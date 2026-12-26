package org.bitexperiments.bci

import androidx.lifecycle.ViewModel
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import org.bitexperiments.bci.data.*
import java.io.Closeable
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.ceil

interface SessionLease {
    fun begin(stop: () -> Unit)
    fun end()
}

enum class Page(val title: String) { STUDIO("Studio"), OFFLINE("FETTUCCINE"), BENCHMARK("Benchmark") }
enum class Phase { EDITING, PLAYING, PAUSED, FINISHED }
enum class Work(val label: String) {
    SCAN("Reading folders"), IMPORT("Importing and verifying"), LOAD("Opening model"),
    PLAY("Replay"), RECOVER("Restoring the last release"), DECODE("Decoding trial"), BENCHMARK("Running cohort"),
}

data class StudioState(
    val catalog: Catalog = Catalog(),
    val library: ConversationLibrary? = null,
    val blocks: List<Block> = emptyList(),
    val speech: ModelPack? = null,
    val lm: ModelPack? = null,
    val lmEnabled: Boolean = false,
    val qwen: QwenSettings = QwenSettings(),
    val settings: Settings = Settings(),
    val phase: Phase = Phase.EDITING,
    val work: Work? = null,
    val speed: Float = 1f,
    val take: Take = Take(),
    val corpus: ValidationCorpus? = null,
    val corpusFile: File? = null,
    val offlinePack: ModelPack? = null,
    val trial: Trial? = null,
    val results: List<OfflineResult> = emptyList(),
    val benchmark: BenchmarkProgress = BenchmarkProgress(),
    val capabilities: String = "",
    val canUseVulkan: Boolean = true,
    val notice: String? = null,
    val error: String? = null,
) {
    val editing get() = phase == Phase.EDITING && work == null
    val busy get() = work != null
    val totalBins get() = blocks.sumOf { it.bins }
    val activeLm get() = lm.takeIf { lmEnabled }
    val lmPacks get() = catalog.models(PackKind.QWEN).filter { it.index == speech?.index }
    val title get() = when (phase) {
        Phase.EDITING -> "Play"
        Phase.PLAYING -> "Pause"
        Phase.PAUSED -> "Resume"
        Phase.FINISHED -> "Play again"
    }
}

/** The VM is the only native owner. A stop flag can be set without waiting
 * behind synchronous JNI. Closing the executor is the final queued action. */
class StudioViewModel(
    private val manager: PackManager,
    private val engine: Engine,
    private val lease: SessionLease,
    private val reports: File,
    private val scratch: File,
    private val sensor: (() -> PowerReading)? = null,
    private val serial: ExecutorCoroutineDispatcher = Executors.newSingleThreadExecutor { r ->
        Thread(r, "BCI native session")
    }.asCoroutineDispatcher(),
) : ViewModel(), Closeable {
    private val scope = CoroutineScope(SupervisorJob() + serial)
    private val mutableState = MutableStateFlow(StudioState())
    val state: StateFlow<StudioState> = mutableState.asStateFlow()
    private val monitor = PowerMonitor()
    private val readings = MutableStateFlow<PowerSnapshot?>(null)
    // Drained between blocking native trials, including samples taken during
    // a long trial that would otherwise be lost when StateFlow conflates them.
    private var pendingPower: MutableList<PowerSnapshot>? = null
    val power = readings.asStateFlow()
    val raster = RasterRing()
    private val session = StreamingSession(engine, raster) { message, enabled, options ->
        mutableState.update { it.copy(lmEnabled = enabled, qwen = options, notice = message) }
    }
    private val offline = OfflineSession(engine)
    private val stopped = AtomicBoolean(false)
    private val closed = AtomicBoolean(false)
    private val drained = CompletableDeferred<Unit>()
    @Volatile private var visible = true
    @Volatile private var foreground = false
    private var task: Job? = null
    private val telemetry = sensor?.let {
        scope.launch(Dispatchers.IO) {
            while (isActive) {
                if (visible || foreground) samplePower()
                delay(2_000)
            }
        }
    }

    init { refresh() }

    private fun samplePower(reset: Boolean = false): PowerSnapshot? = synchronized(monitor) {
        if (reset) {
            monitor.reset()
            pendingPower = mutableListOf()
        }
        val reading = try {
            sensor?.invoke()?.let(monitor::observe)
        } catch (_: Exception) {
            monitor.invalidate()
            null
        }
        readings.value = reading
        if (reading != null) pendingPower?.add(reading)
        reading
    }

    private fun drainPower(): List<PowerSnapshot> = synchronized(monitor) {
        pendingPower?.also { pendingPower = mutableListOf() }.orEmpty()
    }

    @Synchronized private fun submit(
        work: Work, active: Boolean = false, action: suspend () -> Unit,
    ) {
        if (closed.get()) return
        if (task?.isActive == true) {
            if (work == Work.IMPORT) mutableState.update {
                it.copy(notice = "Folder selection skipped while busy. Choose the folder again when this job finishes.")
            }
            return
        }
        stopped.set(false)
        mutableState.update { it.copy(work = work, error = null, notice = null) }
        if (active) {
            try {
                lease.begin(::pause)
                foreground = true
            } catch (e: Exception) {
                mutableState.update { it.copy(work = null, error = e.message ?: "Cannot start the replay service") }
                return
            }
        }
        task = scope.launch {
            try {
                action()
            } catch (failure: Throwable) {
                if (failure !is Exception && failure !is LinkageError) throw failure
                cleanup(::releaseIdle)
                mutableState.update {
                    val keepLm = it.lmEnabled && !(failure is NativeFailure && failure.code == "RESCORE")
                    it.copy(
                        phase = if (it.phase == Phase.PLAYING) Phase.PAUSED else it.phase,
                        error = failure.message ?: failure.javaClass.simpleName,
                        lmEnabled = keepLm, qwen = it.qwen.compatible(it.settings.beam, keepLm),
                    )
                }
            } finally {
                if (!visible) cleanup(::releaseIdle)
                if (active) {
                    cleanup(lease::end)
                    foreground = false
                }
                synchronized(this@StudioViewModel) {
                    task = null
                    mutableState.update { it.copy(work = null) }
                }
            }
        }
    }

    fun dismissNotice() = mutableState.update { it.copy(error = null, notice = null) }
    fun pause() { stopped.set(true) }
    fun setVisible(value: Boolean) {
        visible = value
        if (!value && !closed.get()) scope.launch {
            if (!foreground && !visible) cleanup(::releaseIdle)
        }
    }

    // Even if a device or service disappears during teardown, always drain
    // the other resources and make replay controls available again.
    private fun cleanup(action: () -> Unit) {
        try {
            action()
        } catch (failure: Exception) {
            mutableState.update { it.copy(error = it.error ?: failure.message ?: "Session cleanup failed") }
        }
    }

    private fun releaseIdle() {
        try { session.releaseModel() } finally { offline.close() }
    }

    fun refresh(import: ((stopped: () -> Boolean) -> Unit)? = null) = submit(
        if (import == null) Work.SCAN else Work.IMPORT, active = import != null,
    ) {
        session.close()
        offline.close()
        import?.invoke(stopped::get)
        val old = state.value
        val catalog = manager.discover()
        val issues = catalog.issues.toMutableList()
        val library = catalog.recordings.sortedByDescending { it == old.library?.binary?.parentFile }
            .firstNotNullOfOrNull { directory ->
            runCatching { ConversationLibrary.load(directory) }
                .onFailure { issues += directory.name + " · " + it.message }.getOrNull()
        }
        val models = catalog.models(PackKind.SIRLOIN)
        val speech = models.find { it.id == old.speech?.id }
            ?: models.find { it.index == library?.index && it.channels == CHANNELS } ?: models.firstOrNull()
        val bases = catalog.models(PackKind.FETTUCCINE).filter { it.zeroShotBase }
        val fettuccine = bases.find { it.id == old.offlinePack?.id } ?: bases.firstOrNull()
        val lms = catalog.models(PackKind.QWEN).filter { it.index == speech?.index }
        val lm = lms.find { it.id == old.lm?.id } ?: lms.firstOrNull()
        val useLibrary = old.library != null && old.corpusFile == null && library != null
        val source = if (useLibrary) null else old.corpusFile?.takeIf { it in catalog.corpora }
            ?: catalog.corpora.firstOrNull()
        val loaded = source?.let { file ->
            runCatching { ValidationCorpus.load(file) }.onFailure { issues += file.name + " · " + it.message }.getOrNull()
        }
        val corpus = loaded ?: library?.let(ValidationCorpus::from)
        val blocks = if (old.library != null && old.library.binary == library?.binary &&
            old.library.index == library.index && old.library.clips == library.clips) old.blocks else library?.let {
            it.preset(Preset.PARTNER) ?: it.preset(Preset.PAUSE) ?: listOf(Block(it.speech.first()))
        }.orEmpty()
        val capabilities = runCatching { engine.probe() }.onFailure {
            issues += "Native runtime unavailable · " + it.message
        }.getOrNull()
        val canUseVulkan = capabilities != null && capabilities.opt("vulkan") != false &&
            capabilities.opt("vulkan_available") != false
        val previousSettings = if (canUseVulkan) old.settings else old.settings.cpu
        val settings = if (speech?.checkpoint == old.speech?.checkpoint) previousSettings
            else previousSettings.copy(wakeThreshold = Settings.FIXED_GATE)
        val previous = reports.listFiles()?.filter { it.extension == "json" }?.maxByOrNull { it.lastModified() }
        mutableState.update {
            StudioState(
                catalog = catalog.copy(issues = issues), library = library, blocks = blocks,
                speech = speech, lm = lm, settings = settings, work = it.work, corpus = corpus,
                corpusFile = source.takeIf { loaded != null },
                offlinePack = fettuccine, trial = corpus?.trials?.firstOrNull(),
                capabilities = capabilities?.toString(2).orEmpty(), canUseVulkan = canUseVulkan,
                benchmark = BenchmarkProgress(file = previous),
                notice = it.notice ?: issues.firstOrNull(),
            )
        }
    }

    fun selectRecordings(directory: File) = submit(Work.SCAN) {
        val library = ConversationLibrary.load(directory)
        session.close()
        mutableState.update { s ->
            val corpus = if (s.corpusFile == null) ValidationCorpus.from(library) else s.corpus
            val model = s.catalog.models(PackKind.SIRLOIN).firstOrNull {
                it.channels == CHANNELS && it.index == library.index
            } ?: s.speech
            s.copy(library = library, blocks = listOf(Block(library.speech.first())), take = Take(),
                speech = model, settings = if (model?.checkpoint == s.speech?.checkpoint) s.settings
                    else s.settings.copy(wakeThreshold = Settings.FIXED_GATE),
                lmEnabled = false, qwen = QwenSettings(),
                lm = s.catalog.models(PackKind.QWEN).find { it.index == model?.index },
                phase = Phase.EDITING, corpus = corpus, trial = corpus?.trials?.firstOrNull(), results = emptyList())
        }
    }

    fun selectCorpus(file: File?) = submit(Work.SCAN) {
        val corpus = if (file == null) ValidationCorpus.from(requireNotNull(state.value.library))
            else ValidationCorpus.load(file)
        mutableState.update { it.copy(corpus = corpus, corpusFile = file, trial = corpus.trials.first(), results = emptyList()) }
    }

    fun setBlocks(blocks: List<Block>) {
        mutableState.update { s ->
            if (!s.editing) s else s.copy(blocks = blocks.toList(), notice = null, error = null)
        }
    }

    fun edit() = submit(Work.LOAD) {
        session.discardTake()
        mutableState.update { it.copy(phase = Phase.EDITING, take = Take()) }
    }

    fun setSpeed(speed: Float) {
        require(speed == 1f || speed == 1.5f)
        mutableState.update { it.copy(speed = speed) }
    }

    fun changeSettings(settings: Settings, model: ModelPack? = state.value.speech) {
        if (!state.value.editing) return
        submit(Work.LOAD) {
            releaseIdle()
            mutableState.update { s ->
                val same = s.speech === model
                s.copy(settings = if (s.speech?.checkpoint == model?.checkpoint) settings
                    else settings.copy(wakeThreshold = Settings.FIXED_GATE), speech = model, results = emptyList(),
                    lm = if (same) s.lm else s.catalog.models(PackKind.QWEN).find { it.index == model?.index },
                    lmEnabled = same && s.lmEnabled, qwen = s.qwen.compatible(settings.beam, same && s.lmEnabled))
            }
        }
    }

    fun setLm(enabled: Boolean, choice: ModelPack? = state.value.lm) {
        if (!state.value.editing) return
        submit(Work.LOAD) {
            if (enabled) {
                offline.close()
                val s = state.value
                val lm = requireNotNull(choice) { "Select a compatible Qwen3.5 pack" }
                session.prepare(requireNotNull(s.speech), s.settings, lm, s.qwen)
            } else {
                mutableState.update { it.copy(lmEnabled = false, qwen = QwenSettings()) }
                session.turnOff()
            }
            mutableState.update { it.copy(lm = choice, lmEnabled = enabled && session.hasLm, qwen = session.qwen) }
        }
    }

    /** A single serialized update also works from the default greedy mode. */
    fun applyLowFlickerPreset() {
        val current = state.value
        val lm = current.lm ?: return
        val model = current.speech ?: return
        if (!current.editing) return
        submit(Work.LOAD) {
            offline.close()
            val settings = current.settings.copy(beam = 3)
            val options = current.qwen.copy(live = true, lambda = .30, hysteresis = 2.0,
                marginThreshold = 1.5, wordBoundaryOnly = false, escalationBeam = 0)
            session.prepare(model, settings, lm, options)
            mutableState.update { it.copy(settings = settings, lmEnabled = session.hasLm, qwen = session.qwen) }
        }
    }

    fun setLiveQwenMargin(threshold: Double) {
        val options = state.value.qwen
        if (options.live && threshold.isFinite() && threshold >= 0.0) {
            setQwen(options.copy(marginThreshold = threshold))
        }
    }

    fun setQwen(options: QwenSettings) {
        val current = state.value
        if (!current.editing || current.activeLm == null) return
        val requested = options.copy(userLexicon = options.userLexicon.toList()).compatible(current.settings.beam, true)
        if (requested.pass2UnionBeam > 0 && current.speech?.pass2Available != true) {
            mutableState.update { it.copy(notice = "Pass-2 union needs a dual-mode speech pack.") }
            return
        }
        if (requested == current.qwen) return
        submit(Work.LOAD) {
            offline.close()
            session.prepare(requireNotNull(current.speech), current.settings, current.activeLm, requested)
            mutableState.update { it.copy(lmEnabled = session.hasLm, qwen = session.qwen) }
        }
    }

    fun play(step: Boolean = false, appendRest: Boolean = false) = submit(Work.LOAD, active = !step) {
        val initial = state.value
        val model = requireNotNull(initial.speech) { "Choose a SIRLOIN model folder" }
        val library = requireNotNull(initial.library) { "Choose a conversation pack" }
        val blocks = if (appendRest) initial.blocks + requireNotNull(library.trailingRest(initial.blocks)) else initial.blocks
        val resume = initial.phase == Phase.PAUSED && !appendRest
        offline.close()
        var settings = initial.settings
        val stepTarget = if (resume) initial.take.position + CHUNK else CHUNK
        var fresh = !resume
        var needsRestore = resume && !session.loaded
        var failures = 0
        var next = 0L
        while (!stopped.get()) {
            try {
                // A live joint decision affects later commits and endpoints,
                // so restore it on the replacement backend as well.
                val current = state.value
                val lm = current.activeLm.takeUnless { needsRestore && !current.qwen.needsHistoryReplay }
                session.prepare(model, settings, lm, current.qwen)
                if (fresh) {
                    session.begin(library, blocks, model)
                    fresh = false
                } else if (needsRestore) {
                    session.restore(stopped::get)
                    if (!stopped.get()) session.prepare(model, settings, state.value.activeLm, state.value.qwen)
                    needsRestore = false
                }
                if (stopped.get()) break
                mutableState.update { it.copy(blocks = blocks, phase = Phase.PLAYING, work = Work.PLAY,
                    settings = settings, take = session.take, lmEnabled = session.hasLm, qwen = session.qwen) }
                if (next == 0L) next = System.nanoTime()
                while (!stopped.get() && !session.finished) {
                    val speed = state.value.speed
                    if (!step) {
                        next += (320_000_000.0 / speed).toLong()
                        val remaining = next - System.nanoTime()
                        if (remaining > 0) delay(ceil(remaining / 1e6).toLong())
                        if (stopped.get()) break
                    }
                    session.advance(speed)
                    mutableState.update { it.copy(take = session.take, lmEnabled = session.hasLm) }
                    if (step && session.take.position >= stepTarget) break
                }
                break
            } catch (failure: NativeFailure) {
                val lmFailed = failure.code == "RESCORE" && state.value.lmEnabled
                if ((!failure.deviceLost && !lmFailed) || failures >= 2) throw failure
                failures++
                val previousBackend = settings.backend
                if (failure.deviceLost && failures == 2) settings = settings.cpu
                session.rewind(backendChanged = settings.backend != previousBackend)
                mutableState.update {
                    it.copy(work = Work.RECOVER, take = session.take, settings = settings,
                        lmEnabled = !lmFailed && it.lmEnabled,
                        qwen = it.qwen.compatible(settings.beam, !lmFailed && it.lmEnabled),
                        notice = if (lmFailed) "Turn-end scoring failed. Replaying live words without the LM."
                        else "GPU context lost. Restoring the last release on " + settings.backend.title + ".")
                }
                needsRestore = !fresh
                next = 0
            }
        }
        mutableState.update { s ->
            s.copy(take = session.take, phase = when {
                fresh -> initial.phase
                session.finished -> Phase.FINISHED
                else -> Phase.PAUSED
            })
        }
    }

    fun chooseOffline(pack: ModelPack) = submit(Work.LOAD) {
        offline.close()
        mutableState.update { it.copy(offlinePack = pack, results = emptyList()) }
    }

    fun chooseTrial(trial: Trial) {
        mutableState.update { if (it.busy) it else it.copy(trial = trial, results = emptyList()) }
    }

    fun decode(arm: Arm, fitted: ModelPack?) = submit(Work.DECODE, active = true) {
        session.releaseModel()
        val s = state.value
        val base = requireNotNull(s.offlinePack)
        val trial = requireNotNull(s.trial)
        val result = try {
            offline.decode(base, s.settings.backend, trial, arm, fitted)
        } catch (e: NativeFailure) {
            if (!e.deviceLost || s.settings.backend == Backend.CPU) throw e
            offline.close()
            mutableState.update { it.copy(settings = s.settings.cpu, results = emptyList(),
                notice = "GPU context lost. Retrying this recording on CPU.") }
            offline.decode(base, Backend.CPU, trial, arm, fitted)
        }
        mutableState.update { it.copy(results = it.results.filter { row -> row.arm != arm } + result) }
    }

    fun benchmark(options: BenchmarkOptions) = submit(Work.BENCHMARK, active = true) {
        val s = state.value
        val model = requireNotNull(s.speech)
        val corpus = requireNotNull(s.corpus)
        corpus.match(model)
        offline.close()
        session.releaseModel()
        val handle = session.prepare(model, s.settings, if (BenchMode.LM in options.modes) s.activeLm else null,
            s.qwen.copy(live = false))
        require(BenchMode.LM !in options.modes || session.hasLm) { "Enable turn-end scoring before an LM benchmark" }
        samplePower(reset = true)
        val runner = BenchmarkRunner(engine, reports, scratch)
        try {
            val result = runner.run(handle, model, s.settings, corpus, options,
                power = { if (options.soak) samplePower() else power.value },
                stopped = stopped::get, drainPower = ::drainPower,
                update = { progress -> mutableState.update { it.copy(benchmark = progress) } })
            mutableState.update { it.copy(benchmark = result, notice = when {
                !result.completed && result.soak -> "Soak stopped or interrupted. Partial report saved."
                !result.completed -> "Stopped. Partial report saved."
                result.soak && !result.soakValid -> "Unplugged measurement incomplete. Check the power trace."
                else -> "Validation report saved."
            }) }
        } finally {
            synchronized(monitor) { pendingPower = null }
            session.releaseModel()
        }
    }

    fun leavePage() {
        if (state.value.busy || closed.get()) return
        scope.launch { cleanup(::releaseIdle) }
    }

    @Synchronized override fun close() {
        if (!closed.compareAndSet(false, true)) return
        pause()
        telemetry?.cancel()
        val running = task
        scope.launch {
            try {
                running?.join()
                cleanup(session::close)
                cleanup(offline::close)
            } finally {
                drained.complete(Unit)
                scope.cancel()
                serial.close()
            }
        }
    }

    suspend fun awaitDrained() = drained.await()
    override fun onCleared() = close()
}
