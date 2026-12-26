package org.bitexperiments.bci

import org.bitexperiments.bci.data.*
import java.io.Closeable

data class Take(
    val position: Int = 0,
    val count: Int = 0,
    val boundDay: Int = -1,
    val transcript: Transcript = Transcript(),
    val result: Prediction = Prediction(),
    val timing: Timing = Timing(),
    val lastMs: Double? = null,
    val recoveries: Int = 0,
    val lastLiveQwen: QwenTelemetry? = null,
    val lastTurnQwen: QwenTelemetry? = null,
    val greedyFastPaths: Int = 0,
    val escalations: Int = 0,
)

internal class StreamingSession(
    private val engine: Engine,
    val raster: RasterRing,
    private val warning: (String, Boolean, QwenSettings) -> Unit,
) : Closeable {
    private var handle = 0L
    private var opened: ModelPack? = null
    private var options: Settings? = null
    private var activeLm: ModelPack? = null
    var qwen = QwenSettings()
        private set
    private var stream: FrameReader? = null
    private var checkpoint = Take()
    private var changingBackend = false
    private val replayText = mutableMapOf<Int, String>()
    private var timings = Timings()
    var take = Take()
        private set
    val hasLm get() = activeLm != null
    val finished get() = stream?.total == take.position

    fun prepare(model: ModelPack, settings: Settings, lm: ModelPack?, requested: QwenSettings = QwenSettings()): Long {
        if (opened !== model || options != settings || handle == 0L) {
            releaseModel()
            handle = engine.open(model, settings)
            check(handle != 0L) { "Model initialization failed" }
            opened = model
            options = settings
        }
        if (activeLm !== lm) {
            require(lm == null || (lm.index == model.index && lm.kind == PackKind.QWEN)) {
                "Language model validation fingerprint mismatch"
            }
            try {
                engine.rescore(handle, lm)
                activeLm = lm
                qwen = QwenSettings()
            } catch (failure: Exception) {
                if (failure is NativeFailure && failure.deviceLost) throw failure
                disableLm("Turn-end scoring unavailable. " + failure.message)
            }
        }
        if (hasLm) configureQwen(requested.compatible(settings.beam, true))
        return handle
    }

    private fun configureQwen(requested: QwenSettings) {
        if (requested == qwen) return
        try {
            if (requested.advanced || qwen.advanced) {
                // Native validation and cache allocation happen before the
                // accepted settings replace the current model's session.
                engine.setQwenOptions(handle, requested)
                qwen = requested
                return
            }
            if (qwen.incremental != requested.incremental) {
                engine.setIncrementalQwen(handle, requested.incremental)
                qwen = qwen.copy(incremental = requested.incremental)
            }
            if (qwen.live != requested.live || (requested.live && qwen != requested)) {
                engine.setLiveQwenRescore(handle, requested)
            }
            qwen = requested
        } catch (failure: Exception) {
            if (failure is NativeFailure && failure.deviceLost) throw failure
            // Leave standard turn-end scoring and any previously accepted
            // options available on older runtimes and unsupported backends.
            warning("Qwen option unavailable. " + failure.message, hasLm, qwen)
        }
    }

    private fun disableLm(message: String) {
        activeLm = null
        qwen = QwenSettings()
        try {
            if (handle != 0L) engine.rescore(handle, null)
        } catch (failure: Exception) {
            releaseModel()
            throw failure
        } finally {
            warning(message, false, qwen)
        }
    }

    fun turnOff() {
        if (activeLm != null) {
            try {
                engine.rescore(handle, null)
                activeLm = null
                qwen = QwenSettings()
            } catch (failure: Exception) {
                releaseModel()
                throw failure
            }
        }
    }

    fun begin(library: ConversationLibrary, blocks: List<Block>, model: ModelPack) {
        require(library.index == model.index && model.channels == CHANNELS) { "Choose a matching T15 speech model" }
        require(blocks.isNotEmpty())
        discardTake()
        stream = FrameReader(library, blocks)
        engine.reset(handle, blocks.first().clip.day)
    }

    /** Rebuild hidden state from exactly the observed prefix after a lifecycle
     * drain or a device loss. No callback, cue, WER, or release is replayed to UI. */
    fun restore(stopped: () -> Boolean) {
        val reader = stream ?: return
        // A carried context must be rebuilt from the same decoded releases.
        // Isolated turn-end scoring can reuse the original releases directly.
        if (!qwen.needsHistoryReplay) turnOff()
        val releases = take.transcript.messages.filter { it.endpoint != null }.associateBy { it.bin }
        val startDay = reader.blocks.first().clip.day
        engine.reset(handle, startDay)
        var position = 0
        var day = startDay
        var awake = false
        // A stopped fallback may need to rebuild the prefix from bin zero.
        if (changingBackend) replayText.clear()
        raster.clear()
        while (position < take.position) {
            if (stopped()) {
                releaseModel()
                return
            }
            reader.read(position)
            raster.stage(reader.samples, reader.count)
            val suffix = if (engine.mixedDays) reader.dayStart else 0
            day = if (suffix > 0) reader.day else reader.decoderDay(awake, day)
            position += reader.count
            val step = engine.step(handle, reader.samples, reader.count, day, position == reader.total, suffix)
            handleScoringErrors(step, restoring = true)
            val expected = releases[position]
            val released = step.endpoint != null && step.text.isNotBlank()
            check(if (expected != null) {
                released && expected.endpoint == step.endpoint &&
                    (changingBackend || (replayText[position] ?: expected.original) == step.text)
            } else !released) {
                "Recovery changed a released turn at bin $position. Edit the take to restart."
            }
            // A CPU near-tie can resolve differently. Preserve the displayed
            // release and check the CPU result on later same-backend restores.
            if (changingBackend && expected != null && expected.original != step.text) {
                replayText[position] = step.text
            }
            awake = step.awake && step.endpoint == null
            raster.commit(reader.count)
        }
        changingBackend = false
    }

    fun advance(speed: Float = 1f) {
        val reader = requireNotNull(stream)
        reader.read(take.position)
        val end = take.position + reader.count
        raster.stage(reader.samples, reader.count)
        // The extension needs original spikes to preserve the incoming suffix
        // in replay history. Older runtimes consume the idle mask directly.
        val suffix = if (engine.mixedDays) reader.dayStart else 0
        val day = if (suffix > 0) reader.day
            else reader.decoderDay(take.result.awake && take.result.endpoint == null, take.boundDay)
        val start = System.nanoTime()
        val result = engine.step(handle, reader.samples, reader.count, day, end == reader.total, suffix)
        val elapsed = (System.nanoTime() - start) / 1e6
        val transcript = take.transcript.observe(result, reader.events, end)
        raster.commit(reader.count)
        timings.add(elapsed, result.gpuMs, speed)
        // Throttled arrivals have no timing. Keep the latest measurement
        // visible until the next window or turn starts.
        val lastLive = result.liveQwen ?: take.lastLiveQwen.takeUnless {
            result.rolled || result.refreshed || result.woke || take.result.endpoint != null
        }
        // Only count new proposals. A skipped packet may retain the last
        // cache metrics, and recovery replays are never new decisions.
        take = Take(end, reader.count, day, transcript, result, timings.summary(), elapsed, take.recoveries,
            lastLiveQwen = lastLive,
            lastTurnQwen = if (result.endpoint != null) result.revision?.qwen else take.lastTurnQwen,
            greedyFastPaths = take.greedyFastPaths + (result.liveQwen?.greedyFastPaths ?: 0),
            escalations = take.escalations + (result.liveQwen?.escalations ?: 0))
        if (result.endpoint != null && result.text.isNotBlank()) checkpoint = take
        handleScoringErrors(result, restoring = false)
    }

    private fun handleScoringErrors(result: Prediction, restoring: Boolean) {
        if (result.rescoreError != null && (hasLm || restoring)) {
            val message = if (restoring) "Turn-end scoring disabled during recovery. "
                else "Live words retained. Turn-end scoring disabled. "
            disableLm(message + result.rescoreError)
        } else if (result.liveQwenError != null && qwen.live) {
            // The controller already disarmed capture and cleared its cache.
            qwen = qwen.copy(live = false)
            warning("Live Qwen disabled. " + result.liveQwenError, hasLm, qwen)
        }
    }

    fun rewind(backendChanged: Boolean) {
        val recoveries = take.recoveries + 1
        if (backendChanged) changingBackend = true
        releaseModel()
        take = checkpoint.copy(recoveries = recoveries)
        raster.clear()
        // Timings after recovery describe the replacement backend only.
        timings = Timings()
        take = take.copy(timing = Timing(), lastMs = null, lastLiveQwen = null)
    }

    val loaded get() = handle != 0L

    fun releaseModel() {
        val old = handle
        handle = 0L
        activeLm = null
        qwen = QwenSettings()
        opened = null
        options = null
        if (old != 0L) engine.close(old)
    }

    fun discardTake() {
        stream?.close()
        stream = null
        timings = Timings()
        checkpoint = Take()
        changingBackend = false
        replayText.clear()
        take = Take()
        raster.clear()
    }

    override fun close() {
        try { discardTake() } finally { releaseModel() }
    }
}
