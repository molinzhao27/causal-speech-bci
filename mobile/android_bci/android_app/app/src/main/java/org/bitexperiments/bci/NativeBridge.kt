package org.bitexperiments.bci

import org.bitexperiments.bci.data.*
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer

enum class Backend(val title: String, val code: Int) { VULKAN("Vulkan", 1), CPU("CPU", 0) }
enum class Policy(val title: String, val code: Int) {
    CONF_LA3("ConfLA-3", 2), LA3("LA-3", 1), FREE("Unconstrained", 0)
}
// These settings can change on an open model between takes. They never
// require reopening the speech pack or loading a second copy of Qwen.
data class QwenSettings(
    val incremental: Boolean = false,
    val live: Boolean = false,
    val lambda: Double = .60,
    val hysteresis: Double = .15,
    val wordBoundaryOnly: Boolean = false,
    val marginThreshold: Double = 0.0,
    val truecaseAndQuestion: Boolean = false,
    val userLexicon: List<String> = emptyList(),
    val preserveDigits: Boolean = false,
    val crossTurnContextTurns: Int = 0,
    val pass2UnionBeam: Int = 0,
    val pass2Weight: Double = .5,
    val delayTerminalCollection: Boolean = false,
    val escalationBeam: Int = 0,
    val escalationMargin: Double = 1.5,
) {
    init {
        require(lambda.isFinite() && lambda >= 0)
        require(hysteresis.isFinite() && hysteresis >= 0)
        require(marginThreshold.isFinite() && marginThreshold >= 0)
        require(crossTurnContextTurns in 0..2)
        require(pass2UnionBeam in listOf(0, 8, 16) && pass2Weight in 0.0..1.0)
        require(escalationBeam in listOf(0, 3, 5, 8) && escalationMargin.isFinite() && escalationMargin >= 0)
        require(validLexicon(userLexicon))
    }

    companion object {
        fun validLexicon(names: List<String>) = names.size <= 4096 && names.all { name ->
            name.isNotBlank() && name.toByteArray().size <= 256 && name.none(Char::isISOControl)
        }
    }

    val advanced get() = truecaseAndQuestion || preserveDigits || crossTurnContextTurns > 0 ||
        pass2UnionBeam > 0 || (live && (delayTerminalCollection || escalationBeam > 0))
    val needsHistoryReplay get() = live || crossTurnContextTurns > 0 || preserveDigits

    // This is a versioned settings request, disjoint from all absolute
    // POSIX pack paths. Older libraries reject it before touching the LM.
    internal fun nativeRequest(): String {
        val turn = JSONObject().put("pass2_union_beam", pass2UnionBeam).put("pass2_weight", pass2Weight)
            .put("truecase_and_question", truecaseAndQuestion).put("cross_turn_context_turns", crossTurnContextTurns)
            .put("user_lexicon", JSONArray(if (truecaseAndQuestion) userLexicon else emptyList<String>()))
        return "bci+qwen:v1:" + JSONObject().put("turn", turn).put("preserve_digits", preserveDigits)
            .put("incremental", incremental).put("live", live).put("lambda", lambda)
            .put("hysteresis_delta", hysteresis).put("word_boundary_only", wordBoundaryOnly)
            .put("margin_threshold", marginThreshold).put("delay_terminal_collection", delayTerminalCollection)
            .put("escalation_beam", escalationBeam).put("escalation_margin", escalationMargin)
    }

    fun compatible(beam: Int, lmEnabled: Boolean) = when {
        !lmEnabled -> QwenSettings()
        beam != 3 && live && escalationBeam == 0 -> copy(live = false)
        else -> this
    }
}

data class Settings(
    val backend: Backend = Backend.VULKAN,
    val closedGate: Backend = Backend.VULKAN,
    val beam: Int = 1,
    val policy: Policy = Policy.CONF_LA3,
    val longHold: Boolean = true,
    val wakeThreshold: Float = FIXED_GATE,
    val enableCoopmat: Boolean = false,
) {
    init {
        require(beam in listOf(1, 3, 8))
        require(wakeThreshold > 0f && wakeThreshold <= 1f)
    }
    companion object { const val FIXED_GATE = .35f }
    val search get() = if (beam == 1) "Greedy" else "Beam-$beam"
    val cpu get() = copy(backend = Backend.CPU, closedGate = Backend.CPU, enableCoopmat = false)
}

class NativeFailure(detail: String) : IllegalStateException(detail) {
    val operation = detail.substringBefore(": ")
    // Only the JNI operation or an explicit leading error code can
    // classify a failure. Provider paths and filenames are arbitrary text.
    private val tag = detail.substringAfter(": ").substringBefore(' ').removeSurrounding("[", "]")
    val code = when {
        tag in setOf("VK_ERROR_DEVICE_LOST", "DEVICE_LOST", "BCI_ERROR_DEVICE_LOST") -> "VK_ERROR_DEVICE_LOST"
        operation in setOf("studioSetTurnRescore", "rescore") || tag in setOf("RESCORE", "LM_ERROR") -> "RESCORE"
        else -> "NATIVE"
    }
    val deviceLost get() = code == "VK_ERROR_DEVICE_LOST"
}

/** All calls, including close, occur on one serial owner. Tests inject this
 * interface and never initialize NativeBridge or load a placeholder library. */
interface Engine {
    val build: BenchmarkBuild
    fun probe(): JSONObject
    fun open(pack: ModelPack, options: Settings, lm: ModelPack? = null): Long
    fun close(handle: Long)
    fun rescore(handle: Long, lm: ModelPack?)
    fun setIncrementalQwen(handle: Long, enabled: Boolean)
    fun setLiveQwenRescore(handle: Long, options: QwenSettings)
    fun setQwenOptions(handle: Long, options: QwenSettings)
    fun reset(handle: Long, day: Int)
    val mixedDays: Boolean get() = false
    fun step(handle: Long, spikes: ByteBuffer, bins: Int, day: Int, eof: Boolean, dayStart: Int = 0): Prediction
    fun benchmark(handle: Long, corpus: File, paced: Boolean, modes: String): JSONObject
    fun openOffline(pack: ModelPack, backend: Backend): Long
    fun closeOffline(handle: Long)
    fun setAdapter(handle: Long, adapter: Adapter)
    fun decode(handle: Long, values: FloatArray, trial: Trial): JSONObject
}

internal object NativeBridge {
    init { System.loadLibrary("bci_jni") }

    external fun buildType(): String
    external fun probeCapabilitiesJson(): ByteArray
    external fun studioOpen(
        path: String?, fds: IntArray?, names: Array<String>?,
        lmPath: String?, lmFds: IntArray?, lmNames: Array<String>?,
        backend: Int, closedGate: Int, beam: Int, policy: Int, longHold: Boolean, rescore: Boolean,
        wakeThreshold: Float, enableCoopmat: Boolean, cache: String, qwenCache: String,
    ): Long
    external fun studioClose(handle: Long)
    external fun studioSetTurnRescore(handle: Long, path: String?, fds: IntArray?, names: Array<String>?, enabled: Boolean)
    external fun studioSetIncrementalQwen(handle: Long, enabled: Boolean)
    external fun studioSetLiveQwenRescore(
        handle: Long, enabled: Boolean, lambda: Double, hysteresis: Double, wordBoundaryOnly: Boolean,
    )
    external fun studioSetLiveQwenRescoreWithMargin(
        handle: Long, enabled: Boolean, lambda: Double, hysteresis: Double, wordBoundaryOnly: Boolean,
        marginThreshold: Double,
    )
    external fun studioReset(handle: Long, day: Int)
    external fun studioMixedDaySupported(): Boolean
    external fun studioStepJson(
        handle: Long, spikes: ByteBuffer, bins: Int, channels: Int, day: Int, dayStart: Int, eof: Boolean, output: ByteBuffer,
    ): Int
    external fun studioRunBenchmarkJson(handle: Long, corpus: String, paced: Boolean, modes: String): ByteArray
    external fun fettuccineOpen(path: String?, fds: IntArray?, names: Array<String>?, backend: Int, cache: String): Long
    external fun fettuccineClose(handle: Long)
    external fun fettuccineSetPreAdapter(
        handle: Long, kind: Int, weights: FloatArray?, bias: FloatArray?, gain: FloatArray?,
    )
    external fun fettuccineDecodeJson(
        handle: Long, spikes: FloatArray, bins: Int, channels: Int, day: Int, maxTokens: Int, beam: Int,
    ): ByteArray
}

class JniEngine(codeCacheDir: File, appVersion: String, deviceModel: String) : Engine {
    override val build by lazy { BenchmarkBuild(NativeBridge.buildType(), appVersion, deviceModel) }
    private val speechCache = File(codeCacheDir, "bci_vk_sirloin.cache").absolutePath
    private val offlineCache = File(codeCacheDir, "bci_vk_fettuccine.cache").absolutePath
    private val qwenCache = File(codeCacheDir, "bci_vk_qwen35.cache").absolutePath
    private val output = ByteBuffer.allocateDirect(256 * 1024)
    private val utf8 = ByteArray(output.capacity())

    private fun parse(bytes: ByteArray, length: Int = bytes.size): JSONObject {
        val json = JSONObject(String(bytes, 0, length, Charsets.UTF_8))
        if (!json.isNull("error") && json.opt("error") != false) {
            throw NativeFailure("engine: [" + json.optString("code", "NATIVE") + "] " + json.get("error"))
        }
        return json
    }

    override fun probe() = parse(NativeBridge.probeCapabilitiesJson())

    override fun open(pack: ModelPack, options: Settings, lm: ModelPack?): Long {
        require(pack.kind == PackKind.SIRLOIN)
        if (lm != null) require(lm.kind == PackKind.QWEN && lm.index == pack.index)
        val bridge = NativeBridge // resolve library before detaching any descriptors
        NativeSource.open(pack).use { source ->
            lm?.let(NativeSource::open).use { q ->
                return bridge.studioOpen(
                    source.path, source.transfer(), source.names, q?.path, q?.transfer(), q?.names,
                    options.backend.code, options.closedGate.code, options.beam, options.policy.code,
                    options.longHold, q != null, options.wakeThreshold, options.enableCoopmat, speechCache, qwenCache,
                )
            }
        }
    }

    override fun close(handle: Long) = NativeBridge.studioClose(handle)
    override fun reset(handle: Long, day: Int) = NativeBridge.studioReset(handle, day)
    override fun rescore(handle: Long, lm: ModelPack?) {
        val bridge = NativeBridge
        lm?.let(NativeSource::open).use {
            bridge.studioSetTurnRescore(handle, it?.path, it?.transfer(), it?.names, lm != null)
        }
    }

    override fun setIncrementalQwen(handle: Long, enabled: Boolean) =
        NativeBridge.studioSetIncrementalQwen(handle, enabled)

    override fun setLiveQwenRescore(handle: Long, options: QwenSettings) {
        if (!options.live || options.marginThreshold == 0.0) {
            NativeBridge.studioSetLiveQwenRescore(
                handle, options.live, options.lambda, options.hysteresis, options.wordBoundaryOnly,
            )
        } else try {
            NativeBridge.studioSetLiveQwenRescoreWithMargin(
                handle, true, options.lambda, options.hysteresis, options.wordBoundaryOnly, options.marginThreshold,
            )
        } catch (_: UnsatisfiedLinkError) {
            throw NativeFailure("This runtime does not support a live Qwen margin.")
        }
    }

    override fun setQwenOptions(handle: Long, options: QwenSettings) =
        NativeBridge.studioSetTurnRescore(handle, options.nativeRequest(), null, null, true)

    override val mixedDays by lazy { NativeBridge.studioMixedDaySupported() }

    override fun step(handle: Long, spikes: ByteBuffer, bins: Int, day: Int, eof: Boolean, dayStart: Int): Prediction {
        output.clear()
        val n = NativeBridge.studioStepJson(handle, spikes, bins, CHANNELS, day, dayStart, eof, output)
        output.get(utf8, 0, n)
        return Prediction.parse(parse(utf8, n))
    }

    override fun benchmark(handle: Long, corpus: File, paced: Boolean, modes: String) =
        parse(NativeBridge.studioRunBenchmarkJson(handle, corpus.absolutePath, paced, modes))

    override fun openOffline(pack: ModelPack, backend: Backend): Long {
        require(pack.kind == PackKind.FETTUCCINE)
        val bridge = NativeBridge
        return NativeSource.open(pack).use {
            bridge.fettuccineOpen(it.path, it.transfer(), it.names, backend.code, offlineCache)
        }
    }

    override fun closeOffline(handle: Long) = NativeBridge.fettuccineClose(handle)
    override fun setAdapter(handle: Long, adapter: Adapter) =
        NativeBridge.fettuccineSetPreAdapter(handle, adapter.kind, adapter.weights, adapter.bias, adapter.gain)
    override fun decode(handle: Long, values: FloatArray, trial: Trial) =
        parse(NativeBridge.fettuccineDecodeJson(handle, values, trial.bins, trial.channels, trial.day, trial.offlineTokens, 1))
}
