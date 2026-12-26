package org.bitexperiments.bci.data

import org.bitexperiments.bci.Backend
import org.bitexperiments.bci.Engine
import java.io.Closeable

enum class Arm(val key: String, val kind: Int, val latent: Boolean = false, val gain: Boolean = false) {
    ZERO("zero_shot", 0),
    ORTHO("ortho4x128", 1),
    SHIFT_ORTHO("shift_scale_ortho4x128", 1, gain = true),
    AFFINE("affine", 2),
    SO512("so512", 2),
    LATENT("latent_so", 0, latent = true),
    ORTHO_LATENT("ortho4x128_plus_latent_so", 1, latent = true),
    BLOCK_AFFINE("block_affine4x128", 1),
    LOWRANK("lowrank_affine", 2),
    SHUFFLED("ortho4x128_shuffled", 2),
    SHIFT_SHUFFLED("shift_scale_ortho4x128_shuffled", 2, gain = true),
    SHIFT_SO512("shift_scale_so512", 2, gain = true),
    SHIFT("shift_scale", 2, gain = true),
    CLOSED_FORM("closed_form_shift_scale", 2, gain = true),
    LATENT_SHIFT("latent_shift_scale_so", 0, latent = true);

    fun label(channels: Int) = key.replace("4x128", (channels / 128).toString() + "x128")

    fun accepts(base: ModelPack, candidate: ModelPack, day: Int): Boolean {
        val m = candidate.manifest
        return this != ZERO && candidate.kind == PackKind.FETTUCCINE &&
            candidate.index == base.index && candidate.channels == base.channels &&
            candidate.checkpoint == base.checkpoint && m.optInt("pre_adapter_kind", -1) == kind &&
            m.optBoolean("has_latent_adapter") == latent &&
            base.supportsDay(day) && candidate.supportsDay(day) &&
            candidate.condition.removeSuffix("_seq") in listOf(key, label(base.channels))
    }
}

class Adapter(val kind: Int, val weights: FloatArray?, val bias: FloatArray?, val gain: FloatArray?) {
    companion object {
        val none = Adapter(0, null, null, null)

        /** The exporter folds the matrix exponential into FP32 rows. Physical
         * blocks stay in export order, bias and gain stay in native order. */
        fun read(arm: Arm, pack: ModelPack, base: ModelPack, day: Int): Adapter {
            require(!arm.latent && arm.accepts(base, pack, day)) { "Adapter, checkpoint or recording day does not match" }
            val tensors = pack.manifest.getJSONObject("tensors")
            val c = base.channels
            fun tensor(name: String, rows: Int, cols: Int): FloatArray? {
                val t = tensors.optJSONObject("pre_adapter.$name") ?: return null
                val start = t.getLong("offset")
                require(t.getInt("bits") == 32 && t.getBoolean("raw") && start >= 0 && start % 4L == 0L &&
                    t.getInt("rows") == rows && t.getInt("cols") == cols && t.getLong("bytes") == 4L * rows * cols &&
                    start <= pack.weightBytes - rows * cols * 4L) { "Invalid pre_adapter.$name" }
                return pack.files.readFloats(pack.kind.weights, start, rows * cols)
            }
            val w = requireNotNull(tensor("weight", c, if (arm.kind == 1) 128 else c))
            val b = tensor("bias", 1, c)
            val g = tensor("gain", 1, c)
            require(arm.gain == (g != null)) { "Incorrect gain for " + arm.key }
            require((arm.gain || arm in setOf(Arm.AFFINE, Arm.BLOCK_AFFINE, Arm.LOWRANK)) == (b != null)) {
                "Incorrect bias for " + arm.key
            }
            return Adapter(arm.kind, w, b, g)
        }
    }
}

data class OfflineResult(
    val arm: Arm, val source: String?, val text: String, val error: WordError?,
    val encodeMs: Double?, val decodeMs: Double?, val tokenIds: List<Int> = emptyList(),
)

class OfflineSession(private val engine: Engine) : Closeable {
    private var handle = 0L
    private var base: ModelPack? = null
    private var backend: Backend? = null
    private var trial: Trial? = null
    private var samples: FloatArray? = null
    private val cache = mutableMapOf<String, Adapter>()

    fun decode(pack: ModelPack, device: Backend, selected: Trial, arm: Arm, fitted: ModelPack?): OfflineResult {
        require(pack.zeroShotBase && selected.channels == pack.channels && selected.index == pack.index) {
            "Select a matching zero_shot base pack"
        }
        require(pack.supportsDay(selected.day)) { "Model has no map for this recording day" }
        if (arm != Arm.ZERO) require(fitted != null && arm.accepts(pack, fitted, selected.day)) {
            "Select a fitted " + arm.key + " pack for this checkpoint and day"
        }
        // The hot-swap ABI only changes the input adapter. A latent rotation
        // lives after the U-Net, so load the entire authenticated fitted pack
        // and leave its (possibly combined) input map intact.
        val target = if (arm.latent) requireNotNull(fitted) else pack
        if (base !== target || backend != device) {
            close()
            handle = engine.openOffline(target, device)
            base = target
            backend = device
        }
        if (trial !== selected) {
            samples = selected.samples()
            trial = selected
        }
        val adapter = if (arm.latent) null else if (arm == Arm.ZERO) Adapter.none else {
            val source = requireNotNull(fitted)
            cache.getOrPut(source.id) {
                // The native loader already authenticated the base. Other daily
                // packs are read directly here, so authenticate before slicing.
                if (source !== pack) source.verify()
                Adapter.read(arm, source, pack, selected.day)
            }
        }
        if (adapter != null) engine.setAdapter(handle, adapter)
        val result = engine.decode(handle, requireNotNull(samples), selected)
        val text = result.getString("text")
        val error = selected.reference.takeIf { it.isNotBlank() }?.let {
            wordError(normalizedWords(it), normalizedWords(text))
        }
        return OfflineResult(
            arm, if (arm == Arm.ZERO) null else fitted?.files?.label, text, error,
            result.finite("encode_ms"), result.finite("decode_ms"),
            result.optJSONArray("token_ids")?.let { ids -> List(ids.length()) { ids.getInt(it) } }.orEmpty(),
        )
    }

    override fun close() {
        val old = handle
        handle = 0L
        base = null
        trial = null
        samples = null
        backend = null
        cache.clear()
        if (old != 0L) engine.closeOffline(old)
    }
}
