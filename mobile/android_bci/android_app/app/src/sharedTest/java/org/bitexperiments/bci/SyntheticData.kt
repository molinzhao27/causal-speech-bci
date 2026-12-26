package org.bitexperiments.bci

import org.bitexperiments.bci.data.*
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Small, deterministic, validation-only data for format and UI tests. No
 * production engine will accept the synthetic one-tensor model blobs. */
internal const val DAY = 8
internal val INDEX = "a".repeat(64)
internal val CHECKPOINT = "b".repeat(64)

internal fun validationHeader(index: String = INDEX) =
    JSONObject().put("split", "val").put("val_index_sha256", index)

internal fun modelFolder(
    root: File,
    kind: PackKind = PackKind.SIRLOIN,
    arm: Arm = Arm.ZERO,
    index: String = INDEX,
    day: Int = DAY,
    channels: Int = CHANNELS,
    name: String = kind.name.lowercase() + "-" + arm.key,
): File {
    val dir = File(root, name).apply { mkdirs() }
    val weights = File(dir, kind.weights)
    val tensors = JSONObject()
    val sidecars = JSONObject()
    kind.companions.forEach { member ->
        val file = File(dir, member).apply { writeText("fixture-$member") }
        sidecars.put(member, file.inputStream().sha256())
    }
    if (arm.kind == 0) weights.writeText("tiny") else {
        val cols = if (arm.kind == 1) 128 else channels
        val data = ByteBuffer.allocate((channels * cols + 2 * channels) * 4).order(ByteOrder.LITTLE_ENDIAN)
        fun tensor(key: String, rows: Int, columns: Int, value: Float) {
            tensors.put("pre_adapter.$key", JSONObject().put("raw", true).put("bits", 32)
                .put("offset", data.position()).put("rows", rows).put("cols", columns)
                .put("bytes", rows * columns * 4))
            repeat(rows * columns) { data.putFloat(value) }
        }
        tensor("weight", channels, cols, .25f)
        if (arm.gain) tensor("gain", 1, channels, 2f)
        if (arm.gain || arm in setOf(Arm.AFFINE, Arm.BLOCK_AFFINE, Arm.LOWRANK)) tensor("bias", 1, channels, 1f)
        weights.writeBytes(data.array().copyOf(data.position()))
    }
    val hash = weights.inputStream().sha256()
    val manifest = validationHeader(index)
    if (kind == PackKind.QWEN) {
        manifest.put("schema", 2).put("layout", "linear").put("modelName", "Qwen/Qwen3.5-0.8B-Base")
            .put("weightBytes", weights.length()).put("weightSHA256", hash)
            .put("tokenizerSHA256", sidecars.getString("qwen35_tokenizer.json"))
    } else {
        manifest.put("d_model", 512).put("checkpoint_sha256", CHECKPOINT)
            .put("in_channels", channels).put("chunk_bins", CHUNK)
        val header = if (kind == PackKind.SIRLOIN) {
            val metal = JSONObject().put("version", 2).put("quant_mode", "w8")
                .put("encoder_quant", "w8").put("n_enc_layers", 2)
            manifest.put("schema_version", 3).put("metal", metal).put("quant", "w8")
                .put("arch_variant", "metal").put("attn_impl", "flash").put("functions", JSONObject())
                .put("n_layers", 2).put("pass2_max_bins", 96)
                .put("day_affines", JSONObject().put("day_ids", JSONArray(listOf(3, 4, day))))
            metal
        } else {
            if (arm != Arm.ZERO) manifest.put("adapter_day", day)
            manifest.put("schema_version", 1).put("pre_adapter_kind", arm.kind)
                .put("tensors", tensors).put("condition", arm.key).put("has_latent_adapter", arm.latent)
        }
        header.put("weight_bytes", weights.length()).put("weight_sha256", hash).put("sidecar_sha256", sidecars)
    }
    File(dir, kind.manifest).writeText(manifest.toString())
    return dir
}

internal fun recordings(root: File, bins: Int = 64, index: String = INDEX): File {
    val dir = File(root, "library").apply { mkdirs() }
    val binary = File(dir, "conversation_pack.bin")
    val raw = ByteBuffer.allocate((bins + 32 + 64) * CHANNELS * 2).order(ByteOrder.LITTLE_ENDIAN)
    repeat(raw.capacity() / 2) { raw.putShort(if ((it + it / CHANNELS * 9) % 13 == 0) 0x4000 else 0x3800) }
    binary.writeBytes(raw.array())
    fun word(text: String, start: Int, end: Int) =
        JSONObject().put("text", text).put("start_bin", start).put("end_bin", end)
    fun clip(id: String, kind: String, day: Int, trial: Int, offset: Int, length: Int, words: JSONArray) =
        JSONObject().put("id", id).put("kind", kind).put("day", day).put("date", "2024.05.0$day")
            .put("normalization", "released_t15").put("offset_bins", offset).put("bins", length)
            .put("segments", JSONArray().put(JSONObject().put("trial", trial).put("block", 1)
                .put("start_bin", 0).put("bins", length))).put("words", words)
    val clips = JSONArray()
        .put(clip("val-7", "speech", DAY, 7, 0, bins, JSONArray()
            .put(word("hello", 0, 16)).put(word("there", 24, 32))))
        .put(clip("val-8", "speech", 3, 8, bins, 32, JSONArray().put(word("different", 0, 32))))
        .put(clip("pause-8", "silence", DAY, 0, bins + 32, 64, JSONArray()))
    val json = validationHeader(index).put("schema_version", 1).put("participant", "T15")
        .put("bin_ms", BIN_MS).put("chunk_bins", CHUNK).put("channels", CHANNELS)
        .put("dtype", "<f2").put("file", binary.name).put("sha256", binary.inputStream().sha256())
        .put("clips", clips)
    File(dir, "conversation_pack.json").writeText(json.toString())
    return dir
}

internal fun File.mutate(block: (JSONObject) -> Unit) {
    val data = JSONObject(readText())
    block(data)
    writeText(data.toString())
}

internal fun createSessionData(root: File, bins: Int = 64) {
    recordings(root, bins)
    for (kind in PackKind.entries) modelFolder(root, kind)
    for (arm in Arm.entries.drop(1)) modelFolder(root, PackKind.FETTUCCINE, arm)
}
