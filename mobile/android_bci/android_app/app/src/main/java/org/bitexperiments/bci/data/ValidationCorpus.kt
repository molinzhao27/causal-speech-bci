package org.bitexperiments.bci.data

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

data class Trial(
    val id: String,
    val day: Int,
    val bins: Int,
    val channels: Int,
    val reference: String,
    val index: String,
    private val file: File?,
    private val byteOffset: Long,
    private val float16: Boolean,
    private val inline: JSONArray? = null,
    private val checksum: String? = null,
    val revisionBins: Int? = null,
    val offlineTokens: Int = 96,
) {
    fun samples(): FloatArray {
        val count = bins * channels
        val values = FloatArray(count)
        if (inline != null) {
            if (inline.optJSONArray(0) != null) {
                for (i in 0 until bins) {
                    val frame = inline.getJSONArray(i)
                    require(frame.length() == channels)
                    for (j in 0 until channels) values[i * channels + j] = frame.getDouble(j).toFloat()
                }
            } else for (i in 0 until count) values[i] = inline.getDouble(i).toFloat()
        } else {
            val path = requireNotNull(file)
            if (checksum != null) require(path.inputStream().sha256() == checksum) { "Checksum mismatch for $id" }
            RandomAccessFile(path, "r").use { source ->
                source.seek(byteOffset)
                val buffer = ByteBuffer.allocate(64 * 1024).order(ByteOrder.LITTLE_ENDIAN)
                var i = 0
                val stride = if (float16) 2 else 4
                while (i < count) {
                    val n = minOf(buffer.capacity() / stride, count - i)
                    source.readFully(buffer.array(), 0, n * stride)
                    buffer.rewind()
                    if (float16) repeat(n) { values[i++] = halfToFloat(buffer.short) }
                    else { buffer.asFloatBuffer().get(values, i, n); i += n }
                }
            }
        }
        require(values.all { it.isFinite() }) { "Non-finite sample in $id" }
        return values
    }
}

class ValidationCorpus(
    val index: String, val trials: List<Trial>, val flushBins: Int, val maxTokens: Int,
) {
    fun match(pack: ModelPack) {
        require(index == pack.index && trials.all { it.index == index && it.channels == pack.channels }) {
            "Validation fingerprint or channel count differs from the selected model"
        }
        val known = pack.recordingDays
        val unseen = trials.map { it.day }.toSet().filter {
            it < 0 || known?.contains(it) == false ||
                (pack.manifest.has("adapter_day") && pack.manifest.getInt("adapter_day") != it)
        }
        require(unseen.isEmpty()) { "Model has no day maps for recording days " + unseen.sorted().joinToString() }
    }

    companion object {
        fun from(library: ConversationLibrary) = ValidationCorpus(
            library.index, library.speech.map {
                Trial(it.id, it.day, it.bins, CHANNELS, it.cue, library.index, library.binary,
                    it.offset.toLong() * CHANNELS * 2, true)
            }, 0, 48,
        )

        fun load(file: File, expected: String? = null): ValidationCorpus {
            val m = file.readObject(MAX_CORPUS_BYTES)
            val index = m.validationIndex(expected)
            require(m.optInt("bin_ms", BIN_MS) == BIN_MS && m.optInt("chunk_bins", CHUNK) == CHUNK)
            // The native streaming and offline defaults differ. An explicit
            // corpus budget applies to both, including short verification runs.
            val budget = if (m.has("max_tokens")) m.getInt("max_tokens") else null
            require(budget == null || budget in 1..96) { "Invalid token budget" }
            val ids = hashSetOf<String>()
            val trials = m.getJSONArray("trials").objects { row ->
                row.checkRow(index)
                val id = when (val raw = row.opt("id")) {
                    null -> "val-" + row.getInt("trial_id")
                    is String, is Int, is Long -> raw.toString()
                    else -> error("Invalid trial ID")
                }
                require(id.validRecordingId() && ids.add(id)) { "Invalid validation trial ID" }
                val bins = if (row.has("num_bins")) row.getInt("num_bins") else row.getInt("bins")
                val day = row.getInt("day")
                require(bins in 1..32768 && day >= -1) { "Invalid duration or day in $id" }
                val ref = row.optionalText("reference") ?: row.optionalText("ref") ?: ""
                val key = if (row.has("spikes")) "spikes" else "spikes_file"
                val source = row.get(key)
                val checksum = if (row.has(key + "_sha256")) validDigest(row.getString(key + "_sha256")) else null
                val inline = source as? JSONArray
                val binary = if (inline == null) file.parentFile!!.member(source as String) else null
                require(binary == null || binary.isFile) { "Missing recording for $id" }
                val npy = binary?.takeIf { it.extension == "npy" }?.let { readNpy(it, bins) }
                val dtype = row.optionalText("dtype") ?: m.optionalText("dtype") ?: npy?.dtype ?: "<f4"
                val half = when (dtype) {
                    "<f2", "fp16", "float16" -> true
                    "<f4", "fp32", "float32" -> false
                    else -> error("Unsupported validation dtype $dtype")
                }
                val stride = if (half) 2 else 4
                val offset = npy?.offset ?: 0L
                if (npy != null) require(npy.dtype == if (half) "<f2" else "<f4")
                val inferred = when {
                    binary != null -> ((binary.length() - offset) / stride / bins).toInt()
                    inline?.optJSONArray(0) != null -> inline.getJSONArray(0).length()
                    else -> requireNotNull(inline).length() / bins
                }
                val c = row.optInt("in_channels", row.optInt("channels",
                    m.optInt("in_channels", m.optInt("channels", inferred))))
                require(c in listOf(128, 256, 512) && c == inferred && (npy == null || npy.channels == c)) {
                    "Invalid neural geometry in $id"
                }
                if (binary != null) {
                    require(binary.length() == offset + bins.toLong() * c * stride) { "Invalid length in $id" }
                } else {
                    requireNotNull(inline)
                    require(inline.length() == if (inline.optJSONArray(0) == null) bins * c else bins)
                }
                val revisionBins = if (row.has("revision_bins")) row.getInt("revision_bins") else null
                require(revisionBins == null || revisionBins in 1..bins) { "Invalid revision window in $id" }
                Trial(id, day, bins, c, ref, index, binary, offset, half, inline, checksum, revisionBins, budget ?: 96)
            }
            require(trials.isNotEmpty()) { "Empty validation corpus" }
            val flush = m.optInt("flush_bins", 0)
            require(flush in 0..32768)
            return ValidationCorpus(index, trials, flush, budget ?: 48)
        }
    }
}

private data class Npy(val offset: Long, val dtype: String, val channels: Int)

// NumPy v1/v2/v3 little-endian, C-order float matrices only.
private fun readNpy(file: File, bins: Int): Npy = RandomAccessFile(file, "r").use { input ->
    val magic = ByteArray(6).also(input::readFully)
    require(magic.contentEquals(byteArrayOf(-109, 78, 85, 77, 80, 89))) { "Invalid NumPy header" }
    val version = input.readUnsignedByte()
    require(version in 1..3 && input.readUnsignedByte() == 0)
    val size = if (version == 1) java.lang.Short.reverseBytes(input.readShort()).toInt() and 65535
        else Integer.reverseBytes(input.readInt())
    require(size in 1..65536)
    val header = ByteArray(size).also(input::readFully).toString(Charsets.US_ASCII)
    require(Regex("'fortran_order'\\s*:\\s*False").containsMatchIn(header))
    val dtype = requireNotNull(Regex("'descr'\\s*:\\s*'(<f[24])'").find(header)).groupValues[1]
    val match = requireNotNull(Regex("'shape'\\s*:\\s*\\(\\s*(\\d+),\\s*(\\d+),?\\s*\\)").find(header))
    require(match.groupValues[1].toInt() == bins)
    Npy(input.filePointer, dtype, match.groupValues[2].toInt())
}
