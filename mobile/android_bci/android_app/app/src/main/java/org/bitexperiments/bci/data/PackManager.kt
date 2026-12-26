package org.bitexperiments.bci.data

import org.json.JSONObject
import java.io.Closeable
import java.io.File
import java.io.FileInputStream
import java.io.InputStream
import java.security.MessageDigest

enum class PackKind(val manifest: String, val weights: String, vararg val companions: String) {
    SIRLOIN("bundle_manifest.json", "metal_weights.bin", "day_affines.bin", "sink_states.npz", "tokenizer_meta.json"),
    FETTUCCINE("fettuccine_manifest.json", "fettuccine_weights.bin", "fettuccine_sidecars.npz", "tokenizer_meta.json"),
    QWEN("qwen35_manifest.json", "qwen35_weights.bin", "qwen35_tokenizer.json");

    val required get() = listOf(manifest, weights) + companions
}

private val digestPattern = Regex("[a-f0-9]{64}")

fun validDigest(value: String): String = value.also {
    require(digestPattern.matches(it)) { "Invalid SHA-256 digest" }
}

fun JSONObject.validationIndex(expected: String? = null): String {
    require(optString("split") == "val") { "Only validation recordings are allowed (--val-only)" }
    val hash = validDigest(getString("val_index_sha256"))
    require(expected == null || expected == hash) { "The validation index does not match this model" }
    return hash
}

/** Golden traces and previous reports can sit next to a validation corpus.
 * Only offer files that actually contain recording inputs. */
fun JSONObject.containsRecordings(): Boolean {
    val rows = optJSONArray("trials") ?: return false
    val first = rows.optJSONObject(0) ?: return false
    return first.has("spikes") || first.has("spikes_file")
}

fun String.validRecordingId(): Boolean =
    isNotBlank() && length < 256 && this == trim() && !startsWith("test", true) && !startsWith("bit-test", true)

fun JSONObject.checkRow(index: String) {
    require(!has("split") || getString("split") == "val") { "Non-validation row" }
    require(!has("val_index_sha256") || getString("val_index_sha256") == index) { "Row index mismatch" }
}

fun InputStream.sha256(): String = use {
    val digest = MessageDigest.getInstance("SHA-256")
    val chunk = ByteArray(1024 * 1024)
    while (true) {
        val count = it.read(chunk)
        if (count < 0) break
        digest.update(chunk, 0, count)
    }
    digest.digest().joinToString("") { byte -> "%02x".format(byte.toInt() and 255) }
}

fun File.readObject(limit: Int = 16 * 1024 * 1024): JSONObject {
    require(length() in 1L..limit.toLong()) { "Invalid size for $name" }
    return inputStream().use { it.json(limit) }
}

private fun InputStream.json(limit: Int): JSONObject {
    val bytes = readNBytes(limit + 1)
    require(bytes.size <= limit) { "Manifest is too large" }
    return JSONObject(bytes.toString(Charsets.UTF_8))
}

fun safeMember(name: String): String {
    require('\\' !in name && '\u0000' !in name && ':' !in name &&
        name.split('/').all { it.isNotEmpty() && it != "." && it != ".." }) { "Unsafe bundle member" }
    return name
}

fun File.member(name: String): File {
    val base = canonicalFile
    val child = File(base, safeMember(name)).canonicalFile
    require(child.path.startsWith(base.path + File.separator)) { "File leaves selected directory" }
    return child
}

/** Only metadata during discovery. All I/O, including opening a tree, runs off the UI thread. */
interface PackFiles {
    val id: String
    val label: String
    val directory: File? get() = null
    val removable: Boolean get() = false
    val names: Set<String>
    fun length(name: String): Long
    fun open(name: String): InputStream
    fun detach(name: String): Int = error("No descriptor provider")
    fun closeDetached(fd: Int) = Unit
}

interface LocalDescriptors {
    fun detach(file: File): Int
    fun close(fd: Int)
}

class LocalFiles(override val directory: File, private val descriptors: LocalDescriptors? = null) : PackFiles {
    override val removable = descriptors != null
    override val id = directory.canonicalPath
    override val label = directory.name
    override val names = directory.list()?.toSet().orEmpty()
    override fun length(name: String) = directory.member(name).let { if (it.isFile) it.length() else 0L }
    override fun open(name: String) = directory.member(name).inputStream()
    override fun detach(name: String) = checkNotNull(descriptors).detach(directory.member(name))
    override fun closeDetached(fd: Int) = checkNotNull(descriptors).close(fd)
}

class NativeSource private constructor(
    private val files: PackFiles,
    val path: String?,
    val names: Array<String>?,
    val fds: IntArray?,
) : Closeable {
    private var transferred = false

    // Call immediately before a loaded JNI entry point. C owns every descriptor
    // from entry, including when the pack turns out to be corrupt.
    fun transfer(): IntArray? {
        check(!transferred)
        transferred = true
        return fds
    }

    override fun close() {
        if (!transferred) {
            transferred = true
            fds?.forEach { if (it >= 0) runCatching { files.closeDetached(it) } }
        }
    }

    companion object {
        fun open(pack: ModelPack): NativeSource {
            val files = pack.files
            // Keep local directories available for recording discovery, but
            // never give native code a mappable path on a removable volume.
            if (!files.removable) files.directory?.let { return NativeSource(files, it.absolutePath, null, null) }
            val names = pack.members.toTypedArray()
            val fds = IntArray(names.size) { -1 }
            val source = NativeSource(files, null, names, fds)
            try {
                for (i in names.indices) {
                    val fd = files.detach(names[i])
                    require(fd >= 0 && fd !in fds) { "Invalid descriptor for " + names[i] }
                    fds[i] = fd
                }
                return source
            } catch (failure: Throwable) {
                source.close()
                throw failure
            }
        }
    }
}

data class ModelPack(
    val kind: PackKind,
    val files: PackFiles,
    val index: String,
    val model: String,
    val channels: Int,
    val weightBytes: Long,
    val members: List<String>,
    val hashes: Map<String, String>,
    val manifest: JSONObject,
) {
    val id = files.id + "/" + kind.manifest
    val title = "$model · " + files.label
    val sizeLabel = if (weightBytes >= 1_000_000_000L) "%.2f GB".format(weightBytes / 1e9)
        else "%.1f MB".format(weightBytes / 1e6)
    val checkpoint = manifest.optString("checkpoint_sha256")
    val condition = manifest.optString("condition", "zero_shot")
    val zeroShotBase get() = kind == PackKind.FETTUCCINE && condition == "zero_shot" &&
        manifest.optInt("pre_adapter_kind", -1) == 0 && !manifest.optBoolean("has_latent_adapter") &&
        !manifest.has("adapter_day")
    val pass2Available get() = kind == PackKind.SIRLOIN && manifest.optInt("pass2_max_bins") > 0

    // A zero-shot offline pack without day inputs can decode any known day.
    val recordingDays: Set<Int>? get() {
        if (kind == PackKind.FETTUCCINE && !manifest.optBoolean("has_day_input") && !manifest.has("day_affines")) {
            return null
        }
        val ids = requireNotNull(manifest.optJSONObject("day_affines")?.optJSONArray("day_ids")) {
            "Missing recording day maps"
        }
        return (0 until ids.length()).mapTo(hashSetOf()) { ids.getInt(it) }
    }

    fun supportsDay(day: Int) = day >= 0 && recordingDays?.contains(day) != false &&
        (!manifest.has("adapter_day") || manifest.getInt("adapter_day") == day)

    // Training-only T15 calibration values shared with the iOS Studio. Never
    // transfer these across checkpoints on the basis of model or folder name.
    val calibratedThreshold get() = when (checkpoint) {
        "6f2126fcc51a9522b9393a40cb71d2f60a2855d5dc4b1a571c55df3db0562c8b" -> .0006946921348571778f
        "de1ec049977a1040403bc26a1a8bda082ed725f8d427dba1d3470174fa6bf49b" -> .0013289451599121096f
        else -> null
    }

    fun verify() {
        for ((name, hash) in hashes) {
            require(files.open(name).sha256() == hash) { "Checksum mismatch in $name" }
        }
    }
}

data class Catalog(
    val packs: List<ModelPack> = emptyList(),
    val recordings: List<File> = emptyList(),
    val corpora: List<File> = emptyList(),
    val issues: List<String> = emptyList(),
    val linkedFolders: Map<String, String> = emptyMap(),
) {
    fun models(kind: PackKind) = packs.filter { it.kind == kind }
}

open class PackManager(
    private val roots: List<File>,
    private val descriptorsForRoot: (File) -> LocalDescriptors? = { null },
    private val linked: () -> List<PackFiles> = { emptyList() },
) {
    fun inspect(files: PackFiles, kind: PackKind): ModelPack {
        val missing = kind.required.filter { it !in files.names || files.length(it) <= 0 }
        require(missing.isEmpty()) { "Missing or empty " + missing.joinToString() }
        val m = files.open(kind.manifest).use { it.json(8 * 1024 * 1024) }
        val index = m.validationIndex()
        require(!m.optBoolean("is_architecture_stub") && !m.optBoolean("architecture_stub")) {
            "A trained checkpoint is required"
        }
        val members = kind.required.toMutableList()
        val hashes = linkedMapOf<String, String>()
        val channels: Int
        val name: String
        val bytes: Long
        if (kind == PackKind.QWEN) {
            require(m.getInt("schema") == 2 && m.getString("layout") == "linear") {
                "Convert the Qwen pack to schema 2 linear layout"
            }
            val modelName = m.getString("modelName")
            require(modelName in setOf(
                "Qwen/Qwen3.5-0.8B-Base", "Qwen/Qwen3.5-2B-Base",
                "Qwen/Qwen3.5-4B-Base", "Qwen/Qwen3.5-9B-Base",
            )) {
                "Expected Qwen3.5 Base in 0.8B, 2B, 4B or 9B"
            }
            name = modelName.substringAfter('/').removeSuffix("-Base")
            channels = 0
            bytes = m.getLong("weightBytes")
            hashes[kind.weights] = validDigest(m.getString("weightSHA256"))
            hashes["qwen35_tokenizer.json"] = validDigest(m.getString("tokenizerSHA256"))
        } else {
            validDigest(m.getString("checkpoint_sha256"))
            channels = m.getInt("in_channels")
            require(channels in listOf(128, 256, 512)) { "Unsupported channel count" }
            val header = if (kind == PackKind.SIRLOIN) {
                val metal = m.getJSONObject("metal")
                require(m.optString("arch_variant") == "metal" && m.optString("attn_impl") == "flash" &&
                    m.optJSONObject("functions")?.length() == 0 && m.has("quant") &&
                    metal.optString("quant_mode") == m.getString("quant") &&
                    metal.optString("encoder_quant") == m.getString("quant") &&
                    m.getInt("n_layers") == metal.getInt("n_enc_layers")) {
                    "Expected a standalone SIRLOIN pack. Hybrid iOS models are unsupported."
                }
                require(m.getInt("schema_version") == 3 && metal.getInt("version") in 1..2 &&
                    m.getInt("chunk_bins") == 16 && m.optInt("lookahead_bins") == 0 &&
                    metal.optInt("lookahead_bins") == 0) { "Expected a zero-lookahead SIRLOIN pack" }
                metal
            } else {
                require(m.getInt("schema_version") == 1) { "Unsupported FETTUCCINE schema" }
                if (m.has("adapter_day")) {
                    val day = m.get("adapter_day")
                    require(day is Int && day >= 0) { "Invalid fitted adapter day" }
                }
                if (m.optBoolean("has_day_input") || m.optJSONObject("sidecar_sha256")?.has("day_affines.bin") == true) {
                    require(files.length("day_affines.bin") > 0) { "Missing day_affines.bin" }
                    members += "day_affines.bin"
                }
                m
            }
            val size = when (val d = m.optInt("d_model")) {
                512 -> "Base"
                768 -> "Small"
                else -> "d=$d"
            }
            name = kind.name + " " + size
            bytes = header.getLong("weight_bytes")
            hashes[kind.weights] = validDigest(header.getString("weight_sha256"))
            val sidecars = header.getJSONObject("sidecar_sha256")
            for (member in members.drop(2)) hashes[member] = validDigest(sidecars.getString(member))
        }
        require(bytes == files.length(kind.weights)) { "Weight size mismatch" }
        return ModelPack(kind, files, index, name, channels, bytes, members, hashes, m)
    }

    open fun discover(): Catalog {
        val packs = mutableListOf<ModelPack>()
        val recordings = mutableListOf<File>()
        val corpora = mutableListOf<File>()
        val issues = mutableListOf<String>()
        fun scan(files: PackFiles) {
            for (kind in PackKind.entries) {
                if (kind.manifest !in files.names) continue
                runCatching { inspect(files, kind) }
                    .onSuccess { packs += it }
                    .onFailure { issues += files.label + " · " + it.message }
            }
            val dir = files.directory ?: return
            if ("conversation_pack.json" in files.names) {
                if (files.length("conversation_pack.bin") > 0) recordings += dir.canonicalFile
                else issues += files.label + " · Missing conversation_pack.bin"
            }
            for (name in files.names.sorted()) {
                if (!name.endsWith(".json") || name == "conversation_pack.json" ||
                    name.endsWith("_manifest.json") || "tokenizer" in name) continue
                val json = runCatching { dir.member(name) }.getOrNull() ?: continue
                if (json.length() !in 1..MAX_CORPUS_BYTES) continue
                runCatching {
                    val header = json.readObject(MAX_CORPUS_BYTES)
                    if (header.containsRecordings()) {
                        header.validationIndex()
                        corpora += json
                    }
                }.onFailure { if (name.contains("corpus")) issues += "$name · " + it.message }
            }
        }
        val visited = hashSetOf<String>()
        fun visit(dir: File, depth: Int, descriptors: LocalDescriptors?) {
            if (!dir.isDirectory || !visited.add(dir.canonicalPath)) return
            runCatching { scan(LocalFiles(dir, descriptors)) }.onFailure { issues += dir.name + " · " + it.message }
            if (depth == 0) return
            for (child in dir.listFiles().orEmpty().sortedBy { it.name }) {
                if (!child.name.startsWith('.') && child.isDirectory &&
                    child.canonicalFile.parentFile == dir.canonicalFile) visit(child, depth - 1, descriptors)
            }
        }
        for (dir in roots) visit(dir, 3, descriptorsForRoot(dir))
        val folders = runCatching { linked() }.onFailure { issues += "Linked folders · " + it.message }
            .getOrDefault(emptyList())
        for (folder in folders) {
            runCatching { scan(folder) }.onFailure { issues += folder.label + " · " + it.message }
            if (PackKind.entries.none { it.manifest in folder.names }) {
                issues += folder.label + " · No readable model manifest. Reconnect or unlink this folder."
            }
        }
        return Catalog(packs.distinctBy { it.id }, recordings, corpora, issues,
            folders.associate { it.id to it.label })
    }
}

/** Private imports are published by rename. Only leftovers from a prior
 * process are eligible for cleanup, before the first scan or copy. */
internal fun cleanIncoming(root: File) {
    for (file in root.listFiles().orEmpty()) {
        if (file.name.startsWith(".incoming-") && file.isDirectory && file.canonicalFile == File(root.canonicalFile, file.name)) {
            file.deleteRecursively()
        }
    }
}

const val MAX_CORPUS_BYTES = 64 * 1024 * 1024

/** Read only one tensor, never the entire model blob. SAF must be seekable for native pread. */
fun PackFiles.readFloats(name: String, offset: Long, count: Int): FloatArray {
    require(offset >= 0 && count in 1..512 * 512 && offset <= length(name) - count * 4L)
    val bytes = open(name).use { input ->
        if (input is FileInputStream) input.channel.position(offset) else {
            // InputStream.skipNBytes requires API 34. Providers can return
            // short skips, or zero even while more data can still be read.
            var left = offset
            while (left > 0) {
                val skipped = input.skip(left)
                if (skipped > 0) left -= skipped else {
                    require(input.read() >= 0) { "Truncated tensor offset" }
                    left--
                }
            }
        }
        input.readNBytes(count * 4).also { require(it.size == count * 4) { "Truncated tensor" } }
    }
    val src = java.nio.ByteBuffer.wrap(bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
    return FloatArray(count).also { values ->
        src.get(values)
        require(values.all { it.isFinite() }) { "Non-finite recalibration tensor" }
    }
}
