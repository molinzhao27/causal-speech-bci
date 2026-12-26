package org.bitexperiments.bci.data

import android.content.Context
import android.content.Intent
import android.database.Cursor
import android.net.Uri
import android.os.Environment
import android.os.ParcelFileDescriptor
import android.system.Os
import android.system.OsConstants
import androidx.core.content.edit
import androidx.core.net.toUri
import android.provider.DocumentsContract
import android.provider.DocumentsContract.Document
import java.io.File
import java.io.InputStream
import java.util.UUID

internal class TreeFiles(
    context: Context, val uri: Uri,
    private val query: (Uri, Array<String>) -> Cursor? = { source, fields ->
        context.contentResolver.query(source, fields, null, null, null)
    },
) : PackFiles {
    private val resolver = context.contentResolver
    private data class Entry(val uri: Uri, val directory: Boolean, val bytes: Long)
    private val directories = mutableMapOf<Uri, Map<String, Entry>>()
    private val root = DocumentsContract.buildDocumentUriUsingTree(uri, DocumentsContract.getTreeDocumentId(uri))
    override val label = query(root, arrayOf(Document.COLUMN_DISPLAY_NAME))?.use {
        if (it.moveToFirst()) it.getString(0) else null
    } ?: "Document folder"
    override val id = uri.toString()
    override val names = children(root).keys

    // One projected query per directory, including nested trial folders.
    // Do not call DocumentFile.findFile/name/length for every corpus member.
    private fun children(parent: Uri): Map<String, Entry> = directories.getOrPut(parent) {
        val list = DocumentsContract.buildChildDocumentsUriUsingTree(uri, DocumentsContract.getDocumentId(parent))
        val columns = arrayOf(Document.COLUMN_DISPLAY_NAME, Document.COLUMN_DOCUMENT_ID,
            Document.COLUMN_MIME_TYPE, Document.COLUMN_SIZE)
        val entries = linkedMapOf<String, Entry>()
        requireNotNull(query(list, columns)) { "Cannot list $label" }.use { cursor ->
            val nameColumn = cursor.getColumnIndexOrThrow(Document.COLUMN_DISPLAY_NAME)
            val idColumn = cursor.getColumnIndexOrThrow(Document.COLUMN_DOCUMENT_ID)
            val typeColumn = cursor.getColumnIndexOrThrow(Document.COLUMN_MIME_TYPE)
            val sizeColumn = cursor.getColumnIndexOrThrow(Document.COLUMN_SIZE)
            while (cursor.moveToNext()) {
                val name = cursor.getString(nameColumn)?.takeIf { it.isNotBlank() } ?: continue
                val child = DocumentsContract.buildDocumentUriUsingTree(uri, cursor.getString(idColumn) ?: continue)
                val entry = Entry(child, cursor.getString(typeColumn) == Document.MIME_TYPE_DIR, cursor.getLong(sizeColumn))
                require(entries.put(name, entry) == null) { "Duplicate document name $name" }
            }
        }
        entries
    }

    private fun entry(name: String): Entry {
        var current = Entry(root, true, 0)
        for (part in safeMember(name).split('/')) {
            require(current.directory) { "Expected a directory in $name" }
            current = requireNotNull(children(current.uri)[part]) { "Missing $name" }
        }
        require(!current.directory) { "Expected a regular file for $name" }
        return current
    }

    override fun length(name: String) = entry(name).bytes
    override fun open(name: String): InputStream =
        requireNotNull(resolver.openInputStream(entry(name).uri)) { "Cannot read $name" }

    override fun detach(name: String): Int {
        val pfd = requireNotNull(resolver.openFileDescriptor(entry(name).uri, "r"))
        return pfd.use {
            require(OsConstants.S_ISREG(Os.fstat(it.fileDescriptor).st_mode)) {
                "Provider does not support random access. Import a copy instead."
            }
            it.detachFd()
        }
    }

    override fun closeDetached(fd: Int) = ParcelFileDescriptor.adoptFd(fd).close()
}

private object RemovableDescriptors : LocalDescriptors {
    override fun detach(file: File) =
        ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY).use { it.detachFd() }

    override fun close(fd: Int) = ParcelFileDescriptor.adoptFd(fd).close()
}

class AndroidStorage(private val context: Context) {
    private companion object {
        private var startupCleanupDone = false

        @Synchronized fun cleanOnce(internal: File) {
            if (!startupCleanupDone) {
                cleanIncoming(internal)
                startupCleanupDone = true
            }
        }
    }

    private val internal = File(context.filesDir, "packs")
    private val prefs = context.getSharedPreferences("pack_trees", Context.MODE_PRIVATE)
    private fun linkedUris() = prefs.getStringSet("read", emptySet()).orEmpty().toSet()
    val manager = object : PackManager(emptyList()) {
        // Re-query mounted volumes on each rescan, including newly inserted cards.
        override fun discover(): Catalog {
            cleanOnce(internal)
            val roots = listOf(internal) + context.getExternalFilesDirs(null).filterNotNull()
            val inaccessible = linkedMapOf<String, String>()
            val catalog = PackManager(roots, descriptorsForRoot = { root ->
                // An ejected card can disappear between listing and lookup.
                if (root != internal && runCatching { Environment.isExternalStorageRemovable(root) }.getOrDefault(true)) {
                    RemovableDescriptors
                } else null
            }) {
                linkedUris().sorted().mapNotNull { id ->
                    val uri = id.toUri()
                    runCatching { TreeFiles(context, uri) }.onFailure {
                        inaccessible[id] = uri.lastPathSegment?.substringAfterLast('/') ?: "Document folder"
                    }.getOrNull()
                }
            }.discover()
            return catalog.copy(linkedFolders = catalog.linkedFolders + inaccessible,
                issues = catalog.issues + inaccessible.values.map { "$it · Reconnect or unlink this folder." })
        }
    }

    /** Large model folders can stay in place. Recordings need random file access
     * and the benchmark ABI requires a local pathname, so stage those atomically. */
    fun addTree(uri: Uri, copy: Boolean, stopped: () -> Boolean = { false }) {
        fun checkRunning() = check(!stopped()) { "Folder import stopped" }
        cleanOnce(internal)
        checkRunning()
        val source = TreeFiles(context, uri)
        val kinds = PackKind.entries.filter { it.manifest in source.names }
        val packs = kinds.map { manager.inspect(source, it) }
        val hasClips = "conversation_pack.json" in source.names
        val corpora = source.names.filter { it.endsWith(".json") &&
            it != "conversation_pack.json" && !it.endsWith("_manifest.json") &&
            !it.contains("tokenizer") && source.length(it) in 1..MAX_CORPUS_BYTES }
            .mapNotNull { name ->
                val json = runCatching {
                    source.open(name).use { org.json.JSONObject(it.readNBytes(MAX_CORPUS_BYTES + 1).toString(Charsets.UTF_8)) }
                }.getOrNull()
                if (json?.containsRecordings() == true) name to json else null
            }
        require(packs.isNotEmpty() || hasClips || corpora.isNotEmpty()) {
            "Select a model, conversation or validation corpus folder"
        }
        if (copy || hasClips || corpora.isNotEmpty()) {
            val members = linkedSetOf<String>()
            if (copy) packs.forEach { members.addAll(it.members) }
            if (hasClips) members += listOf("conversation_pack.json", "conversation_pack.bin")
            for ((name, json) in corpora) {
                val index = json.validationIndex()
                members += name
                val rows = json.getJSONArray("trials")
                for (i in 0 until rows.length()) {
                    val row = rows.getJSONObject(i)
                    row.checkRow(index)
                    val path = row.opt("spikes") ?: row.opt("spikes_file")
                    if (path is String) members += safeMember(path)
                }
            }
            val token = UUID.randomUUID().toString()
            val staging = File(internal, ".incoming-$token")
            check(staging.mkdirs()) { "Could not create import directory" }
            try {
                val buffer = ByteArray(1024 * 1024)
                for (name in members) {
                    checkRunning()
                    val out = staging.member(name)
                    out.parentFile?.mkdirs()
                    val length = source.length(name)
                    require(length > 0 && length < staging.usableSpace) { "Check free storage and size of $name" }
                    source.open(name).use { input ->
                        out.outputStream().use { output ->
                            var copied = 0L
                            while (true) {
                                checkRunning()
                                val count = input.read(buffer)
                                if (count == -1) break
                                copied += count
                                check(copied <= length) { "Size changed during copy of $name" }
                                output.write(buffer, 0, count)
                            }
                            check(copied == length) { "Incomplete copy of $name" }
                            output.fd.sync()
                        }
                    }
                }
                if (copy) kinds.forEach { manager.inspect(LocalFiles(staging), it).verify() }
                if (hasClips) ConversationLibrary.load(staging)
                corpora.forEach { (name, _) -> ValidationCorpus.load(staging.member(name)) }
                checkRunning()
                val clean = source.label.replace(Regex("[^A-Za-z0-9._ -]"), "_").trim('.', ' ').take(60)
                check(staging.renameTo(File(internal, clean.ifEmpty { "Pack" } + "-" + token.take(8)))) {
                    "Could not publish the imported folder"
                }
            } finally {
                if (staging.exists()) staging.deleteRecursively()
            }
        }
        if (!copy && packs.isNotEmpty()) {
            checkRunning()
            context.contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
            prefs.edit { putStringSet("read", linkedUris() + uri.toString()) }
        }
    }

    fun unlink(id: String) {
        if (id !in linkedUris()) return
        prefs.edit { putStringSet("read", linkedUris() - id) }
        runCatching {
            context.contentResolver.releasePersistableUriPermission(id.toUri(), Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
    }
}
