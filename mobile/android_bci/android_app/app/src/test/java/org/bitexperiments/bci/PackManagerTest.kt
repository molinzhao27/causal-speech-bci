package org.bitexperiments.bci

import org.bitexperiments.bci.data.*
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.InputStream

class PackManagerTest {
    @get:Rule val temp = TemporaryFolder()

    @Test fun startupCleanupRemovesOnlyUnpublishedImports() {
        val stale = temp.newFolder(".incoming-abandoned")
        File(stale, "partial").writeText("incomplete")
        val published = temp.newFolder("finished")
        val other = temp.newFolder(".other")
        val ordinary = temp.newFile(".incoming-report")
        cleanIncoming(temp.root)
        assertFalse(stale.exists())
        assertTrue(published.isDirectory && other.isDirectory && ordinary.isFile)
    }

    @Test fun discoversAllFourLinearBasePackSizes() {
        val sizes = listOf("0.8B", "2B", "4B", "9B")
        for (size in sizes) {
            val folder = modelFolder(temp.root, PackKind.QWEN, name = "qwen-$size")
            File(folder, PackKind.QWEN.manifest).mutate { it.put("modelName", "Qwen/Qwen3.5-$size-Base") }
        }
        val result = PackManager(listOf(temp.root)).discover()
        assertTrue(result.issues.toString(), result.issues.isEmpty())
        assertEquals(sizes.map { "Qwen3.5-$it" }.toSet(), result.packs.map { it.model }.toSet())
    }

    @Test fun scansInternalAndMicroSdWithoutOpeningWeightStreams() {
        val internal = temp.newFolder("packs")
        val sd = temp.newFolder("microSD")
        val speech = modelFolder(internal)
        val offline = modelFolder(File(sd, "models"), PackKind.FETTUCCINE)
        val lm = Tree(modelFolder(temp.root, PackKind.QWEN))
        val result = PackManager(listOf(internal, sd, internal)) { listOf(lm) }.discover()
        assertEquals(emptyList<String>(), result.issues)
        assertEquals(listOf(speech, offline, null), result.packs.map { it.files.directory })
        assertEquals(listOf("qwen35_manifest.json"), lm.opened)
        assertEquals("Qwen3.5-0.8B", result.packs.last().model)
        NativeSource.open(result.packs.first()).use {
            assertEquals(speech.absolutePath, it.path)
            assertNull(it.names)
            assertNull(it.transfer())
        }
    }

    @Test fun recordingAliasesResolveToTheSelectedLibraryAndGoldensAreNotCorpora() {
        val dir = recordings(temp.root)
        val alias = File(temp.root, "alias")
        java.nio.file.Files.createSymbolicLink(alias.toPath(), dir.toPath())
        val file = File(dir, "validation.json")
        for ((output, key) in listOf(file to "spikes", File(dir, "golden.json") to "greedy")) {
            output.writeText(validationHeader().put("trials", org.json.JSONArray().put(
                org.json.JSONObject().put("id", "val-0").put(key, "trial.f32")
            )).toString())
        }
        val catalog = PackManager(listOf(alias, dir)).discover()
        val library = ConversationLibrary.load(catalog.recordings.single())
        assertEquals(catalog.recordings.single(), library.binary.parentFile)
        assertEquals(listOf(file.canonicalFile), catalog.corpora)
    }

    @Test fun removablePacksUseDetachedDescriptorsEvenInNestedDirectories() {
        val internal = temp.newFolder("private")
        val sd = temp.newFolder("card")
        val stable = modelFolder(internal)
        val model = modelFolder(File(sd, "models"), PackKind.QWEN)
        val library = recordings(sd)
        val opened = mutableListOf<File>()
        val closed = mutableListOf<Int>()
        val card = object : LocalDescriptors {
            override fun detach(file: File): Int {
                opened += file
                return 100 + opened.lastIndex
            }
            override fun close(fd: Int) { closed += fd }
        }
        val catalog = PackManager(listOf(internal, sd), descriptorsForRoot = {
            if (it == sd) card else null
        }).discover()
        assertTrue(opened.isEmpty())
        assertEquals(library.canonicalFile, catalog.recordings.single())
        NativeSource.open(catalog.packs.first()).use { assertEquals(stable.absolutePath, it.path) }
        val pack = catalog.models(PackKind.QWEN).single()
        NativeSource.open(pack).use {
            assertNull(it.path)
            assertEquals(pack.members, it.names!!.toList())
            assertEquals(pack.members.map { name -> model.member(name) }, opened)
            assertArrayEquals(intArrayOf(100, 101, 102), it.fds)
        }
        assertEquals(listOf(100, 101, 102), closed)
    }

    @Test fun aRevokedTreeRemainsAvailableToUnlinkAndDoesNotHideOtherPacks() {
        val unavailable = Tree(temp.newFolder())
        val working = Tree(modelFolder(temp.newFolder()))
        val result = PackManager(emptyList()) { listOf(unavailable, working) }.discover()
        assertEquals(1, result.packs.size)
        assertEquals(setOf(unavailable.id, working.id), result.linkedFolders.keys)
        assertTrue(result.issues.single().contains("unlink"))
    }

    @Test fun missingOrEmptyCompanionsAndInvalidLengthsAreRejectedForEachFamily() {
        for (kind in PackKind.entries) {
            for (name in kind.required) {
                val root = temp.newFolder()
                val dir = modelFolder(root, kind)
                File(dir, name).writeBytes(byteArrayOf())
                val catalog = PackManager(listOf(root)).discover()
                assertTrue(catalog.packs.isEmpty())
                assertTrue(catalog.issues.single().contains(name))
            }
            val root = temp.newFolder()
            val dir = modelFolder(root, kind)
            File(dir, kind.weights).appendText("unexpected")
            assertTrue(PackManager(listOf(root)).discover().issues.single().contains("size mismatch"))
        }
    }

    @Test fun discoveryRejectsStubsNonValidationLookaheadAndNonLinearLayouts() {
        val folders = listOf(
            PackKind.SIRLOIN to ("split" to "test"),
            PackKind.SIRLOIN to ("lookahead_bins" to 1),
            PackKind.SIRLOIN to ("arch_variant" to "hybrid"),
            PackKind.SIRLOIN to ("attn_impl" to "eager"),
            PackKind.SIRLOIN to ("functions" to org.json.JSONObject().put("encoder", "CoreML")),
            PackKind.SIRLOIN to ("quant" to "w4"),
            PackKind.SIRLOIN to ("is_architecture_stub" to true),
            PackKind.FETTUCCINE to ("has_day_input" to true),
            PackKind.FETTUCCINE to ("adapter_day" to "unknown"),
            PackKind.FETTUCCINE to ("adapter_day" to -1),
            PackKind.FETTUCCINE to ("adapter_day" to 3.5),
            PackKind.FETTUCCINE to ("val_index_sha256" to "wrong"),
            PackKind.QWEN to ("layout" to "metal"),
            PackKind.QWEN to ("modelName" to "other"),
        )
        for ((kind, pair) in folders) {
            val dir = modelFolder(temp.newFolder(), kind)
            File(dir, kind.manifest).mutate { it.put(pair.first, pair.second) }
            val result = PackManager(listOf(dir)).discover()
            assertTrue(result.packs.isEmpty())
            assertEquals(1, result.issues.size)
        }
    }

    @Test fun verifiedCopiesDetectSameSizeCorruption() {
        val dir = modelFolder(temp.root)
        val model = PackManager(listOf(temp.root)).discover().packs.single()
        model.verify()
        File(dir, model.kind.weights).writeText("oops")
        assertThrows(IllegalArgumentException::class.java) { model.verify() }
    }

    @Test fun mapsSafNamesInStableOrderAndHandsOverOwnershipExactlyOnce() {
        for (kind in PackKind.entries) {
            val tree = Tree(modelFolder(temp.root, kind))
            val pack = PackManager(emptyList()) { listOf(tree) }.discover().packs.single()
            NativeSource.open(pack).use {
                assertNull(it.path)
                assertEquals(kind.required, it.names!!.toList())
                assertEquals(kind.required, tree.detached)
                assertArrayEquals(IntArray(kind.required.size) { i -> 100 + i }, it.transfer())
                assertThrows(IllegalStateException::class.java) { it.transfer() }
            }
            assertTrue(tree.closed.isEmpty())
        }
    }

    @Test fun closesIncompleteSafBatchesAndAbandonedTransfers() {
        val tree = Tree(modelFolder(temp.root))
        val pack = PackManager(emptyList()).inspect(tree, PackKind.SIRLOIN)
        tree.failAt = 2
        assertThrows(IllegalStateException::class.java) { NativeSource.open(pack) }
        assertEquals(listOf(100, 101), tree.closed)
        val second = Tree(modelFolder(temp.root, PackKind.QWEN))
        val source = NativeSource.open(PackManager(emptyList()).inspect(second, PackKind.QWEN))
        source.close()
        source.close()
        assertEquals(listOf(100, 101, 102), second.closed)
    }

    @Test fun rejectsUnsafeNamesAndSymlinksOutsideSelectedDirectory() {
        for (name in listOf("..", "../file", "/", "a//b", "a/./b", "file:abc", "x\\y", "bad\u0000name")) {
            assertThrows(IllegalArgumentException::class.java) { temp.root.member(name) }
        }
        val safe = temp.newFolder()
        java.nio.file.Files.createSymbolicLink(File(safe, "escape").toPath(), temp.root.toPath())
        assertThrows(IllegalArgumentException::class.java) { safe.member("escape/something") }
    }

    private class Tree(dir: File) : PackFiles by LocalFiles(dir) {
        override val directory: File? = null
        private val source = LocalFiles(dir)
        val detached = mutableListOf<String>()
        val closed = mutableListOf<Int>()
        val opened = mutableListOf<String>()
        var failAt = -1
        override fun open(name: String): InputStream {
            opened += name
            return source.open(name)
        }
        override fun detach(name: String): Int {
            check(detached.size != failAt) { "Provider not available" }
            detached += name
            return 99 + detached.size
        }
        override fun closeDetached(fd: Int) { closed += fd }
    }
}
