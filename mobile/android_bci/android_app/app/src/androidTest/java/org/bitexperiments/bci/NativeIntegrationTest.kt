package org.bitexperiments.bci

import android.content.Context
import android.os.ParcelFileDescriptor
import androidx.test.core.app.ActivityScenario
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.bitexperiments.bci.data.*
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer

/** Opt in with -e fixtures NAME. Only exporter-generated synthetic validation
 * packs under cacheDir/NAME are accepted. Trained weights never enter this test. */
@RunWith(AndroidJUnit4::class)
class NativeIntegrationTest {
    private val app = ApplicationProvider.getApplicationContext<Context>()
    private val engine = JniEngine(app.codeCacheDir, BuildConfig.VERSION_NAME, android.os.Build.MODEL)
    private lateinit var root: File
    private val cpu = Settings().cpu
    private val checkVulkan get() = InstrumentationRegistry.getArguments().getString("checkVulkan") == "true"

    @Before fun fixtures() {
        val folder = InstrumentationRegistry.getArguments().getString("fixtures")
        assumeTrue("No synthetic fixture directory requested", folder != null)
        root = app.cacheDir.member(requireNotNull(folder))
        check(root.isDirectory)
    }

    private fun synthetic(dir: File, kind: PackKind, fd: Boolean): ModelPack {
        val manifest = dir.member(kind.manifest).readObject()
        require(manifest.getBoolean("is_architecture_stub"))
        val index = manifest.validationIndex()
        val files = if (!fd) LocalFiles(dir) else object : PackFiles by LocalFiles(dir) {
            override val directory: File? = null
            override fun detach(name: String) = ParcelFileDescriptor.open(
                dir.member(name), ParcelFileDescriptor.MODE_READ_ONLY,
            ).use { it.detachFd() }
            override fun closeDetached(fd: Int) = ParcelFileDescriptor.adoptFd(fd).close()
        }
        val members = kind.required.toMutableList()
        if (kind == PackKind.FETTUCCINE && manifest.optBoolean("has_day_input")) members += "day_affines.bin"
        val header = manifest.optJSONObject("metal") ?: manifest
        val hash = header.getString(if (kind == PackKind.QWEN) "weightSHA256" else "weight_sha256")
        val pack = ModelPack(kind, files, index, "synthetic", manifest.optInt("in_channels"),
            files.length(kind.weights), members, mapOf(kind.weights to hash), manifest)
        pack.verify()
        return pack
    }

    @Test fun studioPosixAndFdArrivalsMatchEveryGoldenDecision() {
        assertTrue(engine.probe().has("cpu"))
        val dir = root.member("studio")
        val library = ConversationLibrary.load(dir)
        val reference = dir.member("golden.json").readObject()
        reference.validationIndex(library.index)
        val gold = reference.getJSONArray("clips")
        for (fd in listOf(false, true)) {
            val model = synthetic(dir.member("pack"), PackKind.SIRLOIN, fd)
            val lm = dir.member("qwen").takeIf { fd && it.isDirectory }?.let { synthetic(it, PackKind.QWEN, true) }
            val handle = engine.open(model, if (fd && checkVulkan) Settings() else cpu, lm)
            try {
                if (lm != null) {
                    // Cover both simultaneous descriptor batches at open and
                    // a fresh set of LM descriptors when enabling a second time.
                    engine.rescore(handle, null)
                    engine.rescore(handle, lm)
                }
                for (i in 0 until gold.length()) {
                    val expected = gold.getJSONObject(i)
                    val clip = library.clips.single { it.id == expected.getString("id") }
                    val rows = expected.getJSONArray("arrivals")
                    engine.reset(handle, clip.day)
                    FrameReader(library, listOf(Block(clip))).use { reader ->
                        assertEquals(expected.getInt("effective_bins"), reader.total)
                        var position = 0
                        for (j in 0 until rows.length()) {
                            reader.read(position)
                            position += reader.count
                            val result = engine.step(handle, reader.samples, reader.count, clip.day, position == reader.total)
                            val row = rows.getJSONObject(j)
                            val where = clip.id + " packet " + j
                            assertEquals(where, row.getString("text"), result.text)
                            assertEquals(where, row.getBoolean("awake"), result.awake)
                            assertEquals(where, row.getString("endpoint"), result.endpoint.orEmpty())
                            assertEquals(where, row.getInt("hold_goal"), result.holdGoal)
                            assertEquals(where, row.getInt("hold"), result.hold)
                            assertEquals(where, row.getInt("stable"), result.stable)
                            assertEquals(where, row.getInt("score_bits"), result.score.toFloat().toRawBits())
                            assertEquals(where, row.getBoolean("woke"), result.woke)
                            assertEquals(where, row.getBoolean("rolled"), result.rolled)
                            assertEquals(where, row.getBoolean("refreshed"), result.refreshed)
                            assertNull(result.rescoreError)
                            if (lm != null && result.endpoint != null) assertNotNull(result.revision)
                        }
                        assertEquals(reader.total, position)
                    }
                }
                engine.rescore(handle, null)
            } finally { engine.close(handle) }
        }
    }

    @Test fun beam3IncrementalAndThrottledQwenUseOneHandleAcrossResets() {
        val dir = root.member("studio")
        val qwen = dir.member("qwen")
        assumeTrue("Generate the optional Studio Qwen fixture first", qwen.isDirectory)
        val model = synthetic(dir.member("pack"), PackKind.SIRLOIN, true)
        val lm = synthetic(qwen, PackKind.QWEN, true)
        val library = ConversationLibrary.load(dir)
        val settings = if (checkVulkan) Settings(beam = 3) else cpu.copy(beam = 3)
        val handle = engine.open(model, settings, lm)
        try {
            fun replay(options: QwenSettings): List<Prediction> {
                engine.setIncrementalQwen(handle, options.incremental)
                engine.setLiveQwenRescore(handle, options)
                val rows = mutableListOf<Prediction>()
                for (clip in library.speech) {
                    engine.reset(handle, clip.day)
                    FrameReader(library, listOf(Block(clip))).use { reader ->
                        var pos = 0
                        while (pos < reader.total) {
                            reader.read(pos)
                            pos += reader.count
                            val row = engine.step(handle, reader.samples, reader.count, clip.day, pos == reader.total)
                            assertNull(row.liveQwenError)
                            assertNull(row.rescoreError)
                            if (row.endpoint != null)
                                assertEquals(options.incremental, requireNotNull(row.revision).qwen != null)
                            rows += row
                        }
                    }
                }
                return rows
            }
            fun decisions(rows: List<Prediction>) = rows.map {
                it.copy(gpuMs = null, revision = it.revision?.copy(totalMs = null, qwen = null))
            }
            val baseline = replay(QwenSettings())
            assertTrue(baseline.any { it.revision != null })
            val cached = QwenSettings(incremental = true)
            assertEquals(decisions(baseline), decisions(replay(cached)))
            val live = cached.copy(live = true)
            fun calls(rows: List<Prediction>) = rows.sumOf { it.liveQwen?.liveCalls ?: 0 }
            val unrestricted = calls(replay(live))
            val throttled = calls(replay(live.copy(wordBoundaryOnly = true)))
            assertTrue(throttled in 1 until unrestricted)
            // A small positive threshold accepts the fixture's distinct
            // acoustic winners. Zero disables the gate entirely.
            val gated = replay(live.copy(marginThreshold = 1e-6))
            assertTrue(gated.any { (it.liveQwen?.marginSkips ?: 0) > 0 })
            assertEquals(0, calls(gated))
            assertEquals(decisions(baseline), decisions(replay(QwenSettings())))
        } finally { engine.close(handle) }
    }

    @Test fun offlineFittedAndLatentAdaptersMatchExportedTrials() {
        val folder = root.member("fettuccine/tiny-t15-zero_shot")
        val base = synthetic(folder.member("pack"), PackKind.FETTUCCINE, true)
        val corpus = ValidationCorpus.load(folder.member("corpus.json"), base.index)
        val backend = if (checkVulkan) Backend.VULKAN else Backend.CPU
        OfflineSession(engine).use { session ->
            for (arm in Arm.entries) {
                val daily = root.member("fettuccine/tiny-t15-" + arm.key)
                val pack = synthetic(daily.member("pack"), PackKind.FETTUCCINE, false)
                val golden = daily.member("golden.json").readObject()
                golden.validationIndex(base.index)
                val rows = golden.getJSONArray("trials")
                for ((i, trial) in corpus.trials.withIndex()) {
                    val result = session.decode(base, backend, trial, arm, if (arm == Arm.ZERO) null else pack)
                    val expected = rows.getJSONObject(i).getJSONObject("greedy")
                    assertEquals(arm.key + " " + trial.id, expected.getJSONArray("token_ids").toString(),
                        org.json.JSONArray(result.tokenIds).toString())
                    assertTrue(requireNotNull(result.encodeMs) >= 0)
                    assertTrue(requireNotNull(result.decodeMs) >= 0)
                }
            }
        }
    }

    @Test fun pacedCohortPublishesNativeTimesAndTheRequestedBackend() {
        val config = if (checkVulkan) Settings() else cpu
        val capabilities = engine.probe()
        if (checkVulkan) assertTrue(capabilities.toString(), capabilities.getBoolean("vulkan_available"))
        val dir = root.member("sirloin/tiny-t15-00-w8")
        val pack = synthetic(dir.member("pack"), PackKind.SIRLOIN, true)
        val corpus = ValidationCorpus.load(dir.member("fp16/corpus.json"), pack.index)
        val scratch = java.nio.file.Files.createTempDirectory(app.cacheDir.toPath(), "abi-bench-").toFile()
        try {
            val handle = engine.open(pack, config)
            val options = BenchmarkOptions(modes = setOf(BenchMode.GREEDY, BenchMode.BEAM3, BenchMode.PASS2))
            val result = try {
                BenchmarkRunner(engine, scratch, scratch).run(handle, pack, config, corpus, options,
                    power = { null }, stopped = { false }, update = {})
            } finally { engine.close(handle) }
            assertTrue(result.completed)
            assertTrue(result.elapsedMs >= (result.timing.count - 1L) * 320 - 5)
            val report = requireNotNull(result.file).readObject()
            assertTrue(report.getString("build_type") in setOf("Debug", "Release", "RelWithDebInfo"))
            assertEquals(BuildConfig.VERSION_NAME, report.getString("app_version"))
            assertEquals(android.os.Build.MODEL, report.getString("device_model"))
            assertEquals(pack.hashes.getValue(pack.kind.weights), report.getString("weight_sha256"))
            assertFalse(report.getBoolean("enable_coopmat"))
            assertEquals(.35, report.getDouble("ctc_threshold"), 1e-6)
            val native = report.getJSONArray("trial_reports").getJSONObject(0)
            assertEquals(config.backend.name.lowercase(), native.getString("backend"))
            assertTrue(native.getBoolean("paced"))
            assertEquals(native.getDouble("gpu_active_ms"), requireNotNull(result.timing.gpuMs), .0001)
            val expected = dir.member("fp16/golden.json").readObject().getJSONArray("trials").getJSONObject(0)
            val actual = native.getJSONArray("trials").getJSONObject(0)
            for (mode in options.modes) {
                assertEquals(expected.getJSONObject(mode.key).getJSONArray("token_ids").toString(),
                    actual.getJSONObject(mode.key).getJSONArray("token_ids").toString())
                assertEquals(1, result.scores.getValue(mode).trials)
            }
            assertEquals(corpus.trials.single().revisionBins, actual.getJSONObject("pass2").getInt("revision_bins"))
            if (InstrumentationRegistry.getArguments().getString("checkSoak") == "true") {
                checkLongSoak(pack, config, dir.member("fp16/corpus.json"), scratch)
            }
        } finally { scratch.deleteRecursively() }
    }

    // Opt in only on an unplugged device. This exercises the real clocks,
    // framework battery reader and foreground service for the whole window.
    private fun checkLongSoak(pack: ModelPack, config: Settings, file: File, scratch: File) {
        val manager = object : PackManager(emptyList()) {
            override fun discover() = Catalog(packs = listOf(pack), corpora = listOf(file))
        }
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            val vm = StudioViewModel(manager, JniEngine(app.codeCacheDir, BuildConfig.VERSION_NAME, android.os.Build.MODEL), AndroidSession(app), scratch, scratch,
                AndroidPower(app)::read)
            fun idle(timeout: Long = 15_000) = runBlocking {
                withTimeout(timeout) { vm.state.first { !it.busy } }
            }
            try {
                assertNull(idle().error)
                vm.changeSettings(config)
                assertNull(idle().error)
                scenario.onActivity { vm.benchmark(BenchmarkOptions(soak = true, modes = setOf(BenchMode.GREEDY))) }
                val result = idle(420_000)
                assertNull(result.error)
                assertTrue(result.benchmark.completed)
                assertTrue(result.benchmark.soakValid)
                assertTrue(result.benchmark.elapsedMs >= PowerMonitor.WINDOW_MS)
                val report = requireNotNull(result.benchmark.file).readObject()
                assertTrue(report.getBoolean("unplugged_soak_valid"))
                val trace = report.getJSONArray("power_samples")
                assertTrue(trace.length() > 10)
                val last = trace.getJSONObject(trace.length() - 1)
                assertTrue(last.getDouble("unplugged_5min_average_mw") > 0)
                assertTrue(report.getDouble("unplugged_run_average_mw") > 0)
                assertTrue(report.getDouble("unplugged_5min_average_mw") > 0)
                assertTrue(last.getString("current_unit") in setOf("uA", "mA"))
                assertNotEquals(0, last.getInt("current_raw"))
                assertNull(SessionService.cancel.get())
            } finally {
                vm.close()
                runBlocking { withTimeout(30_000) { vm.awaitDrained() } }
            }
        }
    }

    @Test fun detachedFilesCloseAfterBothJniValidationAndNativeLoaderFailures() {
        val file = root.member("studio/pack/bundle_manifest.json")
        for ((name, shared) in listOf("../escape" to false, "bundle_manifest.json" to false,
            "bundle_manifest.json" to true)) {
            fun open() = ParcelFileDescriptor.open(file, ParcelFileDescriptor.MODE_READ_ONLY).use { it.detachFd() }
            val fd = open()
            val companion = if (shared) fd else open()
            val result = runCatching {
                NativeBridge.studioOpen(null, intArrayOf(fd), arrayOf(name), null, intArrayOf(companion),
                    arrayOf("qwen35_manifest.json"), 0, 0, 1, 2, true, true,
                    .35f, false, app.codeCacheDir.resolve("bci_vk_sirloin.cache").absolutePath,
                    app.codeCacheDir.resolve("bci_vk_qwen35.cache").absolutePath)
            }
            val error = result.exceptionOrNull()
            assertTrue(error is NativeFailure)
            if (shared) assertTrue(error?.message.orEmpty().contains("Invalid detached descriptor"))
            for (number in listOf(fd, companion)) {
                val link = runCatching { android.system.Os.readlink("/proc/self/fd/" + number) }.getOrNull()
                assertNotEquals(file.canonicalPath, link)
            }
        }
    }

    @Test fun mixedDayBoundariesKeepTheirOriginalSpikes() {
        val dir = root.member("studio")
        val library = ConversationLibrary.load(dir)
        val model = synthetic(dir.member("pack"), PackKind.SIRLOIN, false)
        val handle = engine.open(model, cpu)
        try {
            val first = library.clips.first { it.day == -1 }
            val second = library.speech.first()
            engine.reset(handle, first.day)
            FrameReader(library, listOf(Block(first, bins = 7), Block(second))).use { frame ->
                frame.read(0)
                assertEquals(7, frame.dayStart)
                val original = frame.samples.getFloat(0)
                val day = if (engine.mixedDays) frame.day else frame.decoderDay(false, first.day)
                val offset = if (engine.mixedDays) frame.dayStart else 0
                engine.step(handle, frame.samples, frame.count, day, false, offset)
                if (engine.mixedDays) assertEquals(original, frame.samples.getFloat(0), 0f)
            }
        } finally { engine.close(handle) }
    }

    @Test fun benchmarkRunsThroughTheRealAbiAndRejectsWrongBuffers() {
        val dir = root.member("sirloin/tiny-t15-00-w8")
        val pack = synthetic(dir.member("pack"), PackKind.SIRLOIN, false)
        val corpusFile = dir.member("fp16/corpus.json")
        val corpus = ValidationCorpus.load(corpusFile, pack.index)
        val handle = engine.open(pack, cpu)
        try {
            val report = engine.benchmark(handle, corpusFile, false, "greedy,beam3,pass2")
            report.validationIndex(pack.index)
            assertEquals((corpus.trials.single().bins + 15) / 16, report.getJSONArray("chunk_ms").length())
            val expected = dir.member("fp16/golden.json").readObject().getJSONArray("trials").getJSONObject(0)
            val actual = report.getJSONArray("trials").getJSONObject(0)
            for (mode in listOf("greedy", "beam3", "pass2")) {
                assertEquals(expected.getJSONObject(mode).getJSONArray("token_ids").toString(),
                    actual.getJSONObject(mode).getJSONArray("token_ids").toString())
            }
            engine.reset(handle, corpus.trials.single().day)
            val error = runCatching { engine.step(handle, ByteBuffer.allocate(32), 16, 8, false) }.exceptionOrNull()
            assertTrue(error is NativeFailure)
        } finally { engine.close(handle) }
    }
}
