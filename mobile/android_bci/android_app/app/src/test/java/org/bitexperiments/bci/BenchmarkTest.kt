package org.bitexperiments.bci

import org.bitexperiments.bci.data.*
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.random.Random

class BenchmarkTest {
    @get:Rule val temp = TemporaryFolder()
    private val engine = FakeEngine()
    private val corpus by lazy { ValidationCorpus.from(ConversationLibrary.load(recordings(temp.root))) }
    private val speech by lazy {
        PackManager(emptyList()).inspect(LocalFiles(modelFolder(temp.root)), PackKind.SIRLOIN)
    }
    private val out get() = File(temp.root, "out")
    private val work get() = File(temp.root, "work")
    private fun run(
        options: BenchmarkOptions = BenchmarkOptions(),
        now: () -> Long = { 0L },
        power: () -> PowerSnapshot? = { null },
        stop: () -> Boolean = { false },
        update: (BenchmarkProgress) -> Unit = {},
    ) = BenchmarkRunner(engine, out, work, now).run(1L, speech, Settings(), corpus, options, power, stop, update)

    @Test fun liveDeadlineUsesTheSpeedOfEachArrival() {
        val timings = Timings()
        timings.add(220.0)
        timings.add(213.0, speed = 1.5f)
        timings.add(214.0, speed = 1.5f)
        assertEquals(1, timings.summary().deadlineMisses)
        assertEquals(setOf(BenchMode.GREEDY), BenchmarkOptions().modes)
    }

    @Test fun unseenDaysAndMissingPassTwoAreRejectedBeforeAnyNativeTrial() {
        val days = speech.manifest.getJSONObject("day_affines")
        days.put("day_ids", JSONArray(listOf(DAY)))
        assertThrows(IllegalArgumentException::class.java) { run() }
        days.put("day_ids", JSONArray(listOf(DAY, 3)))
        speech.manifest.put("pass2_max_bins", 0)
        assertThrows(IllegalArgumentException::class.java) {
            run(BenchmarkOptions(modes = setOf(BenchMode.GREEDY, BenchMode.PASS2)))
        }
        assertTrue(engine.calls.isEmpty())
    }

    @Test fun exactCohortPercentilesMatchInterpolatedNativeDistribution() {
        val times = Timings()
        val values = mutableListOf<Double>()
        val random = Random(19)
        for (batch in listOf(1, 2, 1, 17, 350, 841, 1, 764, 0)) {
            repeat(batch) {
                val value = random.nextInt(501).toDouble()
                times.add(value)
                values += value
            }
            val sorted = values.sorted()
            fun percentile(q: Double): Double {
                val p = q * (sorted.size - 1)
                val i = p.toInt()
                return sorted[i] + (p - i) * (sorted[minOf(i + 1, sorted.lastIndex)] - sorted[i])
            }
            val summary = times.summary()
            assertEquals(percentile(.50), summary.p50!!, 1e-8)
            assertEquals(percentile(.95), summary.p95!!, 1e-8)
            assertEquals(percentile(.99), summary.p99!!, 1e-8)
            assertEquals(values.count { it > 320 }, summary.deadlineMisses)
            assertEquals(summary, times.summary())
        }
    }

    @Test fun stagesOnePrivateTrialPerCallAndPublishesAtomicUnpacedJson() {
        val respond = engine.onBenchmark
        engine.onBenchmark = { file, paced, modes ->
            assertFalse(paced)
            assertEquals("greedy,beam8", modes)
            val restored = ValidationCorpus.load(file, speech.index)
            val row = restored.trials.single()
            val original = corpus.trials.single { it.id == row.id }
            assertArrayEquals(original.samples(), row.samples(), 0f)
            assertEquals(original.reference, row.reference)
            respond(file, paced, modes)
        }
        val progress = run(BenchmarkOptions(paced = false, modes = linkedSetOf(BenchMode.GREEDY, BenchMode.BEAM8))) {
            val json = it.file!!.readObject()
            assertEquals(INDEX, json.validationIndex())
        }
        assertTrue(progress.completed)
        assertEquals(6, progress.timing.count)
        assertEquals(2, progress.timing.deadlineMisses)
        assertEquals(1.0, progress.timing.gpuMs!!, .001)
        assertEquals(WordError(2, 4), progress.scores.getValue(BenchMode.BEAM8).error)
        assertEquals(3.0, progress.scores.getValue(BenchMode.GREEDY).encodeMs!!, .01)
        val report = progress.file!!.readObject()
        assertFalse(report.getBoolean("paced_320ms"))
        assertEquals("Debug", report.getString("build_type"))
        assertEquals("1.0-test", report.getString("app_version"))
        assertEquals("JVM test device", report.getString("device_model"))
        assertEquals(speech.hashes[speech.kind.weights], report.getString("weight_sha256"))
        assertFalse(report.getBoolean("enable_coopmat"))
        assertEquals(.35, report.getDouble("ctc_threshold"), .000001)
        assertEquals(2, report.getJSONArray("trial_reports").length())
        assertEquals(.5, report.getJSONObject("scores").getJSONObject("beam8").getDouble("wer"), .01)
        assertTrue(report.getBoolean("completed"))
        assertEquals(1, out.listFiles()!!.size)
        assertTrue(work.listFiles()!!.isEmpty())
    }

    @Test fun stopPersistsOnlyCompletedTrialsAndNoScratchFiles() {
        var stop = false
        val progress = run(stop = { stop }) { stop = it.done == 1 }
        assertFalse(progress.completed)
        assertFalse(progress.file!!.readObject().getBoolean("completed"))
        assertEquals(1, progress.file.readObject().getJSONArray("trial_reports").length())
        assertEquals(1, progress.done)
        assertEquals(1, engine.calls.size)
        assertTrue(work.listFiles()!!.isEmpty())
    }

    @Test fun chargingDuringABlockingTrialIsPreservedAndInterruptsTheSoak() {
        var elapsed = 0L
        val monitor = PowerMonitor()
        var power = monitor.observe(sample(0))
        val queue = mutableListOf<PowerSnapshot>()
        val respond = engine.onBenchmark
        engine.onBenchmark = { file, paced, modes ->
            for (plug in listOf(0, 2, 0)) {
                elapsed += 2_000
                power = monitor.observe(sample(elapsed, plugged = plug))
                queue += power
            }
            respond(file, paced, modes)
        }
        val result = BenchmarkRunner(engine, out, work) { elapsed }.run(
            1, speech, Settings(), corpus, BenchmarkOptions(soak = true), { power }, { false }, {},
            drainPower = { queue.toList().also { queue.clear() } })
        assertEquals(1, result.done)
        assertFalse(result.completed)
        assertFalse(result.soakValid)
        val trace = result.file!!.readObject().getJSONArray("power_samples")
        assertEquals(4, trace.length())
        assertEquals(2, trace.getJSONObject(2).getInt("plugged"))
        assertEquals(0, trace.getJSONObject(3).getInt("plugged"))
    }

    @Test fun powerChangeInsideOneClockTickStillStopsTheSoak() {
        val monitor = PowerMonitor()
        var power = monitor.observe(sample(10))
        val respond = engine.onBenchmark
        engine.onBenchmark = { file, paced, modes ->
            check(engine.calls.size == 1)
            power = monitor.observe(sample(10, plugged = 2))
            respond(file, paced, modes)
        }
        val result = run(BenchmarkOptions(soak = true), power = { power })
        assertFalse(result.completed)
        assertEquals(1, result.done)
        assertEquals(2, result.file!!.readObject().getJSONArray("power_samples").length())
    }

    @Test fun nativeFailureFlushesCompletedRowsBeforeRemovingPrivateTrials() {
        val respond = engine.onBenchmark
        engine.onBenchmark = { file, paced, modes ->
            if (engine.calls.size > 1) throw NativeFailure("DEVICE_LOST")
            respond(file, paced, modes)
        }
        assertThrows(NativeFailure::class.java) { run() }
        val report = out.listFiles()!!.single().readObject()
        assertFalse(report.getBoolean("completed"))
        assertEquals(1, report.getJSONArray("trial_reports").length())
        assertTrue(work.listFiles()!!.isEmpty())
    }

    @Test fun badNativeIdentityCannotBeReportedAsACompleteCohort() {
        val respond = engine.onBenchmark
        engine.onBenchmark = { file, paced, modes ->
            respond(file, paced, modes).put("val_index_sha256", "d".repeat(64))
        }
        assertThrows(IllegalArgumentException::class.java) { run() }
        assertFalse(out.listFiles()!!.single().readObject().getBoolean("completed"))
        assertTrue(work.listFiles()!!.isEmpty())
    }

    @Test fun soakRequiresValidUnpluggedTelemetryAndAStreamingSearch() {
        assertThrows(IllegalArgumentException::class.java) { BenchmarkOptions(paced = false, soak = true) }
        assertThrows(IllegalArgumentException::class.java) { BenchmarkOptions(soak = true, modes = setOf(BenchMode.PASS2)) }
        assertThrows(IllegalArgumentException::class.java) {
            run(BenchmarkOptions(soak = true), power = { PowerMonitor().observe(sample(0L, plugged = 2)) })
        }
        assertTrue(engine.calls.isEmpty())
    }

    @Test fun pacedSoakLoopsSmallCohortsUntilFiveMinutesAndStopsOnCharging() {
        var elapsed = 0L
        val monitor = PowerMonitor()
        val respond = engine.onBenchmark
        engine.onBenchmark = { file, paced, modes ->
            assertTrue(paced)
            elapsed += 30_000
            respond(file, paced, modes)
        }
        val options = BenchmarkOptions(soak = true)
        val result = run(options, now = { elapsed }, power = { monitor.observe(sample(elapsed)) })
        assertTrue(result.completed)
        assertTrue(result.soakValid)
        assertEquals(5, result.pass)
        assertEquals(300_000, result.elapsedMs)
        assertEquals(11, result.file!!.readObject().getJSONArray("power_samples").length())
        monitor.reset()
        elapsed = 0L
        val interrupted = run(options, now = { elapsed }, power = {
            monitor.observe(sample(elapsed, plugged = if (elapsed >= 30_000) 2 else 0))
        })
        assertFalse(interrupted.completed)
        assertFalse(interrupted.soakValid)
    }

    @Test fun thirtyMinuteSoakEndsAtFirstBoundaryEvenMidCohortAndRetainsBothAverages() {
        val monitor = PowerMonitor()
        var elapsed = 0L
        var latest = monitor.observe(sample(0))
        val respond = engine.onBenchmark
        engine.onBenchmark = { file, paced, modes ->
            repeat(21) {
                elapsed += 30_000
                latest = monitor.observe(sample(elapsed, ua = if (elapsed < 1_500_000) -500_000 else -1_000_000))
            }
            respond(file, paced, modes)
        }
        val options = BenchmarkOptions(soak = true, soakDurationMs = 1_800_000)
        val result = run(options, now = { elapsed }, power = { latest })
        assertTrue(result.completed && result.soakValid)
        assertEquals(1_890_000L, elapsed)
        assertEquals(1, result.done)
        assertEquals(2, result.pass)
        val report = result.file!!.readObject()
        assertEquals(3, report.getJSONArray("trial_reports").length())
        assertEquals(4_000.0, report.getDouble("unplugged_5min_average_mw"), .001)
        assertEquals(2_000.0 + 2_000.0 * 405 / 1890, report.getDouble("unplugged_run_average_mw"), .001)
    }

    @Test fun zeroCurrentCannotPassEvenAtTheLastSoakBoundary() {
        val monitor = PowerMonitor()
        var elapsed = 0L
        val respond = engine.onBenchmark
        engine.onBenchmark = { file, paced, modes -> elapsed += 30_000; respond(file, paced, modes) }
        val result = run(BenchmarkOptions(soak = true), now = { elapsed }, power = {
            monitor.observe(sample(elapsed, if (elapsed >= 300_000) 0 else -500_000))
        })
        assertFalse(result.soakValid)
        assertFalse(result.file!!.readObject().getBoolean("unplugged_soak_valid"))
    }

    private fun trialFile(row: JSONObject): File = File(temp.root, "corpus.json").apply {
        writeText(validationHeader().put("trials", JSONArray().put(row)).toString())
    }
    private fun inputRow() = JSONObject().put("id", "val-4").put("num_bins", 1).put("day", 4)
        .put("spikes", "trial.f32")

    @Test fun explicitTokenLimitAppliesToBothEnginesWhileDefaultsRemainIndependent() {
        File(temp.root, "trial.f32").writeBytes(ByteArray(CHANNELS * 4))
        val file = trialFile(inputRow())
        val default = ValidationCorpus.load(file)
        assertEquals(48, default.maxTokens)
        assertEquals(96, default.trials.single().offlineTokens)
        file.writeText(file.readObject().put("max_tokens", 5).toString())
        val short = ValidationCorpus.load(file)
        assertEquals(5, short.maxTokens)
        assertEquals(5, short.trials.single().offlineTokens)
        file.writeText(file.readObject().put("max_tokens", 0).toString())
        assertThrows(IllegalArgumentException::class.java) { ValidationCorpus.load(file) }
    }

    @Test fun validatesRowIdentityGeometryIndexAndOptionalDigestBeforeNativeUse() {
        val binary = File(temp.root, "trial.f32").apply { writeBytes(ByteArray(CHANNELS * 4)) }
        val file = trialFile(inputRow().put("spikes_sha256", binary.inputStream().sha256()))
        val loaded = ValidationCorpus.load(file)
        loaded.match(speech)
        assertEquals(CHANNELS, loaded.trials.single().samples().size)
        assertThrows(IllegalArgumentException::class.java) { loaded.match(speech.copy(index = CHECKPOINT)) }
        binary.writeBytes(ByteArray(CHANNELS * 4) { 1 })
        assertThrows(IllegalArgumentException::class.java) { loaded.trials.single().samples() }
        for ((key, bad) in listOf("id" to "test-0", "split" to "test", "day" to -2,
            "spikes" to "../data", "dtype" to "i4", "in_channels" to 256, "val_index_sha256" to CHECKPOINT)) {
            assertThrows(Exception::class.java) { ValidationCorpus.load(trialFile(inputRow().put(key, bad))) }
        }
    }

    @Test fun preservesExplicitPassTwoPrefixAndRejectsOutOfRangeWindows() {
        File(temp.root, "trial.f32").writeBytes(ByteArray(CHANNELS * 4 * 4))
        val row = inputRow().put("num_bins", 4)
        for (invalid in listOf(0, 5)) {
            assertThrows(IllegalArgumentException::class.java) {
                ValidationCorpus.load(trialFile(row.put("revision_bins", invalid)))
            }
        }
        val input = ValidationCorpus.load(trialFile(row.put("revision_bins", 3)))
        val respond = engine.onBenchmark
        engine.onBenchmark = { file, paced, modes ->
            assertEquals(3, ValidationCorpus.load(file).trials.single().revisionBins)
            respond(file, paced, modes)
        }
        val options = BenchmarkOptions(modes = setOf(BenchMode.GREEDY, BenchMode.PASS2))
        BenchmarkRunner(engine, out, work).run(1, speech, Settings(), input, options, { null }, { false }, {})
    }

    @Test fun acceptsNumpyLegacyTrialIdsAndInlineMatrices() {
        val header = "{'descr': '<f2', 'fortran_order': False, 'shape': (1, 512), }\n".toByteArray()
        val bytes = ByteBuffer.allocate(10 + header.size + CHANNELS * 2).order(ByteOrder.LITTLE_ENDIAN)
        bytes.put(0x93.toByte()).put("NUMPY".toByteArray()).put(1).put(0)
            .putShort(header.size.toShort()).put(header)
        repeat(CHANNELS) { bytes.putShort(0x3c00) }
        File(temp.root, "trial.npy").writeBytes(bytes.array())
        val row = JSONObject().put("trial_id", 21).put("bins", 1).put("day", 4).put("spikes_file", "trial.npy")
        val trial = ValidationCorpus.load(trialFile(row)).trials.single()
        assertEquals("val-21", trial.id)
        assertTrue(trial.samples().all { it == 1f })
        val inline = JSONArray().put(JSONArray(List(256) { .25f }))
        val matrix = ValidationCorpus.load(trialFile(inputRow().put("spikes", inline))).trials.single()
        assertEquals(256, matrix.samples().size)
        assertEquals(.25f, matrix.samples().last(), 0f)
    }
}
