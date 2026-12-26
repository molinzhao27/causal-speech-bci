package org.bitexperiments.bci.data

import org.bitexperiments.bci.Engine
import org.bitexperiments.bci.Settings
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.UUID

data class BenchmarkBuild(val type: String, val appVersion: String, val deviceModel: String)

data class Timing(
    val count: Int = 0, val p50: Double? = null, val p95: Double? = null, val p99: Double? = null,
    val deadlineMisses: Int = 0, val gpuMs: Double? = null,
)

class Timings {
    private var latencies = DoubleArray(256)
    private var count = 0
    private var sorted = 0
    private var tail = DoubleArray(256)
    private var over = 0
    private var gpu: Double? = null

    fun add(ms: Double, gpuMs: Double? = null, speed: Float = 1f) {
        require(speed.isFinite() && speed > 0)
        require(ms.isFinite() && ms >= 0)
        if (count == latencies.size) latencies = latencies.copyOf(count * 2)
        latencies[count++] = ms
        if (ms > 320.0 / speed) over++
        if (gpuMs != null) gpu = (gpu ?: 0.0) + gpuMs
    }

    fun add(report: JSONObject, modes: List<String>) {
        val raw = report.getJSONArray("chunk_ms")
        for (i in 0 until raw.length()) add(raw.getDouble(i))
        // A live beam and Greedy share one encoder. Each mode includes that
        // time, so summing the individual rows would count it more than once.
        val active = report.finite("gpu_active_ms")
        if (active != null) gpu = (gpu ?: 0.0) + active
        else if (modes.size == 1) {
            val trials = report.getJSONArray("trials")
            for (i in 0 until trials.length()) {
                trials.getJSONObject(i).optJSONObject(modes.first())?.finite("gpu_ms")?.let {
                    gpu = (gpu ?: 0.0) + it
                }
            }
        }
    }

    fun summary(): Timing {
        // Keep the already sorted prefix. One arrival only moves a suffix,
        // while a cohort report sorts and merges its new trial as one batch.
        val added = count - sorted
        if (added == 1) {
            val value = latencies[sorted]
            val at = latencies.binarySearch(value, 0, sorted).let { if (it >= 0) it else -it - 1 }
            latencies.copyInto(latencies, at + 1, at, sorted)
            latencies[at] = value
        } else if (added > 1) {
            if (tail.size < added) tail = DoubleArray(added * 2)
            latencies.copyInto(tail, 0, sorted, count)
            tail.sort(0, added)
            var i = sorted - 1
            var j = added - 1
            var dest = count - 1
            while (j >= 0) {
                latencies[dest--] = if (i >= 0 && latencies[i] > tail[j]) latencies[i--] else tail[j--]
            }
        }
        sorted = count
        // Match bci::summarize_latency, including interpolation for short takes.
        fun quantile(q: Double): Double? {
            if (count == 0) return null
            val p = q * (count - 1)
            val i = p.toInt()
            return latencies[i] + (p - i) * (latencies[minOf(i + 1, count - 1)] - latencies[i])
        }
        return Timing(count, quantile(.50), quantile(.95), quantile(.99), over, gpu)
    }
}

enum class BenchMode(val key: String, val label: String) {
    GREEDY("greedy", "Greedy"), BEAM3("beam3", "Beam-3"), BEAM8("beam8", "Beam-8"),
    PASS2("pass2", "Pass-2"), LM("turn_rescore", "Turn-end LM"),
}

data class BenchmarkOptions(
    val paced: Boolean = true,
    val soak: Boolean = false,
    val modes: Set<BenchMode> = setOf(BenchMode.GREEDY),
    val soakDurationMs: Long = PowerMonitor.WINDOW_MS,
) {
    init {
        require(modes.isNotEmpty() && (!soak || (paced && soakDurationMs >= PowerMonitor.WINDOW_MS)))
        require(modes.any { it != BenchMode.PASS2 && it != BenchMode.LM })
    }
}

data class ModeScore(
    val trials: Int = 0,
    val error: WordError = WordError(0, 0),
    val encodeMs: Double? = null,
    val decodeMs: Double? = null,
    val rescoreMs: Double? = null,
) {
    fun accumulate(row: JSONObject): ModeScore {
        fun sum(ms: Double?, key: String) = row.finite(key)?.let { (ms ?: 0.0) + it } ?: ms
        val edits = row.optInt("word_edits", 0)
        val words = row.optInt("reference_words", 0)
        require(edits >= 0 && words >= 0)
        return ModeScore(trials + 1, WordError(error.edits + edits, error.words + words),
            sum(encodeMs, "encode_ms"), sum(decodeMs, "decode_ms"), sum(rescoreMs, "total_ms"))
    }
    fun json() = JSONObject().put("trials", trials).put("word_edits", error.edits)
        .put("reference_words", error.words).put("wer", error.rate ?: JSONObject.NULL)
        .put("encode_ms", encodeMs ?: JSONObject.NULL).put("decode_ms", decodeMs ?: JSONObject.NULL)
        .put("rescore_ms", rescoreMs ?: JSONObject.NULL)
}

data class BenchmarkProgress(
    val file: File? = null,
    val completed: Boolean = false,
    val pass: Int = 1,
    val done: Int = 0,
    val total: Int = 0,
    val current: String = "",
    val timing: Timing = Timing(),
    val soak: Boolean = false,
    val soakValid: Boolean = false,
    val elapsedMs: Long = 0,
    val scores: Map<BenchMode, ModeScore> = emptyMap(),
)

private fun File.publish(json: JSONObject) {
    val temp = File(parentFile, ".$name.part")
    try {
        temp.outputStream().use { output ->
            output.write(json.toString().toByteArray(Charsets.UTF_8))
            output.fd.sync()
        }
        Files.move(temp.toPath(), toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
    } finally {
        temp.delete()
    }
}

/** Normalizes the official Android and historical iOS validation layouts into
 * a private, one-trial ABI request. Keeps source folders read-only. */
private fun writeTrial(folder: File, corpus: ValidationCorpus, trial: Trial): File {
    val binary = File(folder, "trial.f32")
    val values = trial.samples()
    binary.outputStream().use { output ->
        val buffer = ByteBuffer.allocate(65536).order(ByteOrder.LITTLE_ENDIAN)
        val floats = buffer.asFloatBuffer()
        var offset = 0
        while (offset < values.size) {
            val count = minOf(floats.capacity(), values.size - offset)
            floats.clear()
            floats.put(values, offset, count)
            output.write(buffer.array(), 0, count * 4)
            offset += count
        }
    }
    val row = JSONObject().put("id", trial.id).put("split", "val").put("day", trial.day)
        .put("num_bins", trial.bins).put("in_channels", trial.channels).put("spikes", binary.name)
        .put("dtype", "<f4").put("reference", trial.reference)
    trial.revisionBins?.let { row.put("revision_bins", it) }
    val payload = JSONObject().put("split", "val").put("val_index_sha256", corpus.index)
        .put("flush_bins", corpus.flushBins).put("max_tokens", corpus.maxTokens)
        .put("trials", JSONArray().put(row))
    return File(folder, "corpus.json").also { it.writeText(payload.toString()) }
}

/** The frozen benchmark ABI is synchronous. One native request per trial
 * preserves its pacing grid, exposes complete raw timings, and bounds stop
 * latency to the current trial. A partial run is always marked incomplete. */
class BenchmarkRunner(
    private val engine: Engine, private val reports: File, private val work: File,
    private val now: () -> Long = { System.nanoTime() / 1_000_000L },
) {
    fun run(
        handle: Long, pack: ModelPack, settings: Settings, corpus: ValidationCorpus,
        options: BenchmarkOptions, power: () -> PowerSnapshot?,
        stopped: () -> Boolean, update: (BenchmarkProgress) -> Unit,
        drainPower: () -> List<PowerSnapshot> = { emptyList() },
    ): BenchmarkProgress {
        corpus.match(pack)
        require(corpus.trials.isNotEmpty())
        require(BenchMode.PASS2 !in options.modes || pack.pass2Available) { "This model lacks Pass-2" }
        val build = engine.build
        val weightHash = validDigest(pack.hashes.getValue(pack.kind.weights))
        if (options.soak) {
            val battery = power()?.reading
            require(battery != null && battery.plugged == 0 && battery.charging == false &&
                battery.milliwatts != null) { "Use wireless ADB, unplug USB and verify battery readings before a soak" }
        }
        reports.mkdirs()
        work.mkdirs()
        val temp = Files.createTempDirectory(work.toPath(), "cohort-").toFile()
        val destination = File(reports, "validation-" + UUID.randomUUID().toString() + ".json")
        val modes = options.modes.map { it.key }
        val modeCsv = modes.joinToString(",")
        val requests = JSONArray()
        val telemetry = JSONArray()
        val timings = Timings()
        val start = now()
        val report = JSONObject().put("split", "val").put("val_index_sha256", corpus.index)
            .put("build_type", build.type).put("app_version", build.appVersion)
            .put("device_model", build.deviceModel).put("weight_sha256", weightHash)
            .put("ctc_threshold", settings.wakeThreshold.toDouble()).put("enable_coopmat", settings.enableCoopmat)
            .put("soak_duration_ms", if (options.soak) options.soakDurationMs else JSONObject.NULL)
            .put("cohort_trials", corpus.trials.size).put("latency_modes", modeCsv)
            .put("checkpoint_sha256", pack.checkpoint).put("backend", settings.backend.title.lowercase())
            .put("closed_gate_backend", settings.closedGate.title.lowercase())
            .put("policy", settings.policy.title).put("long_pause_hold", settings.longHold)
            .put("max_tokens", corpus.maxTokens).put("flush_bins", corpus.flushBins)
            .put("paced_320ms", options.paced).put("unplugged_wireless_adb_soak", options.soak)
            .put("modes", JSONArray(modes)).put("trial_reports", requests).put("power_samples", telemetry)
        var state = BenchmarkProgress(file = destination, total = corpus.trials.size, soak = options.soak)
        val scores = linkedMapOf<BenchMode, ModeScore>()
        var lastSample: PowerSnapshot? = null
        var lastWrite = -1L
        var interrupted = false
        var dirty = false
        fun capture(sample: PowerSnapshot) {
            // Charging can change twice in one clock tick. Drop only exact
            // duplicates and never suppress evidence of an invalid interval.
            interrupted = interrupted || sample.interrupted || sample.reading.plugged != 0 ||
                sample.reading.charging != false || sample.reading.milliwatts == null
            if (sample == lastSample) return
            telemetry.put(sample.json())
            lastSample = sample
        }
        fun publish(complete: Boolean, force: Boolean = false) {
            val latest = power()
            val pending = drainPower()
            pending.forEach(::capture)
            // The sampling coroutine can publish a newer reading while this
            // thread is draining. Avoid re-appending a stale snapshot.
            val newest = pending.lastOrNull()?.reading?.elapsedMs ?: -1L
            if (latest != null && latest.reading.elapsedMs >= newest) capture(latest)
            if (latest == null && options.soak) interrupted = true
            val elapsed = now() - start
            val timing = timings.summary()
            val finished = complete && !(options.soak && interrupted)
            val last = lastSample
            val valid = finished && options.soak && elapsed >= options.soakDurationMs &&
                last?.averageMw != null && last.runAverageMw != null && last.validMs >= options.soakDurationMs
            state = state.copy(completed = finished, timing = timing, scores = scores.toMap(),
                soakValid = valid, elapsedMs = elapsed)
            // Do not serialize the growing cohort on every fast unpaced trial.
            // A clean stop and every failure always publish all completed rows.
            dirty = true
            if (force || lastWrite == -1L || elapsed - lastWrite >= 30_000) {
                report.put("completed", finished).put("elapsed_ms", elapsed)
                    .put("pass", state.pass).put("trials_in_pass", state.done)
                    .put("unplugged_soak_valid", valid).put("chunks_over_320ms", timing.deadlineMisses)
                    .put("unplugged_run_average_mw", last?.runAverageMw ?: JSONObject.NULL)
                    .put("unplugged_5min_average_mw", last?.averageMw ?: JSONObject.NULL)
                    .put("cohort_completed", state.pass > 1 || state.done == state.total)
                    .put("gpu_active_ms", timing.gpuMs ?: JSONObject.NULL)
                    .put("scores", JSONObject().also { obj ->
                        for ((mode, score) in scores) obj.put(mode.key, score.json())
                    })
                    .put("latency_ms", JSONObject().put("count", timing.count)
                        .put("p50", timing.p50 ?: JSONObject.NULL).put("p95", timing.p95 ?: JSONObject.NULL)
                        .put("p99", timing.p99 ?: JSONObject.NULL))
                destination.publish(report)
                lastWrite = elapsed
                dirty = false
            }
            update(state)
        }
        try {
            publish(false)
            cohort@ do {
                for ((i, trial) in corpus.trials.withIndex()) {
                    if (stopped() || (options.soak && interrupted)) break@cohort
                    state = state.copy(current = trial.id, done = i)
                    update(state)
                    val request = writeTrial(temp, corpus, trial)
                    if (stopped()) break@cohort
                    val response = engine.benchmark(handle, request, options.paced, modeCsv)
                    response.validationIndex(pack.index)
                    val rows = response.getJSONArray("trials")
                    require(rows.length() == 1 && rows.getJSONObject(0).getString("id") == trial.id) {
                        "Benchmark returned a different trial"
                    }
                    val row = rows.getJSONObject(0)
                    val updated = options.modes.associateWith { mode ->
                        (scores[mode] ?: ModeScore()).accumulate(row.getJSONObject(mode.key))
                    }
                    timings.add(response, modes)
                    scores.putAll(updated)
                    requests.put(response)
                    state = state.copy(done = i + 1)
                    publish(false)
                    if (stopped() || (options.soak && (interrupted || state.elapsedMs >= options.soakDurationMs))) {
                        break@cohort
                    }
                }
                if (!options.soak) break
                state = state.copy(pass = state.pass + 1, done = 0)
            } while (!stopped())
            state = state.copy(current = "")
            val reachedTarget = if (options.soak) state.elapsedMs >= options.soakDurationMs else state.done == state.total
            publish(!stopped() && reachedTarget, force = true)
            return state
        } finally {
            try {
                if (dirty) publish(false, force = true)
            } finally {
                temp.deleteRecursively()
            }
        }
    }
}
