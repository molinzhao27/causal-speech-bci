package org.bitexperiments.bci

import org.bitexperiments.bci.data.*
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.ByteBuffer
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicInteger

internal class FakeLease : SessionLease {
    var stop: (() -> Unit)? = null
    val starts = AtomicInteger()
    val ends = AtomicInteger()
    var denied = false
    var failEnd = false
    override fun begin(stop: () -> Unit) {
        if (denied) error("Foreground denied")
        starts.incrementAndGet()
        this.stop = stop
    }
    override fun end() {
        ends.incrementAndGet()
        stop = null
        if (failEnd) error("Service already stopped")
    }
}

internal class FakeEngine : Engine {
    override val build = BenchmarkBuild("Debug", "1.0-test", "JVM test device")
    val calls = CopyOnWriteArrayList<String>()
    val threads = CopyOnWriteArrayList<Long>()
    val adapters = mutableListOf<Adapter>()
    val offlinePacks = mutableListOf<ModelPack>()
    val opened = mutableListOf<Settings>()
    val arrivals = mutableListOf<Int>()
    val eof = mutableListOf<Boolean>()
    var allowGpu = true
    var onStep: (Int) -> Prediction = { Prediction() }
    var onRescore: (Boolean) -> Unit = {}
    var onIncrementalQwen: (Boolean) -> Unit = {}
    var onLiveQwen: (QwenSettings) -> Unit = {}
    val liveOptions = mutableListOf<QwenSettings>()
    val qwenOptions = mutableListOf<QwenSettings>()
    var onQwenOptions: (QwenSettings) -> Unit = {}
    val activeMargin get() = liveOptions.lastOrNull()?.takeIf { it.live }?.marginThreshold ?: 0.0
    var onClose: () -> Unit = {}
    var onOpen: (Settings) -> Unit = {}
    var onDecode: () -> Unit = {}
    var onBenchmark: (File, Boolean, String) -> JSONObject = { file, _, modes ->
        val row = file.readObject().getJSONArray("trials").getJSONObject(0)
        val output = JSONObject().put("id", row.getString("id"))
        for (mode in modes.split(',')) {
            output.put(mode, JSONObject().put("gpu_ms", .4).put("text", "hello there")
                .put("word_edits", 1).put("reference_words", 2).put("encode_ms", 1.5).put("decode_ms", 2.0))
        }
        validationHeader().put("chunk_ms", JSONArray().put(2.0).put(320.0).put(450.0))
            .put("gpu_active_ms", .5).put("trials", JSONArray().put(output))
    }
    private fun called(key: String) {
        threads += Thread.currentThread().id
        calls += key
    }
    override fun probe(): JSONObject {
        called("probe")
        return JSONObject().put("vulkan_available", allowGpu)
    }
    override fun open(pack: ModelPack, options: Settings, lm: ModelPack?): Long {
        called("open")
        opened += options
        onOpen(options)
        return 1
    }
    override fun close(handle: Long) { called("close"); onClose() }
    override fun rescore(handle: Long, lm: ModelPack?) {
        called(if (lm != null) "lm-on" else "lm-off")
        onRescore(lm != null)
    }
    override fun setIncrementalQwen(handle: Long, enabled: Boolean) {
        called(if (enabled) "incremental-on" else "incremental-off")
        onIncrementalQwen(enabled)
    }
    override fun setLiveQwenRescore(handle: Long, options: QwenSettings) {
        called(if (options.live) "live-on" else "live-off")
        onLiveQwen(options)
        liveOptions += options
    }
    override fun setQwenOptions(handle: Long, options: QwenSettings) {
        called("qwen-options")
        onQwenOptions(options)
        qwenOptions += options
    }
    override fun reset(handle: Long, day: Int) { called("reset") }
    override var mixedDays = false
    val boundaries = mutableListOf<Triple<Int, Int, Float>>()
    override fun step(handle: Long, spikes: ByteBuffer, bins: Int, day: Int, eof: Boolean, dayStart: Int): Prediction {
        boundaries += Triple(day, dayStart, spikes.getFloat(0))
        called("step")
        check(spikes.isDirect && spikes.remaining() == bins * CHANNELS * 4)
        arrivals += bins
        this.eof += eof
        return onStep(arrivals.size)
    }
    override fun benchmark(handle: Long, corpus: File, paced: Boolean, modes: String): JSONObject {
        called("benchmark")
        return onBenchmark(corpus, paced, modes)
    }
    override fun openOffline(pack: ModelPack, backend: Backend): Long {
        called("offline-" + backend.name)
        offlinePacks += pack
        return 2
    }
    override fun closeOffline(handle: Long) { called("close-offline") }
    override fun setAdapter(handle: Long, adapter: Adapter) {
        called("adapter")
        adapters += adapter
    }
    override fun decode(handle: Long, values: FloatArray, trial: Trial): JSONObject {
        called("decode")
        onDecode()
        check(values.size == trial.bins * trial.channels)
        return JSONObject().put("text", if (offlinePacks.last().zeroShotBase && adapters.last().kind == 0) "hello" else "hello there")
            .put("encode_ms", 7.1).put("decode_ms", 3.2)
    }
}
