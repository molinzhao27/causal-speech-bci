import Accelerate
import CoreML
import Darwin
import Foundation
import QuartzCore

enum Compute: String, CaseIterable, Identifiable, Codable {
    case cpuOnly = "CPU Only"
    case all = "All"
    case ane = "CPU + Neural Engine"
    case gpu = "CPU + GPU"
    var id: Self { self }
    var units: MLComputeUnits {
        switch self {
        case .cpuOnly: .cpuOnly
        case .all: .all
        case .ane: .cpuAndNeuralEngine
        case .gpu: .cpuAndGPU
        }
    }
}

struct BenchError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

struct ReplayUpdate {
    let title, text: String
    let start: Date
    let durationMs: Int
    let lagMs: Double?
    var wordConfidence = [Double]()
    var turnEnded = false
    var committedText: String? = nil
    var chunkMs: Double? = nil
    var elapsedBeforeChunkMs: Double? = nil
}

struct BenchmarkReport: Encodable {
    let schemaVersion = 3
    let completed: Bool
    let created, savedAt: Date
    let deviceModel, osVersion: String
    #if DEBUG
        let buildConfiguration = "Debug"
    #else
        let buildConfiguration = "Release"
    #endif
    let debuggerAttached: Bool
    let computeUnitsAllowed: Compute
    let pacingMode: Pacing
    let thermalStateStart, thermalStateEnd, thermalStateMax: String
    let lowPowerModeStart, lowPowerModeEnd: Bool
    @Nullable var batteryLevelStart: Float?
    @Nullable var batteryLevelEnd: Float?
    @Nullable var batteryStateStart: String?
    @Nullable var batteryStateEnd: String?
    let checkpointSha256, modelPackageSha256: [String: String]
    let runPeakPhysFootprintMb, processPeakPhysFootprintMb: Double
    let livePhasePeakPhysFootprintMb, livePhaseProcessPeakPhysFootprintMb: Double?
    let modelReloadCount: Int
    let modelWarmupMs: [String: Double]
    let computePlanEstimate: [String: PlanEstimate]?
    let summary: [Summary]
    let trials: [TrialResult]

    func save(to url: URL) throws {
        let json = JSONEncoder()
        json.keyEncodingStrategy = .convertToSnakeCase
        json.dateEncodingStrategy = .iso8601
        try json.encode(self).write(to: url, options: .atomic)
    }

}

private func scalar(_ n: Int) throws -> MLMultiArray {
    let value = try MLMultiArray(shape: [1], dataType: .int32)
    value[0] = NSNumber(value: n)
    return value
}

func clockMs() -> Double { CACurrentMediaTime() * 1000 }

func deviceModel() -> String {
    #if os(macOS)
    var size = 0
    if sysctlbyname("hw.model", nil, &size, nil, 0) == 0, size > 0 {
        var model = [CChar](repeating: 0, count: size)
        if sysctlbyname("hw.model", &model, &size, nil, 0) == 0 { return String(cString: model) }
    }
    #endif
    var system = utsname()
    uname(&system)
    return withUnsafeBytes(of: system.machine) { bytes in
        String(decoding: bytes.prefix(while: { $0 != 0 }), as: UTF8.self)
    }
}

func footprint() -> (current: Double, peak: Double) {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(
        MemoryLayout.size(ofValue: info) / MemoryLayout<integer_t>.size)
    let status = withUnsafeMutablePointer(to: &info) { pointer in
        pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    guard status == KERN_SUCCESS else { return (0, 0) }
    return (Double(info.phys_footprint) / 1e6, Double(info.ledger_phys_footprint_peak) / 1e6)
}

public actor CausalStreamingEngine {
    private let corpus: Corpus
    private let tokenizer: BPETokenizer
    private var encoder: MLModel?
    private var demoEncoder: (name: String, model: MLModel)?
    private var decoder: MLModel?
    private let compute: Compute
    private let resourceBundle: Bundle
    private var emptyCache: MLMultiArray?

    private let encoderMode: EncoderMode
    private var positionTable: Data?

    init(_ compute: Compute, encoderMode: EncoderMode = .benchmarkSelection, bundle: Bundle = .main) throws {
        self.encoderMode = encoderMode
        self.compute = compute
        resourceBundle = bundle
        func url(_ name: String, _ ext: String) throws -> URL {
            guard let url = bundle.url(forResource: name, withExtension: ext) else {
                throw BenchError("Missing " + name + "." + ext)
            }
            return url
        }
        let json = JSONDecoder()
        json.keyDecodingStrategy = .convertFromSnakeCase
        corpus = try json.decode(
            Corpus.self, from: Data(contentsOf: url("iphone_benchmark_bundle", "json")))
        guard corpus.schemaVersion == 2, corpus.split == "val", corpus.maxDay == 33,
            corpus.chunkBins == 16, corpus.binMs == 20, !corpus.trials.isEmpty,
            corpus.trials.allSatisfy({ (0...33).contains($0.day) })
        else {
            throw BenchError("Invalid historical T15 validation bundle")
        }
        let bytes = try json.decode([String].self, from: Data(contentsOf: url("token_bytes", "json")))
            .map {
                guard let entry = Data(base64Encoded: $0) else {
                    throw BenchError("Invalid BPE byte table")
                }
                return entry
            }
        tokenizer = BPETokenizer(bytes: bytes, cleanup: corpus.config.cleanUpTokenizationSpaces)
    }

    private func loadModel(_ name: String) throws -> MLModel {
        guard let url = resourceBundle.url(forResource: name, withExtension: "mlmodelc") else {
            throw BenchError("Missing " + name)
        }
        let config = MLModelConfiguration()
        config.computeUnits = compute.units
        return try autoreleasepool { try MLModel(contentsOf: url, configuration: config) }
    }

    private func loadDecoder() throws {
        guard decoder == nil else { return }
        let model = try loadModel("WhisperDecoderStep")
        if emptyCache == nil {
            let shape = model.modelDescription.inputDescriptionsByName["cache"]!.multiArrayConstraint!.shape
            let cache = try MLMultiArray(shape: shape, dataType: .float16)
            memset(cache.dataPointer, 0, cache.count * 2)
            emptyCache = cache
        }
        decoder = model
    }

    private func predict(_ model: MLModel, _ features: [String: MLMultiArray]) throws
        -> MLFeatureProvider
    {
        try model.prediction(from: MLDictionaryFeatureProvider(dictionary: features))
    }

    private var stepInputs = [String: MLMultiArray]()
    private var crossBuffer: MLMultiArray?
    private var stepOffset = 0
    private func resetStep() {
        stepInputs.removeAll()
        crossBuffer = nil
        stepOffset = 0
    }

    private func appendKV(_ src: MLMultiArray, from: Int, count: Int, to dst: MLMultiArray, at: Int) throws {
        let shape = src.shape.map { $0.intValue }
        let ss = src.strides.map { $0.intValue }, ds = dst.strides.map { $0.intValue }
        guard src.dataType == .float16, dst.dataType == .float16, shape.count == 4,
              ss[3] == 1, ds[3] == 1, from + count <= shape[2],
              at + count <= dst.shape[2].intValue else { throw BenchError("Invalid encoder cache layout") }
        for l in 0..<shape[0] {
            for h in 0..<shape[1] {
                for t in 0..<count {
                    let source = l * ss[0] + h * ss[1] + (from+t) * ss[2]
                    let dest = l * ds[0] + h * ds[1] + (at+t) * ds[2]
                    memcpy(dst.dataPointer.advanced(by: 2*dest), src.dataPointer.advanced(by: 2*source), 2*shape[3])
                }
            }
        }
    }

    private func encodeSteps(_ model: MLModel, data: Data, end: Int, valid: Int) throws -> (MLMultiArray, Int) {
        if stepInputs.isEmpty {
            for (name, feature) in model.modelDescription.inputDescriptionsByName
                where name.contains("halo") || name.hasSuffix("_cache") {
                guard let shape = feature.multiArrayConstraint?.shape else { throw BenchError("Missing encoder state shape") }
                let array = try MLMultiArray(shape: shape, dataType: .float16)
                memset(array.dataPointer, 0, array.count*2)
                stepInputs[name] = array
            }
        }
        let sink = corpus.config.prefixSinkBins ?? 0
        guard let keys = stepInputs["enc_k_cache"], let values = stepInputs["enc_v_cache"],
              valid + sink <= keys.shape[2].intValue else { throw BenchError("Encoder step capacity exceeded") }
        while stepOffset < valid {
            let n = min(16, valid-stepOffset)
            let chunk = try MLMultiArray(shape: [1,16,512], dataType: .float16)
            memset(chunk.dataPointer, 0, chunk.count*2)
            let copied = max(0, min(16, end-stepOffset))*1024
            if copied > 0 {
                _ = data.withUnsafeBytes { memcpy(chunk.dataPointer, $0.baseAddress!.advanced(by: stepOffset*1024), copied) }
            }
            if n < 16 {
                chunk.dataPointer.assumingMemoryBound(to: Float16.self).advanced(by: n*512)
                    .initialize(repeating: -100, count: (16-n)*512)
            }
            var inputs = stepInputs
            inputs["chunk_spikes"] = chunk
            let descriptions = model.modelDescription.inputDescriptionsByName
            guard let shape = descriptions["pos_embed"]?.multiArrayConstraint?.shape else {
                throw BenchError("Step model requires float position and mask inputs")
            }
            if positionTable == nil {
                let metadata = model.modelDescription.metadata[.creatorDefinedKey] as? [String: String]
                positionTable = metadata?["position_table_f16"].flatMap { Data(base64Encoded: $0) }
            }
            let positions = try MLMultiArray(shape: shape, dataType: .float16)
            let start = sink + stepOffset
            let byteOffset = 2 * start * shape[2].intValue
            guard let positionTable, byteOffset + positions.count*2 <= positionTable.count else {
                throw BenchError("Invalid encoder position table")
            }
            _ = positionTable.withUnsafeBytes {
                memcpy(positions.dataPointer, $0.baseAddress!.advanced(by: byteOffset), positions.count*2)
            }
            inputs["pos_embed"] = positions
            let cache = keys.shape[2].intValue
            let width = cache + 16
            let mask = try MLMultiArray(shape: [1, 1, 16, NSNumber(value: width)], dataType: .float16)
            let maskValues = mask.dataPointer.assumingMemoryBound(to: Float16.self)
            for row in 0..<16 {
                let base = maskValues.advanced(by: row*width)
                base.initialize(repeating: 0, count: start)
                base.advanced(by: start).initialize(repeating: -10000, count: cache-start)
                base.advanced(by: cache).initialize(repeating: 0, count: n)
                base.advanced(by: cache+n).initialize(repeating: -10000, count: 16-n)
            }
            inputs["attn_mask"] = mask
            let frames = try MLMultiArray(shape: [1, 16, 1], dataType: .float16)
            let spikes = chunk.dataPointer.assumingMemoryBound(to: Float16.self)
            for t in 0..<16 {
                let padded = (0..<512).allSatisfy { spikes[t*512+$0] == -100 }
                frames[t] = NSNumber(value: padded ? 0 : 1)
            }
            inputs["frame_valid"] = frames
            let output = try predict(model, inputs)
            func array(_ name: String) throws -> MLMultiArray {
                guard let a = output.featureValue(for: name)?.multiArrayValue else { throw BenchError("Missing " + name) }
                return a
            }
            for name in stepInputs.keys.filter({ $0.contains("halo") }) { stepInputs[name] = try array("next_" + name) }
            try appendKV(array("new_k"), from: 0, count: n, to: keys, at: sink+stepOffset)
            try appendKV(array("new_v"), from: 0, count: n, to: values, at: sink+stepOffset)
            let cross = try array("chunk_cross_kv")
            if crossBuffer == nil {
                var shape = cross.shape
                shape[2] = keys.shape[2]
                crossBuffer = try MLMultiArray(shape: shape, dataType: .float16)
                memset(crossBuffer!.dataPointer, 0, crossBuffer!.count*2)
                if sink > 0 { try appendKV(cross, from: 0, count: sink, to: crossBuffer!, at: 0) }
            }
            try appendKV(cross, from: sink, count: n, to: crossBuffer!, at: stepOffset+sink)
            stepOffset += n
        }
        guard let crossBuffer else { throw BenchError("Empty incremental context") }
        return (crossBuffer, valid)
    }

    private func encode(_ data: Data, end: Int, final: Bool, offline: Bool) throws -> (
        MLMultiArray, Int
    ) {
        let valid = end + (final && !offline ? corpus.flushBins : 0)
        if let encoder, !offline, encoderMode == .incrementalO1 {
            return try encodeSteps(encoder, data: data, end: end, valid: valid)
        }
        let length = offline ? corpus.offlineBins : bucket(valid)
        guard let encoder, valid <= length, offline || (length % 16 == 0 && length <= corpus.maxBins)
        else {
            throw BenchError("Trial exceeds encoder capacity")
        }
        return try autoreleasepool {
            let spikes = try MLMultiArray(shape: [1, NSNumber(value: length), 512], dataType: .float16)
            let copied = end * 512 * 2
            _ = data.withUnsafeBytes { memcpy(spikes.dataPointer, $0.baseAddress!, copied) }
            memset(spikes.dataPointer.advanced(by: copied), 0, spikes.count * 2 - copied)
            let outputs = try predict(
                encoder, ["spikes": spikes, "valid_bins": try scalar(valid)])
            guard let kv = outputs.featureValue(for: "cross_kv")?.multiArrayValue else {
                throw BenchError("Missing cross-attention cache")
            }
            return (kv, offline ? length : valid)
        }
    }

    private var measureConfidence = false
    private var tokenLogProbs = [Double]()
    private var endedWithEOS = false

    private func lexicalConfidence(_ ids: [Int]) -> [Double] {
        let words = normalizedWords(tokenizer.text(ids))
        var sums = Array(repeating: 0.0, count: words.count)
        var counts = Array(repeating: 0, count: words.count)
        var previous = [String]()
        for (i, lp) in tokenLogProbs.prefix(ids.count).enumerated() {
            let now = normalizedWords(tokenizer.text(Array(ids[...i])))
            for w in prefixCount(previous, now)..<now.count where w < words.count {
                if now[w].contains(where: { $0.isLetter }) && tokenizer.text([ids[i]]).contains(where: { $0.isLetter }) {
                    sums[w] += lp
                    counts[w] += 1
                }
            }
            previous = now
        }
        return zip(sums, counts).map { $1 == 0 ? 0.0 : exp($0 / Double($1)) }
    }

    private func decode(_ kv: MLMultiArray, valid: Int, committed: [Int], final: Bool, offline: Bool)
        throws -> (
            [Int], [Double]
        )
    {
        let cfg = corpus.config
        endedWithEOS = false
        tokenLogProbs = Array(tokenLogProbs.prefix(committed.count))
        var tokens = committed
        var input = cfg.prefixTokens + committed
        var pos = 0
        guard let decoder, var cache = emptyCache else { throw BenchError("Decoder unavailable") }
        var timings = [Double]()
        let validBins = try scalar(valid + (offline ? 0 : cfg.prefixSinkBins ?? 0))
        let wait = !final && !offline
        let banned = cfg.suppressTokens.filter {
            (offline || $0 != cfg.eosId) && (!wait || $0 != cfg.waitId)
        }
        let begin = cfg.beginSuppressTokens.filter {
            (offline || $0 != cfg.eosId) && (!wait || $0 != cfg.waitId)
        }
        while tokens.count < corpus.maxTokens {
            try Task.checkCancellation()
            let started = clockMs()
            let next: Int? = try autoreleasepool {
                let out = try predict(
                    decoder,
                    [
                        "token": try scalar(input[pos]), "position": try scalar(pos),
                        "cache": cache, "cross_kv": kv, "valid_bins": validBins,
                    ])
                guard let nextCache = out.featureValue(for: "new_cache")?.multiArrayValue,
                    let scores = out.featureValue(for: "logits")?.multiArrayValue
                else { throw BenchError("Incomplete decoder outputs") }
                cache = nextCache
                pos += 1
                guard pos == input.count else { return nil }
                return scores.withUnsafeMutableBufferPointer(ofType: Float.self) { ptr, strides -> Int in
                    let stride = strides.last!
                    var logZ = 0.0
                    if measureConfidence {
                        let count = scores.shape.last!.intValue
                        var maximum: Float = 0
                        vDSP_maxv(ptr.baseAddress!, vDSP_Stride(stride), &maximum, vDSP_Length(count))
                        var sum = 0.0
                        for i in 0..<count { sum += exp(Double(ptr[i*stride] - maximum)) }
                        logZ = Double(maximum) + log(sum)
                    }
                    for id in banned { ptr[id * stride] = -.infinity }
                    if tokens.isEmpty { for id in begin { ptr[id * stride] = -.infinity } }
                    var best: Float = -.infinity
                    var index: vDSP_Length = 0
                    vDSP_maxvi(ptr.baseAddress!, vDSP_Stride(stride), &best, &index, vDSP_Length(cfg.eosId + 1))
                    let id = wait && ptr[cfg.waitId * stride] > best ? cfg.waitId : Int(index) / stride
                    if measureConfidence && id != cfg.eosId && id != cfg.waitId {
                        tokenLogProbs.append(Double(ptr[id*stride]) - logZ)
                    }
                    endedWithEOS = id == cfg.eosId
                    return id
                }
            }
            timings.append(clockMs() - started)
            guard let next else { continue }
            if next == cfg.eosId || next == cfg.waitId { break }
            input.append(next)
            tokens.append(next)
        }
        return (tokens, timings)
    }

    private func inferChunk(_ spikes: Data, end: Int, committed: [Int], final: Bool, offline: Bool)
        throws -> (tokens: [Int], stepTimesMs: [Double], encodeMs: Double, decodeMs: Double, encoderInputBins: Int)
    {
        try autoreleasepool {
            let start = clockMs()
            let previousOffset = stepOffset
            let (kv, valid) = try encode(spikes, end: end, final: final, offline: offline)
            let encoded = clockMs()
            let (tokens, steps) = try decode(kv, valid: valid, committed: committed, final: final, offline: offline)
            return (tokens, steps, encoded - start, clockMs() - encoded, offline ? corpus.offlineBins : (encoderMode == .incrementalO1 ? ((valid - previousOffset + 15) / 16 * 16) : bucket(valid)))
        }
    }

    private func bucket(_ valid: Int) -> Int {
        min(corpus.maxBins, (valid + corpus.bucketBins - 1) / corpus.bucketBins * corpus.bucketBins)
    }

    private func warm(
        _ trials: [Trial], offline: Bool, timings: inout [String: Double],
        runPeak: inout Double, minimumOnly: Bool = false
    ) throws {
        var sizes = Set<Int>()
        if offline {
            sizes.insert(corpus.offlineBins)
        } else if minimumOnly {
            sizes.insert(corpus.bucketBins)
        } else {
            for trial in trials {
                for start in stride(from: 0, to: trial.bins, by: corpus.chunkBins) {
                    let end = min(start + corpus.chunkBins, trial.bins)
                    sizes.insert(bucket(end + (end == trial.bins ? corpus.flushBins : 0)))
                }
            }
        }
        let zero = Data(count: max(corpus.maxBins, corpus.offlineBins) * 1024)
        let sorted = sizes.sorted()
        guard let first = sorted.first, let last = sorted.last else { return }
        let incremental = !offline && encoderMode == .incrementalO1
        for size in incremental ? [16] : Set([first, sorted[(sorted.count - 1) / 2], last]).sorted() {
            resetStep()
            if !minimumOnly, footprint().current > 1100 { break }
            try Task.checkCancellation()
            try autoreleasepool {
                let start = clockMs()
                let (kv, valid) = try encode(zero, end: size, final: offline, offline: offline)
                let encoded = clockMs()
                _ = try decode(kv, valid: valid, committed: [], final: offline, offline: offline)
                timings[offline ? "OfflineEncoder" : (incremental ? "CausalEncoderStep" : "CausalEncoder"), default: 0] += encoded - start
                timings["WhisperDecoderStep", default: 0] += clockMs() - encoded
                runPeak = max(runPeak, footprint().current)
            }
        }
    }

    typealias Progress = @MainActor @Sendable (ReplayUpdate) async -> Bool
    typealias Saved = @MainActor @Sendable (BenchmarkReport) -> Void

    func run(
        replay: Bool, selected: Policy, trialID: Int, pacing: Pacing, destination: URL,
        saved: @escaping Saved, update: @escaping Progress
    ) async throws -> BenchmarkReport {
        let trials = replay ? corpus.trials.filter { $0.trialId == trialID } : corpus.trials
        guard !trials.isEmpty else { throw BenchError("Trial unavailable") }
        let policies = replay ? [selected] : Policy.allCases
        let created = Date()
        let monitor = await RunMonitor()
        let initial = await Conditions()
        let attached = debuggerAttached()
        var runPeak = footprint().current
        var livePeak: Double?
        var liveProcessPeak: Double?
        var modelReloadCount = 0
        var results = [TrialResult]()
        var warmup = [String: Double]()
        var plans = [String: PlanEstimate]()
        let config = MLModelConfiguration()
        config.computeUnits = compute.units
        func modelURL(_ name: String) throws -> URL {
            guard let url = resourceBundle.url(forResource: name, withExtension: "mlmodelc") else {
                throw BenchError("Missing " + name)
            }
            return url
        }
        func persist(completed: Bool) async throws -> BenchmarkReport {
            let end = await Conditions()
            await monitor.sampleThermal()
            let memory = footprint()
            runPeak = max(runPeak, memory.current)
            if let last = results.last, last.mode != .offline, liveProcessPeak == nil {
                livePeak = runPeak
            }
            let report = BenchmarkReport(
                completed: completed, created: created, savedAt: .now, deviceModel: deviceModel(),
                osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
                debuggerAttached: attached, computeUnitsAllowed: compute, pacingMode: pacing,
                thermalStateStart: thermalName(initial.thermal), thermalStateEnd: thermalName(end.thermal),
                thermalStateMax: thermalName(await monitor.maxThermal),
                lowPowerModeStart: initial.lowPower, lowPowerModeEnd: end.lowPower,
                batteryLevelStart: initial.batteryLevel, batteryLevelEnd: end.batteryLevel,
                batteryStateStart: initial.batteryState, batteryStateEnd: end.batteryState,
                checkpointSha256: corpus.checkpointSha256, modelPackageSha256: corpus.modelPackageSha256,
                runPeakPhysFootprintMb: runPeak,
                processPeakPhysFootprintMb: memory.peak,
                livePhasePeakPhysFootprintMb: livePeak, livePhaseProcessPeakPhysFootprintMb: liveProcessPeak,
                modelReloadCount: modelReloadCount, modelWarmupMs: warmup,
                computePlanEstimate: plans.isEmpty ? nil : plans,
                summary: policies.filter { p in results.contains { $0.mode == p } }.map {
                    Summary($0, results)
                },
                trials: results)
            try report.save(to: destination)
            await saved(report)
            return report
        }
        defer { encoder = nil; decoder = nil }
        if #available(iOS 17.4, macOS 14.4, *) {
            plans["WhisperDecoderStep"] = try? await PlanEstimate.read(
                modelURL("WhisperDecoderStep"), configuration: config)
        }
        for offline in [false, true] {
            let modes = policies.filter { ($0 == .offline) == offline }
            guard !modes.isEmpty else { continue }
            try Task.checkCancellation()
            let name = offline ? "OfflineEncoder" : (encoderMode == .incrementalO1 ? "CausalEncoderStep" : "CausalEncoder")
            let url = try modelURL(name)
            if #available(iOS 17.4, macOS 14.4, *) {
                plans[name] = try? await PlanEstimate.read(url, configuration: config)
            }
            let recycleDecoder = !results.isEmpty && footprint().current > 900
            if recycleDecoder {
                modelReloadCount += 1
                decoder = nil
                try await Task.sleep(for: .milliseconds(50))
            }
            encoder = try loadModel(name)
            try loadDecoder()
            try warm(trials, offline: offline, timings: &warmup, runPeak: &runPeak, minimumOnly: recycleDecoder)
            for (order, trial) in trials.enumerated() {
                if order > 0, footprint().current > 900 {
                    modelReloadCount += 1
                    encoder = nil
                    decoder = nil
                    try await Task.sleep(for: .milliseconds(50))
                    encoder = try loadModel(name)
                    try loadDecoder()
                    try warm(trials, offline: offline, timings: &warmup, runPeak: &runPeak, minimumOnly: true)
                }
                guard let file = resourceBundle.url(forResource: trial.spikesFile, withExtension: nil)
                else {
                    throw BenchError("Missing spikes")
                }
                let spikes = try Data(contentsOf: file, options: .mappedIfSafe)
                guard spikes.count == trial.bins * 1024 else {
                    throw BenchError("Invalid spike byte count")
                }
                for mode in modes {
                    let result = try await runTrial(
                        trial, spikes, mode: mode, pacing: pacing,
                        title: "\(mode.title) · trial \(trial.trialId) · \(order + 1)/\(trials.count)",
                        monitor: monitor, runPeak: &runPeak, update: update)
                    results.append(result)
                    _ = try await persist(completed: false)
                }
            }
            if !offline {
                let memory = footprint()
                runPeak = max(runPeak, memory.current)
                livePeak = runPeak
                liveProcessPeak = memory.peak
            }
            encoder = nil
        }
        return try await persist(completed: true)
    }

    // Called only on the demo's private engine, with successive plays serialized by the UI.
    // The formal suite keeps its own model lifetime, warmup, and report writer.
    func playDemo(trialID: Int, mode: Policy, autoReset: Bool = false, update: Progress) async throws -> TrialResult {
        try Task.checkCancellation()
        guard let trial = corpus.trials.first(where: { $0.trialId == trialID }),
            let file = resourceBundle.url(forResource: trial.spikesFile, withExtension: nil)
        else { throw BenchError("Trial unavailable") }
        let spikes = try Data(contentsOf: file, options: .mappedIfSafe)
        guard spikes.count == trial.bins * 1024 else { throw BenchError("Invalid spike byte count") }
        let name = mode == .offline ? "OfflineEncoder" : (encoderMode == .incrementalO1 ? "CausalEncoderStep" : "CausalEncoder")
        if footprint().current > 900 {
            demoEncoder = nil
            encoder = nil
            decoder = nil
        }
        if demoEncoder?.name != name {
            encoder = nil
            demoEncoder = nil
            demoEncoder = (name, try loadModel(name))
        }
        try loadDecoder()
        try Task.checkCancellation()
        encoder = demoEncoder?.model
        let monitor = await RunMonitor()
        var runPeak = footprint().current
        return try await runTrial(
            trial, spikes, mode: mode, pacing: .live, title: mode.title,
            monitor: monitor, runPeak: &runPeak, demo: true, autoReset: autoReset, update: update)
    }

    private func runTrial(
        _ trial: Trial, _ spikes: Data, mode: Policy, pacing: Pacing, title: String,
        monitor: RunMonitor, runPeak: inout Double, demo: Bool = false, autoReset: Bool = false, update: Progress
    ) async throws -> TrialResult {
        let offline = mode == .offline
        resetStep()
        measureConfidence = demo
        defer { resetStep(); measureConfidence = false }
        var turnStart = 0
        var turnData = spikes
        var stableCount = 0
        var previousWords = [String]()
        let duration = trial.bins * corpus.binMs
        let edges =
            offline
            ? [trial.bins]
            : stride(from: 0, to: trial.bins, by: corpus.chunkBins).map {
                min($0 + corpus.chunkBins, trial.bins)
            }
        guard let reference = trial.referenceTokens[mode.rawValue], reference.count == edges.count,
            let texts = trial.referenceChunkText[mode.rawValue], texts.count == edges.count
        else {
            throw BenchError("Reference and neural arrival counts differ")
        }
        var committed = [Int]()
        var history = [[Int]]()
        var chunks = [Chunk]()
        var timeline = WordTimeline(ref: normalizedWords(trial.ref), intervals: trial.wordIntervalsMs)
        await monitor.beginTrial()
        if !demo {
            _ = await update(
                ReplayUpdate(title: title, text: "", start: .now, durationMs: duration, lagMs: nil))
        }
        let start = clockMs()
        let startDate = Date()
        if demo {
            _ = await update(
                ReplayUpdate(title: title, text: "", start: startDate, durationMs: duration, lagMs: nil))
        }
        for (i, end) in edges.enumerated() {
            try Task.checkCancellation()
            let arrival = end * corpus.binMs
            let final = end == trial.bins
            let remaining = Double(arrival) - (clockMs() - start)
            let sleep = pacing == .live && remaining > 0
            if sleep { try await Task.sleep(for: .milliseconds(remaining), tolerance: .zero) }
            let t = clockMs()
            let (ids, steps, encodeMs, decodeMs, inputBins) = try inferChunk(
                turnData, end: end-turnStart, committed: committed, final: final, offline: offline)
            let display = tokenizer.text(ids)
            if mode == .la3 && !final {
                history.append(ids)
                if history.count > 3 { history.removeFirst() }
                committed = Array(ids.prefix(max(committed.count, tokenizer.commitLength(ids, history))))
            }
            let total = clockMs() - t
            let words = normalizedWords(display)
            stableCount = endedWithEOS && !words.isEmpty && words == previousWords ? stableCount+1 : 0
            previousWords = words
            let turnEnded = autoReset && !offline && !final && stableCount >= 5
            let confidence = demo ? lexicalConfidence(ids) : []
            let completion = Double(arrival) + total
            let backlog = max(Double(arrival), chunks.last?.backlogCompletionMs ?? 0) + total
            let latest = timeline.append(text: display, arrival: arrival, final: final)
            let lag = latest.flatMap { trial.wordIntervalsMs?[$0][1] }.map {
                (pacing == .live ? clockMs() - start : backlog) - Double($0)
            }
            var publishMs: Double?
            if pacing == .live,
                await update(
                    ReplayUpdate(
                        title: title, text: display, start: startDate, durationMs: duration, lagMs: lag,
                        wordConfidence: confidence, turnEnded: turnEnded,
                        committedText: demo && mode == .la3 && !final ? tokenizer.text(committed) : nil,
                        chunkMs: total, elapsedBeforeChunkMs: t - start))
            {
                publishMs = clockMs() - start
            }
            if turnEnded {
                turnStart = end
                turnData = spikes.subdata(in: (end*1024)..<spikes.count)
                resetStep()
                committed.removeAll()
                history.removeAll()
                stableCount = 0
                previousWords.removeAll()
            }
            chunks.append(
                Chunk(
                    arrivalMs: arrival, encoderInputBins: inputBins,
                    encodeMs: encodeMs, decodeMs: decodeMs, totalChunkMs: total,
                    completionMs: completion,
                    backlogCompletionMs: backlog,
                    sleepJitterMs: sleep ? abs(t - start - Double(arrival)) : nil,
                    publishMs: publishMs,
                    overrunMs: max(0, total - Double(corpus.chunkBins * corpus.binMs)), stepTimesMs: steps,
                    tokens: ids, text: display, exactTokens: ids == reference[i],
                    exactText: display == texts[i]))
            runPeak = max(runPeak, footprint().current)
        }
        let inactive = await monitor.inactive
        return TrialResult(
            trial: trial, policy: mode, chunks: chunks, timeline: timeline, binMs: corpus.binMs,
            backgrounded: pacing == .live && inactive, endPhysFootprintMb: footprint().current,
            encoderMode: offline ? nil : encoderMode.rawValue)
    }
}
