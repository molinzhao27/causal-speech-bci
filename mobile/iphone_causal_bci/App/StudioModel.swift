import Foundation

/// Everything the editor can display before loading the model. No model
/// compilation or bulk weight reads run on the main actor.
struct StudioModel: Equatable {
    let directory: URL
    let checkpoint: String
    let name: String
    let lookaheadMs: Int
    let pureMetal: Bool
    let usesMetal: Bool

    // Training-only T15 calibrations. Match the full digest, never a folder
    // name, a shortened hash, or just the size of the Whisper backbone.
    private static let calibrations: [String: (name: String, threshold: Double)] = [
        "6f2126fcc51a9522b9393a40cb71d2f60a2855d5dc4b1a571c55df3db0562c8b": ("v2g", 0.0006946921348571778),
        "de1ec049977a1040403bc26a1a8bda082ed725f8d427dba1d3470174fa6bf49b": ("soup3", 0.0013289451599121096),
    ]
    var calibratedThreshold: Double? { Self.calibrations[checkpoint]?.threshold }
    var calibratedLabel: String? { calibratedThreshold.map { String(format: "%.3g", $0) } }
    var isEmbedded: Bool { directory.standardizedFileURL == Bundle.main.resourceURL?.standardizedFileURL }
    var source: String {
        let label = isEmbedded ? "Embedded Model" : "Selected Model"
        return Self.calibrations[checkpoint].map { "\(label) (\($0.name))" } ?? label
    }

    init(directory: URL, manifest m: V2dManifest) {
        self.directory = directory
        checkpoint = m.checkpointSha256
        pureMetal = m.pureMetal
        usesMetal = m.metal != nil
        lookaheadMs = (m.metal?.lookaheadBins ?? m.lookaheadBins ?? 0) * 20
        let size = [1024: "Medium", 768: "Small", 512: "Base"][m.dModel] ?? "\(m.dModel)d"
        var format = m.quant.uppercased()
        #if SIRLOIN_METAL
        if let metal = m.metal {
            let cache = metal.kvCache ?? "fp16"
            let mode = ["q8_0": "Q8", "q11_0": "Q11", "fp16": "FP16"][cache] ?? cache
            format += "/\(mode) " + (m.pureMetal ? "Metal" : "Hybrid")
        } else {
            format += " Core ML"
        }
        #else
        format += " Core ML"
        #endif
        name = "\(size) · \(format) · \(checkpoint.prefix(8))"
    }

    static func candidates(in documents: URL = .documentsDirectory, resources: URL? = Bundle.main.resourceURL) -> [URL] {
        [resources, documents.appendingPathComponent("CausalV2d", isDirectory: true),
         documents.appendingPathComponent("V2dHostReplay", isDirectory: true)].compactMap { $0 }
    }

    /// Shared by automatic discovery, the folder picker, Studio and validation.
    /// The runtime additionally hashes the sidecars and mapped weight pages.
    static func manifest(at directory: URL, index: String, conversation: Bool = true) throws -> V2dManifest {
        let m = try v2dJSON(V2dManifest.self, directory.appendingPathComponent("bundle_manifest.json"))
        try m.validate()
        guard !m.isArchitectureStub, m.valIndexSha256 == index,
              !conversation || (m.inChannels == 512 && m.neuralCapacity >= 160 && !m.dayAffines.dayIds.contains(-1))
        else { throw BenchError("Choose a trained export that matches these validation recordings.") }

        func checkFile(_ filename: String, bytes: Int? = nil) throws {
            let url = directory.appendingPathComponent(filename)
            let attributes = try url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            guard attributes.isRegularFile == true, let count = attributes.fileSize, count > 0,
                  bytes == nil || count == bytes else { throw BenchError("Missing or incomplete \(filename)") }
        }
        #if SIRLOIN_METAL
        if let metal = m.metal { try checkFile("metal_weights.bin", bytes: metal.weightBytes) }
        #else
        guard m.metal == nil, !m.pureMetal else { throw BenchError("This pack requires the Metal build.") }
        #endif
        try checkFile("tokenizer_meta.json")
        try checkFile("sink_states.npz")
        let affineBytes = m.dayAffines.dtype == "<f4" ? 4 : 2
        try checkFile("day_affines.bin", bytes: m.dayAffines.dayIds.count * 129 * m.inChannels * affineBytes)
        for package in Set(m.functions.values.map(\.package)) {
            let url = directory.appendingPathComponent(package)
            let compiled = url.deletingPathExtension().appendingPathExtension("mlmodelc")
            guard [url, compiled].contains(where: {
                (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
            }) else { throw BenchError("Missing \(package) or its compiled model") }
        }
        return m
    }

    static func inspect(_ directory: URL, index: String) throws -> Self {
        let scoped = directory.startAccessingSecurityScopedResource()
        defer { if scoped { directory.stopAccessingSecurityScopedResource() } }
        return try Self(directory: directory, manifest: manifest(at: directory, index: index))
    }
}

struct StudioConfiguration: Equatable {
    var model: StudioModel?
    var useFixedGate = true
    var extendedHold = true
    var beam = 1
    var useTurnRescore = false
    var turnPack: Qwen35Pack?

    var activeTurnPack: Qwen35Pack? { useTurnRescore && model?.pureMetal == true ? turnPack : nil }

    var directory: URL? { model?.directory }
    var threshold: Double { useFixedGate ? 0.35 : (model?.calibratedThreshold ?? 0.35) }
    func meterPosition(_ value: Double) -> Double {
        let p = min(1, max(0, value))
        return threshold < 0.01 ? (log10(max(1e-6, p)) + 6) / 6 : p
    }
    var modeLabel: String {
        let search = beam == 3 ? "Beam-3" : "Greedy"
        if !useFixedGate, let value = model?.calibratedLabel { return "\(search) · Calibrated \(value)" }
        return "\(search) · Fixed 0.35"
    }

    static func installed(index: String, in documents: URL = .documentsDirectory,
                          resources: URL? = Bundle.main.resourceURL) -> Self {
        for url in StudioModel.candidates(in: documents, resources: resources) {
            if let model = try? StudioModel.inspect(url, index: index) {
                return Self(model: model, turnPack: Qwen35Pack.installed(in: documents, resources: resources))
            }
        }
        return Self(turnPack: Qwen35Pack.installed(in: documents, resources: resources))
    }
}

/// Validate the corpus as well as the pack before advertising a benchmark.
struct V2dBenchmarkPack {
    let model: StudioModel
    let corpus: URL
    let trialCount: Int

    static func inspect(_ directory: URL, sample: URL) throws -> Self {
        let scoped = directory.startAccessingSecurityScopedResource()
        defer { if scoped { directory.stopAccessingSecurityScopedResource() } }
        let adjacent = directory.appendingPathComponent("iphone_benchmark_bundle.json")
        let url = FileManager.default.fileExists(atPath: adjacent.path) ? adjacent : sample
        let corpus = try v2dJSON(V2dCorpus.self, url)
        let manifest = try StudioModel.manifest(at: directory, index: corpus.valIndexSha256, conversation: false)
        try corpus.validate(for: manifest)
        let stride = manifest.inChannels * (corpus.dtype == .fp32 ? 4 : 2)
        let folder = url.deletingLastPathComponent()
        for trial in corpus.trials {
            let path = folder.appendingPathComponent(trial.spikesFile)
            let file = try path.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            guard file.isRegularFile == true, let bytes = file.fileSize,
                  bytes.isMultiple(of: stride), bytes / stride == trial.bins
            else { throw BenchError("Incomplete validation trial \(trial.trialId)") }
        }
        return Self(model: StudioModel(directory: directory, manifest: manifest), corpus: url,
                    trialCount: corpus.trials.count)
    }

    static func installed(in documents: URL = .documentsDirectory, resources: URL? = Bundle.main.resourceURL) -> Self? {
        guard let sample = resources?.appendingPathComponent("iphone_benchmark_bundle.json") else { return nil }
        for url in StudioModel.candidates(in: documents, resources: resources) {
            if let pack = try? inspect(url, sample: sample) { return pack }
        }
        return nil
    }
}
