import SwiftUI
import UIKit

struct DemoMessage: Identifiable, Equatable {
    let id: UUID
    let text: String
    let committed: String
    let caption: String
    let measurement: String
    var confidence = [Double]()
    let detail: String
}

@MainActor
final class DemoPlayback: ObservableObject {
    enum Phase {
        case ready, loading, listening, done
        var label: String {
            switch self {
            case .ready: "Ready"
            case .loading: "Loading…"
            case .listening: "Listening"
            case .done: "Done"
            }
        }
    }

    let trials: [Trial]
    @Published var encoderMode = EncoderMode.prefixReencode
    @Published var autoReset = false
    @Published var selected = 303
    @Published var policy: Policy = .la3
    @Published private(set) var phase = Phase.ready
    @Published private(set) var history = [DemoMessage]()
    @Published private(set) var current: DemoMessage?
    @Published private(set) var clock: ReplayUpdate?
    @Published private(set) var bands = [CGImage]()
    @Published private(set) var frozenSeconds: Double = 0
    @Published var error: String?

    private let rasters = TrialRasters()
    private var engine: (compute: Compute, mode: EncoderMode, model: CausalStreamingEngine)?
    private var job: Task<Void, Never>?
    private var playID: UUID?
    var isPlaying: Bool { phase == .loading || phase == .listening }

    init() {
        do {
            let decoder = JSONDecoder()
            decoder.keyDecodingStrategy = .convertFromSnakeCase
            guard let url = Bundle.main.url(forResource: "iphone_benchmark_bundle", withExtension: "json")
            else { throw BenchError("Missing historical validation trials") }
            let corpus = try decoder.decode(Corpus.self, from: Data(contentsOf: url))
            let showcases = [303, 430, 33, 537]
            trials = showcases.compactMap { id in corpus.trials.first { $0.trialId == id } }
                + corpus.trials.filter { !showcases.contains($0.trialId) }
        } catch {
            trials = []
            self.error = error.localizedDescription
        }
    }

    func loadPreview() async {
        guard let trial = trials.first(where: { $0.trialId == selected }), bands.isEmpty else { return }
        do {
            let preview = try await rasters.bands(for: trial)
            if !Task.isCancelled && selected == trial.trialId { bands = preview }
        } catch {
            if !Task.isCancelled && selected == trial.trialId { self.error = error.localizedDescription }
        }
    }

    func play(_ id: Int, compute: Compute) {
        guard let trial = trials.first(where: { $0.trialId == id }) else { return }
        stop()
        let previous = job
        let token = UUID()
        playID = token
        if selected != id { bands = [] }
        selected = id
        let mode = policy
        error = nil
        clock = nil
        frozenSeconds = 0
        phase = .loading
        job = Task {
            // An in-flight Core ML prediction or model load must finish before the next trial.
            await previous?.value
            guard !Task.isCancelled else { return }
            UIApplication.shared.isIdleTimerDisabled = true
            defer { UIApplication.shared.isIdleTimerDisabled = false }
            do {
                let images = try await rasters.bands(for: trial)
                try Task.checkCancellation()
                bands = images
                let selection = encoderMode
                if engine?.compute != compute || engine?.mode != selection { engine = nil }
                if engine == nil {
                    let model = try await Task.detached(priority: .userInitiated) {
                        try CausalStreamingEngine(compute, encoderMode: selection)
                    }.value
                    engine = (compute, selection, model)
                }
                try Task.checkCancellation()
                guard let engine else { return }
                var bubbleID = UUID()
                let result = try await engine.model.playDemo(trialID: id, mode: mode, autoReset: autoReset) { [self] update in
                    guard playID == token, !Task.isCancelled else { return false }
                    clock = update
                    phase = .listening
                    let text = update.text.trimmingCharacters(in: .whitespacesAndNewlines)
                    if text.isEmpty || text == "<|nocaptions|>" {
                        current = nil
                    } else if let chunk = update.chunkMs {
                        let prefix = update.committedText?.trimmingCharacters(in: .whitespacesAndNewlines)
                        current = DemoMessage(
                            id: bubbleID, text: text,
                            committed: prefix.map { text.hasPrefix($0) ? $0 : "" } ?? text,
                            caption: mode == .offline ? "offline · " : "live · ",
                            measurement: Self.ms(chunk), confidence: update.wordConfidence, detail: mode == .offline ? "" : "/chunk")
                    }
                    if update.turnEnded, let completed = current {
                        history.append(completed)
                        current = nil
                        bubbleID = UUID()
                    }
                    return false
                }
                try Task.checkCancellation()
                if let current, let last = result.chunks.last {
                    let finished: DemoMessage
                    if mode == .offline, let waited = clock?.elapsedBeforeChunkMs {
                        finished = DemoMessage(
                            id: bubbleID, text: current.text, committed: current.text,
                            caption: String(format: "offline · waited %.1f s ", waited / 1_000),
                            measurement: "(+" + Self.ms(last.totalChunkMs) + ")", confidence: current.confidence, detail: "")
                    } else {
                        let median = Percentiles(result.chunks.map(\.totalChunkMs)).p50!
                        let lag = Percentiles(result.words.compactMap(\.stabilizedCorrectLatencyMs)).p50
                            .map { " · " + Self.ms($0) + " lag" } ?? ""
                        finished = DemoMessage(
                            id: bubbleID, text: current.text, committed: current.text,
                            caption: "decoded live · ", measurement: Self.ms(median), confidence: current.confidence, detail: "/chunk" + lag)
                    }
                    history.append(finished)
                }
                current = nil
                frozenSeconds = Double(result.durationMs) / 1_000
                phase = .done
                UIApplication.shared.isIdleTimerDisabled = false
                try await Task.sleep(for: .seconds(1.3))
                phase = .ready
            } catch is CancellationError {
                // stop() already removed the interrupted draft and froze its playhead.
            } catch {
                if playID == token {
                    stop()
                    self.error = error.localizedDescription
                }
            }
        }
    }

    func stop() {
        job?.cancel()
        playID = nil
        if phase == .listening, let clock {
            frozenSeconds = min(Double(clock.durationMs) / 1_000, max(0, Date().timeIntervalSince(clock.start)))
        }
        current = nil
        phase = .ready
    }

    func clear() {
        stop()
        history = []
    }

    func prepareBenchmark() async {
        stop()
        await job?.value
        job = nil
        engine = nil
    }

    private static func ms(_ value: Double) -> String { String(format: "%.0f ms", value) }
}

struct StudioConfiguration: Equatable {
    var directory: URL?
    var useFixedGate = true
    var extendedHold = true

    static func installed(index: String, in documents: URL = .documentsDirectory,
                          resources: URL? = Bundle.main.resourceURL) -> Self {
        let candidates = [documents.appendingPathComponent("CausalV2d"), resources,
                          documents.appendingPathComponent("V2dHostReplay")]
        let found = candidates.compactMap { $0 }.first { url in
            func exists(_ path: String) -> Bool {
                FileManager.default.fileExists(atPath: url.appendingPathComponent(path).path)
            }
            guard let m = try? v2dJSON(V2dManifest.self, url.appendingPathComponent("bundle_manifest.json")),
                !m.isArchitectureStub, m.inChannels == 512, m.valIndexSha256 == index, (try? m.validate()) != nil,
                ["tokenizer_meta.json", "day_affines.bin", "sink_states.npz"].allSatisfy(exists),
                (m.pureMetal && exists("metal_weights.bin"))
                    || ["CausalV2dEncoder", "WhisperV2dDecoder"].allSatisfy({ exists($0 + ".mlmodelc") || exists($0 + ".mlpackage") })
            else { return false }
            return true
        }
        return Self(directory: found)
    }
}

/// The worker cannot see the timeline or even the current cue. Keep Core ML
/// compilation, state and synchronous inference off the main actor.
private actor StudioInference {
    private var decoder: ConversationDecoder?
    private var selected: StudioConfiguration?
    private var scoped: URL?

    deinit { scoped?.stopAccessingSecurityScopedResource() }

    func unload() {
        decoder = nil
        selected = nil
        scoped?.stopAccessingSecurityScopedResource()
        scoped = nil
    }

    func prepare(_ configuration: StudioConfiguration, index: String) throws -> (String, Double) {
        guard let url = configuration.directory else {
            throw BenchError("Select the trained CausalV2d model folder to decode this session.")
        }
        if configuration != selected {
            unload()
            if url.startAccessingSecurityScopedResource() { scoped = url }
            do {
                decoder = try ConversationDecoder(directory: url, valIndexSha256: index,
                    fixedThreshold: configuration.useFixedGate, extendedHold: configuration.extendedHold)
                selected = configuration
            } catch {
                unload()
                throw error
            }
        }
        guard let decoder else { throw BenchError("Could not open the live decoder") }
        decoder.rewind()
        return (decoder.modelName, decoder.threshold)
    }

    func consume(_ data: Data, day: Int) throws -> (ConversationPrediction, Double) {
        guard let decoder else { throw BenchError("No active decoder") }
        let start = clockMs()
        let prediction = try autoreleasepool { try decoder.consume(data, day: day) }
        return (prediction, clockMs() - start)
    }
}

@MainActor
final class StudioPlayback: ObservableObject {
    enum Phase { case editing, loading, playing, paused, finished }

    @Published var configuration: StudioConfiguration
    @Published var speed = 1.0
    @Published var error: String?
    @Published private(set) var phase = Phase.editing
    @Published private(set) var transcript = ConversationTranscript()
    @Published private(set) var prediction: ConversationPrediction?
    @Published private(set) var position = 0
    @Published private(set) var raster = LiveRaster()
    @Published private(set) var latency: Double?
    @Published private(set) var modelName = ""
    @Published private(set) var threshold = 0.35
    @Published private(set) var current: ConversationBlock?
    @Published private(set) var consumedInBlock = 0
    @Published private(set) var overBudget = 0
    @Published private(set) var chunks = 0
    private(set) var timings = [Double]()
    private let worker = StudioInference()
    private var job: Task<Void, Never>?
    private var token: UUID?
    private var cursor: ConversationFrameStream?
    private var predicting = false
    private var pauseRequested = false
    private var arrivalStart: ContinuousClock.Instant?
    private var arriving = 0, heldFrames = 0
    private var frameRate = 50.0

    init(index: String) {
        configuration = StudioConfiguration.installed(index: index)
    }

    // Only the clock advances between arrivals. Display never trails the
    // most recently decoded frame or moves past the pending 16-bin quantum.
    func playhead() -> Double {
        let start = Double(position + heldFrames)
        guard phase == .playing, let arrivalStart else { return start }
        let d = arrivalStart.duration(to: .now).components
        let elapsed = Double(d.seconds) + Double(d.attoseconds) / 1e18
        return start + min(Double(arriving), max(0, floor(elapsed * frameRate)))
    }

    func start(_ timeline: ConversationTimelineModel, step: Bool = false) {
        guard !timeline.blocks.isEmpty, phase != .playing && phase != .loading else { return }
        let resume = phase == .paused
        if !resume {
            reset()
            cursor = ConversationFrameStream(timeline)
        }
        let playID = UUID()
        let prior = job
        let settings = configuration
        let duration = timeline.bins
        token = playID
        pauseRequested = false
        error = nil
        phase = resume ? .playing : .loading
        job = Task {
            await prior?.value
            guard !Task.isCancelled, token == playID else { return }
            let wasDisabled = UIApplication.shared.isIdleTimerDisabled
            UIApplication.shared.isIdleTimerDisabled = true
            defer { UIApplication.shared.isIdleTimerDisabled = wasDisabled }
            do {
                if !resume {
                    let model = try await worker.prepare(settings, index: timeline.library.valIndexSha256)
                    try Task.checkCancellation()
                    modelName = model.0
                    threshold = model.1
                    if pauseRequested { phase = .paused; return }
                    phase = .playing
                }
                let clock = ContinuousClock()
                var due = clock.now
                while position < duration {
                    let frames = min(16, duration - position)
                    if !step {
                        // Monotonic arrival grid. Never sleep an extra interval for
                        // time already spent predicting, or pre-read the next chunk.
                        arrivalStart = due
                        arriving = frames - heldFrames
                        frameRate = 50 * speed
                        due = due.advanced(by: .milliseconds(Double(arriving * 20) / speed))
                        try await clock.sleep(until: due, tolerance: .zero)
                    }
                    try Task.checkCancellation()
                    guard let packet = try cursor?.next() else { throw BenchError("Recording ended early") }
                    predicting = true
                    let (result, ms) = try await worker.consume(packet.samples, day: packet.arrival.clip.day)
                    try Task.checkCancellation()
                    predicting = false
                    latency = ms
                    chunks += 1
                    timings.append(ms)
                    if ms > 320 { overBudget += 1 }
                    current = packet.arrival
                    consumedInBlock = packet.slices.last?.local.upperBound ?? 0
                    prediction = result
                    transcript.observe(packet, result, computeMs: ms)
                    raster.append(packet.samples, interval: step ? 0 : Double(packet.count) * 0.02 / speed)
                    position = packet.endBin
                    heldFrames = 0
                    arrivalStart = nil
                    if position == duration { phase = .finished; break }
                    if pauseRequested || step { phase = .paused; break }
                }
            } catch is CancellationError {
                // Cancelled before consuming, or deliberately discarded on reset.
            } catch {
                if token == playID {
                    reset()
                    self.error = error.localizedDescription
                    await worker.unload()
                }
            }
        }
    }

    func pause() {
        guard phase == .playing || phase == .loading else { return }
        if predicting || phase == .loading {
            // Once an append starts the model owns that transition. Publish it
            // exactly once, then suspend. Never rewind or silently drop samples.
            pauseRequested = true
        } else {
            // Freeze the within-chunk clock too. Resume waits only for the
            // remaining frames, then appends the original, complete quantum.
            heldFrames = Int(playhead()) - position
            arrivalStart = nil
            job?.cancel()
            phase = .paused
        }
    }

    func reset() {
        job?.cancel()
        token = nil
        arrivalStart = nil
        heldFrames = 0
        predicting = false
        cursor = nil
        phase = .editing
        transcript = ConversationTranscript()
        position = 0
        consumedInBlock = 0
        prediction = nil
        modelName = ""
        current = nil
        raster = LiveRaster()
        latency = nil
        chunks = 0
        overBudget = 0
        timings.removeAll()
    }

    func close() async {
        reset()
        await job?.value
        await worker.unload()
    }
}
