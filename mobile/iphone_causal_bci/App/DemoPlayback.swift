import SwiftUI
#if os(iOS)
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

#endif

/// The worker only receives observed neural bytes, the recording day and
/// decoder settings. Model compilation and inference stay off the main actor.
actor StudioInference {
    private(set) var decoder: ConversationDecoder?
    private var scoped: URL?

    deinit { scoped?.stopAccessingSecurityScopedResource() }

    func unload() {
        decoder = nil
        scoped?.stopAccessingSecurityScopedResource()
        scoped = nil
    }

    func invalidate() { decoder?.rewind() }

    func prepare(_ settings: StudioConfiguration, index: String, prewarming: Bool = false,
                 after quiet: ConversationDecoder.QuietContext? = nil) throws {
        try Task.checkCancellation()
        guard let model = settings.model else {
            throw BenchError("Select the trained CausalV2d model folder to decode this session.")
        }
        let url = model.directory
        if decoder?.model.directory != url {
            unload()
            if url.startAccessingSecurityScopedResource() { scoped = url }
            do {
                decoder = try ConversationDecoder(directory: url, valIndexSha256: index,
                    fixedThreshold: settings.useFixedGate, extendedHold: settings.extendedHold, beam: settings.beam)
            } catch {
                unload()
                throw error
            }
        } else if prewarming {
            // Never rewind an already prepared or playing take on foregrounding.
            return
        }
        guard let decoder, decoder.model == model else {
            unload()
            throw BenchError("The selected model changed. Choose the folder again.")
        }
        decoder.updateGate(fixedThreshold: settings.useFixedGate, extendedHold: settings.extendedHold)
        try decoder.selectBeam(settings.beam)
        decoder.rewind(after: quiet)
        if prewarming {
            try Task.checkCancellation()
            try autoreleasepool { try decoder.warmUp() }
        }
    }

    func consume(_ data: Data, day: Int, dayStart: Int) throws
        -> (ConversationPrediction, Double, ConversationDecoder.QuietContext?) {
        guard let decoder else { throw BenchError("No active decoder") }
        let start = clockMs()
        let prediction = try autoreleasepool { try decoder.consume(data, day: day, dayStart: dayStart) }
        return (prediction, clockMs() - start, prediction.endpoint == .quiet ? decoder.quietContext : nil)
    }
}

@MainActor
final class StudioPlayback: ObservableObject {
    enum Phase { case editing, loading, playing, paused, finished }

    @Published private(set) var configuration: StudioConfiguration
    @Published var speed = 1.0
    @Published var error: String?
    private(set) var modelError = false
    @Published private(set) var phase = Phase.editing
    @Published private(set) var transcript = ConversationTranscript()
    @Published private(set) var prediction: ConversationPrediction?
    @Published private(set) var position = 0
    @Published private(set) var raster = LiveRaster()
    @Published private(set) var latency: Double?
    @Published private(set) var lastBudgetMs = 320.0
    @Published private(set) var needsRecovery = false
    var modelName: String { configuration.model?.name ?? "Choose a trained model" }
    var threshold: Double { configuration.threshold }
    var lookahead: String { configuration.model.map { "\($0.lookaheadMs) ms" } ?? "—" }
    var warmingLabel: String {
        if needsRecovery { return "Restoring observed frames…" }
        return configuration.model?.pureMetal == true ? "Warming Metal 3 decoder…" : "Preparing Core ML…"
    }
    let embedded: StudioModel?
    private let index: String
    @Published private(set) var current: ConversationBlock?
    @Published private(set) var consumedInBlock = 0
    @Published private(set) var overBudget = 0
    @Published private(set) var chunks = 0
    private(set) var timings = [Double]()
    let worker = StudioInference()
    private(set) var job: Task<Void, Never>?
    private var token: UUID?
    private var cursor: ConversationFrameStream?
    private var lastRelease: ConversationFrameStream?
    private var lastQuiet: ConversationDecoder.QuietContext?
    private var predicting = false
    private var pauseRequested = false
    private var arrivalStart: ContinuousClock.Instant?
    private var arriving = 0, heldFrames = 0
    private var frameRate = 50.0

    init(index: String) {
        self.index = index
        let settings = StudioConfiguration.installed(index: index)
        configuration = settings
        embedded = settings.model?.isEmbedded == true ? settings.model : nil
    }

    // A paused replay retains the exact decoder that produced its prefix.
    // Reject stale menu callbacks as well as folder changes during a take.
    func configure(_ settings: StudioConfiguration) {
        guard phase == .editing, configuration.model == settings.model else { return }
        configuration = settings
    }

    @discardableResult
    func selectModel(_ url: URL) -> Bool {
        guard phase == .editing else { return false }
        do {
            let model = try StudioModel.inspect(url, index: index)
            configuration.model = model
            if model.calibratedThreshold == nil { configuration.useFixedGate = true }
            if !model.usesMetal { configuration.beam = 1 }
            error = nil
            return true
        } catch {
            report(error, model: true)
            return false
        }
    }

    func report(_ error: Error, model: Bool) {
        modelError = model
        self.error = error.localizedDescription
    }

    func prewarm() async {
        let settings = configuration
        guard phase == .editing, settings.model?.pureMetal == true else { return }
        do {
            try await worker.prepare(settings, index: index, prewarming: true)
        } catch is CancellationError {
        } catch is MetalBackgroundError {
            // The warmup never published an arrival. Play will reseed the GPU.
        } catch {
            guard !Task.isCancelled, phase == .editing, settings.directory == configuration.directory else { return }
            report(error, model: true)
        }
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
        // A delayed editor action may replace the timeline while paused.
        // Never run the old cursor against the new recording's duration.
        let resume = phase == .paused && cursor?.timeline.blocks == timeline.blocks
        if !resume {
            reset()
            cursor = ConversationFrameStream(timeline)
            lastRelease = cursor
        }
        let playID = UUID()
        let prior = job
        let settings = configuration
        let duration = timeline.bins
        token = playID
        pauseRequested = false
        error = nil
        phase = resume && !needsRecovery ? .playing : .loading
        job = Task {
            await prior?.value
            guard !Task.isCancelled, token == playID else { return }
            var loadingModel = !resume
            do {
                if !resume || needsRecovery {
                    try await worker.prepare(settings, index: timeline.library.valIndexSha256,
                                             after: needsRecovery ? lastQuiet : nil)
                    try Task.checkCancellation()
                    loadingModel = false
                    // After a denied submission the GPU may have advanced only
                    // part of the turn. Rebuild the last published prefix only.
                    // No cue, future frame, second display or timing is added.
                    if needsRecovery, var restored = lastRelease {
                        while restored.position < position {
                            if pauseRequested { phase = .paused; return }
                            guard let prior = try restored.next(limit: min(16, position - restored.position))
                            else { throw BenchError("Could not restore the interrupted turn") }
                            _ = try await worker.consume(prior.samples, day: prior.arrival.clip.day, dayStart: prior.dayStart)
                            try Task.checkCancellation()
                        }
                        needsRecovery = false
                    }
                    if pauseRequested { phase = .paused; return }
                    phase = .playing
                }
                let clock = ContinuousClock()
                var due = clock.now
                while position < duration {
                    let frames = min(16, duration - position)
                    let replaySpeed = speed
                    if !step {
                        // Monotonic arrival grid. Never sleep an extra interval for
                        // time already spent predicting, or pre-read the next chunk.
                        arrivalStart = due
                        arriving = frames - heldFrames
                        frameRate = 50 * replaySpeed
                        due = due.advanced(by: .milliseconds(Double(arriving * 20) / replaySpeed))
                        try await clock.sleep(until: due, tolerance: .zero)
                    }
                    try Task.checkCancellation()
                    // Advance the cursor only after a successful GPU return.
                    guard var next = cursor, let packet = try next.next() else { throw BenchError("Recording ended early") }
                    predicting = true
                    let (result, ms, quiet) = try await worker.consume(packet.samples, day: packet.arrival.clip.day,
                                                                       dayStart: packet.dayStart)
                    try Task.checkCancellation()
                    predicting = false
                    cursor = next
                    if result.endpoint != nil {
                        lastRelease = next
                        lastQuiet = quiet
                    }
                    latency = ms
                    chunks += 1
                    timings.append(ms)
                    // A final partial quantum arrives on the recording
                    // clock. It doesn't have a full 320 ms of headroom.
                    lastBudgetMs = Double(packet.count * 20) / replaySpeed
                    if ms > lastBudgetMs { overBudget += 1 }
                    current = packet.arrival
                    consumedInBlock = packet.slices.last?.local.upperBound ?? 0
                    prediction = result
                    transcript.observe(packet, result, computeMs: ms)
                    raster.append(packet.samples, interval: step ? 0 : Double(packet.count) * 0.02 / replaySpeed)
                    position = packet.endBin
                    heldFrames = 0
                    arrivalStart = nil
                    if position == duration { phase = .finished; break }
                    if pauseRequested || step { phase = .paused; break }
                }
            } catch is CancellationError {
                // Cancelled before consuming, or deliberately discarded on reset.
            } catch is MetalBackgroundError {
                guard token == playID else { return }
                predicting = false
                arrivalStart = nil
                heldFrames = 0
                needsRecovery = true
                phase = .paused
                await worker.invalidate()
            } catch {
                if token == playID {
                    reset()
                    report(error, model: loadingModel)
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
        lastRelease = nil
        lastQuiet = nil
        needsRecovery = false
        phase = .editing
        transcript = ConversationTranscript()
        position = 0
        consumedInBlock = 0
        prediction = nil
        current = nil
        raster = LiveRaster()
        latency = nil
        lastBudgetMs = 320 / speed
        chunks = 0
        overBudget = 0
        timings.removeAll()
    }

    func close() async {
        reset()
        await job?.value
        guard phase == .editing else { return }
        await worker.unload()
    }

    func releaseIdleModel() async {
        // Reclaim the KV pages on a system memory warning. Recovery, if
        // needed, uses exactly the same observed-prefix path as suspension.
        guard phase != .loading && phase != .playing else { return }
        if phase == .paused { needsRecovery = true }
        await worker.unload()
    }
}
