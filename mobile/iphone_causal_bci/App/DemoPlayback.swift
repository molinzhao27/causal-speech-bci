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
    struct LanguageModelError: LocalizedError {
        let detail: String
        var errorDescription: String? { detail + " You can still play with the speech model." }
    }

    private(set) var decoder: ConversationDecoder?
    private var scoped: URL?

    private var scopedLM: URL?
    private var activePack: Qwen35Pack?
    private let loadLM: @Sendable (Qwen35Pack) throws -> ExternalTurnRescorer

    init(loadLM: @escaping @Sendable (Qwen35Pack) throws -> ExternalTurnRescorer = { try $0.load() }) {
        self.loadLM = loadLM
    }

    deinit {
        scopedLM?.stopAccessingSecurityScopedResource()
        scoped?.stopAccessingSecurityScopedResource()
    }

    func disableTurnRescore() {
        decoder?.disableTurnRescore()
        activePack = nil
        scopedLM?.stopAccessingSecurityScopedResource()
        scopedLM = nil
    }

    private func prepareTurnScorer(_ pack: Qwen35Pack?, decoder: ConversationDecoder) throws {
        if activePack == pack { return }
        disableTurnRescore()
        guard let pack else { return }
        if pack.directory.startAccessingSecurityScopedResource() { scopedLM = pack.directory }
        do {
            try Task.checkCancellation()
            let lm = try loadLM(pack)
            guard lm.modelName == pack.model.rawValue, lm.weightBytes == pack.weightBytes else {
                throw BenchError("The Qwen3.5 pack has changed. Choose the folder again.")
            }
            try decoder.enableTurnRescore(lm: lm, config: pack.model.config)
            try Task.checkCancellation()
            activePack = pack
        } catch {
            disableTurnRescore()
            if error is CancellationError || error is MetalBackgroundError { throw error }
            #if SIRLOIN_METAL
            if MetalBackgroundError.matches(error) { throw MetalBackgroundError() }
            #endif
            throw LanguageModelError(detail: error.localizedDescription)
        }
    }

    func unload() {
        disableTurnRescore()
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
        let requested = settings.activeTurnPack
        guard !settings.useTurnRescore || requested != nil else {
            disableTurnRescore()
            throw BenchError("Choose a Metal speech model and a Qwen3.5 pack first.")
        }
        let newModel = decoder?.model.directory != url
        if newModel {
            unload()
            if url.startAccessingSecurityScopedResource() { scoped = url }
            do {
                decoder = try ConversationDecoder(directory: url, valIndexSha256: index,
                    fixedThreshold: settings.useFixedGate, extendedHold: settings.extendedHold, beam: settings.beam)
            } catch {
                unload()
                throw error
            }
        } else if prewarming && requested == activePack {
            // Never rewind an already prepared or playing take on foregrounding.
            return
        }
        guard let decoder, decoder.model == model else {
            unload()
            throw BenchError("The selected model changed. Choose the folder again.")
        }
        decoder.updateGate(fixedThreshold: settings.useFixedGate, extendedHold: settings.extendedHold)
        try decoder.selectBeam(settings.beam)
        if requested != activePack { decoder.rewind() }
        if prewarming && newModel {
            try Task.checkCancellation()
            try autoreleasepool { try decoder.warmUp() }
        }
        try autoreleasepool { try prepareTurnScorer(requested, decoder: decoder) }
        // Preparing the silence cache resets the speech encoder. Reinstall
        // the last quiet tail afterwards, including on memory-pressure recovery.
        decoder.rewind(after: quiet)
    }

    func consume(_ data: Data, day: Int, dayStart: Int) throws
        -> (ConversationPrediction, Double, ConversationDecoder.QuietContext?) {
        guard let decoder else { throw BenchError("No active decoder") }
        let start = clockMs()
        let prediction = try autoreleasepool { try decoder.consume(data, day: day, dayStart: dayStart) }
        if prediction.turnOutcome == .unavailable { disableTurnRescore() }
        return (prediction, clockMs() - start, prediction.endpoint == .quiet ? decoder.quietContext : nil)
    }
}

@MainActor
final class StudioPlayback: ObservableObject {
    enum Phase { case editing, loading, playing, paused, finished }
    enum ErrorSource { case speechModel, languageModel, playback }

    @Published private(set) var configuration: StudioConfiguration
    @Published var speed = 1.0
    @Published var error: String?
    private(set) var errorSource = ErrorSource.playback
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
        if let pack = configuration.activeTurnPack { return "Preparing speech model and \(pack.model.label)…" }
        return configuration.model?.pureMetal == true ? "Warming Metal 3 decoder…" : "Preparing Core ML…"
    }
    let embedded: StudioModel?
    let availableTurnPacks: [Qwen35Pack]
    private let index: String
    @Published private(set) var current: ConversationBlock?
    @Published private(set) var consumedInBlock = 0
    @Published private(set) var overBudget = 0
    @Published private(set) var chunks = 0
    private(set) var timings = [Double]()
    let worker: StudioInference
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

    init(index: String, worker: StudioInference = StudioInference()) {
        self.worker = worker
        self.index = index
        let settings = StudioConfiguration.installed(index: index)
        configuration = settings
        embedded = settings.model?.isEmbedded == true ? settings.model : nil
        availableTurnPacks = Qwen35Pack.available()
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
            if !model.pureMetal && configuration.useTurnRescore { setTurnRescore(false) }
            error = nil
            return true
        } catch {
            report(error, source: .speechModel)
            return false
        }
    }

    func setTurnRescore(_ enabled: Bool) {
        guard phase == .editing else { return }
        configuration.useTurnRescore = enabled && configuration.turnPack != nil && configuration.model?.pureMetal == true
        if !configuration.useTurnRescore {
            // Drop weights and endpoint scratch without waiting for another Play.
            Task { [weak self, worker] in
                guard self?.configuration.useTurnRescore != true else { return }
                await worker.disableTurnRescore()
            }
        }
    }

    func selectTurnPack(_ pack: Qwen35Pack) {
        guard phase == .editing, configuration.model?.pureMetal == true else { return }
        if configuration.turnPack == pack { return }
        configuration.turnPack = pack
        error = nil
    }

    func selectTurnPack(_ url: URL, enable: Bool) {
        guard phase == .editing, configuration.model?.pureMetal == true else { return }
        do {
            configuration.turnPack = try Qwen35Pack.inspect(url)
            // Selecting a different folder while off only updates the header.
            // The toggle owns the decision to load weights.
            setTurnRescore(enable)
            error = nil
        } catch {
            report(error, source: .languageModel)
        }
    }

    func report(_ error: Error, source: ErrorSource) {
        errorSource = source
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
            guard !Task.isCancelled, phase == .editing, settings == configuration else { return }
            let lmFailed = error is StudioInference.LanguageModelError
            if lmFailed { setTurnRescore(false) }
            report(error, source: lmFailed ? .languageModel : .speechModel)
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
                    // Display arrived sensor samples on the arrival grid so turn-end
                    // rescoring never stalls the scrolling raster; roll back on denial.
                    let priorRaster = raster
                    raster.append(packet.samples, interval: step ? 0 : Double(packet.count) * 0.02 / replaySpeed)
                    predicting = true
                    let result: ConversationPrediction
                    let ms: Double
                    let quiet: ConversationDecoder.QuietContext?
                    do {
                        (result, ms, quiet) = try await worker.consume(packet.samples, day: packet.arrival.clip.day,
                                                                       dayStart: packet.dayStart)
                    } catch {
                        raster = priorRaster
                        throw error
                    }
                    if Task.isCancelled {
                        raster = priorRaster
                        throw CancellationError()
                    }
                    predicting = false
                    cursor = next
                    if result.turnOutcome == .unavailable { configuration.useTurnRescore = false }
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
            } catch let error as StudioInference.LanguageModelError {
                guard token == playID else { return }
                // Loading is optional. Keep the warm speech model and, on
                // recovery, the exact last published arrival.
                configuration.useTurnRescore = false
                if resume { phase = .paused } else { reset() }
                report(error, source: .languageModel)
            } catch {
                if token == playID {
                    reset()
                    report(error, source: loadingModel ? .speechModel : .playback)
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
