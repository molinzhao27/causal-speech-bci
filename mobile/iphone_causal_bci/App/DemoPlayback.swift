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
