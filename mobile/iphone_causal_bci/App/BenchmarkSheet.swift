import SwiftUI
import UIKit

@MainActor
final class BenchmarkSession: ObservableObject {
    @Published var update: ReplayUpdate?
    @Published var message = ""
    @Published var run: Task<Void, Never>?
    @Published var summaries = [Summary]()
    private static let reportFile = URL.documentsDirectory.appendingPathComponent(
        "iphone_live_latency_report.json")
    @Published var reportURL: URL? =
        FileManager.default.fileExists(atPath: reportFile.path) ? reportFile : nil
    @Published var pacing: Pacing?

    func start(_ pacingMode: Pacing, compute: Compute, prepare: @escaping @MainActor () async -> Void) {
        guard run == nil else { return }
        summaries = []
        update = nil
        pacing = pacingMode
        message = "Loading models and warming up…"
        run = Task {
            await prepare()
            let wasDisabled = UIApplication.shared.isIdleTimerDisabled
            UIApplication.shared.isIdleTimerDisabled = true
            defer {
                run = nil
                UIApplication.shared.isIdleTimerDisabled = wasDisabled
            }
            do {
                try Task.checkCancellation()
                let engine = try await Task.detached(priority: .userInitiated) {
                    try CausalStreamingEngine(compute)
                }.value
                try Task.checkCancellation()
                let report = try await engine.run(
                    replay: false, selected: .la3, trialID: 303,
                    pacing: pacingMode, destination: Self.reportFile,
                    saved: { [self] partial in
                        reportURL = Self.reportFile
                        summaries = partial.summary
                    },
                    update: { [self] value in
                        update = value
                        message = value.title
                        return pacingMode == .live ? await DisplayRefresh.next() : false
                    })
                let console = JSONEncoder()
                console.keyEncodingStrategy = .convertToSnakeCase
                print(
                    "BCI_BENCH_SUMMARY " + String(decoding: try console.encode(report.summary), as: UTF8.self)
                )
                message = "Completed \(report.trials.count) trial replays."
            } catch is CancellationError {
                message = "Run stopped."
                update = nil
            } catch {
                message = error.localizedDescription
                update = nil
            }
        }
    }
}

struct BenchmarkSheet: View {
    @ObservedObject var session: BenchmarkSession
    @Binding var compute: Compute
    @Binding var benchmarkEncoder: EncoderMode
    let trialCount: Int
    let prepare: @MainActor () async -> Void
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                Section("Causal-v2d") {
                    NavigationLink("Causal-v2d validation replay") {
                        V2dBenchmarkView().task { await prepare() }
                    }
                    .disabled(session.run != nil)
                }

                Section {
                    Picker("Encoder", selection: $benchmarkEncoder) {
                        Text("Prefix replay").tag(EncoderMode.prefixReencode)
                        Text("Incremental").tag(EncoderMode.incrementalO1)
                    }
                    Picker("Compute units", selection: $compute) {
                        ForEach(Compute.allCases) { Text($0.rawValue).tag($0) }
                    }
                    Button("Run Live Benchmark", systemImage: "play.fill") {
                        session.start(.live, compute: compute, prepare: prepare)
                    }
                    Button("Unpaced Compute Sweep", systemImage: "stopwatch") {
                        session.start(.sweep, compute: compute, prepare: prepare)
                    }
                } header: {
                    Text("Single-trial latency suite")
                } footer: {
                    Text(
                        "Live Benchmark plays \(trialCount) historical T15 validation trials at recording speed through both live policies and the whole-sentence decoder. Unpaced Compute Sweep skips playback and display waits."
                    )
                }
                .disabled(session.run != nil)

                if !session.message.isEmpty || session.pacing != nil || session.run != nil {
                    Section("Status") {
                        if let pacing = session.pacing {
                            LabeledContent("Pacing", value: pacing.rawValue)
                        }
                        if !session.message.isEmpty {
                            HStack(spacing: 10) {
                                if session.run != nil {
                                    ProgressView().controlSize(.small)
                                }
                                Text(session.message)
                                    .font(.subheadline)
                                    .accessibilityIdentifier("status")
                            }
                        }
                        if let run = session.run {
                            Button("Stop run", role: .destructive) { run.cancel() }
                        }
                    }
                }

                if let update = session.update, session.pacing == .live {
                    Section(update.title) {
                        TimelineView(.periodic(from: .now, by: 0.05)) { context in
                            let t = min(
                                Double(update.durationMs),
                                max(0, context.date.timeIntervalSince(update.start) * 1000))
                            VStack(alignment: .leading, spacing: 6) {
                                ProgressView(value: t, total: Double(update.durationMs))
                                Text(String(format: "%.2f / %.2f s", t / 1000, Double(update.durationMs) / 1000))
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                        }
                        Text(update.text.isEmpty ? "Waiting for words…" : update.text)
                            .font(.title3)
                        if let lag = update.lagMs {
                            LabeledContent("Latest word lag", value: "\(Int(lag.rounded())) ms")
                        }
                    }
                }

                if !session.summaries.isEmpty {
                    Section("On-device results") {
                        ScrollView(.horizontal) {
                            Grid(alignment: .trailing, horizontalSpacing: 18, verticalSpacing: 10) {
                                GridRow {
                                    Text("Metric").gridColumnAlignment(.leading)
                                    ForEach(session.summaries) { Text($0.mode.title) }
                                }
                                .font(.caption.weight(.semibold))
                                .foregroundStyle(.secondary)
                                values("First aligned draft · p50 ms") { ms($0.firstDisplayAnyLatencyMs.p50) }
                                values("First exact word · p50 ms") { ms($0.firstCorrectDisplayLatencyMs.p50) }
                                values("Offline, all words · p50 ms") { ms($0.offlineAllWordsLatencyMs.p50) }
                                values("Offline, LA-3 matches · p50 ms") { ms($0.offlineMatchedToLa3LatencyMs.p50) }
                                values("Offline, unconstrained matches · p50 ms") {
                                    ms($0.offlineMatchedToUnconstrainedLatencyMs.p50)
                                }
                                values("Stabilized exact word · p50 ms") { ms($0.stabilizedCorrectLatencyMs.p50) }
                                values("Chunk · p95 ms") { ms($0.totalChunkMs.p95) }
                                values("WER") { String(format: "%.1f%%", 100 * $0.wer) }
                                values("Exact chunk tokens") { "\($0.exactTokenChunks)/\($0.chunkCount)" }
                                values("Exact chunk text") { "\($0.exactTextChunks)/\($0.chunkCount)" }
                                values("Exact final tokens") { "\($0.exactFinalTrials)/\($0.trialCount)" }
                            }
                            .font(.caption.monospacedDigit())
                            .padding(.vertical, 4)
                        }
                    }
                }

                if let reportURL = session.reportURL {
                    Section {
                        ShareLink("Share saved JSON", item: reportURL)
                    }
                }
            }
            .monospacedDigit()
            .navigationTitle("Benchmarks")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }.disabled(session.run != nil)
                }
            }
        }
        .tint(StudioInk.speech)
        .interactiveDismissDisabled(session.run != nil)
    }

    private func ms(_ value: Double?) -> String { value.map { String(format: "%.0f", $0) } ?? "—" }
    private func values(_ key: String, _ value: @escaping (Summary) -> String) -> some View {
        GridRow {
            Text(key).gridColumnAlignment(.leading)
            ForEach(session.summaries) { Text(value($0)) }
        }
    }
}

// Sample the next display refresh following the SwiftUI state update. Display scan-out itself
// cannot be timed in software. The report separately records inference and UI-ready latency.
@MainActor private final class DisplayRefresh: NSObject {
    private var completion: CheckedContinuation<Bool, Never>?
    private var link: CADisplayLink?
    private var timeout: DispatchWorkItem?

    static func next() async -> Bool {
        guard !Task.isCancelled, UIApplication.shared.applicationState == .active else { return false }
        let observer = DisplayRefresh()
        return await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                observer.completion = continuation
                guard !Task.isCancelled, UIApplication.shared.applicationState == .active else {
                    observer.finish()
                    return
                }
                let link = CADisplayLink(target: observer, selector: #selector(refreshed(_:)))
                observer.link = link
                link.add(to: .main, forMode: .common)
                let timeout = DispatchWorkItem { observer.finish() }
                observer.timeout = timeout
                DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(50), execute: timeout)
            }
        } onCancel: {
            Task { @MainActor in observer.finish() }
        }
    }

    // Refresh, timeout and cancellation all compete on the main actor.
    @objc private func refreshed(_ sender: CADisplayLink) { finish(true) }

    private func finish(_ tick: Bool = false) {
        guard let continuation = completion else { return }
        completion = nil
        link?.invalidate()
        link = nil
        timeout?.cancel()
        timeout = nil
        continuation.resume(returning: tick)
    }
}
