import SwiftUI
import UIKit
import UniformTypeIdentifiers

@MainActor final class V2dBenchmarkSession: ObservableObject {
  @Published var message = ""
  @Published var result: V2dReport?

  func run(directory: URL, corpus: URL, compute: Compute, policy: V2dPolicy = .confidence,
           modes: [V2dMode] = V2dMode.allCases, plans: Bool = true, paced: Bool, output: URL) async throws {
    let idleTimer = UIApplication.shared.isIdleTimerDisabled
    UIApplication.shared.isIdleTimerDisabled = true
    defer { UIApplication.shared.isIdleTimerDisabled = idleTimer }
    result = nil
    message = "Loading bundle…"
    do {
      // The shared async runner performs compilation and inference off the main actor.
      result = try await CausalStreamingEngine.runV2d(
        directory: directory, corpusURL: corpus, compute: compute, policy: policy, modes: modes, plans: plans,
        paced: paced, destination: output
      ) { status in await MainActor.run { self.message = status } }
      message = "Validation complete"
    } catch {
      message = error is CancellationError || error is MetalBackgroundError ? "Replay stopped" : error.localizedDescription
      throw error
    }
  }
}

struct V2dBenchmarkView: View {
  @State private var pack: V2dBenchmarkPack?
  private let embedded: V2dBenchmarkPack?
  @Environment(\.scenePhase) private var scene
  @State private var picking = false
  @State private var units = Compute.ane
  @State private var policy = V2dPolicy.confidence
  @State private var paced = false
  @State private var task: Task<Void, Never>?
  @StateObject private var session = V2dBenchmarkSession()
  private let output = URL.documentsDirectory.appendingPathComponent("v2d_validation.json")

  init() {
    let selected = V2dBenchmarkPack.installed()
    _pack = State(initialValue: selected)
    embedded = selected?.model.isEmbedded == true ? selected : nil
  }

  var body: some View {
    List {
      Section("Configuration") {
        Button {
          picking = true
        } label: {
          LabeledContent("Model bundle", value: pack?.model.source ?? "Choose folder…")
        }
        if let pack {
          LabeledContent("Model", value: pack.model.name)
          LabeledContent("Validation sample", value: "\(pack.trialCount) trials")
          if !pack.model.isEmbedded, let embedded {
            Button("Use embedded model") { select(embedded.model.directory) }
          }
        }
        if pack?.model.pureMetal == true {
          LabeledContent("Backend", value: "Metal 3 (GPU)")
        } else {
          Picker("Compute units", selection: $units) {
            ForEach(Compute.allCases) { Text($0.rawValue).tag($0) }
          }
        }
        Picker("Live policy", selection: $policy) {
          ForEach(V2dPolicy.allCases, id: \.self) { Text($0.displayName).tag($0) }
        }
        Toggle("Real-time paced (320 ms)", isOn: $paced)
        Button("Run validation", systemImage: "play.fill", action: start)
          .disabled(pack == nil)
      }
      .disabled(task != nil)

      if !session.message.isEmpty || task != nil {
        Section("Status") {
          if !session.message.isEmpty {
            HStack(spacing: 10) {
              if task != nil { ProgressView().controlSize(.small) }
              Text(session.message).font(.subheadline)
            }
          }
          if let task {
            Button("Stop replay", role: .destructive) { task.cancel() }
          }
        }
      }

      if let result = session.result {
        let count = Set(result.trials.map(\.trial)).count
        Section("\(count)-trial sample WER (n = \(count))") {
          ForEach(V2dMode.allCases, id: \.self) { mode in
            if let summary = result.modes[mode.rawValue] {
              LabeledContent(mode.displayName, value: String(format: "%.2f%%", 100 * summary.wer))
            }
          }
          let fallback = result.trials.filter { $0.revisionFallback }.count
          if fallback > 0 {
            Text("\(fallback) overlength trials used greedy decoding instead of revision.")
              .font(.caption).foregroundStyle(.secondary)
          }
        }
        Section("Latency · p50 / p95 ms") {
          ForEach(result.latencyMs.keys.sorted(), id: \.self) { key in
            let stats = result.latencyMs[key]!
            if let p50 = stats.p50, let p95 = stats.p95 {
              LabeledContent(latencyName(key), value: String(format: "%.1f / %.1f", p50, p95))
            }
          }
          LabeledContent(
            "Peak footprint", value: String(format: "%.0f MB", result.processPeakPhysFootprintMb))
        }
        if !result.plan.isEmpty || !result.planErrors.isEmpty {
          Section("Static plan · ANE ops / cost") {
            ForEach(result.plan.keys.sorted(), id: \.self) { key in
              let p = result.plan[key]!
              LabeledContent(latencyName(key), value: pct(p.aneOpPct) + " / " + pct(p.aneCostPct))
            }
            ForEach(result.planErrors.keys.sorted(), id: \.self) { key in
              Text(latencyName(key) + " · " + result.planErrors[key]!)
                .font(.caption)
                .foregroundStyle(.secondary)
            }
          }
        }
        Section {
          ShareLink("Share validation report", item: output)
        }
      }
    }
    .monospacedDigit()
    .navigationTitle("Causal-v2d")
    .navigationBarTitleDisplayMode(.inline)
    .tint(StudioInk.speech)
    .fileImporter(isPresented: $picking, allowedContentTypes: [.folder]) {
      switch $0 {
      case .success(let url): select(url)
      case .failure(let error): session.message = error.localizedDescription
      }
    }
    .onChange(of: scene) { _, phase in
      if phase != .active { task?.cancel() }
    }
    .onChange(of: policy) { _, _ in clearResults() }
    .onChange(of: units) { _, _ in clearResults() }
    .onChange(of: paced) { _, _ in clearResults() }
    .onDisappear { task?.cancel() }
  }

  private func clearResults() {
    session.result = nil
    session.message = ""
  }

  private func select(_ url: URL) {
    guard let sample = Bundle.main.resourceURL?.appendingPathComponent("iphone_benchmark_bundle.json") else { return }
    do {
      pack = try V2dBenchmarkPack.inspect(url, sample: sample)
      clearResults()
    } catch {
      session.message = error.localizedDescription
    }
  }

  private func latencyName(_ key: String) -> String {
    [
      "causal_step": "Encoder", "ingest_cross_chunk": "Cross-attention cache",
      "prefill": "Prompt", "decode_step_b1": "Greedy step", "decode_step_b3": "Beam-3 step",
      "decode_step_b8": "Beam-8 step", "decode_batch": "Decoder batch",
      "full_chunk": "Live chunk", "full_chunk_b1": "Greedy chunk", "full_chunk_b3": "Beam-3 chunk",
      "full_chunk_b8": "Beam-8 chunk", "pass2_turn": "Pass-2 turn", "pass2_bidir": "Pass-2 encoder",
    ][key] ?? key
  }

  private func pct(_ v: Double?) -> String { v.map { String(format: "%.1f%%", $0) } ?? "—" }

  private func start() {
    guard let pack, task == nil, scene == .active else { return }
    let directory = pack.model.directory
    task = Task {
      let scoped = directory.startAccessingSecurityScopedResource()
      defer {
        if scoped { directory.stopAccessingSecurityScopedResource() }
        task = nil
      }
      try? await session.run(
          directory: directory, corpus: pack.corpus, compute: units, policy: policy,
          plans: !pack.model.pureMetal, paced: paced, output: output)
    }
  }
}
