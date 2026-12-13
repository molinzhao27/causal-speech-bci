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
      message = error is CancellationError ? "Replay stopped" : error.localizedDescription
      throw error
    }
  }
}

struct V2dBenchmarkView: View {
  @State private var directory: URL? = {
    let candidates = [
      URL.documentsDirectory.appendingPathComponent("CausalV2d"),
      Bundle.main.resourceURL,
    ].compactMap { $0 }
    return candidates.first {
      FileManager.default.fileExists(atPath: $0.appendingPathComponent("bundle_manifest.json").path)
    }
  }()
  @State private var picking = false
  @State private var units = Compute.ane
  @State private var policy = V2dPolicy.confidence
  @State private var paced = false
  @State private var task: Task<Void, Never>?
  @StateObject private var session = V2dBenchmarkSession()
  private let output = URL.documentsDirectory.appendingPathComponent("v2d_validation.json")

  var body: some View {
    List {
      Section("Configuration") {
        Button {
          picking = true
        } label: {
          LabeledContent(
            "Model bundle",
            value: directory == Bundle.main.resourceURL
              ? "Embedded SIRLOIN" : (directory?.lastPathComponent ?? "Choose folder…"))
        }
        Picker("Compute units", selection: $units) {
          ForEach(Compute.allCases) { Text($0.rawValue).tag($0) }
        }
        Picker("Live policy", selection: $policy) {
          ForEach(V2dPolicy.allCases, id: \.self) { Text($0.rawValue).tag($0) }
        }
        Toggle("Real-time paced (320 ms)", isOn: $paced)
        Button("Run validation", systemImage: "play.fill", action: start)
          .disabled(directory == nil)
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
        Section("Validation WER") {
          ForEach(result.modes.keys.sorted(), id: \.self) { key in
            LabeledContent(key, value: String(format: "%.2f%%", 100 * result.modes[key]!.wer))
          }
        }
        Section("Latency · p50 / p95 ms") {
          ForEach(result.latencyMs.keys.sorted(), id: \.self) { key in
            let stats = result.latencyMs[key]!
            LabeledContent(
              key, value: stats.p50.map { String(format: "%.1f / %.1f", $0, stats.p95!) } ?? "—")
          }
          LabeledContent(
            "Peak footprint", value: String(format: "%.0f MB", result.processPeakPhysFootprintMb))
        }
        Section("Static plan · ANE ops / cost") {
          ForEach(result.plan.keys.sorted(), id: \.self) { key in
            let p = result.plan[key]!
            LabeledContent(key, value: pct(p.aneOpPct) + " / " + pct(p.aneCostPct))
          }
          ForEach(result.planErrors.keys.sorted(), id: \.self) { key in
            Text(key + " · " + result.planErrors[key]!)
              .font(.caption)
              .foregroundStyle(.secondary)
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
      case .success(let url): directory = url
      case .failure(let error): session.message = error.localizedDescription
      }
    }
    .onDisappear { task?.cancel() }
  }

  private func pct(_ v: Double?) -> String { v.map { String(format: "%.1f%%", $0) } ?? "—" }

  private func start() {
    guard let directory,
      let sample = Bundle.main.url(forResource: "iphone_benchmark_bundle", withExtension: "json")
    else { return }
    task = Task {
      let scoped = directory.startAccessingSecurityScopedResource()
      defer {
        if scoped { directory.stopAccessingSecurityScopedResource() }
        task = nil
      }
      let adjacent = directory.appendingPathComponent("iphone_benchmark_bundle.json")
      try? await session.run(
          directory: directory,
          corpus: FileManager.default.fileExists(atPath: adjacent.path) ? adjacent : sample,
          compute: units, policy: policy, paced: paced, output: output)
    }
  }
}
