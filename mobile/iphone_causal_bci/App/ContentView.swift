import SwiftUI
import UIKit

@main
struct CausalBCIBenchApp: App {
    var body: some Scene {
        WindowGroup {
            Group {
                if ProcessInfo.processInfo.arguments.contains("--autorun-v2d") {
                    V2dAutorunView()
                } else {
                    ConversationStudioView()
                }
            }.preferredColorScheme(.dark)
        }
    }
}

private struct V2dAutorunView: View {
    @StateObject private var session = V2dBenchmarkSession()
    @State private var started = false
    @State private var finished = false
    @State private var settings = ""

    var body: some View {
        VStack(spacing: 16) {
            Text("Causal-v2d validation").font(.title2.bold())
            if !settings.isEmpty { Text(settings).foregroundStyle(.secondary) }
            if !finished { ProgressView() }
            Text(session.message).monospacedDigit()
        }
        .padding()
        .multilineTextAlignment(.center)
        .task {
            UIApplication.shared.isIdleTimerDisabled = true
            guard !started else { return }
            started = true
            defer { finished = true }
            do {
                let run = try V2dAutorunOptions(arguments: ProcessInfo.processInfo.arguments,
                                                documents: .documentsDirectory)
                let marker = run.output.appendingPathExtension("done")
                if FileManager.default.fileExists(atPath: marker.path) {
                    guard try marker.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
                        throw BenchError("Completion marker must be a regular file")
                    }
                    try FileManager.default.removeItem(at: marker)
                }
                settings = run.compute.rawValue + (run.paced ? " · 320 ms paced" : " · Unpaced")
                do {
                    try await session.run(directory: run.directory,
                                          corpus: run.directory.appendingPathComponent("iphone_benchmark_bundle.json"),
                                          compute: run.compute, modes: run.modes, plans: run.plans, paced: run.paced, output: run.output)
                } catch {
                    try Data(("failed: " + error.localizedDescription + "\n").utf8).write(to: marker, options: .atomic)
                    throw error
                }
                try Data("completed\n".utf8).write(to: marker, options: .atomic)
            } catch {
                session.message = error.localizedDescription
            }
        }
    }
}
