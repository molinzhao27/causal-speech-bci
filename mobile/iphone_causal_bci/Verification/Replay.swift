import Foundation

// Built by Verification/build.sh for macOS 15+.
@main struct Replay {
    static func main() async {
        do { try await verify() }
        catch {
            FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8))
            exit(1)
        }
    }

    @MainActor static func verify() async throws {
        let args = CommandLine.arguments
        if args.contains("--self-test") || args.contains("--v2d") {
            try await V2dCLI.run(Array(args.dropFirst()))
            return
        }
        guard args.count == 5, args[1] == "--val-only", let bundle = Bundle(path: args[2]),
            let compute = Compute(rawValue: args[3])
        else {
            throw BenchError("Usage: Replay --val-only <compiled bundle> <compute units> <report.json>")
        }
        let engine = try CausalStreamingEngine(compute, bundle: bundle)
        let destination = URL(fileURLWithPath: args[4])
        var snapshots = 0
        let report = try await engine.run(
            replay: false, selected: .la3, trialID: 303, pacing: .sweep,
            destination: destination,
            saved: { snapshot in
                snapshots += 1
                precondition(snapshot.trials.count == min(snapshots, 36))
                precondition(snapshot.completed == (snapshots == 37))
                guard let data = try? Data(contentsOf: destination),
                    let disk = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                    disk["completed"] as? Bool == snapshot.completed,
                    (disk["trials"] as? [Any])?.count == snapshot.trials.count
                else {
                    preconditionFailure("Invalid incremental report")
                }
            },
            update: {
                print($0.title)
                return false
            })
        guard report.completed, report.trials.count == 36,
            report.summary.allSatisfy({
                $0.trialCount == 12 && $0.finalParityPassed && $0.exactTokenChunks == $0.chunkCount
                    && $0.exactTextChunks == $0.chunkCount
            })
        else {
            throw BenchError("Swift / PyTorch replay differs. Inspect the saved report.")
        }
    }
}
