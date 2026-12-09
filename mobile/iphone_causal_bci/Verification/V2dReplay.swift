import Foundation

struct PythonV2dReport: Decodable {
  struct Replay: Decodable {
    let policy: String
    let maxTokens, finalFlushBins: Int
    let beam3LengthPenalty: Double
  }
  struct WER: Decodable {
    struct Mode: Decodable {
      struct Row: Decodable {
        let trial, day: Int
        let reference, coreml: String
      }
      struct Metrics: Decodable { let wordEdits, referenceWords: Int }
      let rows: [Row]
      let coreml: Metrics

      func compare(_ actual: [V2dTrialRow], summary: V2dSummary, mode: String, matchPrefix: Bool) throws {
        let count = min(rows.count, actual.count)
        guard count > 0, matchPrefix || rows.count == actual.count else {
          throw BenchError("Unmatched " + mode + " cohort")
        }
        var mismatches = 0, pythonEdits = 0, pythonWords = 0
        for (lhs, rhs) in zip(rows, actual) {
          guard lhs.trial == rhs.trial, lhs.day == rhs.day, lhs.reference == rhs.reference else {
            throw BenchError("Unpaired validation rows")
          }
          let text = normalizedWords(lhs.coreml)
          if text != normalizedWords(rhs.text) { mismatches += 1 }
          if count < rows.count {
            let ref = normalizedWords(lhs.reference)
            pythonWords += ref.count
            pythonEdits += align(ref, text).edits
          }
        }
        let python = count == rows.count ? coreml : Metrics(wordEdits: pythonEdits, referenceWords: pythonWords)
        let paired = actual.prefix(count)
        let swift = count == actual.count ? summary : V2dSummary(
          wordEdits: paired.reduce(0) { $0 + $1.wordEdits },
          referenceWords: paired.reduce(0) { $0 + $1.referenceWords })
        guard swift.referenceWords == python.referenceWords, swift.referenceWords > 0 else {
          throw BenchError("WER denominator differs")
        }
        let delta = swift.wordEdits - python.wordEdits
        print(String(format: "%@ · %d paired trials · %d words · %+.4f pp · %d transcript mismatches",
                     mode, count, swift.referenceWords, 100 * Double(delta) / Double(swift.referenceWords), mismatches))
        guard mismatches == 0, delta == 0 else { throw BenchError("Python/Swift validation parity failed") }
      }
    }
    let modes: [String: Mode]
  }
  let split, checkpointSha256, archVariant, attnImpl, quant, computeUnits: String
  let exportProvenanceVerified, isArchitectureStub: Bool
  let replay: Replay
  let wer: WER

  func compare(_ report: V2dReport, matchPrefix: Bool = false) throws {
    guard report.completed, split == "val", checkpointSha256 == report.checkpointSha256,
      archVariant == report.archVariant, attnImpl == report.attnImpl, quant == report.quant,
      computeUnits == report.computeUnits, isArchitectureStub == report.isArchitectureStub,
      exportProvenanceVerified, replay.maxTokens == report.maxTokens,
      replay.policy == report.policy.rawValue,
      replay.beam3LengthPenalty == 0.2, replay.finalFlushBins == report.finalFlushBins
    else { throw BenchError("Python and Swift reports use different exports or replay settings") }
    for mode in report.modes.keys.sorted() {
      let actual = report.trials.filter { $0.mode.rawValue == mode }
      guard let python = wer.modes[mode], let score = report.modes[mode] else {
        throw BenchError("Missing " + mode + " cohort")
      }
      try python.compare(actual, summary: score, mode: mode, matchPrefix: matchPrefix)
    }
  }
}

enum V2dCLI {
  static let usage = """
    Replay --val-only --self-test [export-directory ...]
    Replay --val-only --v2d EXPORT --corpus iphone_benchmark_bundle.json --out report.json
           [--compute CPU_AND_NE|ALL|CPU_ONLY|CPU_AND_GPU] [--policy confla3_075_hyst015|la3|unconstrained]
           [--modes greedy,beam3,pass2] [--max-tokens 48] [--skip-plans] [--python-report report.json [--match-prefix]]
    """

  static func run(_ args: [String]) async throws {
    guard args.first == "--val-only" else { throw BenchError(usage) }
    if args.dropFirst().first == "--self-test" {
      try await V2dSelfTest.run(directories: args.dropFirst(2).map { URL(fileURLWithPath: $0) })
      return
    }
    var options = [String: String]()
    var iter = args.dropFirst().makeIterator()
    var plans = true
    var matchPrefix = false
    let names = [
      "--v2d", "--corpus", "--out", "--compute", "--policy", "--max-tokens", "--modes",
      "--python-report",
    ]
    while let key = iter.next() {
      if key == "--match-prefix" {
        matchPrefix = true
        continue
      }
      if key == "--skip-plans" {
        plans = false
        continue
      }
      guard names.contains(key), options[key] == nil, let value = iter.next(),
        !value.hasPrefix("--")
      else { throw BenchError(usage) }
      options[key] = value
    }
    guard !matchPrefix || options["--python-report"] != nil,
      let path = options["--v2d"], let corpus = options["--corpus"],
      let output = options["--out"],
      let compute = Compute.allCases.first(where: {
        $0.v2dName == (options["--compute"] ?? "CPU_AND_NE")
      }),
      let policy = V2dPolicy(rawValue: options["--policy"] ?? V2dPolicy.confidence.rawValue),
      let maxTokens = Int(options["--max-tokens"] ?? "48")
    else { throw BenchError(usage) }
    let modes: [V2dMode] = try (options["--modes"] ?? "greedy,beam3,pass2").split(separator: ",")
      .map {
        guard let mode = V2dMode(rawValue: String($0)) else { throw BenchError(usage) }
        return mode
      }
    let destination = URL(fileURLWithPath: output).standardizedFileURL
    let protected = [corpus, options["--python-report"]].compactMap { $0 }.map {
      URL(fileURLWithPath: $0).standardizedFileURL
    }
    guard !protected.contains(destination) else {
      throw BenchError("Choose a separate Swift output file")
    }
    let python = try options["--python-report"].map {
      try v2dJSON(PythonV2dReport.self, URL(fileURLWithPath: $0))
    }
    let report = try await CausalStreamingEngine.runV2d(
      directory: URL(fileURLWithPath: path), corpusURL: URL(fileURLWithPath: corpus),
      compute: compute, policy: policy, modes: modes, maxTokens: maxTokens, plans: plans,
      destination: destination, progress: { print($0) })
    try python?.compare(report, matchPrefix: matchPrefix)
    print(destination.path)
  }
}
