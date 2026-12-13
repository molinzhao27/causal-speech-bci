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
    Replay --val-only --v2d EXPORT --corpus iphone_benchmark_bundle.json --probe-bins N [--probe-trials COUNT] [--profile-kernels SAMPLES] --out NEW_DIRECTORY
    Replay --val-only --v2d EXPORT --corpus iphone_benchmark_bundle.json --out report.json
           [--compute CPU_AND_NE|ALL|CPU_ONLY|CPU_AND_GPU] [--policy confla3_075_hyst015|la3|unconstrained]
           [--modes greedy,beam3,beam8,pass2] [--steps-per-submission 1..8 or up to 16 with --gpu-search] [--max-tokens 48] [--skip-plans] [--paced]
           [--gpu-search [--beam-draft]] [--revision-beam 1|3] [--revision-draft] [--revision-reuse] [--kv-cache fp16|q8_0|q8_decoder|q8_source|q8_cross|q8_cross_blocks|q11_0] [--ctc-gated|--ctc-shadow [--ctc-threshold 0.35] [--ctc-min-frames 2]] [--trace-work] [--python-report report.json [--match-prefix]]
    """

  static func run(_ args: [String]) async throws {
    guard args.first == "--val-only" else { throw BenchError(usage) }
    if args.dropFirst().first == "--self-test" {
      try await V2dSelfTest.run(directories: args.dropFirst(2).map { URL(fileURLWithPath: $0) })
      return
    }
    var options = [String: String]()
    var iter = args.dropFirst().makeIterator()
    var plans = true, paced = false, gated = false, indirect = false, trace = false
    var matchPrefix = false
    let names = [
      "--v2d", "--corpus", "--out", "--compute", "--policy", "--max-tokens", "--modes",
      "--python-report", "--steps-per-submission", "--probe-bins", "--profile-kernels", "--probe-trials",
      "--kv-cache", "--ctc-threshold", "--ctc-min-frames", "--revision-beam",
    ]
    var verifyLive = false, beamDraft = false, reuse = false
    while let key = iter.next() {
      if key == "--beam-draft" {
        guard !beamDraft else { throw BenchError(usage) }
        beamDraft = true
        continue
      }
      if key == "--revision-reuse" {
        guard !reuse else { throw BenchError(usage) }
        reuse = true
        continue
      }
      if key == "--revision-draft" {
        guard !verifyLive else { throw BenchError(usage) }
        verifyLive = true
        continue
      }
      if key == "--trace-work" {
        guard !trace else { throw BenchError(usage) }
        trace = true
        continue
      }
      if key == "--gpu-search" {
        guard !indirect else { throw BenchError(usage) }
        indirect = true
        continue
      }
      if key == "--ctc-gated" || key == "--ctc-shadow" {
        guard !gated else { throw BenchError(usage) }
        gated = true
        continue
      }
      if key == "--match-prefix" {
        matchPrefix = true
        continue
      }
      if key == "--paced" {
        guard !paced else { throw BenchError(usage) }
        paced = true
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
      let steps = Int(options["--steps-per-submission"] ?? "1"),
      let maxTokens = Int(options["--max-tokens"] ?? "48")
    else { throw BenchError(usage) }
    let pack = try v2dJSON(V2dManifest.self, URL(fileURLWithPath: path).appendingPathComponent("bundle_manifest.json"))
    let defaults = pack.pureMetal ? "greedy,beam3" : "greedy,beam3,pass2"
    let modes: [V2dMode] = try (options["--modes"] ?? defaults).split(separator: ",", omittingEmptySubsequences:false)
      .map {
        guard let mode = V2dMode(rawValue: String($0)) else { throw BenchError(usage) }
        return mode
      }
    guard !modes.isEmpty, Set(modes).count == modes.count, (1...(indirect ? 16 : 8)).contains(steps),
      !beamDraft || (indirect && pack.pureMetal && modes.contains(.beam3)),
      !reuse || (pack.pureMetal && options["--profile-kernels"] == nil
        && (options["--probe-bins"] != nil || Set(modes) == [.beam3, .pass2])),
      !verifyLive || (indirect && pack.pureMetal && options["--revision-beam"] != "3"
        && (options["--probe-bins"] != nil || (modes.contains(.pass2) && modes.contains(.beam3)))),
      !trace || (pack.pureMetal && modes.count == 1 && !modes.contains(.pass2) && options["--probe-bins"] == nil),
      pack.metal != nil || (steps == 1 && !modes.contains(.beam8)),
      pack.revisionLimit > 0 || !modes.contains(.pass2),
      options["--revision-beam"] == nil || (pack.pureMetal && pack.revisionLimit > 0 &&
        (modes.contains(.pass2) || options["--probe-bins"] != nil)),
      pack.metal != nil || (!indirect && options["--kv-cache"] == nil),
      gated || (options["--ctc-threshold"] == nil && options["--ctc-min-frames"] == nil),
      !gated || (pack.pureMetal && options["--probe-bins"] == nil && modes.contains(where: { $0 != .pass2 }))
    else { throw BenchError("Unsupported search settings") }
    let destination = URL(fileURLWithPath: output).standardizedFileURL
    let protected = [corpus, options["--python-report"]].compactMap { $0 }.map {
      URL(fileURLWithPath: $0).standardizedFileURL
    }
    guard !protected.contains(destination) else {
      throw BenchError("Choose a separate Swift output file")
    }
    if let bins = options["--probe-bins"] {
      guard !paced, let count = Int(bins), let trials = Int(options["--probe-trials"] ?? "1"),
        let samples = Int(options["--profile-kernels"] ?? "0"), (0...500).contains(samples), options["--python-report"] == nil, options["--modes"] == nil
      else { throw BenchError(usage) }
      try MetalProbe.run(directory: URL(fileURLWithPath: path), corpusURL: URL(fileURLWithPath: corpus),
                         destination: destination, frames: count, compute: compute, samples: samples, trials: trials, maxTokens: maxTokens)
      return
    }
    guard options["--profile-kernels"] == nil, options["--probe-trials"] == nil else { throw BenchError(usage) }
    // Keep the existing ability to rerun a benchmark at the same path,
    // without ever replacing a model, tokenizer or validation recording.
    if FileManager.default.fileExists(atPath: destination.path) {
      struct PreviousOutput: Decodable {
        let split: String
        let completed: Bool
        let trials: [Row]
        struct Row: Decodable { let trial: Int; let mode: V2dMode }
      }
      guard (try? v2dJSON(PreviousOutput.self, destination))?.split == "val" else {
        throw BenchError("Output already exists and is not a validation report")
      }
    }
    let python = try options["--python-report"].map {
      try v2dJSON(PythonV2dReport.self, URL(fileURLWithPath: $0))
    }
    let report = try await CausalStreamingEngine.runV2d(
      directory: URL(fileURLWithPath: path), corpusURL: URL(fileURLWithPath: corpus),
      compute: compute, policy: policy, modes: modes, maxTokens: maxTokens, plans: plans,
      paced: paced, stepsPerSubmission: steps, destination: destination, progress: { print($0) })
    try python?.compare(report, matchPrefix: matchPrefix)
    print(destination.path)
  }
}
