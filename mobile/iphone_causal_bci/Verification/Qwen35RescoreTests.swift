import Foundation
import Metal

// Validation-only harness. The fixture holds the complete, deduplicated
// candidate lists in decoder order. Reference transcripts never reach Metal.
@main
struct Qwen35RescoreTests {
  struct Trial: Decodable {
    let trial: Int
    let b8, b16: [Int]
  }
  struct Corpus: Decodable {
    let source, split: String
    let texts, extra: [String]
    let trials: [Trial]
    let ids: [String: [[Int]]]
  }
  struct Row: Encodable {
    let trial: Int
    let indices: [Int]
    let scores: [Double]
    let tokens: [[Float]]
    let nodes, rows: Int
    let ms, gpuMs: Double
  }
  struct Report: Encodable {
    let source, split, model, format, device, revision, weightSHA256: String
    let weightBytes, beam: Int
    let sharing, fused: Bool
    let initMs: Double
    let rows: [Row]
  }
  struct Probe: Encodable {
    let source, split, model, format, text, weightSHA256: String
    let ids: [Int]
    let start: Int
    let tokens: [Float]
    let score, maxIndependentError, maxFlatError, maxUnfusedError: Double
    let checkedSequences: Int
  }

  static func require(_ ok: Bool, _ message: String) throws {
    if !ok { throw Qwen35Error(message) }
  }

  static func sanity() throws {
    let sequences = [([1, 2, 3], 2), ([1, 2, 3, 4], 2), ([1, 2, 5, 6], 2), ([1, 2, 3], 2)]
    let trie = try Qwen35Trie(sequences)
    try require(trie.nodes.count == 4 && trie.gather == [1, 2, 3], "Unexpected node or prompt rows")
    try require(trie.starts == [0, 2, 3, 4] && trie.tokens == [3, 5, 4, 6], "Target grouping changed")
    try require(trie.paths == [[0], [0, 2], [1, 3], [0]], "Duplicate or internal terminal lost")
    let flat = try Qwen35Trie(sequences, sharing: false)
    try require(flat.nodes.count == 10 && flat.tokens.count == 6, "Flat forest unexpectedly shared rows")
    for bad in [([], 0), ([1, -1], 1), ([1, 248320], 1), ([1], 2), ([Int](repeating: 1, count: 258), 1)] {
      do {
        _ = try Qwen35Trie([bad])
        throw NSError(domain: "Invalid input accepted", code: 1)
      } catch is Qwen35Error {}
    }
    let denied = NSError(domain: MTLCommandBufferErrorDomain, code: Int(MTLCommandBufferError.notPermitted.rawValue))
    let wrapped = NSError(domain: "wrapper", code: 0, userInfo: [NSUnderlyingErrorKey: denied])
    let timeout = NSError(domain: MTLCommandBufferErrorDomain, code: Int(MTLCommandBufferError.timeout.rawValue))
    try require(MetalBackgroundError.matches(wrapped) && !MetalBackgroundError.matches(timeout), "GPU refusal policy")
    print("Trie, limits, and background-error controls passed")
    try gpuIncrementalSanity()
  }

  // A causal stateless run also supplies the live reference. Discard only
  // the final punctuation edges and sum the remaining terms in Float64.
  @discardableResult
  static func parity(_ run: Qwen35PrefixSession.IncrementalRun, engine: Qwen35MetalEngine,
                     candidates: [String], format: Qwen35Format, includeSuffix: Bool,
                     label: String) throws -> Double {
    let full = try engine.run(candidates, format: format)
    try require(run.scores.count == candidates.count && run.tokens.count == candidates.count,
                "\(label): wrong candidate count")
    var worst = 0.0
    for i in candidates.indices {
      let seq = engine.tokenizer.sequence(candidates[i], format: format, includeSuffix: includeSuffix)
      let n = seq.ids.count - seq.start
      let terms = full.tokens[i].prefix(n)
      try require(terms.count == n && run.tokens[i].count == n && (!includeSuffix || full.tokens[i].count == n),
                  "\(label) candidate \(i): wrong token count")
      let live = terms.isEmpty ? -50.0 : terms.reduce(0.0) { $0 + Double($1) }
      let error = abs(run.scores[i] - (includeSuffix ? full.scores[i] : live))
      try require(error < 1e-4, "\(label) candidate \(i): score error \(error)")
      worst = max(worst, error)
      for j in terms.indices {
        let delta = abs(Double(run.tokens[i][j]) - Double(terms[j]))
        try require(delta < 1e-4, "\(label) candidate \(i) token \(j): error \(delta)")
        worst = max(worst, delta)
      }
    }
    return worst
  }

  static func gpuIncrementalSanity() throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw Qwen35Error("Metal GPU required") }
    let engine = try Qwen35MetalEngine.makeSyntheticForVerification(device: device, layerCount: 4, bits: 8)
    let tokenizer = engine.tokenizer
    for format in Qwen35Format.allCases {
      let prompt = tokenizer.prefixTokens(for: format)
      let suffix = tokenizer.encode(format == .rawLower ? "" : (format == .sentPeriod ? "." : ".\""))
      for text in ["i think i'm here", "café 雪 i", ""] {
        let live = tokenizer.sequence(text, format: format, includeSuffix: false)
        let end = tokenizer.sequence(text, format: format, includeSuffix: true)
        try require(live == tokenizer.unicodeSequence(text, format: format, includeSuffix: false)
                    && end == tokenizer.unicodeSequence(text, format: format, includeSuffix: true)
                    && live.start == prompt.count && end.start == live.start && live.ids.starts(with: prompt)
                    && end.ids == live.ids + suffix && end == tokenizer.sequence(text, format: format),
                    "\(format) tokenizer bookends for \(text)")
      }
    }

    weak var weakSession: Qwen35PrefixSession?
    try autoreleasepool {
      let session = try engine.makePrefixSession()
      weakSession = session
      @discardableResult
      func verify(_ texts: [String], _ format: Qwen35Format, suffix: Bool = true,
                  commit: [String]? = nil, _ label: String) throws -> Qwen35PrefixSession.IncrementalRun {
        let run = try session.runIncremental(texts, format: format, includeSuffix: suffix,
                                             commitCommittedWords: commit)
        try parity(run, engine: engine, candidates: texts, format: format, includeSuffix: suffix, label: label)
        return run
      }

      for format in [Qwen35Format.rawLower, .sentPeriod, .spokenPrompt] {
        let run = try verify(["i think so", "i think i can"], format, commit: ["i", "think"], "switch \(format)")
        try require(run.cacheHitTokens == 0 && run.advancedTokens > 0 && run.rolledBack == (format != .rawLower),
                    "Format switch did not replace the prefix for \(format)")
      }

      // The verification tokenizer emits one byte per token. The safe
      // prefix excludes the last word, so grow the preceding word by a byte.
      session.resetTurn()
      for length in 0...10 {
        try require(session.cachedTokenCount == length, "Expected convolution history L=\(length)")
        let word = String("abcdefghij".prefix(length))
        let words = length == 0 ? ["next"] : [word, "next"]
        let run = try verify([words.joined(separator: " ")], .rawLower, suffix: false,
                             commit: words, "convolution L=\(length)")
        try require(run.advancedTokens == 1 && session.cachedTokenCount == length + 1 && !run.rolledBack,
                    "Expected a one-token advance from L=\(length)")
      }

      // Prefilling exactly 64 bytes after "i" needs 64 rows and 64 targets,
      // yet the boundary residual lives at index 64. Do this before any
      // larger batch can hide a missing scratch row.
      session.resetTurn()
      try session.prefillPrefix(committedWords: ["i", "think"], format: .rawLower)
      let word = String(repeating: "x", count: 63)
      let stem = "i " + word
      let initial = session.cachedTokenCount
      try session.prefillPrefix(committedWords: ["i", word, "so"], format: .rawLower)
      try require(session.cachedTokenCount == initial + 64 && session.gqaCapacityForVerification >= 128,
                  "64-node prefill did not grow the populated KV cache")
      try verify([stem + " so"], .rawLower, "64-node prefill")

      // A shared branch with two final targets also exercises the boundary
      // row during ordinary scoring, where the last token is only an edge.
      session.resetTurn()
      try session.prefillPrefix(committedWords: ["i", "think"], format: .rawLower)
      let boundary = try verify([stem + "a", stem + "b"], .rawLower, "64 nodes")
      try require(boundary.nodes == 64 && boundary.rows == 65, "Missing boundary row at 64 nodes")
      let long = ["i"] + Array(repeating: "think", count: 13)
      let body = long.joined(separator: " ")
      let grown = try verify([body + " so", body + " otherwise"], .rawLower, suffix: false,
                             commit: long + ["so"], "grow GQA KV")
      try require(grown.cacheHitTokens > 0 && session.cachedTokenCount > 70
                  && session.gqaCapacityForVerification >= 128, "GQA KV did not grow with a populated prefix")
      try verify([body + " again", body + " today"], .rawLower, "reuse grown GQA KV")

      session.resetTurn()
      let committed = ["i", "think", "so"]
      try session.prefillPrefix(committedWords: committed, format: .sentPeriod)
      let dot = try verify(["i think"], .sentPeriod, "suffix only")
      try require(dot.nodes == 0 && dot.rows == 1, "Expected just the cached head for a period")
      for format in [Qwen35Format.rawLower, .sentPeriod] {
        session.resetTurn()
        try session.prefillPrefix(committedWords: committed, format: format)
        let covered = tokenizer.sequence("i think", format: format, includeSuffix: false)
        try require(session.cachedTokenCount == covered.ids.count && covered.ids.count > covered.start,
                    "Expected the complete body in cache")
        let mixed = try verify(["i think", "i think so", ""], format, "empty and covered \(format)")
        if format == .rawLower {
          try require(!mixed.rolledBack && mixed.cacheHitTokens == covered.ids.count
                      && mixed.scores[2] == -50 && mixed.tokens[2].isEmpty && !mixed.tokens[0].isEmpty,
                      "Empty raw string disturbed the cached body")
        } else {
          try require(mixed.rolledBack && mixed.tokens[2].count == 1, "Empty sentence must score the period")
        }
      }

      session.resetTurn()
      let words = ["i", "think", "i", "will", "have", "another", "cup"]
      try session.prefillPrefix(committedWords: words, format: .rawLower)
      let divergent = try verify(["i think i will have another cup", "you think something else"],
                                 .rawLower, "divergence")
      try require(divergent.rolledBack, "Divergent candidate did not roll back")

      session.resetTurn()
      let live = ["i think i will have another cup", "i think i will have another tea"]
      for count in [2, 4, 6] {
        let step = try verify(live, .spokenPrompt, suffix: false, commit: Array(words.prefix(count)),
                              "live commit \(count)")
        try require(step.advancedTokens > 0 && !step.memoHit, "Memo blocked live prefix growth")
      }
      let end = try verify(live, .spokenPrompt, "live to turn end")
      try require(!end.rolledBack && end.cacheHitTokens > 0 && !end.memoHit, "Lost live prefix at turn end")
      let repeated = try verify(live, .spokenPrompt, "memo")
      try require(repeated.memoHit && repeated.scores == end.scores && repeated.tokens == end.tokens,
                  "Repeat failed to reuse exact turn-end scores")
      session.invalidateForVerification()
      let recovered = try verify(live, .spokenPrompt, "background recovery")
      try require(!recovered.memoHit && recovered.cacheHitTokens == 0, "Invalidated state was reused")
    }
    try withExtendedLifetime(engine) {
      try require(weakSession == nil, "Engine retained the prefix session")
    }
    print("Incremental Metal score and token parity passed on \(device.name)")
  }

  static func tokenCheck(_ tokenizer: Qwen35Tokenizer, _ data: Corpus) throws {
    let texts = data.texts + data.extra
    // Short exhaustive strings hit optional leading punctuation, standalone
    // pronouns, whitespace fallback and contractions at word boundaries.
    let alphabet = ["a", "i", "'", "-", " ", "e", "l", "m", "s"]
    let pairs = alphabet.flatMap { a in alphabet.map { a + $0 } }
    for format in Qwen35Format.allCases {
      guard let expected = data.ids[format.rawValue], expected.count == texts.count else {
        throw Qwen35Error("Missing tokenizer references")
      }
      for (i, text) in texts.enumerated() {
        let got = tokenizer.sequence(text, format: format)
        try require(got.ids == expected[i], "Tokenizer mismatch at \(i) \(format) \(got.ids) vs \(expected[i])")
      }
      for first in pairs {
        for second in pairs {
          let text = first + second
          let ascii = tokenizer.sequence(text, format: format)
          let unicode = tokenizer.unicodeSequence(text, format: format)
          try require(ascii == unicode, "ASCII and Unicode tokenizers disagree for \(text)")
        }
      }
      print("\(format.rawValue) matched \(data.texts.count) N-best strings and \(data.extra.count) controls")
    }
  }

  static func loaderCheck(_ pack: URL, _ engine: Qwen35MetalEngine) throws {
    let fm = FileManager.default
    let tmp = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(at: tmp, withIntermediateDirectories: false)
    defer { try? fm.removeItem(at: tmp) }
    for name in ["qwen35_tokenizer.json", "qwen35_weights.bin"] {
      try fm.createSymbolicLink(at: tmp.appendingPathComponent(name), withDestinationURL: pack.appendingPathComponent(name))
    }
    let name = "qwen35_manifest.json"
    let json = try Data(contentsOf: pack.appendingPathComponent(name))
    let manifest = try JSONSerialization.jsonObject(with: json) as! [String: Any]
    for key in ["hidden", "weightBytes", "tokenizerSHA256", "weightSHA256"] {
      var bad = manifest
      if key.hasSuffix("SHA256") { bad[key] = String(repeating: "0", count: 64) } else { bad[key] = -1 }
      try JSONSerialization.data(withJSONObject: bad).write(to: tmp.appendingPathComponent(name))
      do {
        _ = try Qwen35MetalEngine(directory: tmp)
        throw NSError(domain: "Corrupt Qwen pack was accepted", code: 1)
      } catch is Qwen35Error {}
    }
    let limited = try Qwen35MetalEngine(directory: pack, device: nil, limitBytes: 64 << 20)
    let texts = ["the sky", "the sky is blue", "雪", "<|endoftext|>", "a <|fim_suffix|> test"]
    let scores = try engine.score(candidates: texts, format: .sentPeriod)
    let chunked = try limited.score(candidates: texts, format: .sentPeriod)
    let control = try limited.run(texts, format: .sentPeriod, fused: false)
    try require(scores == chunked, "Segmented vocabulary mismatch")
    try require(zip(scores, control.scores).allSatisfy { abs($0 - $1) < 1e-4 }, "Segmented control mismatch")
    print("Rejected four corrupt packs. The 64 MiB mapping limit preserved every score")
  }

  static func check(_ engine: Qwen35MetalEngine, _ data: Corpus, _ format: Qwen35Format, _ path: URL) throws {
    try tokenCheck(engine.tokenizer, data)
    let empty = try engine.score(candidates: [], format: .rawLower)
    let raw = try engine.score(candidates: [""], format: .rawLower)
    try require(empty.isEmpty && raw == [-50], "Empty turn handling")
    var independent = 0.0, flat = 0.0, unfused = 0.0, sequences = 0
    func error(_ a: [Double], _ b: [Double]) -> Double {
      guard a.count == b.count else { return .infinity }
      return zip(a, b).map { abs($0 - $1) }.max() ?? 0
    }
    let trieInputs = ["i", "i think", "i think so", "i think so", "i thought so", "you think so", "i'm smiling", ""]
    for f in Qwen35Format.allCases {
      for inputs in [trieInputs, data.trials[0].b8.map { data.texts[$0] },
                     data.trials[356].b16.map { data.texts[$0] }] {
        let shared = try engine.run(inputs, format: f)
        let linear = try engine.run(inputs, format: f, sharing: false)
        let reference = try engine.run(inputs, format: f, fused: false)
        let one = try inputs.map { try engine.score(candidates: [$0], format: f)[0] }
        try require(shared.nodes < linear.nodes, "No shared prefix")
        independent = max(independent, error(shared.scores, one))
        flat = max(flat, error(shared.scores, linear.scores))
        unfused = max(unfused, error(shared.scores, reference.scores))
        sequences += inputs.count
      }
    }
    print("Errors over \(sequences) sequences: single \(independent), flat \(flat), separate head \(unfused)")
    try require(max(independent, flat) < 1e-4, "Trie mismatch")
    try require(unfused < 1e-4, "Fused vocabulary mismatch")
    let text = "i think i'll have another cup of coffee"
    let ids = engine.tokenizer.sequence(text, format: format)
    let trace = try engine.run([text], format: format, trace: true)
    let probe = Probe(source: data.source, split: data.split, model: engine.modelName, format: format.rawValue,
                      text: text, weightSHA256: engine.weightSHA256, ids: ids.ids, start: ids.start, tokens: trace.tokens[0], score: trace.scores[0],
                      maxIndependentError: independent, maxFlatError: flat, maxUnfusedError: unfused,
                      checkedSequences: sequences)
    try trace.trace.withUnsafeBytes { try Data($0).write(to: path.appendingPathExtension("f32"), options: .atomic) }
    try JSONEncoder().encode(probe).write(to: path, options: .atomic)
    print("Probe \(engine.modelName) \(trace.scores[0]), \(trace.trace.count) floats")
  }

  static func main() throws {
    let args = Array(CommandLine.arguments.dropFirst())
    try require(args.first == "--val-only", "Use --val-only with a T15 validation fixture")
    try sanity()
    if args.count == 1 { return }
    func option(_ flag: String) -> String? {
      guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
      return args[i + 1]
    }
    guard let packPath = option("--pack"), let corpusPath = option("--corpus") else {
      throw Qwen35Error("Specify --pack DIRECTORY and --corpus candidates.json")
    }
    let pack = URL(fileURLWithPath: packPath, isDirectory: true)
    let data = try JSONDecoder().decode(Corpus.self, from: Data(contentsOf: URL(fileURLWithPath: corpusPath)))
    try require(data.split == "val" && data.source == "542793fa5be30e434166673d6898f37d2e99fac8228c90bf5fe033e620b6db3f"
      && data.texts.count == 9537 && data.trials.map(\.trial) == Array(0..<713), "Wrong validation fixture")
    if args.contains("--tokenizer-only") {
      try tokenCheck(Qwen35Tokenizer(directory: pack), data)
      return
    }
    guard let format = Qwen35Format(rawValue: option("--format") ?? "sentPeriod"),
      let output = option("--out"), let device = MTLCreateSystemDefaultDevice()
    else { throw Qwen35Error("Specify --out FILE, --format rawLower|sentPeriod|spokenPrompt and a Metal GPU") }
    let url = URL(fileURLWithPath: output)
    let started = DispatchTime.now().uptimeNanoseconds
    let engine = try Qwen35MetalEngine(directory: pack, device: device)
    let initMs = Double(DispatchTime.now().uptimeNanoseconds - started) * 1e-6
    print("\(device.name), \(engine.modelName) loaded \(engine.weightBytes) bytes in \(initMs) ms")
    if args.contains("--check") {
      try loaderCheck(pack, engine)
      try check(engine, data, format, url)
      return
    }
    guard let beam = Int(option("--beam") ?? "8"), [8, 16].contains(beam),
      let limit = Int(option("--limit") ?? "713"), (1...713).contains(limit)
    else { throw Qwen35Error("Expected --beam 8|16 and --limit 1...713") }
    let sharing = !args.contains("--flat"), fused = !args.contains("--unfused")
    let incremental = args.contains("--incremental")
    try require(!incremental || (sharing && fused), "--incremental requires shared, fused scoring")
    let session = incremental ? try engine.makePrefixSession() : nil
    var maxIncrementalError = 0.0, rollbacks = 0
    var rows = [Row]()
    for i in -5..<limit {
      let trial = data.trials[i < 0 ? -i : (i * 713 / limit)]
      let indices = beam == 8 ? trial.b8 : trial.b16
      try require(!indices.isEmpty && indices.count <= beam && indices.allSatisfy { data.texts.indices.contains($0) },
                  "Invalid validation beam")
      let candidates = indices.map { data.texts[$0] }
      if let session {
        session.resetTurn()
        let words = candidates[0].split(separator: " ").map(String.init)
        // Short utterances can put the two-word hold before the second
        // third. Keep commits monotone, even for one-word and empty turns.
        let commits = [words.prefix(words.count / 3), words.prefix(2 * words.count / 3), words.dropLast(2)]
          .sorted { $0.count < $1.count }
        for prefix in commits.dropLast() {
          _ = try session.runIncremental([candidates[0]], format: format, includeSuffix: false,
                                         commitCommittedWords: Array(prefix))
        }
        try session.prefillPrefix(committedWords: Array(commits[2]), format: format)
        let start = DispatchTime.now().uptimeNanoseconds
        let run = try session.runIncremental(candidates, format: format, includeSuffix: true)
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) * 1e-6
        let error = try parity(run, engine: engine, candidates: candidates, format: format,
                               includeSuffix: true, label: "trial \(trial.trial)")
        if i >= 0 {
          maxIncrementalError = max(maxIncrementalError, error)
          if run.rolledBack { rollbacks += 1 }
          rows.append(Row(trial: trial.trial, indices: indices, scores: run.scores, tokens: run.tokens,
                          nodes: run.nodes, rows: run.rows, ms: ms, gpuMs: run.gpuMs))
        }
        continue
      }
      let start = DispatchTime.now().uptimeNanoseconds
      let run = try engine.run(candidates, format: format, sharing: sharing, fused: fused)
      let ms = Double(DispatchTime.now().uptimeNanoseconds - start) * 1e-6
      if i >= 0 {
        rows.append(Row(trial: trial.trial, indices: indices, scores: run.scores, tokens: run.tokens,
                        nodes: run.nodes, rows: run.rows, ms: ms, gpuMs: run.gpuMs))
      }
    }
    let report = Report(source: data.source, split: data.split, model: engine.modelName, format: format.rawValue,
                        device: device.name, revision: engine.revision, weightSHA256: engine.weightSHA256,
                        weightBytes: engine.weightBytes, beam: beam, sharing: sharing,
                        fused: fused, initMs: initMs, rows: rows)
    try JSONEncoder().encode(report).write(to: url, options: .atomic)
    let times = rows.map(\.ms).sorted()
    if incremental {
      func percentile(_ sorted: [Double], _ fraction: Double) -> Double {
        let position = fraction * Double(sorted.count - 1)
        let lower = Int(position), upper = min(lower + 1, sorted.count - 1)
        return sorted[lower] + (position - Double(lower)) * (sorted[upper] - sorted[lower])
      }
      let gpu = rows.map(\.gpuMs).sorted()
      print("b\(beam) \(format.rawValue) \(rows.count) incremental trials. "
            + "maxIncrementalError \(maxIncrementalError), rollbacks \(rollbacks), "
            + "medianNodes \(percentile(rows.map { Double($0.nodes) }.sorted(), 0.5)), "
            + "medianRows \(percentile(rows.map { Double($0.rows) }.sorted(), 0.5)), "
            + "p50/p95 ms \(percentile(times, 0.5))/\(percentile(times, 0.95)), "
            + "gpuMs \(percentile(gpu, 0.5))/\(percentile(gpu, 0.95))")
    } else {
      print("b\(beam) \(format.rawValue) \(rows.count) trials. Median \(times[times.count / 2]) ms")
    }
  }
}
