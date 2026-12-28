// Build with the patched Studio sources and both Metal libraries (see benchmark report).
import Foundation

private func emit(_ object: [String: Any]) throws {
  let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
  FileHandle.standardOutput.write(data + Data([10]))
}

private func check(_ ok: Bool, _ message: String) throws {
  if !ok { throw Olmo2Error(message) }
}

private func difference(_ a: [[Float]], _ b: [[Float]], strict: Bool = true) throws -> Double {
  try check(a.map(\.count) == b.map(\.count), "Token counts changed")
  let delta = zip(a.joined(), b.joined()).map { abs(Double($0) - Double($1)) }.max() ?? 0
  try check(!strict || delta < 1e-5, "Token parity failure \(delta)")
  return delta
}

private final class TimedLM: IncrementalTurnRescorer {
  let base: IncrementalTurnRescorer
  var modelName: String { base.modelName }
  var weightBytes: Int { base.weightBytes }
  var times = [Double]()
  init(_ base: IncrementalTurnRescorer) { self.base = base }
  func resetTurn() { base.resetTurn() }
  func prefillPrefix(committedWords: [String], format: Qwen35Format) throws {
    try base.prefillPrefix(committedWords: committedWords, format: format)
  }
  func score(candidates: [String], format: Qwen35Format) throws -> [Double] {
    try base.score(candidates: candidates, format: format)
  }
  func scoreIncremental(candidates: [String], format: Qwen35Format, includeSuffix: Bool,
                        commitCommittedWords: [String]?) throws -> [Double] {
    let start = clockMs()
    let scores = try base.scoreIncremental(candidates: candidates, format: format, includeSuffix: includeSuffix,
                                           commitCommittedWords: commitCommittedWords)
    times.append(clockMs() - start)
    return scores
  }
}

@main
struct Olmo2RescoreTests {
  private static func live(_ lm: IncrementalTurnRescorer) throws {
    let library = try DemoClipLibrary(directory: URL(fileURLWithPath: "Resources/Conversation"))
    let decoder = try ConversationDecoder(directory: URL(fileURLWithPath: ".inputs/CausalV2d"),
                                          valIndexSha256: library.valIndexSha256, beam: 3)
    try check(decoder.model.pureMetal && decoder.model.checkpoint.hasPrefix("de1ec049"), "Wrong neural pack")
    try decoder.warmUp()
    let timed = TimedLM(lm)
    decoder.rewind()
    try decoder.enableLiveIncrementalRescore(lm: timed, config: .qwen2B)
    var timeline = ConversationTimelineModel(library: library)
    try check(library.t15Speech.count == 713, "Expected the 713 validation clips")
    for clip in library.t15Speech {
      try check(timeline.solo(clip), "No validation clip")
      decoder.rewind()
      timed.times.removeAll(keepingCapacity: true)
      var stream = ConversationFrameStream(timeline), transcript = ConversationTranscript(), times = [Double]()
      while let packet = try stream.next() {
        let start = clockMs()
        let y = try autoreleasepool {
          try decoder.consume(packet.samples, day: packet.arrival.clip.day, dayStart: packet.dayStart)
        }
        times.append(clockMs() - start)
        transcript.observe(packet, y, computeMs: times.last!)
        try check(decoder.liveRescorer != nil, "Live LM disabled during replay")
      }
      try emit(["id": clip.id, "words": transcript.referenceCount, "edits": transcript.liveEdits,
                "pending": transcript.pending, "ms": times, "lmMs": timed.times])
    }
  }

  private static func regression(_ engine: Olmo2MetalEngine, _ session: Olmo2PrefixSession) throws {
    let cases = ["we should go", "we should go home", "we should stay", "we should go", ""]
    for format in Qwen35Format.allCases {
      session.resetTurn()
      for suffix in [false, true] {
        let flat = try engine.run(cases, format: format, sharing: false, includeSuffix: suffix)
        let shared = try engine.run(cases, format: format, includeSuffix: suffix)
        _ = try difference(flat.tokens, shared.tokens)
        try check(shared.nodes < flat.nodes, "No trie sharing")
        let first = try session.runIncremental(cases, format: format, includeSuffix: suffix,
                                               commitCommittedWords: ["we", "should", "go"])
        _ = try difference(flat.tokens, first.tokens)
        let hit = try session.runIncremental(cases, format: format, includeSuffix: suffix)
        try check(hit.memoHit && hit.nodes == 0, "Expected memo hit")
        let fork = Array(cases.reversed())
        let rerun = try session.runIncremental(fork, format: format, includeSuffix: suffix)
        try check(rerun.cacheHitTokens > 1 && !rerun.memoHit, "Expected prefix reuse")
        _ = try difference(Array(flat.tokens.reversed()), rerun.tokens)
      }
      let rewrite = try session.runIncremental(["they left"], format: format)
      try check(rewrite.rolledBack, "Expected rollback")
      _ = try difference(engine.run(["they left"], format: format).tokens, rewrite.tokens)
    }
    session.resetTurn()
    let composed = try session.runIncremental(["café"], format: .rawLower)
    let decomposed = try session.runIncremental(["cafe\u{301}"], format: .rawLower)
    try check(!decomposed.memoHit && composed.tokens != decomposed.tokens, "Unexpected Unicode normalization")
    let words = Array(repeating: "we", count: 70)
    try session.prefillPrefix(committedWords: Array(words.prefix(6)), format: .sentPeriod)
    try session.prefillPrefix(committedWords: words, format: .sentPeriod)
    let long = [words.joined(separator: " "), words.dropLast().joined(separator: " ")]
    let grown = try session.runIncremental(long, format: .sentPeriod)
    try check(grown.cacheHitTokens > 64, "Expected cache growth")
    _ = try difference(engine.run(long, format: .sentPeriod).tokens, grown.tokens)
    session.resetTurn()
  }

  static func main() throws {
    let args = Array(CommandLine.arguments.dropFirst())
    try check(args.count == 3 && args[0] == "--val-only" &&
              ["check", "score", "bench", "live", "tokenize"].contains(args[2]),
              "Expected --val-only PACK check|score|bench|live|tokenize")
    let url = URL(fileURLWithPath: args[1])
    if args[2] == "tokenize" {
      let tokenizer = try Olmo2Tokenizer(directory: url)
      while let line = readLine() {
        let candidates = try JSONDecoder().decode([String].self, from: Data(line.utf8))
        try emit(["ids": candidates.map { tokenizer.sequence($0, format: .sentPeriod).ids }])
      }
      return
    }
    let isOlmo = FileManager.default.fileExists(atPath: url.appendingPathComponent("olmo2_manifest.json").path)
    let olmo = try isOlmo ? Olmo2MetalEngine(directory: url) : nil
    let qwen = try isOlmo ? nil : Qwen35MetalEngine(directory: url)
    let os = try olmo?.makePrefixSession(), qs = try qwen?.makePrefixSession()
    let session: IncrementalTurnRescorer
    if let os { session = os } else { session = qs! }
    if args[2] == "live" { return try live(session) }
    if args[2] == "check", let olmo, let os { try regression(olmo, os) }
    while let line = readLine() {
      let candidates = try JSONDecoder().decode([String].self, from: Data(line.utf8))
      let start = clockMs()
      let scores: [Double], tokens: [[Float]]
      if let olmo {
        let r = try olmo.run(candidates, format: .sentPeriod)
        (scores, tokens) = (r.scores, r.tokens)
      } else {
        let r = try qwen!.run(candidates, format: .sentPeriod)
        (scores, tokens) = (r.scores, r.tokens)
      }
      var result: [String: Any] = ["scores": scores, "ms": clockMs() - start]
      if args[2] == "check", let olmo {
        result["ids"] = candidates.map { olmo.tokenizer.sequence($0, format: .sentPeriod).ids }
      }
      if args[2] == "bench" || args[2] == "check" {
        let flatStart = clockMs()
        let flat = try olmo?.run(candidates, format: .sentPeriod, sharing: false).tokens
          ?? qwen!.run(candidates, format: .sentPeriod, sharing: false).tokens
        result["flatMs"] = clockMs() - flatStart
        result["flatDelta"] = try difference(flat, tokens, strict: isOlmo)
        session.resetTurn()
        var common = candidates.first?.split(separator: " ").map(String.init) ?? []
        for c in candidates.dropFirst() {
          let words = c.split(separator: " ").map(String.init)
          while !words.starts(with: common) { common.removeLast() }
        }
        let pre = clockMs()
        try session.prefillPrefix(committedWords: common, format: .sentPeriod)
        result["prefillMs"] = clockMs() - pre
        let incStart = clockMs()
        let inc: [[Float]], hits: Int
        if let os {
          let r = try os.runIncremental(candidates, format: .sentPeriod)
          (inc, hits) = (r.tokens, r.cacheHitTokens)
        } else {
          let r = try qs!.runIncremental(candidates, format: .sentPeriod)
          (inc, hits) = (r.tokens, r.cacheHitTokens)
        }
        result["incMs"] = clockMs() - incStart
        result["incDelta"] = try difference(inc, tokens, strict: isOlmo)
        result["hits"] = hits
      }
      try emit(result)
    }
  }
}
