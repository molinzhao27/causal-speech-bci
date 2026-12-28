import Foundation
import Metal

// Session-owned storage. A zero prefix length makes every old GPU value
// unreachable, including after a partially executed command buffer.
final class Olmo2PrefixCache {
  let lastResidual: MTLBuffer
  private(set) var kv: MTLBuffer
  private(set) var capacity = 64
  private let positionBytes = 16 * 2 * 2048 * 4

  init(engine: Olmo2MetalEngine) throws {
    guard let last = engine.device.makeBuffer(length: 2048 * 4, options: .storageModePrivate),
          let initial = engine.device.makeBuffer(length: 64 * positionBytes, options: .storageModePrivate)
    else { throw Olmo2Error("Unable to allocate OLMo prefix cache") }
    lastResidual = last
    kv = initial
  }

  // Position-major layout permits one contiguous blit. Encode it before
  // compute on the first command so completion covers the copy as well.
  func ensureCapacity(_ count: Int, preserving length: Int, command: MTLCommandBuffer) throws {
    guard count > capacity else { return }
    let capacity = (count + 63) / 64 * 64
    guard capacity <= 256,
      let buffer = command.device.makeBuffer(length: capacity * positionBytes, options: .storageModePrivate)
    else { throw Olmo2Error("Unable to grow OLMo prefix cache") }
    if length > 0 {
      guard let blit = command.makeBlitCommandEncoder() else {
        throw Olmo2Error("Unable to copy OLMo prefix cache")
      }
      blit.copy(from: kv, sourceOffset: 0, to: buffer, destinationOffset: 0, size: length * positionBytes)
      blit.endEncoding()
    }
    kv = buffer
    self.capacity = capacity
  }
}

/// A single turn's committed state. Multiple sessions may share the same
/// engine, its immutable weights and its serialized temporary workspace.
public final class Olmo2PrefixSession {
  public struct IncrementalRun {
    public let scores: [Double]
    public let tokens: [[Float]]
    public let nodes, rows: Int
    public let gpuMs: Double
    public let cacheHitTokens: Int
    public let advancedTokens: Int
    public let rolledBack: Bool
    public let memoHit: Bool
  }

  private struct MemoKey: Hashable {
    let format: Qwen35Format
    let includeSuffix: Bool
    // cl100k has no normalization. Swift String equality merges canonically
    // equivalent spellings, so key the memo by the actual token paths.
    let paths: [[Int]]
  }

  private let engine: Olmo2MetalEngine
  private let cache: Olmo2PrefixCache
  private var cachedFormat: Qwen35Format?
  private var cachedStart = 0
  private var cachedTokens = [Int]()
  private var cachedTokenLogProbs = [Float]()
  private var valid = true
  private var memo = [MemoKey: IncrementalRun]()

  public var modelName: String { engine.modelName }
  public var weightBytes: Int { engine.weightBytes }
  public var cachedTokenCount: Int { engine.lock.withLock { valid ? cachedTokens.count : 0 } }

  public init(engine: Olmo2MetalEngine) throws {
    self.engine = engine
    cache = try Olmo2PrefixCache(engine: engine)
  }

  private func clear() {
    cachedTokens = []
    cachedTokenLogProbs = []
    cachedFormat = nil
    cachedStart = 0
    valid = true
    memo.removeAll()
  }

  public func resetTurn() {
    engine.lock.withLock { clear() }
  }

  static func safeCommittedTokens(committedWords: [String], format: Qwen35Format,
                                  tokenizer: Olmo2Tokenizer) -> [Int] {
    guard committedWords.count > 1 else { return tokenizer.prefixTokens(for: format) }
    let body = committedWords.dropLast().joined(separator: " ")
    return tokenizer.sequence(body, format: format, includeSuffix: false).ids
  }

  // Comparing actual IDs also catches equal-length rewrites and changes to
  // capitalization or BPE at a word boundary. Empty turns have no evidence
  // of a rewrite and do not evict an otherwise usable prefix.
  private func prepare(_ format: Qwen35Format, common: ArraySlice<Int>?) -> Bool {
    let rollback = !valid || (cachedFormat != nil && cachedFormat != format)
      || (common.map { !$0.starts(with: cachedTokens) } ?? false)
    if rollback { clear() }
    cachedFormat = format
    cachedStart = engine.tokenizer.prefixTokens(for: format).count
    return rollback
  }

  public func prefillPrefix(committedWords: [String], format: Qwen35Format) throws {
    try engine.lock.withLock {
      try autoreleasepool {
        let ids = Self.safeCommittedTokens(committedWords: committedWords, format: format,
                                           tokenizer: engine.tokenizer)
        guard ids.count <= 256 else { throw Olmo2Error("OLMo prefix exceeds the token budget") }
        _ = prepare(format, common: ids[...])
        guard ids.count > cachedTokens.count else { return }
        _ = try advanceAndScore([(ids, cachedStart)], target: ids.count, prefill: true)
      }
    }
  }

  public func score(candidates: [String], format: Qwen35Format, includeSuffix: Bool = true,
                    commitCommittedWords: [String]? = nil) throws -> [Double] {
    try runIncremental(candidates, format: format, includeSuffix: includeSuffix,
                       commitCommittedWords: commitCommittedWords).scores
  }

  func runIncremental(_ candidates: [String], format: Qwen35Format, includeSuffix: Bool = true,
                      commitCommittedWords: [String]? = nil) throws -> IncrementalRun {
    guard candidates.count <= 64, candidates.allSatisfy({ $0.utf8.count <= 4096 }) else {
      throw Olmo2Error("OLMo turn exceeds the candidate budget")
    }
    return try engine.lock.withLock {
      try autoreleasepool {
        let sequences = candidates.map {
          engine.tokenizer.sequence($0, format: format, includeSuffix: includeSuffix)
        }
        let indices = sequences.indices.filter { sequences[$0].ids.count > sequences[$0].start }
        let scored = indices.map { sequences[$0] }
        let shortest = scored.map { $0.ids.count }.min() ?? 0
        let common = scored.first.map { first in
          var count = shortest
          for (ids, _) in scored.dropFirst() {
            for i in 0..<count where ids[i] != first.ids[i] {
              count = i
              break
            }
          }
          return first.ids.prefix(count)
        }
        let rolledBack = prepare(format, common: common)
        let length = cachedTokens.count
        var target = length
        if let words = commitCommittedWords, let common {
          let safe = Self.safeCommittedTokens(committedWords: words, format: format, tokenizer: engine.tokenizer)
          let limit = min(safe.count, common.count, shortest - 1, 256)
          // Also compare a shared terminal token excluded by the node limit.
          if limit > length && common.starts(with: safe.prefix(common.count)) { target = limit }
        }
        let key = MemoKey(format: format, includeSuffix: includeSuffix, paths: sequences.map { $0.ids })
        if target == length, let hit = memo[key] {
          return IncrementalRun(scores: hit.scores, tokens: hit.tokens, nodes: 0, rows: 0, gpuMs: 0,
                                cacheHitTokens: scored.isEmpty ? 0 : length, advancedTokens: 0,
                                rolledBack: false, memoHit: true)
        }
        var tokens = [[Float]](repeating: [], count: candidates.count)
        var nodes = 0, rows = 0, gpuMs = 0.0
        if !scored.isEmpty {
          let prefix = cachedTokenLogProbs
          let tail = try advanceAndScore(scored, target: target)
          for (index, terms) in zip(indices, tail.tokens) { tokens[index] = prefix + terms }
          nodes = tail.nodes
          rows = tail.rows
          gpuMs = tail.gpuMs
        }
        let scores = tokens.map { terms in terms.isEmpty ? -50.0 : terms.reduce(0.0) { $0 + Double($1) } }
        let result = IncrementalRun(scores: scores, tokens: tokens, nodes: nodes, rows: rows, gpuMs: gpuMs,
                                    cacheHitTokens: scored.isEmpty ? 0 : length, advancedTokens: target - length,
                                    rolledBack: rolledBack, memoHit: false)
        if memo.count >= 128 { memo.removeAll(keepingCapacity: true) }
        memo[key] = result
        return result
      }
    }
  }

  private func advanceAndScore(_ scored: [(ids: [Int], start: Int)], target: Int,
                               prefill: Bool = false) throws -> Olmo2MetalEngine.Run {
    let length = cachedTokens.count, delta = target - length
    // The first scored path inserts the entire common chain at rows
    // 0..<delta before any branch. Only explicit prefill needs a final node.
    let trie = try Qwen35Trie(scored, prefixLength: length, includeLastNode: prefill)
    guard delta >= 0, delta <= trie.nodes.count, target <= 256 else {
      throw Olmo2Error("Invalid OLMo prefix advance")
    }
    if delta > 0 { valid = false }
    let tail = try engine.execute(trie, cache: cache, prefixLength: length, advancing: delta)
    if delta > 0 {
      // execute has checked every submitted command and every score.
      cachedTokens = Array(scored[0].ids.prefix(target))
      cachedTokenLogProbs += tail.tokens[0].prefix(target - max(length, cachedStart))
      valid = true
    }
    return tail
  }
}

// Build with the Studio app sources when using its scoring protocols.
#if OLMO2_STUDIO
extension Olmo2MetalEngine: ExternalTurnRescorer {}
extension Olmo2PrefixSession: IncrementalTurnRescorer {
  func score(candidates: [String], format: Qwen35Format) throws -> [Double] {
    try score(candidates: candidates, format: format, includeSuffix: true)
  }

  func scoreIncremental(candidates: [String], format: Qwen35Format, includeSuffix: Bool,
                        commitCommittedWords: [String]?) throws -> [Double] {
    try score(candidates: candidates, format: format, includeSuffix: includeSuffix,
              commitCommittedWords: commitCommittedWords)
  }
}
#endif
