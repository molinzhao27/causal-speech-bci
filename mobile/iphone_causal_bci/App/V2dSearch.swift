import Accelerate
import Foundation

public struct V2dHypothesis {
  public enum Stop { case wait, eos }
  public let ids: [Int]
  public let logProbs: [Double]
  /// Stop evidence for the winning path only. A length cap has no terminal.
  public internal(set) var stop: Stop? = nil
}

// Fixed workspace for vocabulary reduction and beam ancestry. Slots 0...2 and 3...5
// alternate generations; slot 6 preserves the best terminal independently of live beams.
final class V2dSearchSpace {
  let vocab, cache: Int
  let allowed: [Bool], initial: [Bool]
  private var shifted, exponentials: [Float]
  private var path: [Int], probabilities: [Double]
  private var logSum: Float = 0

  init(meta: V2dTokens, vocabulary: Int, cache: Int) {
    vocab = vocabulary
    self.cache = cache
    let suppressed = Set(meta.suppressTokens)
    let first = Set(meta.beginSuppressTokens)
    allowed = (0..<vocab).map { $0 < meta.eosId && !suppressed.contains($0) }
    initial = (0..<vocab).map { $0 < meta.eosId && !suppressed.contains($0) && !first.contains($0) }
    shifted = Array(repeating: 0, count: vocab)
    exponentials = Array(repeating: 0, count: vocab)
    path = Array(repeating: 0, count: 7 * cache)
    probabilities = Array(repeating: 0, count: 7 * cache)
  }

  func prepare(_ input: UnsafePointer<Float16>) throws {
    var src = vImage_Buffer(
      data: UnsafeMutableRawPointer(mutating: input), height: 1, width: UInt(vocab),
      rowBytes: 2 * vocab)
    try shifted.withUnsafeMutableBufferPointer { vals in
      let x = vals.baseAddress!
      var dst = vImage_Buffer(data: x, height: 1, width: UInt(vocab), rowBytes: 4 * vocab)
      guard vImageConvert_Planar16FtoPlanarF(&src, &dst, 0) == kvImageNoError else {
        throw BenchError("Invalid FP16 logits")
      }
      var maximum: Float = 0
      vDSP_maxv(x, 1, &maximum, vDSP_Length(vocab))
      var shift = -maximum
      vDSP_vsadd(x, 1, &shift, x, 1, vDSP_Length(vocab))
      var n = Int32(vocab)
      vvexpf(&exponentials, x, &n)
      var total: Float = 0
      vDSP_sve(exponentials, 1, &total, vDSP_Length(vocab))
      guard total.isFinite && total > 0 else { throw BenchError("Nonfinite decoder logits") }
      logSum = log(total)
    }
  }
  func lp(_ id: Int) -> Double { Double(shifted[id] - logSum) }

  func greedy(first: Bool, eos: Int, wait: Int?) -> Int {
    let mask = first ? initial : allowed
    var best = eos
    for id in 0..<eos where mask[id] {
      if shifted[id] > shifted[best] || (shifted[id] == shifted[best] && id < best) { best = id }
    }
    if let wait, shifted[wait] > shifted[best] { best = wait }
    return best
  }

  func topThree(first: Bool) -> SIMD3<Int32> {
    let mask = first ? initial : allowed
    // Three-element partial-sort heap. Preserve the CPU PyTorch/libc++ ordering on FP16 ties.
    var ids = SIMD3<Int32>(0, 1, 2)
    func value(_ i: Int32) -> Float { mask[Int(i)] ? shifted[Int(i)] - logSum : -.infinity }
    func sift(_ ids: inout SIMD3<Int32>) {
      let child = value(ids[1]) > value(ids[2]) ? 2 : 1
      if value(ids[child]) <= value(ids[0]) {
        let old = ids[0]
        ids[0] = ids[child]
        ids[child] = old
      }
    }
    sift(&ids)
    for i in 3..<vocab where mask[i] && shifted[i] - logSum > value(ids[0]) {
      ids[0] = Int32(i)
      sift(&ids)
    }
    let first = value(ids[1]) > value(ids[2]) ? 1 : 2
    return SIMD3(ids[first], ids[3 - first], ids[0])
  }

  func copy(from: Int, to: Int, length: Int) {
    for i in 0..<length {
      path[to * cache + i] = path[from * cache + i]
      probabilities[to * cache + i] = probabilities[from * cache + i]
    }
  }
  func put(slot: Int, index: Int, token: Int, lp: Double) {
    path[slot * cache + index] = token
    probabilities[slot * cache + index] = lp
  }
  func result(committed: [Int], slot: Int, length: Int, stop: V2dHypothesis.Stop? = nil) -> V2dHypothesis {
    let range = (slot * cache)..<(slot * cache + length)
    return V2dHypothesis(
      ids: committed + path[range],
      logProbs: Array(repeating: 0, count: committed.count) + probabilities[range], stop: stop)
  }
}

protocol V2dLogits {
  var searchSpace: V2dSearchSpace { get }
  var kernels: V2dKernelSession? { get }
  var kernelReady: Bool { get }
  var meta: V2dTokens { get }
  func prefill(_ ids: [Int], beam: Int) throws -> UnsafePointer<Float16>
  func step(_ tokens: SIMD3<Int32>, parents: SIMD3<Int32>, beam: Int) throws -> UnsafePointer<
    Float16
  >
}

extension CausalStreamingEngine.V2d: V2dLogits {}

extension V2dLogits {
  var kernels: V2dKernelSession? { nil }
  var kernelReady: Bool { false }

  func search(committed: [Int], beam: Int, final: Bool, maxTokens: Int) throws -> V2dHypothesis {
    guard (kernels != nil ? (1...8).contains(beam) : beam == 1 || beam == 3), maxTokens <= searchSpace.cache - meta.prefixTokens.count,
      maxTokens > 0, committed.count <= maxTokens,
      committed.allSatisfy({ (0..<searchSpace.vocab).contains($0) })
    else { throw BenchError("Invalid search budget") }
    let w = searchSpace
    let count = maxTokens - committed.count
    guard count > 0 else { return w.result(committed: committed, slot: 0, length: 0) }
    if let kernels {
      guard kernelReady else { throw BenchError("Reset before decoding") }
      return try kernels.search(committed: committed, beam: beam, final: final, maxTokens: maxTokens)
    }
    var logits = try prefill(meta.prefixTokens + committed, beam: beam)
    let eos = meta.eosId
    let wait: Int? = final ? nil : meta.waitId
    if beam == 1 {
      for t in 0..<count {
        try w.prepare(logits)
        let id = w.greedy(first: t == 0 && committed.isEmpty, eos: eos, wait: wait)
        if id == eos || id == wait {
          return w.result(committed: committed, slot: 0, length: t, stop: id == eos ? .eos : .wait)
        }
        w.put(slot: 0, index: t, token: id, lp: w.lp(id))
        if t + 1 < count { logits = try step(SIMD3(repeating: Int32(id)), parents: .zero, beam: 1) }
      }
      return w.result(committed: committed, slot: 0, length: count)
    }

    var bank = 0
    var live = 1
    var bestLength = 0
    var bestStop: V2dHypothesis.Stop?
    var scores = SIMD3<Double>.zero
    var best = -Double.infinity
    let bound = pow(Double(count), 0.2)
    for t in 0..<count {
      let penalty = pow(Double(t + 1), 0.2)
      var ranked = SIMD3<Double>(repeating: -.infinity)
      var tokenLP = SIMD3<Double>.zero
      var ids = SIMD3<Int32>.zero
      var parents = SIMD3<Int32>.zero
      for parent in 0..<live {
        let row = logits.advanced(by: parent * w.vocab)
        try w.prepare(row)
        let stop = max(w.lp(eos), wait.map(w.lp) ?? -.infinity)
        let terminal = (scores[parent] + stop) / penalty
        if terminal > best {
          best = terminal
          bestLength = t
          bestStop = wait.map { row[$0] > row[eos] } == true ? .wait : .eos
          w.copy(from: bank + parent, to: 6, length: t)
        }
        let top = w.topThree(first: t == 0 && committed.isEmpty)
        for k in 0..<3 {
          let id = top[k]
          guard (t == 0 && committed.isEmpty ? w.initial : w.allowed)[Int(id)] else { continue }
          let lp = w.lp(Int(id))
          let sum = scores[parent] + lp
          // Stable parent-major ordering, as in Python's sorted(next_live).
          for slot in 0..<3 where sum > ranked[slot] {
            if slot < 2 {
              for j in stride(from: 2, to: slot, by: -1) {
                ranked[j] = ranked[j - 1]
                ids[j] = ids[j - 1]
                parents[j] = parents[j - 1]
                tokenLP[j] = tokenLP[j - 1]
              }
            }
            ranked[slot] = sum
            ids[slot] = id
            parents[slot] = Int32(parent)
            tokenLP[slot] = lp
            break
          }
        }
      }
      if ranked[0] / bound <= best { break }
      live = 0
      let next = 3 - bank
      for i in 0..<3 where ranked[i].isFinite {
        live += 1
        w.copy(from: bank + Int(parents[i]), to: next + i, length: t)
        w.put(slot: next + i, index: t, token: Int(ids[i]), lp: tokenLP[i])
      }
      if t + 1 == count { return w.result(committed: committed, slot: next, length: count) }
      for i in live..<3 {
        ids[i] = ids[live - 1]
        parents[i] = parents[live - 1]
      }
      logits = try step(ids, parents: parents, beam: 3)
      bank = next
      scores = ranked
    }
    return w.result(committed: committed, slot: 6, length: bestLength, stop: bestStop)
  }

  func scoreTail(committed: [Int], tail: ArraySlice<Int>, beam: Int = 1) throws -> Double {
    guard meta.prefixTokens.count + committed.count + tail.count <= searchSpace.cache,
      tail.allSatisfy({ (0..<searchSpace.vocab).contains($0) }),
      committed.allSatisfy({ (0..<searchSpace.vocab).contains($0) }) else { throw BenchError("Invalid forced tail") }
    if let kernels {
      guard kernelReady else { throw BenchError("Reset before scoring") }
      return try kernels.scoreTail(committed: committed, tail: tail)
    }
    var logits = try prefill(meta.prefixTokens + committed, beam: beam)
    var total = 0.0
    for token in tail {
      try searchSpace.prepare(logits)
      total += searchSpace.lp(token)
      logits = try step(SIMD3(repeating: Int32(token)), parents: .zero, beam: beam)
    }
    try searchSpace.prepare(logits)
    return (total + searchSpace.lp(meta.waitId)) / Double(tail.count + 1)
  }
}

enum V2dPolicy: String, CaseIterable, Codable {
  case confidence = "confla3_075_hyst015"
  case la3, unconstrained

  var displayName: String {
    switch self {
    case .confidence: "Confidence LA-3"
    case .la3: "LA-3"
    case .unconstrained: "Unconstrained"
    }
  }
}

struct V2dDisplay {
  let policy: V2dPolicy
  var committed = [Int](), display = [Int]()
  private var recent = [[Int]]()
  init(_ policy: V2dPolicy) { self.policy = policy }

  // word_start includes intervening separators, following token_word_boundaries.
  static func spans(_ ids: [Int], tokenizer: BPETokenizer) -> [Range<Int>] {
    var spans = [Range<Int>]()
    var previous = [String]()
    var start = 0
    for i in ids.indices {
      let words = normalizedWords(tokenizer.text(Array(ids[...i])))
      if words.count > previous.count {
        if !previous.isEmpty {
          spans.append(start..<i)
          start = i
        }
        for _ in words.dropFirst(previous.count).dropLast() {
          spans.append(start..<i + 1)
          start = i + 1
        }
        previous = words
      } else if let last = previous.last, let current = words.last, last != current {
        previous = words
      }
    }
    if !previous.isEmpty { spans.append(start..<ids.count) }
    return spans
  }

  mutating func update(
    _ hyp: V2dHypothesis, final: Bool, tokenizer: BPETokenizer,
    score: (ArraySlice<Int>) throws -> Double
  ) throws {
    guard hyp.ids.starts(with: committed), hyp.logProbs.count == hyp.ids.count else {
      throw BenchError("Decoder violated committed prefix")
    }
    if final {
      committed = hyp.ids
      display = hyp.ids
      return
    }
    if policy == .unconstrained {
      display = hyp.ids
      return
    }
    var accept = true
    if policy == .confidence {
      let old = normalizedWords(tokenizer.text(display))
      let candidate = normalizedWords(tokenizer.text(hyp.ids))
      if prefixCount(old, candidate) < old.count {
        let previous = try score(display.dropFirst(committed.count))
        accept = try score(hyp.ids.dropFirst(committed.count)) - previous >= 0.15
      }
    }
    if accept { display = hyp.ids }
    recent.append(hyp.ids)
    if recent.count > 3 { recent.removeFirst() }
    guard recent.count == 3 else { return }
    let limit = recent.map { prefixCount(display, $0) }.min()!
    var end = committed.count
    for span in Self.spans(display, tokenizer: tokenizer).dropLast() where span.upperBound > end {
      guard span.upperBound <= limit else { break }
      if policy == .confidence {
        var sum = 0.0
        var count = 0
        for i in span {
          let normalized = normalizedWords(tokenizer.text([display[i]])).joined(separator: " ")
          if normalized.contains(where: { $0 != " " && $0 != "-" && $0 != "'" }) {
            sum += hyp.logProbs[i]
            count += 1
          }
        }
        if count == 0 || sum < log(0.75) * Double(count) { break }
      }
      end = span.upperBound
    }
    committed = Array(display.prefix(end))
  }
}
