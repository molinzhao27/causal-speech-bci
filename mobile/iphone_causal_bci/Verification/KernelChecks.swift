import Foundation
import Metal

// Feed a prescribed sequence of FP16 score rows into the original Accelerate
// search and the GPU reductions. This isolates search errors from model error.
private final class FixedLogits: V2dLogits {
  let searchSpace: V2dSearchSpace
  let meta: V2dTokens
  private let rows: [[Float16]]
  private let buffer: UnsafeMutablePointer<Float16>
  private var index = 0

  init(_ session: MetalSession, rows: [[Float16]]) {
    self.rows = rows
    meta = session.meta
    searchSpace = V2dSearchSpace(meta: meta, vocabulary: session.m.vocabSize, cache: session.m.cacheSize)
    buffer = .allocate(capacity: 3 * session.m.vocabSize)
  }
  deinit { buffer.deallocate() }

  private func next() throws -> UnsafePointer<Float16> {
    guard index < rows.count else { throw BenchError("Missing fixture logits") }
    buffer.update(from: rows[index], count: rows[index].count)
    index += 1
    return UnsafePointer(buffer)
  }
  func prefill(_ ids: [Int], beam: Int) throws -> UnsafePointer<Float16> { try next() }
  func step(_ tokens: SIMD3<Int32>, parents: SIMD3<Int32>, beam: Int) throws -> UnsafePointer<Float16> {
    try next()
  }
}

enum KernelChecks {
  static func search(_ session: MetalSession) throws -> Int {
    let m = session.m
    let meta = session.meta
    let mask = Set(meta.suppressTokens + meta.beginSuppressTokens)
    let candidates = Array((0..<meta.eosId).filter { !mask.contains($0) }.prefix(10))
    guard candidates.count >= 8, meta.prefixTokens.count + 4 <= m.cacheSize else {
      throw BenchError("Search diagnostics need eight lexical tokens and four decode positions")
    }
    let v = m.vocabSize
    let a = candidates[0]
    let b = candidates[1]
    let c = candidates[2]
    let eos = meta.eosId
    let wait = meta.waitId
    func row(_ scores: [Int: Float16]) -> [Float16] {
      var out = [Float16](repeating: -15, count: v)
      for (id, score) in scores { out[id] = score }
      return out
    }
    let stop = row([eos: 8])
    let tied = row(Dictionary(uniqueKeysWithValues: candidates.map { ($0, Float16(5)) }))
    var masked = row([a: 6, b: 5, c: 4, eos: 3])
    for t in mask where t >= 0 && t < meta.eosId { masked[t] = 9 }
    // The first EOS is better in absolute score than a later greedy stop.
    // Greedy must keep every selected token even if that terminal scored higher.
    let later = row([a: 5, b: 5, c: 5, eos: 4.99])
    var checks = 0
    for beam in [1, 3] {
      func repeatRow(_ value: [Float16]) -> [Float16] { Array(repeating: value, count: beam).flatMap { $0 } }
      let cases = [
        [later, repeatRow(later), repeatRow(stop)],
        [row([a: 4, wait: 5]), repeatRow(stop)],
        [row([a: 5, eos: 5, wait: 5]), repeatRow(stop)],
        [masked, repeatRow(row([b: 8])), repeatRow(stop)],
        [tied, repeatRow(tied), repeatRow(stop)],
        [row([a: 6, b: 5, c: 4]), repeatRow(row([b: 6, a: 5, c: 4]))],
        [row([a: 6, b: 5.9, c: 5.8]), beam == 1 ? stop : tied + row([b: 9]) + row([c: 9]), repeatRow(stop)],
      ]
      for final in [true, false] {
        for (i, rows) in cases.enumerated() {
          let ref = try FixedLogits(session, rows: rows).search(
            committed: [], beam: beam, final: final, maxTokens: rows.count)
          let got = try session.replayScoresForVerification(rows, beam: beam, final: final)
          guard got.ids == ref.ids,
            zip(got.logProbs, ref.logProbs).allSatisfy({ abs($0 - $1) < 2e-5 })
          else {
            throw BenchError(
              "Fixed scores disagree for case \(i) at beam \(beam), final \(final) (\(got.ids) vs \(ref.ids))")
          }
          checks += 1
        }
      }
    }
    for beam in 2...8 {
      let rows = [
        row([a: 9]), Array(repeating: row([b: 9]), count: beam).flatMap { $0 },
        Array(repeating: stop, count: beam).flatMap { $0 },
      ]
      let got = try session.replayScoresForVerification(rows, beam: beam, final: true)
      guard got.ids == [a, b] else { throw BenchError("Incorrect wide beam path") }
      checks += 1
    }
    return checks
  }

  // Command-buffer GPU timestamps, with repeated dispatches per sample to
  // amortize startup. Inputs are deterministic and weights come from the pack.
  // These hot-cache microbenchmarks are distinct from end-to-end wall times.
  static func profile(_ session: MetalSession, samples: Int) throws -> [String: [String: Double]] {
    let gpu = session.gpu
    var result = [String: [String: Double]]()
    gpu.control.u32[0] = 0
    let layers = ["vocab", "dec.0.qkv", "dec.0.fc1", "dec.0.fc2", "dec.0.out", "cross_kv", "down.0.0"]
    for name in layers {
      guard let w = gpu.weights[name] else { continue }
      let s = w.spec
      let src = try gpu.buffer(4 * 16 * s.cols, "Microbenchmark input", shared: true)
      let dst = try gpu.buffer(4 * 16 * s.rows, "Microbenchmark output")
      for i in 0..<(16 * s.cols) { src.fp32[i] = Float(i % 97) / 97 - 0.5 }
      for batch in name == "vocab" ? [1, 3, 8] : (name.hasPrefix("dec.") ? [1, 3, 8, 16] : [16]) {
        let count = max(2, min(48, 16_000_000 / s.bytes))
        var ts = [Double]()
        for i in 0...samples {
          let time = try gpu.submit("Benchmark " + name) { e in
            for _ in 0..<count { gpu.linear(e, name, src, dst, batch) }
          }
          if i > 0 { ts.append(time * 1000 / Double(count)) }
        }
        ts.sort()
        let median = ts[ts.count / 2]
        result[name + "@" + String(batch)] = [
          "median_us": median, "p95_us": ts[(ts.count - 1) * 95 / 100],
          "packed_bytes": Double(s.bytes), "logical_GB_per_s": Double(s.bytes) / max(0.001, median * 1000),
        ]
      }
    }
    for b in [1, 3, 8] {
      result["lm_staged@" + String(b)] = try session.profileProjection(b, staged: true, samples: samples)
      result["lm_fused@" + String(b)] = try session.profileProjection(b, staged: false, samples: samples)
    }
    return result
  }
}
