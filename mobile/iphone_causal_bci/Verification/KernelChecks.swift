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
    guard let excluded = (eos + 1..<v).last(where: { $0 != wait })
    else { throw BenchError("Search diagnostics need an excluded vocabulary row") }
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
        // A suppressed language/timestamp row dominates the denominator.
        // Dropping it from the projection changes confidence even if IDs match.
        [row([a: 6, b: 5, c: 4, excluded: 12]), repeatRow(stop)],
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
    // The first two candidates are viable in one case, only the first
    // in the other. Compare the bound with unpruned three-way search.
    for dropped in [1, 2] {
      let rows = [
        row([a: 6, b: dropped == 1 ? 5.5 : 1, c: 0, eos: 5]),
        Array(repeating: stop, count: 3).flatMap { $0 },
      ]
      let full = try session.replayScoresForVerification(rows, beam: 3, final: true)
      let kept = try session.replayScoresForVerification(rows, beam: 3, final: true, prune: true)
      guard session.gpu.control.u32[28] == UInt32(dropped), session.gpu.control.u32[25] == 0,
        kept.ids == full.ids, kept.logProbs == full.logProbs
      else { throw BenchError("Terminal bound changed a viable beam") }
      checks += 1
    }
    return checks
  }

  // Compare actual bytes, including ties, zero heads, multiple frames,
  // asymmetric K/V scales, odd head widths, beam slots and a pinned sink.
  static func cacheCodec(_ session: MetalSession) throws -> Int {
    let gpu = session.gpu
    let d = session.m.dModel, heads = session.m.nHeads, hd = d / heads
    let maximumCode: Float = gpu.q11 ? 1023 : 127
    let payload = gpu.q11 ? 88 : hd
    let stride = 2 * heads * (payload + gpu.scaleBytes)
    let src = try gpu.buffer(3 * 3 * d * 4, "KV codec input", shared: true)
    let dst = try gpu.buffer(3 * 4 * stride, "KV codec output", shared: true)
    let pattern: [Float] = [maximumCode, -maximumCode, 2.5, 1.5, -2.5, -1.5, 0.5, -0.5, 0, 63.375]
    let scales: [Float] = [0, 1, 0.125, 2, 1.0 / 256, 0.03125]
    for slot in 0..<3 {
      let values = src.fp32.advanced(by: (3 * slot + 1) * d)
      for i in 0..<(2 * d) {
        values[i] = pattern[(i % hd) % pattern.count] * scales[(slot + i / hd) % scales.count]
      }
    }
    memset(dst.contents(), 0x55, dst.length)
    gpu.control.u32[0] = 0
    try gpu.submit("Verify KV packing") { e in
      e.setComputePipelineState(gpu.programs["appendKVPacked"]!)
      e.bind(src, 0)
      e.bind(dst, 1)
      // Ring address 5 in a four-position cache with one sink maps to 2.
      e.args([d, heads, 0, 4, 3, 5, 3, 1, 6, 1, 0, 4, 0], 2)
      e.groups((64 * heads + 127) / 128, 3, threads: 128)
    }
    let bytes = dst.contents().assumingMemoryBound(to: Int8.self)
    for i in 0..<dst.length where i / (3 * stride) != 2 {
      guard bytes[i] == 0x55 else { throw BenchError("Packed KV wrote outside the intended ring slots") }
    }
    for slot in 0..<3 {
      let values = src.fp32.advanced(by: (3 * slot + 1) * d)
      let row = dst.contents().advanced(by: stride * (6 + slot))
      let factors = row.advanced(by: 2 * payload * heads).assumingMemoryBound(to: Float16.self)
      let span = hd / gpu.blocksPerHead
      for block in 0..<(2 * d / span) {
        let head = block * span / hd
        let indices = block * span..<(block + 1) * span
        let maximum = indices.reduce(Float(0)) { max($0, abs(values[$1])) }
        let factor = Float16(maximum / maximumCode)
        guard factors[block].bitPattern == factor.bitPattern else { throw BenchError("Packed KV scale mismatch") }
        for i in indices {
          let q = factor > 0 ? (values[i] / Float(factor)).rounded(.toNearestOrEven) : 0
          let src = row.advanced(by: head * payload).assumingMemoryBound(to: UInt8.self)
          guard MetalCache.code(src, i % hd, wide: gpu.q11) == Int(max(-maximumCode, min(maximumCode, q))) else {
            throw BenchError("Packed KV code mismatch")
          }
        }
      }
    }
    return 6 * d
  }

  // Check the fast encoder and stacked cross projection against an
  // independently materialized FP32 projection, then CPU rounding. Start
  // four rows before a page boundary. Include both K/V heads, all decoder
  // layers, every encoder bit width, and a partial final cross tile.
  static func projectedCache(_ session: MetalSession) throws -> Int {
    let gpu = session.gpu, m = session.m
    guard gpu.projectsIntoCache else { return 0 }
    let d = m.dModel, hd = d / m.nHeads
    let start = m.maxSourcePositions >= 272 ? 252 : min(124, m.maxSourcePositions - 16)
    let x = try gpu.buffer(16 * d * 4, "Projection codec inputs", shared: true)
    for i in 0..<(16 * d) { x.fp32[i] = Float((i * 47 + i / 13) % 103 - 51) / 32 }
    var checked = 0
    func compare(_ key: String, cross: Bool) throws {
      let rows = gpu.weights[key]!.spec.rows
      // A striped output has a different accumulation order.
      guard rows > 1024 else { return }
      let count = cross ? 13 : 16
      let layers = cross ? session.spec.nDecLayers : 1
      let compact = cross ? session.options.kv.packsCross : session.options.kv.packsEncoder
      let cache = MetalCache(gpu, m, layers: layers, packed: compact, label: "Projection codec cache")
      try cache.reserve(start + count)
      if cache.page > 0 && start == 252 {
        // Retire the third page after a short turn. The same table and
        // surviving pages must also work for a subsequent longer turn.
        let table = cache.buffer(0)
        let addresses = table.contents().assumingMemoryBound(to: UInt64.self)
        let first = addresses[0], second = addresses[1]
        guard cache.trim(after: 16) == cache.page * layers * cache.rowBytes,
          cache.capacity == 2 * cache.page, addresses[2] == 0, cache.trim(after: 16) == 0 else {
          throw BenchError("Unexpected source page retention after a short turn")
        }
        try cache.reserve(start + count)
        guard cache.buffer(0) === table, addresses[0] == first, addresses[1] == second,
          addresses[2] != 0, addresses[2] == cache.buffers[2].gpuAddress else {
          throw BenchError("Stale page table after source regrowth")
        }
      }
      let ref = try gpu.buffer(16 * rows * 4, "Materialized FP32 projection", shared: true)
      let query = try gpu.buffer(16 * 3 * d * 4, "Fused Q projection", shared: true)
      gpu.control.u32[0] = 0
      try gpu.submit("Verify direct cache projection") { e in
        gpu.linear(e, key, x, ref, 16)
        if !cross { cache.use(e, write: true) }
        _ = gpu.projectCache(e, name: key, input: x, query: query, cache: cache,
                             m: m, layer: cross ? nil : 0, start: start, count: count)
      }
      for t in 0..<count {
        let frame = ref.fp32.advanced(by: t * rows)
        if !cross {
          guard memcmp(frame, query.fp32.advanced(by: t * rows), d * 4) == 0 else {
            throw BenchError("Fused query projection mismatch")
          }
        }
        for layer in 0..<layers {
          let first = cross ? layer * 2 * d : d
          let decoded = cache.read(layer: layer, time: start + t)
          for h in 0..<(2 * m.nHeads) {
            try cache.checkHead(layer: layer, time: start + t, head: h,
                                reference: UnsafePointer(frame.advanced(by: first + h * hd)), decoded: decoded)
            checked += hd
          }
        }
      }
    }
    var widths = Set<Int>()
    for layer in 0..<session.spec.nEncLayers {
      let key = "enc." + String(layer) + ".qkv"
      if widths.insert(gpu.weights[key]!.spec.bits).inserted { try compare(key, cross: false) }
    }
    try compare("cross_kv", cross: true)
    return checked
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
