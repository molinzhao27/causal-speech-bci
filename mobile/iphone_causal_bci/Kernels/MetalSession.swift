import Foundation
import Metal

// A session has a single owner. The queue is serialized and all GPU work has
// completed when control returns to the caller. Encoder and decoder scratch is
// reused, but self, cross and encoder KV have independent lifetimes.
final class MetalSession: V2dKernelSession {
  let m: V2dManifest
  let spec: MetalSpec
  let meta: V2dTokens
  let gpu: MetalContext
  let metrics = V2dKernelMetrics()
  var stepsPerSubmission = 1
  var allocatedBytes: Int { gpu.device.currentAllocatedSize }
  var selfKVBytes: Int { selfKV.length }

  private let frontend: MetalFrontend?
  private let encoderKV: MTLBuffer?
  private let liveKV: MTLBuffer
  private var selfKV: MTLBuffer
  private var beamSlots = 1
  private var revisionKV: MTLBuffer?
  private var revisionLength = 0, revisionOnly = false
  private var offset = 0, reservedEnd = 0
  private var aliases: (V2dBuffer, V2dBuffer, MTLBuffer, MTLBuffer)?
  private let x, normalized, qkv, attended, parts, ff, crossProjection, ctc, blanks: MTLBuffer
  private let prompt, positions, allowed, logits, tiles, top, targets, scores, ancestry, path: MTLBuffer
  var blank: UnsafePointer<Float16> { UnsafePointer(blanks.fp16) }
  private var tileCount: Int { (m.vocabSize + 127) / 128 }

  init(
    _ m: V2dManifest, directory: URL, meta: V2dTokens, positions dec: [Float16],
    day: [String: V2dBuffer], encoderPositions: V2dBuffer?
  ) throws {
    self.m = m
    let spec = m.metal!
    self.spec = spec
    self.meta = meta
    let g = try MetalContext(m, directory: directory)
    gpu = g
    // Prefill matrix loads round B up to 16. Padded scratch rows are never
    // written into KV, scored, normalized or mixed into a valid row.
    let c = m.cacheSize
    let d = m.dModel
    let v = m.vocabSize
    let n = ((c + 15) / 16) * 16
    let perLayer = 4 * m.maxSourcePositions * d
    liveKV = try g.buffer(perLayer * spec.nDecLayers, "Live cross KV", shared: true)
    selfKV = try g.buffer(4 * spec.nDecLayers * c * d, "Decoder KV")
    encoderKV = m.pureMetal ? try g.buffer(perLayer * spec.nEncLayers, "Encoder KV", shared: true) : nil
    x = try g.buffer(4 * n * d, "Residual")
    normalized = try g.buffer(4 * n * d, "Normalized", shared: true)
    qkv = try g.buffer(12 * n * d, "Queries and new KV")
    attended = try g.buffer(4 * n * d, "Attention")
    let matrixTiles =
      d / m.nHeads == 64 && m.maxSourcePositions <= 4096
      ? m.nHeads * 16 * ((m.maxSourcePositions + 31) / 32) : 0
    parts = try g.buffer(4 * max(1024, matrixTiles) * (d / m.nHeads + 2), "Flash attention partitions")
    ff = try g.buffer(4 * n * max(spec.ffnDim, spec.decoderFfnDim), "FFN")
    crossProjection = try g.buffer(m.pureMetal ? 16 * 8 * d * spec.nDecLayers : 4, "New cross KV")
    ctc = try g.buffer(4 * 16 * spec.ctcClasses, "CTC")
    blanks = try g.buffer(32, "Blank probabilities", shared: true)
    prompt = try g.buffer(4 * c, "Prompt", shared: true)
    positions = try g.buffer(2 * c * d, "Token positions", shared: true)
    let pos = positions.fp16
    dec.withUnsafeBufferPointer { pos.update(from: $0.baseAddress!, count: c * d) }
    allowed = try g.buffer(v, "Lexical eligibility", shared: true)
    let mask = allowed.contents().assumingMemoryBound(to: UInt8.self)
    let suppressed = Set(meta.suppressTokens)
    let initial = Set(meta.beginSuppressTokens)
    for id in 0..<v {
      mask[id] = id >= meta.eosId || suppressed.contains(id) ? 0 : (initial.contains(id) ? 1 : 3)
    }
    logits = try g.buffer(4 * v * 8, "LM projection")
    tiles = try g.buffer(72 * 8 * ((v + 127) / 128), "Local candidates")
    top = try g.buffer(72 * 8, "Row candidates")
    targets = try g.buffer(4 * c, "Forced tokens", shared: true)
    scores = try g.buffer(4 * c, "Forced log probabilities", shared: true)
    ancestry = try g.buffer(4 * c * 16, "Beam ancestry", shared: true)
    path = try g.buffer(8 * c * 17, "Beam paths", shared: true)
    frontend = try encoderPositions.map { try MetalFrontend(m, gpu: g, day: day, positions: $0) }
  }

  private func seed(
    _ dst: MTLBuffer, _ prefix: String, _ layers: Int,
    _ sinks: [String: NumpyTensor]
  ) {
    let d = m.dModel
    let h = m.nHeads
    let hd = d / h
    let s = m.prefixSinkBins
    for (axis, key) in ["k", "v"].enumerated() {
      sinks[prefix + "_" + key + "_cache"]!.bytes.withUnsafeBytes { raw in
        let src = raw.bindMemory(to: Float16.self).baseAddress!
        for layer in 0..<layers {
          for t in 0..<s {
            let row = dst.fp16.advanced(by: ((layer * m.maxSourcePositions + t) * 2 + axis) * d)
            for head in 0..<h {
              let base = ((layer * h + head) * s + t) * hd
              row.advanced(by: head * hd).update(from: src.advanced(by: base), count: hd)
            }
          }
        }
      }
    }
  }

  func reset(sinks: [String: NumpyTensor], revisionOnly: Bool) throws {
    endRevision()
    self.revisionOnly = revisionOnly
    offset = m.prefixSinkBins
    reservedEnd = offset
    if revisionOnly {
      aliases = nil
      return
    }
    // Old neural slots lie outside the visible range. Re-seed only the sinks.
    seed(liveKV, "cross", spec.nDecLayers, sinks)
    if let encoderKV { seed(encoderKV, "enc", spec.nEncLayers, sinks) }
    frontend?.reset()
  }

  func endRevision() {
    revisionKV = nil
    revisionLength = 0
  }

  func ingest(_ keys: V2dBuffer, _ values: V2dBuffer, width: Int, count: Int, revision: Bool) throws {
    let k: MTLBuffer
    let v: MTLBuffer
    if !revision, let aliases, aliases.0 === keys, aliases.1 === values {
      k = aliases.2
      v = aliases.3
    } else {
      k = try gpu.alias(keys)
      v = try gpu.alias(values)
      if !revision { aliases = (keys, values, k, v) }
    }
    let dst = try revision && !revisionOnly ? gpu.buffer(liveKV.length, "Revision cross KV") : liveKV
    let base = revision ? 0 : offset
    gpu.control.u32[0] = 0
    let duration = try gpu.submit("Ingest ANE KV") { e in
      e.setComputePipelineState(gpu.programs["ingestANE"]!)
      e.bind(k, 0)
      e.bind(v, 1)
      e.bind(dst, 2)
      e.args(
        [m.dModel, m.nHeads, 0, m.maxSourcePositions, 1, base, count, m.prefixSinkBins, 0, 3, width, 0], 3)
      e.groups((m.dModel + 127) / 128, count, spec.nDecLayers, threads: 128)
    }
    metrics.record(revision ? "revision_ingest" : "ingest_cross_chunk", gpu: duration)
    if revision {
      revisionKV = dst
      revisionLength = count
    } else {
      reservedEnd = offset + width
      offset += count
    }
  }

  func append(_ recording: V2dRecording, start: Int, count: Int) throws {
    guard let frontend, let encoderKV else { throw BenchError("Missing Metal frontend") }
    frontend.fill(recording, start: start, count: count)
    gpu.control.u32[0] = 0
    let duration = try gpu.submit("Causal encoder and cross KV") { e in
      frontend.encode(e, output: x)
      stack(e, encoder: true, kv: encoderKV, n: 16, position: offset, valid: count)
      gpu.norm(e, "enc.ln", x, normalized, 16)
      gpu.linear(e, "cross_kv", normalized, crossProjection, 16)
      e.setComputePipelineState(gpu.programs["ingest"]!)
      e.bind(crossProjection, 0)
      e.bind(liveKV, 1)
      e.args(
        [
          m.dModel, m.nHeads, 0, m.maxSourcePositions, 1, offset, count, m.prefixSinkBins, 0, 3,
          spec.nDecLayers, 0,
        ], 2)
      e.groups((2 * m.dModel + 127) / 128, count, spec.nDecLayers, threads: 128)
      gpu.norm(e, "ctc.ln", spec.ctcTap == "adapter" ? frontend.neural : normalized, attended, 16)
      gpu.linear(e, "ctc", attended, ctc, 16)
      e.setComputePipelineState(gpu.programs["blankProb"]!)
      e.bind(ctc, 0)
      e.bind(blanks, 1)
      e.args([spec.ctcClasses, spec.blankId], 2)
      e.groups(16)
    }
    if count == 16 { metrics.record("causal_step", gpu: duration) }
    reservedEnd = offset + 16
    offset += count
  }

  private func flash(
    _ e: MTLComputeCommandEncoder, _ kv: MTLBuffer, _ args: [Int],
    _ n: Int, _ length: Int, _ bankOffset: Int = 0
  ) {
    let queries = n * m.nHeads
    let matrix =
      m.dModel / m.nHeads == 64 && n <= 16 && args[9] >= 2
      && m.maxSourcePositions <= 4096 && m.maxSourcePositions % 32 == 0 && args[10] <= m.maxSourcePositions
    let splits =
      matrix
      ? (length + 31) / 32 : min(32, max(1, 1024 / queries), (min(length, m.maxSourcePositions) + 63) / 64)
    e.setComputePipelineState(gpu.programs[matrix ? "flashMatrix" : "flash"]!)
    e.bind(qkv, 0)
    e.bind(kv, 1)
    e.bind(ancestry, 2, offset: bankOffset)
    e.bind(splits == 1 ? attended : parts, 3)
    e.args(args, 4)
    if matrix { e.groups(m.nHeads, (n + 7) / 8, splits) } else { e.groups(m.nHeads, n, splits, threads: 128) }
    if splits > 1 {
      e.setComputePipelineState(gpu.programs[matrix ? "mergeMatrix" : "mergeFlash"]!)
      e.bind(parts, 0)
      e.bind(attended, 1)
      e.args([splits], 2)
      e.groups(queries)
    }
  }

  // Both stacks have the same pre-norm residual blocks. Position indexes
  // the absolute encoder stream or the next token slot of the current search.
  private func stack(
    _ e: MTLComputeCommandEncoder, encoder: Bool, kv: MTLBuffer,
    n: Int, position: Int, valid: Int, step: Int = 0
  ) {
    let d = m.dModel
    let h = m.nHeads
    let cache = m.cacheSize
    let capacity = encoder ? m.maxSourcePositions : cache
    let isStep = !encoder && step > 0
    let bankOffset = (step & 1) * 8 * cache * 4
    let visible = revisionKV == nil ? offset : revisionLength
    let end = revisionKV == nil ? reservedEnd : revisionLength
    for layer in 0..<(encoder ? spec.nEncLayers : spec.nDecLayers) {
      let name = (encoder ? "enc." : "dec.") + String(layer) + "."
      gpu.norm(e, name + "self_ln", x, normalized, n)
      gpu.linear(e, name + "qkv", normalized, qkv, n)
      let a = [
        d, h, layer, capacity, encoder ? 1 : beamSlots, position, n, encoder ? m.prefixSinkBins : 0,
        position + valid, encoder ? 2 : (isStep ? 1 : 0), encoder ? position + 16 : 0, cache,
      ]
      e.setComputePipelineState(gpu.programs["appendKV"]!)
      e.bind(qkv, 0)
      e.bind(kv, 1)
      e.args(a, 2)
      e.groups((d * 2 + 127) / 128, n, threads: 128)
      flash(e, kv, a, n, position + valid, bankOffset)
      gpu.linear(e, name + "out", attended, x, n, fusion: 1)
      if !encoder {
        gpu.norm(e, name + "cross_ln", x, normalized, n)
        gpu.linear(e, name + "cross_q", normalized, qkv, n)
        flash(
          e, revisionKV ?? liveKV,
          [d, h, layer, m.maxSourcePositions, 1, 0, n, m.prefixSinkBins, visible, 3, end, cache], n, visible)
        gpu.linear(e, name + "cross_out", attended, x, n, fusion: 1)
      }
      gpu.norm(e, name + "ff_ln", x, normalized, n)
      gpu.linear(e, name + "fc1", normalized, ff, n, fusion: 2)
      gpu.linear(e, name + "fc2", ff, x, n, fusion: 1)
    }
  }

  private func decode(_ e: MTLComputeCommandEncoder, n: Int, position: Int, step: Int, all: Bool = false) {
    let vocab = gpu.weights["vocab"]!
    let s = vocab.spec
    e.setComputePipelineState(gpu.programs["embed"]!)
    e.bind(vocab, 0)
    e.bind(prompt, 1)
    e.bind(positions, 2)
    e.bind(x, 3)
    e.args([s.cols, s.rows, s.stride, s.group, n, step == 0 ? 0 : 1, position], 4)
    e.groups((s.cols + 127) / 128, n)
    stack(e, encoder: false, kv: selfKV, n: n, position: position, valid: step == 0 ? n : 1, step: step)
    let last = step == 0 && !all
    gpu.norm(e, "dec.ln", x, normalized, last ? 1 : n, start: last ? n - 1 : 0)
  }

  private func project(_ e: MTLComputeCommandEncoder, rows: Int, args: [Int], start: Int = 0) {
    if m.dModel % 32 == 0 {
      let vocab = gpu.weights["vocab"]!
      let s = vocab.spec
      e.setComputePipelineState(gpu.projection[rows - 1])
      e.bind(vocab, 0)
      e.bind(normalized, 1)
      e.bind(logits, 2)
      e.args([s.cols, s.rows, s.stride, s.group, rows, 3, start], 3)
      e.bind(allowed, 4)
      e.bind(tiles, 5)
      e.args(args, 6)
      e.bind(targets, 8)
      e.groups(tileCount, threads: 256)
      combine(e, input: logits, rows: rows, args: args)
    } else {
      gpu.linear(e, "vocab", normalized, logits, rows, fusion: 3, start: start)
      reduce(e, input: logits, rows: rows, args: args)
    }
  }

  private func reduce(_ e: MTLComputeCommandEncoder, input: MTLBuffer, rows: Int, args: [Int]) {
    e.setComputePipelineState(gpu.programs["localTop"]!)
    e.bind(input, 0)
    e.bind(allowed, 1)
    e.bind(tiles, 2)
    e.args(args, 3)
    e.groups(tileCount, rows)
    combine(e, input: input, rows: rows, args: args)
  }

  private func combine(_ e: MTLComputeCommandEncoder, input: MTLBuffer, rows: Int, args: [Int]) {
    e.setComputePipelineState(gpu.programs["reduceTop"]!)
    e.bind(input, 0)
    e.bind(allowed, 1)
    e.bind(tiles, 2)
    e.args(args, 3)
    e.bind(top, 4)
    e.bind(targets, 5)
    e.bind(scores, 6)
    e.groups(rows)
  }

  private func expand(_ e: MTLComputeCommandEncoder, args: [Int]) {
    e.setComputePipelineState(gpu.programs["expandBeam"]!)
    e.bind(top, 0)
    e.bind(ancestry, 1)
    e.bind(path, 2)
    e.args(args, 3)
    e.groups(1, threads: 1)
  }

  private func begin(_ ids: [Int], width: Int = 1) throws {
    // No previous search owns a live self cache across a new prompt.
    // Allocate only the greatest beam width actually used in this session.
    guard (1...8).contains(width), (1...8).contains(stepsPerSubmission),
      (1...m.cacheSize).contains(ids.count)
    else { throw BenchError("Invalid Metal prompt") }
    if width > beamSlots {
      selfKV = try gpu.buffer(4 * spec.nDecLayers * m.cacheSize * width * m.dModel, "Decoder KV")
      beamSlots = width
    }
    let state = gpu.control
    memset(state.contents(), 0, state.length)
    state.u32[1] = 1
    state.fp32[6] = -.infinity
    memset(ancestry.contents(), 0, m.cacheSize * 4)
    for (i, id) in ids.enumerated() { prompt.u32[i] = UInt32(id) }
  }

  func scoreTail(committed: [Int], tail: ArraySlice<Int>) throws -> Double {
    let ids = meta.prefixTokens + committed + tail
    try begin(ids)
    for (i, id) in tail.enumerated() { targets.u32[i] = UInt32(id) }
    targets.u32[tail.count] = UInt32(meta.waitId)
    let count = tail.count + 1
    let duration = try gpu.submit("Teacher-forced tail plus WAIT") { e in
      decode(e, n: ids.count, position: 0, step: 0, all: true)
      for i in stride(from: 0, to: count, by: 8) {
        let args = [
          m.vocabSize, meta.eosId, meta.waitId, 1, 0, 0, tileCount, 0, 0, 0, m.cacheSize, i + 1, 0, 0,
        ]
        project(e, rows: min(8, count - i), args: args, start: ids.count - count + i)
      }
    }
    metrics.record("teacher_forced", gpu: duration)
    let sum = (0..<count).reduce(0.0) { $0 + Double(scores.fp32[$1]) }
    guard sum.isFinite else { throw BenchError("Nonfinite Metal tail score") }
    return sum / Double(count)
  }

  func search(committed: [Int], beam: Int, final: Bool, maxTokens: Int) throws -> V2dHypothesis {
    let prefix = meta.prefixTokens + committed
    let budget = maxTokens - committed.count
    try begin(prefix, width: beam)
    let state = gpu.control.u32
    let bound = Int(Float(pow(Double(budget), 0.2)).bitPattern)
    var t = 0
    while t < budget {
      try Task.checkCancellation()
      let end = min(t + (t == 0 ? 1 : stepsPerSubmission), budget)
      let started = clockMs()
      let duration = try gpu.submit(t == 0 ? "Decoder prompt" : "Beam expansion") { e in
        for i in t..<end {
          let rows = i == 0 ? 1 : beam
          let position = prefix.count + i
          decode(e, n: i == 0 ? prefix.count : beam, position: i == 0 ? 0 : position - 1, step: i)
          let args = [
            m.vocabSize, meta.eosId, meta.waitId, beam, i == 0 && committed.isEmpty ? 1 : 0,
            final ? 1 : 0, tileCount, budget, i, position, m.cacheSize, 0,
            Int(Float(pow(Double(i + 1), 0.2)).bitPattern), bound,
          ]
          project(e, rows: rows, args: args)
          expand(e, args: args)
        }
      }
      if metrics.enabled {
        let elapsed = clockMs() - started
        metrics.submissions += 1
        let name = t == 0 ? "prefill" : (stepsPerSubmission > 1 ? "decode_batch" : "decode_step_b\(beam)")
        metrics.record(name, gpu: duration)
        if t == 0 {
          metrics.prefill.append(elapsed)
        } else if stepsPerSubmission > 1 {
          metrics.batched.append(elapsed)
        } else if beam == 1 {
          metrics.step1.append(elapsed)
        } else if beam == 3 {
          metrics.step3.append(elapsed)
        } else if beam == 8 {
          metrics.step8.append(elapsed)
        }
      }
      if state[0] != 0 { break }
      t = end
    }
    return try readResult(committed: committed, budget: budget)
  }

  private func readResult(committed: [Int], budget: Int) throws -> V2dHypothesis {
    let state = gpu.control.u32
    let length = Int(state[3])
    let slot = Int(state[4])
    guard state[0] == 1, length <= budget, slot <= 16 else {
      throw BenchError("Invalid or nonfinite Metal beam result")
    }
    if metrics.enabled { metrics.steps += Int(state[2]) - 1 }
    var ids = committed
    var lp = Array(repeating: 0.0, count: committed.count)
    for i in 0..<length {
      let at = 2 * (slot * m.cacheSize + i)
      let id = Int(path.u32[at])
      let score = path.fp32[at + 1]
      guard id < meta.eosId, score.isFinite else { throw BenchError("Invalid Metal token") }
      ids.append(id)
      lp.append(Double(score))
    }
    return V2dHypothesis(ids: ids, logProbs: lp)
  }
}

#if os(macOS)
  // The production path never maps or reads LM logits. These probes are built
  // only into the Mac verification CLI, with explicit --val-only selection.
  extension MetalSession {
    func replayScoresForVerification(_ rows: [[Float16]], beam: Int, final: Bool) throws -> V2dHypothesis {
      let count = rows.count
      let v = m.vocabSize
      let n = meta.prefixTokens.count
      guard count > 0, count + n <= m.cacheSize else { throw BenchError("Invalid score fixture") }
      try begin(meta.prefixTokens, width: beam)
      let fixture = try gpu.buffer(4 * beam * v, "Score fixture", shared: true)
      for (i, scores) in rows.enumerated() {
        let b = i == 0 ? 1 : beam
        guard scores.count == b * v else { throw BenchError("Invalid score row") }
        for j in scores.indices { fixture.fp32[j] = Float(scores[j]) }
        let args = [
          v, meta.eosId, meta.waitId, beam, i == 0 ? 1 : 0, final ? 1 : 0, tileCount, count, i, n + i,
          m.cacheSize, 0,
          Int(Float(pow(Double(i + 1), 0.2)).bitPattern), Int(Float(pow(Double(count), 0.2)).bitPattern),
        ]
        try gpu.submit("Verify fixed scores") { e in
          reduce(e, input: fixture, rows: b, args: args)
          expand(e, args: args)
        }
        if gpu.control.u32[0] != 0 { break }
      }
      return try readResult(committed: [], budget: count)
    }

    func profileProjection(_ b: Int, staged: Bool, samples: Int) throws -> [String: Double] {
      let args = [m.vocabSize, meta.eosId, meta.waitId, b, 0, 0, tileCount, 1, 0, 0, m.cacheSize, 0, 0, 0]
      gpu.control.u32[0] = 0
      for i in 0..<(b * m.dModel) { normalized.fp32[i] = Float(i % 101) / 101 - 0.5 }
      var times = [Double]()
      for i in 0...samples {
        let duration = try gpu.submit("Measure LM projection with selection") { e in
          for _ in 0..<3 {
            if staged {
              gpu.linear(e, "vocab", normalized, logits, b, fusion: 3)
              reduce(e, input: logits, rows: b, args: args)
            } else {
              project(e, rows: b, args: args)
            }
          }
        }
        if i > 0 { times.append(duration * 1000 / 3) }
      }
      times.sort()
      return ["median_us": times[times.count / 2], "p95_us": times[(times.count - 1) * 95 / 100]]
    }

    func hiddenForVerification(_ count: Int) -> [Float] {
      Array(UnsafeBufferPointer(start: normalized.fp32, count: count * m.dModel))
    }

    func crossForVerification(start: Int, count: Int) -> [Float] {
      var rows = [Float]()
      let width = 2 * m.dModel
      rows.reserveCapacity(count * spec.nDecLayers * width)
      for t in start..<(start + count) {
        let slot = m.prefixSinkBins + t % m.neuralCapacity
        for layer in 0..<spec.nDecLayers {
          let p = liveKV.fp16.advanced(by: (layer * m.maxSourcePositions + slot) * width)
          rows += UnsafeBufferPointer(start: p, count: width).map(Float.init)
        }
      }
      return rows
    }

    // Two successive steps fork and duplicate parents. Return unrounded FP32
    // scores for numerical diagnosis before applying the FP16 search contract.
    func logitsForVerification(_ ids: [Int], tokens: [[Int]], parents: [[Int]]) throws -> [Float] {
      let out = try gpu.buffer(4 * 3 * m.vocabSize, "Logit probe", shared: true)
      try begin(ids, width: tokens.isEmpty ? 1 : 3)
      var values = [Float]()
      for t in 0...tokens.count {
        let n = t == 0 ? 1 : 3
        if t > 0 {
          for b in 0..<n {
            gpu.control.u32[8 + b] = UInt32(tokens[t - 1][b])
            let src = (((t - 1) & 1) * 8 + parents[t - 1][b]) * m.cacheSize
            let dst = ((t & 1) * 8 + b) * m.cacheSize
            for j in 0..<(ids.count + t - 1) { ancestry.u32[dst + j] = ancestry.u32[src + j] }
            ancestry.u32[dst + ids.count + t - 1] = UInt32(b)
          }
        }
        try gpu.submit("Probe prompt and beam logits") { e in
          decode(e, n: t == 0 ? ids.count : n, position: t == 0 ? 0 : ids.count + t - 1, step: t)
          gpu.linear(e, "vocab", normalized, out, n)
        }
        values.append(contentsOf: UnsafeBufferPointer(start: out.fp32, count: n * m.vocabSize))
      }
      return values
    }
  }
#endif
