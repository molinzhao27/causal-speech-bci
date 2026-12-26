import Foundation
import Metal

struct LiveBeamCandidate: Equatable {
  let hypothesis: V2dHypothesis
  let stopLogProb: Double
  let rankScore: Double
  let committedCount: Int

  /// Unpenalized sum of uncommitted lexical log probabilities and the stop.
  var acousticTailSum: Double {
    hypothesis.logProbs.dropFirst(committedCount).reduce(0.0, +) + stopLogProb
  }

  static func == (lhs: Self, rhs: Self) -> Bool {
    lhs.hypothesis.ids == rhs.hypothesis.ids && lhs.hypothesis.logProbs == rhs.hypothesis.logProbs
      && lhs.hypothesis.stop == rhs.hypothesis.stop && lhs.stopLogProb == rhs.stopLogProb
      && lhs.rankScore == rhs.rankScore && lhs.committedCount == rhs.committedCount
  }
}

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
  var captureLiveNBest = false
  private(set) var lastLiveCandidates: [LiveBeamCandidate] = []
  #if os(macOS)
    var verifyDirectOnly = false
  #endif
  private var beamCommands: MetalBeamCommands?
  private var indirectProgramBuilds = 0, indirectProgramResizes = 0, indirectCommandsEncoded = 0
  private var indirectSearches = 0, indirectSteps = 0
  var allocatedBytes: Int { gpu.device.currentAllocatedSize }
  var selfKVBytes: Int { selfKV.bytes }
  let options: MetalOptions
  let telemetry: MetalTelemetry
  let omittedVocabRows: Int
  private var gate: MetalGate
  // Until the first wake the CPU must inspect the causal blank trace.
  // The latch can only clear on reset. After wake no readback is needed
  // between encoder and prompt, in either the gated or shadow run.
  var canJoinArrival: Bool { options.gate == nil || gate.active }
  private let scratch: MetalScratch
  private let frontend: MetalFrontend?
  private let encoderKV: MetalCache?
  private let liveKV, selfKV: MetalCache
  private var revisionKV: MetalCache?
  private var revisionBuilder: (() throws -> MetalRevision)?
  private var revision: MetalRevision?
  private var savedEntries = [MTLBuffer]()
  private var peakEntryBytes = 0
  private var trimmedSourceBytes = 0, trimmedTurns = 0

  func measurements(complete: Bool) -> MetalMeasurements {
    MetalMeasurements(kvCache: options.kv.rawValue, fp32Preprocess: m.dayAffines.dtype == "<f4",
                      requestedGpuSearch: options.gpuSearch, requestedBeamDraft: options.beamDraft,
                      sourcePageBins: liveKV.page, indirectProgramBuilds: indirectProgramBuilds,
                      indirectProgramResizes: indirectProgramResizes,
                      indirectCommandsEncoded: indirectCommandsEncoded,
                      projectedVocabRows: m.vocabSize - omittedVocabRows,
                      encoderKvBytes: encoderKV?.bytes ?? 0,
                      crossKvBytes: liveKV.bytes, sourceCapacity: liveKV.capacity,
                      selfCapacity: selfKV.capacity, scratchBytes: scratch.storage.length,
                      ctcThreshold: options.gate, ctcMinFrames: options.gate == nil ? nil : options.minFrames,
                      ctcGated: options.ctcGated, wakeMaskSha256: telemetry.wakeDigest,
                      gateAudit: complete ? telemetry.audit.summary : nil, gatedArrivals: telemetry.skippedTotal,
                      indirectSearches: indirectSearches, indirectSteps: indirectSteps,
                      active: telemetry.active.summary, silent: telemetry.silent.summary,
                      revisionBeam: telemetry.revisions.isEmpty ? nil : options.revisionBeam,
                      reuseFrontend: options.reuseFrontend, directRevisionKv: gpu.projectTurn != nil,
                      peakEntryBytes: peakEntryBytes, trimmedSourceBytes: trimmedSourceBytes,
                      trimmedTurns: trimmedTurns,
                      revisionEncoderMs: Percentiles(telemetry.revisions),
                      work: complete ? gpu.accounting.summary : nil)
  }
  private var revisionLength = 0, revisionOnly = false
  private var offset = 0, reservedEnd = 0
  private var aliases: (V2dBuffer, V2dBuffer, MTLBuffer, MTLBuffer)?
  private let x, normalized, qkv, parts, ff, crossProjection, ctc, blanks: MTLBuffer
  // A proposal consists exclusively of the previous live arrival's first
  // lexical candidates and their ancestry. Never copy features, scores
  // or KV between arrivals. A child ID alone does not identify a path.
  private struct Child {
    let token, parent: Int
  }
  private var priorPrefix = [Int]()
  private var priorSeeds = [Int]()
  private var priorChildren = [Child]()
  private var afterCommit = [Int]()
  private let prompt, positions, allowed, logits, tiles, top, targets, scores, ancestry, path: MTLBuffer
  var blank: UnsafePointer<Float16> { UnsafePointer(blanks.fp16) }
  var nonblank: UnsafePointer<Float> { UnsafePointer(blanks.fp32 + 8) }
  private var tileCount: Int { (m.vocabSize + 127) / 128 }

  init(
    _ m: V2dManifest, directory: URL, meta: V2dTokens, positions dec: [Float16],
    day: [String: V2dBuffer], encoderPositions: V2dBuffer?, archive: [String: NumpyTensor],
    configuration: SirloinMetalConfiguration? = nil
  ) throws {
    self.m = m
    let spec = m.metal!
    self.spec = spec
    self.meta = meta
    let config: MetalOptions
    if let configuration {
      config = try MetalOptions(m, configuration: configuration)
      stepsPerSubmission = configuration.stepsPerSubmission
    } else {
      config = try MetalOptions(m)
    }
    options = config
    telemetry = MetalTelemetry(enabled: config.gate != nil)
    gate = MetalGate(threshold: config.gate, minFrames: config.minFrames)
    let g = try MetalContext(m, directory: directory, options: config)
    g.accounting.classifyGate = config.gate != nil
    if m.pureMetal && m.pass2MaxBins > 0 {
      // Borrow only these three immutable tables. Live decoding already maps
      // the position table. No revision-only conversion or buffers until use.
      let tables = archive.filter { ["prefix_sink", "enc_embed_positions", "mode_embedding"].contains($0.key) }
      revisionBuilder = {
        let inputs = try MetalRevisionInputs(m, archive: tables, day: day)
        try g.prepareRevision()
        return try MetalRevision(g, m, inputs: inputs, compact: config.kv.packsCross)
      }
    }
    gpu = g
    // Prefill matrix loads round B up to 16. Padded scratch rows are never
    // written into KV, scored, normalized or mixed into a valid row.
    let c = m.cacheSize
    let d = m.dModel
    let v = m.vocabSize
    let maxRows = config.beamDraft ? 13 : 8
    let n = ((c + 15) / 16) * 16
    liveKV = MetalCache(g, m, layers: spec.nDecLayers, packed: config.kv.packsCross, label: "Live cross KV")
    selfKV = MetalCache(g, m, layers: spec.nDecLayers, packed: config.kv.packsSelf,
                        label: "Decoder KV", decoder: true, depth: spec.nDecLayers)
    encoderKV = m.pureMetal ? MetalCache(g, m, layers: spec.nEncLayers, packed: config.kv.packsEncoder,
                                         label: "Encoder KV") : nil
    let matrixTiles =
      d / m.nHeads == 64 && m.maxSourcePositions <= 4096
      ? m.nHeads * 16 * ((m.maxSourcePositions + 31) / 32) : 0
    // Each pair of producers runs in a separate phase. The first plane
    // holds the U-Net windows and the QKV/FFN projections. The second
    // holds convolution output, then attention partials while Q is live.
    // Classification uses both again, for candidates and logits. Assign
    // the larger of those two to the larger plane to avoid growing both.
    let convolution = m.pureMetal ? 16 * 4 * max(m.inChannels, 2 * spec.widths.max()!) : 0
    let projection = max(12 * n * d, 4 * n * max(spec.ffnDim, spec.decoderFfnDim), 3 * convolution,
                         m.pureMetal && !g.projectsIntoCache ? 16 * 8 * d * spec.nDecLayers : 0)
    let attention = max(convolution, 4 * max(1024, matrixTiles) * (d / m.nHeads + 2))
    let scoresSize = 4 * v * maxRows
    let candidatesSize = 72 * maxRows * ((v + 127) / 128)
    let logitsUseAttention = (projection < attention) == (candidatesSize < scoresSize)
    let temporary = try MetalScratch(g.device, bytes: max(projection, logitsUseAttention ? candidatesSize : scoresSize))
    let second = try g.buffer(max(attention, logitsUseAttention ? scoresSize : candidatesSize), "Attention / classifier")
    scratch = temporary
    qkv = temporary.storage
    ff = temporary.storage
    crossProjection = temporary.storage
    parts = second
    logits = logitsUseAttention ? second : temporary.storage
    tiles = logitsUseAttention ? temporary.storage : second
    x = try g.buffer(4 * n * d, "Residual")
    // Each input normalization has already been projected when attention
    // writes its result. The output projection then reads that same slot
    // before the next normalization. All three dispatches are ordered.
    normalized = try g.buffer(4 * n * d, "Normalized / attention", shared: true)
    #if os(macOS)
      let probeCTC = ProcessInfo.processInfo.arguments.contains("--probe-bins")
    #else
      let probeCTC = false
    #endif
    ctc = try g.buffer(4 * 16 * spec.ctcClasses, "CTC", shared: probeCTC)
    // First 16 FP16 blanks, then 16 FP32 complements from the same softmax.
    blanks = try g.buffer(16 * (2 + 4), "CTC probabilities", shared: true)
    prompt = try g.buffer(4 * c, "Prompt", shared: true)
    positions = try g.buffer(2 * c * d, "Token positions", shared: true)
    let pos = positions.fp16
    dec.withUnsafeBufferPointer { pos.update(from: $0.baseAddress!, count: c * d) }
    let tileCount = (v + 127) / 128
    allowed = try g.buffer(v + tileCount * 129, "Lexical eligibility and duplicates", shared: true)
    let mask = allowed.contents().assumingMemoryBound(to: UInt8.self)
    omittedVocabRows = Self.findDuplicates(g.weights["vocab"]!, mask + v, meta)
    g.accounting.omitVocabularyRows(omittedVocabRows)
    let suppressed = Set(meta.suppressTokens)
    let initial = Set(meta.beginSuppressTokens)
    for id in 0..<v {
      mask[id] = id >= meta.eosId || suppressed.contains(id) ? 0 : (initial.contains(id) ? 1 : 3)
    }
    top = try g.buffer(72 * maxRows, "Row candidates")
    targets = try g.buffer(4 * c, "Forced tokens", shared: true)
    scores = try g.buffer(4 * c, "Forced log probabilities", shared: true)
    ancestry = try g.buffer(4 * c * 16, "Beam ancestry", shared: true)
    path = try g.buffer(8 * c * 24, "Beam paths", shared: true)
    frontend = try encoderPositions.map {
      try MetalFrontend(m, gpu: g, day: day, positions: $0, columns: temporary.storage, output: second)
    }
  }

  // The fused classifier issues pairs of row dots. Skip a pair only if
  // each row has an earlier bit-identical representative in its own tile.
  // A byte holds the one-based representative, zero means project as usual.
  private static func findDuplicates(_ vocab: MetalWeight, _ flags: UnsafeMutablePointer<UInt8>,
                                     _ meta: V2dTokens) -> Int {
    let s = vocab.spec
    let tiles = (s.rows + 127) / 128
    memset(flags, 0, tiles * 129)
    guard s.cols % 32 == 0 else { return 0 }
    let rowBytes = s.stride * s.bits / 8
    let groupBytes = s.group == 0 ? 0 : s.stride / s.group * 4
    let codes = vocab.buffer.contents() + vocab.offset
    let scales = codes + rowBytes * s.rows
    let bias = scales + groupBytes * s.rows
    func equal(_ a: Int, _ b: Int) -> Bool {
      memcmp(codes + a * rowBytes, codes + b * rowBytes, rowBytes) == 0 &&
        memcmp(scales + a * groupBytes, scales + b * groupBytes, groupBytes) == 0 &&
        memcmp(bias + a * 2, bias + b * 2, 2) == 0
    }
    var omitted = 0
    for tile in (meta.eosId / 128)..<tiles {
      let offset = tile * 128
      let aliases = flags + tiles + offset
      let start = max(offset, meta.eosId + 1)
      for row in stride(from: offset, to: min(offset + 128, s.rows) - 1, by: 2) {
        guard row > start, row != meta.waitId, row + 1 != meta.waitId else { continue }
        func match(_ i: Int) -> Int? {
          (start..<row).first { $0 != meta.waitId && aliases[$0 - offset] == 0 && equal($0, i) }
        }
        if let x = match(row), let y = match(row + 1) {
          flags[tile] = 1
          aliases[row - offset] = UInt8(x - offset + 1)
          aliases[row - offset + 1] = UInt8(y - offset + 1)
          omitted += 2
        }
      }
    }
    return omitted
  }

  func reset(sinks: [String: NumpyTensor], revisionOnly: Bool) throws {
    endRevision()
    if revisionOnly != self.revisionOnly {
      beamCommands = nil
      if revisionOnly {
        liveKV.release()
        encoderKV?.release()
        selfKV.release()
      } else {
        revision?.releaseTurn()
      }
    }
    if !revisionOnly && !self.revisionOnly && offset > m.prefixSinkBins {
      let released = liveKV.trim(after: offset) + (encoderKV?.trim(after: offset) ?? 0)
      if released > 0 {
        trimmedTurns += 1
        trimmedSourceBytes += released
      }
    }
    self.revisionOnly = revisionOnly
    savedEntries.removeAll()
    gate.reset()
    priorPrefix = []
    priorSeeds = []
    priorChildren = []
    afterCommit = []
    offset = m.prefixSinkBins
    reservedEnd = offset
    if revisionOnly {
      aliases = nil
      return
    }
    // Old neural slots lie outside the visible range. Re-seed only the sinks.
    try liveKV.seed(sinks, prefix: "cross", count: offset)
    try encoderKV?.seed(sinks, prefix: "enc", count: offset)
    frontend?.reset()
  }

  func beginRevision(_ recording: V2dRecording) throws {
    guard revisionOnly || recording.frames <= offset - m.prefixSinkBins,
      recording.frames <= m.revisionLimit, recording.channels == m.inChannels
    else { throw BenchError("Invalid native revision") }
    try encodeRevision(recording.frames, source: .recording(recording))
  }

  // A consuming revision can only take a prefix of the current live turn.
  // Retain just the arrived activations needed by that prefix, then free
  // both live KV banks before allocating any bidirectional storage.
  private func arrivedPrefix(_ frames: Int) throws -> MetalRevision.Source {
    let count = (frames + MetalRevision.page - 1) / MetalRevision.page
    guard options.reuseFrontend, !revisionOnly, frames > 0, frames <= offset - m.prefixSinkBins,
      frames <= m.revisionLimit, savedEntries.count >= count else { throw BenchError("Missing live entries") }
    return .pages(Array(savedEntries.prefix(count)))
  }

  func consumeEntries(_ frames: Int, sinks: [String: NumpyTensor]) throws {
    let source = try arrivedPrefix(frames)
    try reset(sinks: sinks, revisionOnly: true)
    try encodeRevision(frames, source: source)
  }

  func prepareRevision() throws {
    if revision != nil { return }
    guard let revisionBuilder else { throw BenchError("Missing revision inputs") }
    revision = try revisionBuilder()
    self.revisionBuilder = nil
  }

  private func encodeRevision(_ frames: Int, source: MetalRevision.Source) throws {
    try prepareRevision()
    let n = frames + m.prefixSinkBins
    let started = clockMs()
    let pass = revision!
    try pass.encode(frames, source: source)
    if metrics.enabled {
      telemetry.revisions.append(clockMs() - started)
      metrics.record("revision_encoder", gpu: pass.gpuMs)
    }
    revisionLength = n
    revisionKV = pass.cross
  }

  func endRevision() {
    if revisionKV != nil {
      beamCommands = nil
      if !revisionOnly { revision?.releaseTurn() }
    }
    revisionKV = nil
    revisionLength = 0
  }

  func releaseFinishedTurn() {
    // A consuming final revision may have failed after allocating a partial
    // workspace. No recorded command or GPU page can outlive this turn.
    beamCommands = nil
    selfKV.release()
    // Keep the immutable position, mode and pinned day bindings.
    // Transient projections, activation pages and cross KV can go.
    revision?.releaseTurn()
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
    let dst = revision && !revisionOnly
      ? MetalCache(gpu, m, layers: spec.nDecLayers, packed: options.kv.packsCross, label: "Revision cross KV")
      : liveKV
    let base = revision ? 0 : offset
    try dst.reserve(min(m.maxSourcePositions, base + (revision ? count : width)))
    gpu.control.u32[0] = 0
    let duration = try gpu.submit("Ingest ANE KV") { e in
      e.setComputePipelineState(gpu.programs[dst.packed ? "ingestANEPacked" : "ingestANE"]!)
      dst.use(e, write: true)
      e.bind(k, 0)
      e.bind(v, 1)
      for layer in stride(from: 0, to: dst.layers, by: dst.slabDepth) {
        e.bind(dst.buffer(layer), 2)
        e.args(
          [m.dModel, m.nHeads, layer, dst.capacity, 1, base, count, m.prefixSinkBins, 0, 3, width, 0, dst.page], 3)
        e.groups(((dst.packed ? 64 * m.nHeads : m.dModel) + 127) / 128, count,
                 min(dst.slabDepth, dst.layers - layer), threads: 128)
      }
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

  struct Request {
    let committed: [Int]
    let beam: Int
    let final: Bool
    let maxTokens: Int
  }

  private struct Quantum {
    let frontend: MetalFrontend
    let encoderKV: MetalCache
    let save: (MTLBuffer, Int)?
    let position, count: Int
  }

  private func prepare(_ recording: V2dRecording, start: Int, count: Int) throws -> Quantum {
    guard let frontend, let encoderKV else { throw BenchError("Missing Metal frontend") }
    let required = min(m.maxSourcePositions, offset + 16)
    try encoderKV.reserve(required)
    try liveKV.reserve(required)
    frontend.fill(recording, start: start, count: count)
    var save: (MTLBuffer, Int)?
    let startRow = offset - m.prefixSinkBins
    if options.reuseFrontend && startRow < m.revisionLimit {
      let page = MetalRevision.page
      let index = startRow / page
      guard startRow % 16 == 0, index <= savedEntries.count else { throw BenchError("Invalid live entry offset") }
      if index == savedEntries.count {
        let bytes = page * m.dModel * 4
        savedEntries.append(try gpu.buffer(bytes, "Mode-independent neural entry"))
        peakEntryBytes = max(peakEntryBytes, savedEntries.count * bytes)
      }
      save = (savedEntries[index], startRow % page)
    }
    let input = Quantum(frontend: frontend, encoderKV: encoderKV, save: save, position: offset, count: count)
    reservedEnd = offset + 16
    offset += count
    gpu.accounting.append(visible: min(offset, m.maxSourcePositions))
    return input
  }

  private func encode(_ e: MetalDispatch, _ input: Quantum) {
    let frontend = input.frontend, encoderKV = input.encoderKV
    frontend.encode(e, output: x, save: input.save)
    stack(e, encoder: true, kv: encoderKV, n: 16, position: input.position, valid: input.count)
    gpu.norm(e, "enc.ln", x, normalized, 16)
    if !gpu.projectCache(e, name: "cross_kv", input: normalized, query: crossProjection,
                         cache: liveKV, m: m, start: input.position, count: input.count) {
      gpu.linear(e, "cross_kv", normalized, crossProjection, 16)
      gpu.ingest(e, src: crossProjection, cache: liveKV, m: m, start: input.position, count: input.count)
    }
    // Keep the final normalized state for verification. The residual is dead.
    gpu.norm(e, "ctc.ln", spec.ctcTap == "adapter" ? frontend.neural : normalized, x, 16)
    gpu.linear(e, "ctc", x, ctc, 16)
    e.setComputePipelineState(gpu.programs["blankProb"]!)
    e.bind(ctc, 0)
    e.bind(blanks, 1)
    e.args([spec.ctcClasses, spec.blankId], 2)
    e.bind(blanks, 3, offset: 32)
    e.groups(16)
  }

  func append(_ recording: V2dRecording, start: Int, count: Int) throws {
    let input = try prepare(recording, start: start, count: count)
    gpu.control.u32[0] = 0
    let duration = try gpu.submit("Causal encoder and cross KV") { encode($0, input) }
    try gate.observe(UnsafeBufferPointer(start: blank, count: count))
    if count == 16 { metrics.record("causal_step", gpu: duration) }
  }

  // No intermediate CPU read once the wake decision is known.
  func appendAndSearch(_ recording: V2dRecording, start: Int, count: Int, request: Request) throws
    -> V2dHypothesis
  {
    guard canJoinArrival, request.maxTokens > request.committed.count,
      request.maxTokens <= m.cacheSize - meta.prefixTokens.count, (1...8).contains(request.beam),
      request.committed.allSatisfy({ (0..<m.vocabSize).contains($0) })
    else { throw BenchError("Invalid combined Metal arrival") }
    let input = try prepare(recording, start: start, count: count)
    if telemetry.enabled { telemetry.joinedArrival = true }
    return try search(committed: request.committed, beam: request.beam, final: request.final,
                      maxTokens: request.maxTokens, input: input)
  }

  private func flash(
    _ e: MetalDispatch, _ kv: MetalCache, _ layer: Int, _ args: [Int],
    _ n: Int, _ length: Int, _ bankOffset: Int = 0, wide: Bool = false
  ) {
    let queries = n * m.nHeads
    let matrix =
      m.dModel / m.nHeads == 64 && (n <= 16 || wide && length <= 128) && args[9] >= 2 && args[9] <= 3
      && m.maxSourcePositions <= 4096 && args[3] % 32 == 0 && args[10] <= args[3]
    let splits =
      matrix
      ? (length + 31) / 32 : min(32, max(1, 1024 / queries), (min(length, m.maxSourcePositions) + 63) / 64)
    e.setComputePipelineState(gpu.programs[(matrix ? "flashMatrix" : "flash") + (kv.packed ? "Packed" : "")]!)
    e.bind(qkv, 0)
    e.bind(kv.buffer(layer), 1)
    e.bind(ancestry, 2, offset: bankOffset)
    e.bind(splits == 1 ? normalized : parts, 3)
    e.args(args, 4)
    if matrix && kv.packed && n > 8 && n <= 16 {
      e.groups(m.nHeads, 1, splits, threads: 64)
    } else if matrix {
      e.groups(m.nHeads, (n + 7) / 8, splits)
    } else {
      e.groups(m.nHeads, n, splits, threads: 128)
    }
    if splits > 1 {
      e.setComputePipelineState(gpu.programs[matrix ? "mergeMatrix" : "mergeFlash"]!)
      e.bind(parts, 0)
      e.bind(normalized, 1)
      e.args([splits], 2)
      e.groups(queries)
    }
  }

  private func crossAttention(_ e: MetalDispatch, _ cross: MetalCache, layer: Int, rows: Int) {
    let live = revisionKV == nil
    let visible = live ? offset : revisionLength
    let end = live ? reservedEnd : revisionLength
    let indirect = e.recording != nil
    flash(e, cross, layer,
          [m.dModel, m.nHeads, cross.local(layer), cross.capacity, 1, 0, rows, m.prefixSinkBins,
           indirect ? Int(UInt32.max) : visible, 3, indirect ? 0 : end, m.cacheSize, cross.page],
          rows, e.recording?.key.sourceSpan ?? visible)
  }

  // Both stacks have the same pre-norm residual blocks. Position indexes
  // the absolute encoder stream or the next token slot of the current search.
  private func stack(
    _ e: MetalDispatch, encoder: Bool, kv: MetalCache,
    n: Int, position: Int, valid: Int, step: Int = 0, draftDepth: Int = 0, asVectors: Bool = false,
    turn: MetalTurnSearch? = nil, tree: MetalTurnSearch.Tree? = nil
  ) {
    let d = m.dModel
    let h = m.nHeads
    let cache = m.cacheSize
    let capacity = kv.capacity
    if tree == nil && turn == nil { kv.use(e, write: true) }
    let endpoint = turn ?? tree?.owner
    let source = tree?.silence ?? revisionKV ?? liveKV
    if !encoder { source.use(e) }
    let isStep = !encoder && step > 0
    let indirect = e.recording != nil
    let dynamic = Int(UInt32.max)
    let bankOffset = indirect ? 0 : (step & 1) * 8 * cache * 4
    let layers = encoder ? spec.nEncLayers : spec.nDecLayers
    let compact = d <= 256 && d % 32 == 0 && n <= 5
    for layer in 0..<layers {
      let name = (encoder ? "enc." : "dec.") + String(layer) + "."
      var stored = false
      if compact {
        gpu.compactQKV(e, name, x, qkv, n)
      } else {
        if layer == 0 { gpu.norm(e, name + "self_ln", x, normalized, n) }
        if encoder {
          stored = gpu.projectCache(e, name: name + "qkv", input: normalized, query: qkv,
                                    cache: kv, m: m, layer: layer, start: position, count: 16)
        }
        if !stored { gpu.linear(e, name + "qkv", normalized, qkv, n, draftDepth: draftDepth, asVectors: asVectors, turn: endpoint) }
      }
      let a = [
        d, h, kv.local(layer), capacity, kv.slots, indirect ? dynamic : position, n, encoder ? m.prefixSinkBins : 0,
        indirect ? dynamic : position + valid, encoder ? 2 : (isStep ? 1 : (draftDepth > 0 ? 4 + draftDepth : 0)), encoder ? position + 16 : 0, cache, kv.page,
      ]
      // For a short expansion, one threadgroup owns each (beam, head)
      // from the current K/V append through the reduction.
      if tree == nil && turn == nil && !stored && (!isStep || (!indirect && position + valid > 64)) {
        e.setComputePipelineState(gpu.programs[kv.packed ? "appendKVPacked" : "appendKV"]!)
        e.bind(qkv, 0)
        e.bind(kv.buffer(layer), 1)
        e.args(a, 2)
        e.groups(((kv.packed ? 64 * h : d * 2) + 127) / 128, n, threads: 128)
      }
      if let tree {
        tree.attend(e, qkv: qkv, output: normalized, rows: n)
      } else if let turn {
        turn.attend(e, qkv: qkv, output: normalized, rows: n, layer: layer, prefill: !isStep)
      } else {
        flash(e, kv, layer, a, n, indirect ? 64 : position + valid, bankOffset)
      }
      gpu.linear(e, name + "out", normalized, x, n, fusion: 1,
                 next: (name + (encoder ? "ff_ln" : "cross_ln"), normalized), draftDepth: draftDepth, asVectors: asVectors, turn: endpoint)
      if !encoder {
        gpu.linear(e, name + "cross_q", normalized, qkv, n, draftDepth: draftDepth, asVectors: asVectors, turn: endpoint)
        if let tree {
          let length = tree.visible
          flash(e, source, layer, [d, h, source.local(layer), source.capacity, 1, 0, n,
                m.prefixSinkBins, length, 3, length, cache, source.page], n, length, wide: true)
        } else {
          if source.page > 0 { e.recording?.markCross(layer: layer, rows: n) }
          crossAttention(e, source, layer: layer, rows: n)
        }
        gpu.linear(e, name + "cross_out", normalized, x, n, fusion: 1, next: (name + "ff_ln", normalized),
                   draftDepth: draftDepth, asVectors: asVectors, turn: endpoint)
      }
      if compact, gpu.compactFFN(e, name, normalized, x, n) { continue }
      gpu.linear(e, name + "fc1", normalized, ff, n, fusion: 2, draftDepth: draftDepth, asVectors: asVectors, turn: endpoint)
      let next = (encoder ? "enc." : "dec.") + String(layer + 1) + ".self_ln"
      gpu.linear(e, name + "fc2", ff, x, n, fusion: 1,
                 next: !compact && layer + 1 < layers ? (next, normalized) : nil, draftDepth: draftDepth, asVectors: asVectors, turn: endpoint)
    }
  }

  private func decode(_ e: MetalDispatch, n: Int, position: Int, step: Int, all: Bool = false,
                      draftDepth: Int = 0, asVectors: Bool = false, turn: MetalTurnSearch? = nil) {
    let vocab = gpu.weights["vocab"]!
    let s = vocab.spec
    e.setComputePipelineState(gpu.programs["embed"]!)
    e.bind(vocab, 0)
    e.bind(turn?.prompt ?? prompt, 1)
    e.bind(positions, 2)
    e.bind(x, 3)
    e.args([s.cols, s.rows, s.stride, s.group, n, step == 0 ? (draftDepth > 0 ? 1 + draftDepth : 0) : 1,
            e.recording == nil ? position : Int(UInt32.max)], 4)
    e.groups((s.cols + 127) / 128, n)
    stack(e, encoder: false, kv: selfKV, n: n, position: position,
          valid: step == 0 ? (n - 2 * draftDepth) : 1, step: step, draftDepth: draftDepth, asVectors: asVectors, turn: turn)
    let last = step == 0 && !all
    let normalizedRows = last ? (1 + 3 * draftDepth) : n
    gpu.norm(e, "dec.ln", x, normalized, normalizedRows, start: n - normalizedRows)
  }

  // The endpoint borrows projection scratch only between completed arrivals.
  // Its independent self cache, ancestry and indirect commands all disappear
  // with the optional scorer. Neither live KV bank is reordered or overwritten.
  func turnSource() throws -> (cache: MetalCache, visible: Int, end: Int) {
    guard !revisionOnly, revisionKV == nil, offset > m.prefixSinkBins, offset <= liveKV.capacity
    else { throw BenchError("No complete live Metal source.") }
    return (liveKV, offset, reservedEnd)
  }

  func turnResizeCross(_ e: MetalDispatch, layer: Int, rows: Int) {
    crossAttention(e, liveKV, layer: layer, rows: rows)
  }

  func turnBeamStep(_ e: MetalDispatch, _ turn: MetalTurnSearch, step: Int, beam: Int) {
    let prefix = meta.prefixTokens.count
    decode(e, n: step == 0 ? prefix : beam, position: step == 0 ? 0 : prefix + step - 1,
           step: step, turn: turn)
    gpu.turnProjection(e, turn, input: normalized, output: turn.logits, rows: step == 0 ? 1 : beam)
  }

  func turnTeacher(_ e: MetalDispatch, _ turn: MetalTurnSearch, tree: MetalTurnSearch.Tree, rows: Int) {
    tree.embed(e, positions: positions, output: x, rows: rows)
    stack(e, encoder: false, kv: selfKV, n: rows, position: 0, valid: rows, tree: tree)
    gpu.norm(e, "dec.ln", x, normalized, rows)
    turn.projectTeacher(e, input: normalized, tree: tree)
  }

  var turnMask: MTLBuffer { allowed }
  // Only the final decoder normalization is live during classification.
  // Borrow the larger of the two already-resident projection planes.
  var turnScratch: MTLBuffer { parts.length >= qkv.length ? parts : qkv }
  var turnTreeCapacity: Int {
    let splits = (MetalTurnSearch.silenceBins + m.prefixSinkBins + 31) / 32
    let available = parts.length / (4 * m.nHeads * splits * 66)
    return min(available, m.cacheSize, 128) / 16 * 16
  }

  private func project(_ e: MetalDispatch, rows: Int, args: [Int], start: Int = 0,
                       candidates: MTLBuffer? = nil, offset: Int = 0) {
    if m.dModel % 32 == 0 {
      let vocab = gpu.weights["vocab"]!
      let s = vocab.spec
      // Eight ordinary batch widths and two deeper prompt widths.
      let index = rows <= 8 ? rows - 1 : (rows == 10 ? 8 : 9)
      e.setComputePipelineState(gpu.projection[index])
      e.bind(vocab, 0)
      e.bind(normalized, 1)
      e.bind(logits, 2)
      e.args([s.cols, s.rows, s.stride, s.group, rows, 3, start], 3)
      e.bind(allowed, 4)
      e.bind(tiles, 5)
      e.searchArgs(args, 6)
      e.bind(targets, 8)
      e.groups(tileCount, threads: 256)
      combine(e, input: logits, rows: rows, args: args, candidates: candidates, offset: offset)
    } else {
      gpu.linear(e, "vocab", normalized, logits, rows, fusion: 3, start: start)
      reduce(e, input: logits, rows: rows, args: args)
    }
  }

  private func reduce(_ e: MetalDispatch, input: MTLBuffer, rows: Int, args: [Int]) {
    e.setComputePipelineState(gpu.programs["localTop"]!)
    e.bind(input, 0)
    e.bind(allowed, 1)
    e.bind(tiles, 2)
    e.searchArgs(args, 3)
    e.groups(tileCount, rows)
    combine(e, input: input, rows: rows, args: args)
  }

  private func combine(_ e: MetalDispatch, input: MTLBuffer, rows: Int, args: [Int],
                       candidates: MTLBuffer? = nil, offset: Int = 0) {
    e.setComputePipelineState(gpu.programs["reduceTop"]!)
    e.bind(input, 0)
    e.bind(allowed, 1)
    e.bind(tiles, 2)
    e.searchArgs(args, 3)
    e.bind(candidates ?? top, 4, offset: offset)
    e.bind(targets, 5)
    e.bind(scores, 6)
    e.groups(rows)
  }

  private func expand(_ e: MetalDispatch, args: [Int]) {
    e.setComputePipelineState(gpu.programs["expandBeam"]!)
    e.bind(top, 0)
    e.bind(ancestry, 1)
    e.bind(path, 2)
    e.searchArgs(args, 3)
    e.groups(1, threads: 1)
  }

  private func begin(_ ids: [Int], width: Int = 1, extra: Int = 0) throws {
    // No previous search owns a live self cache across a new prompt.
    // Allocate only the greatest beam width actually used in this session.
    guard (1...8).contains(width), (1...(options.gpuSearch ? 16 : 8)).contains(stepsPerSubmission),
      (1...m.cacheSize).contains(ids.count)
    else { throw BenchError("Invalid Metal prompt") }
    try selfKV.reserve(ids.count + extra, slots: width, preserve: false)
    let state = gpu.control
    memset(state.contents(), 0, 32 * 4)
    state.u32[1] = 1
    state.fp32[6] = -.infinity
    memset(ancestry.contents(), 0, m.cacheSize * 4)
    for (i, id) in ids.enumerated() { prompt.u32[i] = UInt32(id) }
  }

  // Verify as many lexical choices as a single vector batch can hold.
  // A mismatch, a longer revision and EOS all use the ordinary GPU
  // selector. Keep the original first-token mask and lexical tie rule.
  func verifyDraft(_ draft: [Int], maxTokens: Int) throws -> V2dHypothesis? {
    let prefix = meta.prefixTokens
    guard options.gpuSearch, revisionKV != nil, revisionLength > 32,
      let verify = gpu.programs["followGreedy"], m.dModel >= 512,
      m.dModel == 64 * m.nHeads, spec.decoderFfnDim % 32 == 0, (1...5).contains(prefix.count),
      !draft.isEmpty, draft.count < maxTokens, maxTokens <= m.cacheSize - prefix.count,
      draft.allSatisfy({ (0..<m.vocabSize).contains($0) })
    else { return nil }
    let ids = prefix + draft.prefix(16 - prefix.count)
    let count = ids.count - prefix.count + 1
    try begin(ids, extra: maxTokens - count)
    guard let program = try commands(beam: 1, prefix: prefix.count, budget: maxTokens,
                                     final: true, bound: 0) else { return nil }
    indirectSearches += 1
    let candidates = try gpu.buffer(72 * count, "Revision draft candidates")
    let limit = stepsPerSubmission == 1 ? maxTokens : stepsPerSubmission
    var start = 0
    repeat {
      try Task.checkCancellation()
      let end = min(start + limit, maxTokens)
      let duration = try gpu.submit("Verify and continue revision") { e in
        if start == 0 {
          decode(e, n: ids.count, position: 0, step: 0, all: true, asVectors: true)
          var args = [m.vocabSize, meta.eosId, meta.waitId, 1, 1, 1, tileCount, maxTokens,
                      Int(UInt32.max), count, m.cacheSize, 0, 0, 0]
          for i in stride(from: 0, to: count, by: 8) {
            args[4] = i == 0 ? 1 : 0
            project(e, rows: min(8, count - i), args: args, start: prefix.count - 1 + i,
                    candidates: candidates, offset: 72 * i)
          }
          e.setComputePipelineState(verify)
          e.bind(candidates, 0)
          e.bind(ancestry, 1)
          e.bind(path, 2)
          e.args(args, 3)
          e.bind(prompt, 4)
          e.groups(1, threads: 1)
        }
        let first = max(1, start)
        program.execute(e, steps: end - first, first: first)
      }
      if metrics.enabled {
        metrics.record("verify_revision_draft", gpu: duration)
        metrics.submissions += 1
      }
      if gpu.control.u32[0] != 0 { break }
      start = end
    } while start < maxTokens

    let result = try readResult(committed: [], budget: maxTokens)
    let used = 1 + Int(gpu.control.u32[7])
    let extra = Int(gpu.control.u32[2]) - used
    guard used <= count, extra >= 0 else { throw BenchError("Invalid revision draft reuse") }
    indirectSteps += extra
    gpu.accounting.search(prefix: prefix.count, beam: 1, steps: extra)
    gpu.accounting.verification(tokens: ids.count, projected: count, used: used,
                                accepted: extra == 0 && result.ids == draft)
    return result
  }

  func scoreTail(committed: [Int], tail: ArraySlice<Int>) throws -> Double {
    let t0 = telemetry.enabled ? clockMs() : 0
    defer { if telemetry.enabled { telemetry.decoderMs += clockMs() - t0 } }
    let ids = meta.prefixTokens + committed + tail
    try begin(ids)
    for (i, id) in tail.enumerated() { targets.u32[i] = UInt32(id) }
    targets.u32[tail.count] = UInt32(meta.waitId)
    let count = tail.count + 1
    if gpu.accounting.enabled { gpu.accounting.tail(ids.count, projected: count) }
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

  #if os(macOS)
  // Independent verification only. Live search already returns the selected stop.
  func stopPrefersWait(committed: [Int]) throws -> Bool {
    guard committed.count <= m.cacheSize - meta.prefixTokens.count,
      committed.allSatisfy({ (0..<m.vocabSize).contains($0) })
    else { throw BenchError("Invalid stop prefix") }
    let t0 = telemetry.enabled ? clockMs() : 0
    defer { if telemetry.enabled { telemetry.decoderMs += clockMs() - t0 } }
    let ids = meta.prefixTokens + committed
    try begin(ids)
    targets.u32[0] = UInt32(meta.waitId)
    targets.u32[1] = UInt32(meta.eosId)
    let duration = try gpu.submit("Compare WAIT vs EOS stop") { e in
      decode(e, n: ids.count, position: 0, step: 0, all: false)
      let waitArgs = [
        m.vocabSize, meta.eosId, meta.waitId, 1, 0, 0, tileCount, 0, 0, 0, m.cacheSize, 1, 0, 0,
      ]
      let eosArgs = [
        m.vocabSize, meta.eosId, meta.waitId, 1, 0, 0, tileCount, 0, 0, 0, m.cacheSize, 2, 0, 0,
      ]
      project(e, rows: 1, args: waitArgs, start: 0)
      combine(e, input: logits, rows: 1, args: eosArgs)
    }
    metrics.record("stop_choice", gpu: duration)
    let waitLP = Double(scores.fp32[0])
    let eosLP = Double(scores.fp32[1])
    guard waitLP.isFinite, eosLP.isFinite else { throw BenchError("Nonfinite Metal stop score") }
    return waitLP > eosLP
  }
  #endif

  // Indirect commands are valid only while their bound buffers and geometry
  // remain unchanged. A new source page, beam width or self slab rebuilds
  // the recording. Short/irregular heads, FIFO rollover and long token
  // searches retain the general direct implementation.
  private func commands(beam: Int, prefix: Int, budget: Int, final: Bool, bound: Int) throws
    -> MetalBeamCommands?
  {
    #if targetEnvironment(simulator)
      return nil
    #else
      #if os(macOS)
        if verifyDirectOnly { return nil }
      #endif
      let cross = revisionKV ?? liveKV
      let end = revisionKV == nil ? reservedEnd : revisionLength
      guard options.gpuSearch, budget > 1, prefix + budget <= 65, m.dModel / m.nHeads == 64,
        m.maxSourcePositions <= 4096, end <= cross.capacity, cross.capacity % 32 == 0
      else { return nil }
      // The retained pages can be much longer than this turn. Limit the
      // indirect grid to a bucket containing the visible keys. Keep the
      // physical stride and resource identity separate from the grid.
      let span = min(cross.capacity, (end + 255) / 256 * 256)
      let key = MetalBeamCommands.Key(selfBuffer: ObjectIdentifier(selfKV.buffer(0)),
                                     sourceBuffer: ObjectIdentifier(cross.buffer(0)),
                                     sourceCapacity: cross.capacity, sourceSpan: span, beam: beam)
      let args = [m.vocabSize, meta.eosId, meta.waitId, beam, 0, final ? 1 : 0, tileCount,
                  budget, Int(UInt32.max), 0, m.cacheSize, 0, 0, bound]
      if let current = beamCommands, current.key != key, cross.page > 0 {
        let recording = MetalDispatch(recording: current)
        let rewritten = try current.resize(key) { layer, rows in
          crossAttention(recording, cross, layer: layer, rows: rows)
        }
        if rewritten > 0 {
          indirectProgramResizes += 1
          indirectCommandsEncoded += rewritten
        }
      }
      if beamCommands?.key != key {
        let commands = try MetalBeamCommands(gpu, key: key, layers: spec.nDecLayers)
        let recording = MetalDispatch(recording: commands)
        for (index, rows) in (beam == 3 ? [3, 2, 1] : [beam]).enumerated() {
          decode(recording, n: rows, position: 0, step: 1)
          project(recording, rows: rows, args: args)
          expand(recording, args: args)
          try commands.finishVariant(index)
        }
        beamCommands = commands
        indirectProgramBuilds += 1
        indirectCommandsEncoded += commands.count
      }
      let current = beamCommands!
      current.prepare(args, prefix: prefix, visible: revisionKV == nil ? offset : revisionLength)
      return current
    #endif
  }

  func search(committed: [Int], beam: Int, final: Bool, maxTokens: Int) throws -> V2dHypothesis {
    try search(committed: committed, beam: beam, final: final, maxTokens: maxTokens, input: nil)
  }

  func searchLiveNBest(committed: [Int], beam: Int, final: Bool, maxTokens: Int) throws
    -> [LiveBeamCandidate]
  {
    let previous = captureLiveNBest
    captureLiveNBest = true
    defer { captureLiveNBest = previous }
    _ = try search(committed: committed, beam: beam, final: final, maxTokens: maxTokens)
    return lastLiveCandidates
  }

  private func search(committed: [Int], beam: Int, final: Bool, maxTokens: Int, input: Quantum?) throws
    -> V2dHypothesis
  {
    lastLiveCandidates = []
    let capture = captureLiveNBest && beam == 3 && revisionKV == nil
    if telemetry.enabled { telemetry.silentArrival = !gate.active && !final && revisionKV == nil }
    if options.ctcGated && gate.skip(committed: committed, final: final, revision: revisionKV != nil) {
      telemetry.skippedTotal += 1
      return V2dHypothesis(ids: [], logProbs: [])
    }
    let t0 = telemetry.enabled ? clockMs() : 0
    defer { if telemetry.enabled { telemetry.decoderMs += clockMs() - t0 } }
    let prefix = meta.prefixTokens + committed
    let budget = maxTokens - committed.count
    try begin(prefix, width: beam, extra: budget - 1)
    let state = gpu.control.u32
    // begin clears the Beam header. At width three, ids[3] is free even
    // in draft sessions. Both direct and indirect selectors read buffer 7.
    if capture { state[11] = 3 }
    let bound = Int(Float(pow(Double(budget), 0.2)).bitPattern)
    let indirect = try commands(beam: beam, prefix: prefix.count, budget: budget, final: final, bound: bound)
    if indirect != nil { indirectSearches += 1 }
    // Attach the last arrival's three candidates, optionally followed
    // by groups of three children. Each row sees just its own path. The selector
    // verifies the surviving parents at each level independently. A miss
    // at either level leaves that ordinary expansion armed.
    let eligible = !capture && options.beamDraft && indirect != nil && revisionKV == nil && !final && beam == 3
      && spec.decoderFfnDim % 32 == 0
      && budget > 1 && priorSeeds.count == 3
      && (1...13).contains(prefix.count) && prefix.count + 3 <= m.cacheSize && m.dModel >= 512
    // A one-token commit can turn any first-level parent into the new
    // prompt. Use that parent's local top three. Never transfer scores.
    var seeds = eligible && priorPrefix == prefix ? priorSeeds : []
    if eligible, priorPrefix.count + 1 == prefix.count, prefix.starts(with: priorPrefix),
       let last = prefix.last, let row = priorSeeds.firstIndex(of: last), afterCommit.count >= 3 * (row + 1) {
      seeds = Array(afterCommit[(3 * row)..<(3 * row + 3)])
    }
    let forecast = !seeds.isEmpty
    // Keep all offered rows inside the native 16-row tile. A larger
    // prompt already uses a separate vector pass for its new children.
    var offered = forecast ? 1 : 0
    let tree = state.advanced(by: 32 + m.cacheSize)
    if forecast && priorPrefix == prefix {
      let cap = min(prefix.count <= 5 ? 4 : 2, budget - 1,
                    (min(16, m.cacheSize) - prefix.count) / 3, 1 + priorChildren.count / 3)
      while offered < cap {
        let level = offered - 1
        for j in 0..<3 {
          let child = priorChildren[level * 3 + j]
          prompt.u32[prefix.count + 3 * offered + j] = UInt32(child.token)
          tree[12 * level + 6 + j] = UInt32(child.token)
          tree[12 * level + 9 + j] = UInt32(child.parent)
        }
        offered += 1
      }
    }
    if forecast {
      state[7] = UInt32(3 * offered)
      for j in 0..<3 {
        prompt.u32[prefix.count+j] = UInt32(seeds[j])
        state[13+j] = UInt32(seeds[j])
      }
    }
    var t = 0
    while t < budget {
      try Task.checkCancellation()
      let group = indirect == nil ? (t == 0 ? 1 : stepsPerSubmission)
        : (stepsPerSubmission == 1 ? budget : stepsPerSubmission)
      let end = min(t + group, budget)
      let started = clockMs()
      let joined = t == 0 && input != nil
      let label = joined ? "Causal encoder and search" : (t == 0 ? "Decoder prompt" : "Beam expansion")
      let duration = try gpu.submit(label) { e in
        if t == 0, let input { encode(e, input) }
        let directEnd = indirect == nil ? end : min(end, max(1, t))
        for i in t..<directEnd {
          let issued = e.dispatches
          let draftDepth = i == 0 ? offered : 0
          let rows = i == 0 ? (1 + 3 * draftDepth) : beam
          let position = prefix.count + i
          decode(e, n: i == 0 ? prefix.count + 3 * draftDepth : beam,
                 position: i == 0 ? 0 : position - 1, step: i, draftDepth: draftDepth)
          let args = [
            m.vocabSize, meta.eosId, meta.waitId, beam, i == 0 && committed.isEmpty ? 1 : 0,
            final ? 1 : 0, tileCount, budget, i, position, m.cacheSize, 0,
            Int(Float(pow(Double(i + 1), 0.2)).bitPattern), bound,
          ]
          project(e, rows: rows, args: args)
          expand(e, args: args)
          if i > 0 { gpu.accounting.recordStep(e.dispatches - issued) }
        }
        if end > directEnd { indirect?.execute(e, steps: end - directEnd, first: directEnd) }
      }
      if metrics.enabled {
        let elapsed = clockMs() - started
        metrics.submissions += 1
        let name = joined ? "encoder_and_search" : indirect != nil ? "indirect" :
          (t == 0 ? "prefill" : stepsPerSubmission > 1 ? "decode_batch" : "decode_step_b\(beam)")
        metrics.record(name, gpu: duration)
        if joined {
          // This interval includes the encoder. Keep it out of decoder-only percentiles.
        } else if indirect != nil {
          metrics.batched.append(elapsed)
        } else if t == 0 {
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
    let accepted = Int(state[7])
    guard accepted <= offered, accepted < Int(state[2]) else {
      throw BenchError("Invalid draft depth after Metal selection")
    }
    gpu.accounting.search(prefix: prefix.count, beam: beam, steps: Int(state[2]) - 1,
                          offered: offered, accepted: accepted,
                          pruned: SIMD4(state[28], state[29], state[30], state[31]))
    if options.beamDraft && revisionKV == nil {
      priorPrefix = prefix
      priorSeeds = !capture && indirect != nil && beam == 3 && state[2] > 1
        ? (13...15).map { Int(state[$0]) } : []
      afterCommit.removeAll(keepingCapacity: true)
      if !priorSeeds.isEmpty {
        let live = 3 - Int(state[28] & 3)
        for j in 0..<(3 * live) {
          // A tiny vocabulary can have fewer than three lexical scores.
          // Missing optional candidates must never abort ordinary search.
          if tree[36+j] >= m.vocabSize {
            afterCommit.removeAll(keepingCapacity: true)
            break
          }
          afterCommit.append(Int(tree[36+j]))
        }
      }
      priorChildren.removeAll(keepingCapacity: true)
      if !priorSeeds.isEmpty {
        for level in 0..<3 {
          let mask = UInt32((1 << (2 * (level + 2))) - 1)
          if state[2] <= level + 2 || state[28] & mask != 0 { break }
          let values = tree.advanced(by: level * 12)
          for j in 0..<3 {
            guard values[j] < m.vocabSize, values[3+j] < 3 else { throw BenchError("Invalid draft path") }
            priorChildren.append(Child(token: Int(values[j]), parent: Int(values[3+j])))
          }
        }
      }
    }
    if indirect != nil { indirectSteps += Int(state[2]) - 1 - accepted }
    let result = try readResult(committed: committed, budget: budget)
    if capture {
      // Beam.ids[4] holds the count, ids[5...7] the lengths, sums[3...5]
      // the ranks. A capped live result is separate from these terminals.
      let count = Int(state[12])
      guard count <= 3 else { throw BenchError("Invalid Metal terminal count") }
      lastLiveCandidates = try (0..<count).map { r in
        let slot = 16 + r, length = Int(state[13 + r])
        let rank = gpu.control.fp32[19 + r]
        guard length < budget, length < m.cacheSize, rank.isFinite else {
          throw BenchError("Invalid Metal terminal rank or length")
        }
        let hypothesis = try readPath(committed: committed, slot: slot, length: length, budget: budget)
        let stopLP = path.fp32[2 * (slot * m.cacheSize + length) + 1]
        guard hypothesis.stop != nil, stopLP.isFinite else { throw BenchError("Invalid Metal terminal") }
        return LiveBeamCandidate(hypothesis: hypothesis, stopLogProb: Double(stopLP),
                                 rankScore: Double(rank), committedCount: committed.count)
      }
    }
    return result
  }

  private func readResult(committed: [Int], budget: Int) throws -> V2dHypothesis {
    let state = gpu.control.u32
    let length = Int(state[3])
    let slot = Int(state[4])
    guard state[0] == 1, length <= budget, slot <= 16 else {
      throw BenchError("Invalid or nonfinite Metal beam result")
    }
    if metrics.enabled { metrics.steps += Int(state[2]) - 1 }
    return try readPath(committed: committed, slot: slot, length: length, budget: budget)
  }

  private func readPath(committed: [Int], slot: Int, length: Int, budget: Int) throws -> V2dHypothesis {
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
    var stop: V2dHypothesis.Stop?
    if length < budget {
      let terminal = Int(path.u32[2 * (slot * m.cacheSize + length)])
      guard terminal == meta.waitId || terminal == meta.eosId else { throw BenchError("Invalid Metal stop") }
      stop = terminal == meta.waitId ? .wait : .eos
    }
    return V2dHypothesis(ids: ids, logProbs: lp, stop: stop)
  }
}

#if os(macOS)
  // The production path never maps or reads LM logits. These probes are built
  // only into the Mac verification CLI, with explicit --val-only selection.
  extension MetalSession {
    // Use a fixed arrived prefix to force both sides of the draft verifier.
    // Reverse the three candidates to test physical slot remapping, then
    // replace just one and finally all three to force a normal retry.
    func verifyLiveDraft() throws -> (first: Int, second: Int, commits: Int, deep: [Int]) {
      guard options.beamDraft, m.dModel >= 512, m.dModel / m.nHeads == 64,
        spec.decoderFfnDim % 32 == 0, meta.eosId >= 6 else { return (0, 0, 0, [0, 0]) }
      let savedPrefix = priorPrefix, savedSeeds = priorSeeds, savedChildren = priorChildren
      let savedNext = afterCommit
      defer { priorPrefix = savedPrefix; priorSeeds = savedSeeds; priorChildren = savedChildren; afterCommit = savedNext }
      var checks = 0, second = 0, commits = 0, deep = [0, 0]
      // A fourth level needs twelve sibling rows. Probe each short
      // prefix independently, since a bound can prune an entire branch.
      for n in [2, 3, 4, 5, 6, 8, 9, 13] where n >= meta.prefixTokens.count && n + 4 <= m.cacheSize {
        let history = (0..<(n - meta.prefixTokens.count)).map { ($0 * 19 + 7) % meta.eosId }
        // A four-step bound can prune every grandchild in a nearly
        // uniform vocabulary. Exercise the usual live length penalty.
        let budget = history.count + min(48, m.cacheSize - n)
        priorSeeds = []
        let expected = try search(committed: history, beam: 3, final: false, maxTokens: budget)
        let descendants = priorChildren
        let seeds = priorSeeds, children = Array(descendants.prefix(3)), evaluated = gpu.control.u32[2]
        // A winning WAIT or early bound can leave fewer than three candidates.
        if seeds.count != 3 || gpu.control.u32[28] & 3 != 0 { continue }
        if n < 13 && afterCommit.count == 9 {
          let prefix = priorPrefix, next = afterCommit
          for seed in seeds {
            let advanced = history + [seed]
            priorSeeds = []
            let ordinary = try search(committed: advanced, beam: 3, final: false, maxTokens: budget)
            let steps = gpu.control.u32[2]
            priorPrefix = prefix
            priorSeeds = seeds
            afterCommit = next
            let checked = try search(committed: advanced, beam: 3, final: false, maxTokens: budget)
            guard checked.ids == ordinary.ids, checked.logProbs == ordinary.logProbs,
              gpu.control.u32[2] == steps, gpu.control.u32[25] == 0 else {
              throw BenchError("The one-token commit changed a search result")
            }
            commits += 1
          }
          priorPrefix = prefix
        }
        let misses = Array((0..<6).filter { !seeds.contains($0) }.prefix(3))
        for (index, proposal) in [Array(seeds.reversed()), [seeds[0], seeds[1], misses[0]], misses].enumerated() {
          priorSeeds = proposal
          priorChildren = []
          let result = try search(committed: history, beam: 3, final: false, maxTokens: budget)
          let control = gpu.control.u32
          guard control[7] == (index == 0 ? 1 : 0), control[25] == 0, control[2] == evaluated,
            result.ids == expected.ids, result.logProbs == expected.logProbs else {
            throw BenchError("Draft verification changed the search at prefix length \(n), case \(index)")
          }
          checks += 1
        }
        guard children.count == 3, n <= 10, n + 6 <= m.cacheSize else { continue }
        // Reverse both levels. A plausible token with the wrong ancestor
        // must fail even when every proposed token is correct.
        let reordered = children.reversed().map { Child(token: $0.token, parent: 2 - $0.parent) }
        var wrong = reordered
        wrong[0] = Child(token: wrong[0].token, parent: (wrong[0].parent + 1) % 3)
        let bad = (0..<6).first { id in !children.contains(where: { $0.token == id }) }!
        let missing = reordered.map { Child(token: bad, parent: $0.parent) }
        for (index, proposal) in [reordered, wrong, missing, reordered].enumerated() {
          priorSeeds = index == 3 ? misses : Array(seeds.reversed())
          priorChildren = proposal
          let result = try search(committed: history, beam: 3, final: false, maxTokens: budget)
          let control = gpu.control.u32
          let depth: UInt32 = index == 0 ? 2 : (index == 3 ? 0 : 1)
          guard control[7] == depth, control[25] == 0, control[2] == evaluated,
            result.ids == expected.ids, result.logProbs == expected.logProbs else {
            throw BenchError("Second-level draft changed prefix length \(n), case \(index)")
          }
          second += 1
        }
        for depth in 3...4 where n <= 5 && n + 3 * depth <= min(16, m.cacheSize)
          && descendants.count >= 3 * (depth - 1) {
          // Reverse all offered rows. A missing row at any depth must
          // resume at that depth, with the verified parents still in KV.
          var correct = [Child]()
          for level in 0..<(depth - 1) {
            let rows = descendants[3 * level..<(3 * level + 3)]
            correct += rows.reversed().map { Child(token: $0.token, parent: 2 - $0.parent) }
          }
          for hit in 0...depth {
            priorSeeds = hit == 0 ? misses : Array(seeds.reversed())
            priorChildren = correct
            if hit > 0 && hit < depth {
              let first = 3 * (hit - 1)
              let ids = Set(correct[first..<(first + 3)].map(\.token))
              let bad = (0..<6).first { !ids.contains($0) }!
              for j in first..<(first + 3) { priorChildren[j] = Child(token: bad, parent: correct[j].parent) }
            }
            let result = try search(committed: history, beam: 3, final: false, maxTokens: budget)
            let control = gpu.control.u32
            guard control[7] == hit, control[25] == 0, control[2] == evaluated,
              result.ids == expected.ids, result.logProbs == expected.logProbs else {
              throw BenchError("Draft changed a search with \(depth) levels and \(hit) hits at prefix \(n)")
            }
            deep[depth-3] += 1
          }
        }
      }
      return (checks, second, commits, deep)
    }

    func replayScoresForVerification(_ rows: [[Float16]], beam: Int, final: Bool, prune: Bool = false)
      throws -> V2dHypothesis {
      let count = rows.count
      let v = m.vocabSize
      let n = meta.prefixTokens.count
      guard count > 0, count + n <= m.cacheSize, !prune || (beam == 3 && count <= 64)
      else { throw BenchError("Invalid score fixture") }
      try begin(meta.prefixTokens, width: beam)
      if prune { gpu.control.u32[25] = 1 }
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

    func verifyDuplicateProjection() throws -> Int {
      guard omittedVocabRows > 0 else { return 0 }
      let flags = allowed.contents().assumingMemoryBound(to: UInt8.self) + m.vocabSize
      let saved = Array(UnsafeBufferPointer(start: flags, count: tileCount))
      let aliases = flags + tileCount
      guard let duplicate = (0..<m.vocabSize).first(where: { aliases[$0] > 0 }) else {
        throw BenchError("Missing suppressed-row alias")
      }
      let rows = min(8, m.cacheSize)
      let args = [m.vocabSize, meta.eosId, meta.waitId, 1, 0, 0, tileCount, 0, 0, 0, m.cacheSize, 1, 0, 0]
      for r in 0..<rows {
        targets.u32[r] = UInt32([duplicate, meta.eosId, meta.waitId, 0][r % 4])
        for j in 0..<m.dModel { normalized.fp32[r * m.dModel + j] = Float((j + r) % 41) / 23 - 0.7 }
      }
      gpu.control.u32[0] = 0
      func run() throws -> [UInt32] {
        try gpu.submit("Verify exact suppressed-row mass") { e in
          project(e, rows: rows, args: args)
        }
        return Array(UnsafeBufferPointer(start: scores.u32, count: rows))
      }
      let compact = try run()
      memset(flags, 0, tileCount)
      defer { saved.withUnsafeBufferPointer { flags.update(from: $0.baseAddress!, count: tileCount) } }
      let dense = try run()
      guard compact == dense, dense.allSatisfy({ Float(bitPattern: $0).isFinite }) else {
        throw BenchError("Suppressed-row reuse changed a forced log probability")
      }
      return rows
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

    var revisionGpuMsForVerification: Double { revision?.gpuMs ?? 0 }

    // Inspect the same GPU logits that supplied blankProb. Only the Mac
    // probe requests a CPU-visible backing. Ties go to the first class.
    func blankWinnersForVerification(_ n: Int) throws -> [UInt8] {
      guard ctc.storageMode == .shared, (1...16).contains(n) else {
        throw BenchError("A CTC probe needs a readable quantum")
      }
      return try (0..<n).map { t in
        let row = UnsafeBufferPointer(start: ctc.fp32.advanced(by: t * spec.ctcClasses),
                                      count: spec.ctcClasses)
        guard row.allSatisfy(\.isFinite), let maximum = row.max() else { throw BenchError("Invalid CTC row") }
        return row.firstIndex(of: maximum) == spec.blankId ? 1 : 0
      }
    }

    func beginArrivedForVerification(_ frames: Int) throws {
      try encodeRevision(frames, source: arrivedPrefix(frames))
    }

    func revisionHiddenForVerification() throws -> [Float] {
      guard let revision, revisionKV != nil, revisionLength > 0 else {
        throw BenchError("No active native revision")
      }
      return revision.hidden(revisionLength)
    }

    // Check every layer's stored bits as well as the final hidden vectors.
    // Include the per-head scales, excluding all hidden padding and stale rows.
    func sourceBytesForVerification(start: Int, count: Int) -> Data {
      guard let encoderKV else { return Data() }
      let boundary = encoderKV.rowBytes * encoderKV.layers
      let stride = boundary + liveKV.rowBytes * liveKV.layers
      var bytes = Data(count: stride * count)
      bytes.withUnsafeMutableBytes { raw in
        for i in 0..<count {
          let slot = m.prefixSinkBins + (start + i) % m.neuralCapacity
          let dst = raw.baseAddress! + i * stride
          encoderKV.copyFrame(time: slot, into: dst)
          liveKV.copyFrame(time: slot, into: dst + boundary)
        }
      }
      return bytes
    }

    func crossForVerification(start: Int, count: Int) -> [Float] {
      var rows = [Float]()
      let width = 2 * m.dModel
      rows.reserveCapacity(count * spec.nDecLayers * width)
      for t in start..<(start + count) {
        let slot = m.prefixSinkBins + t % m.neuralCapacity
        for layer in 0..<spec.nDecLayers {
          rows += liveKV.read(layer: layer, time: slot)
        }
      }
      return rows
    }

    // The verification stream has already ingested a complete quantum.
    // Hide the suffix from cross attention while retaining the actual
    // physical ring end. No live entry point can rewind the visibility.
    func prefixLogitsForVerification(arrived: Int) throws -> [Float] {
      let saved = offset, visible = m.prefixSinkBins + arrived
      guard revisionKV == nil, visible > m.prefixSinkBins, (1...15).contains(saved - visible)
      else { throw BenchError("Invalid live cutoff for the decoder probe") }
      offset = visible
      defer { offset = saved }
      return try logitsForVerification(meta.prefixTokens, tokens: [], parents: [])
    }

    // Two successive steps fork and duplicate parents. Return unrounded FP32
    // scores for numerical diagnosis before applying the FP16 search contract.
    func logitsForVerification(_ ids: [Int], tokens: [[Int]], parents: [[Int]]) throws -> [Float] {
      let out = try gpu.buffer(4 * 3 * m.vocabSize, "Logit probe", shared: true)
      try begin(ids, width: tokens.isEmpty ? 1 : 3, extra: tokens.count)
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
