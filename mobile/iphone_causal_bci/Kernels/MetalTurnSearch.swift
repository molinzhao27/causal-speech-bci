import Foundation
import Metal

/// Optional endpoint state. Owned by the inference actor through TurnRescorer.
/// Uses the existing causal encoder and weight mapping. No live decoder state
/// or recording is retained to perform a second neural pass.
final class MetalTurnSearch {
  struct Path: Equatable {
    let tokens: [Int]
    let rawLogProb: Double
    let text: String
  }
  static let silenceBins = 64
  private static let maxBeam = 16
  private let session: MetalSession
  private let tokenizer: BPETokenizer
  private let silence: MetalCache
  private var gpu: MetalContext { session.gpu }
  private var meta: V2dTokens { session.meta }
  private var m: V2dManifest { session.m }
  private let budget, capacity, treeStride: Int
  private var cache: (width: Int, buffer: MTLBuffer)?
  let prompt, logits: MTLBuffer
  private let ancestry: MTLBuffer
  private let stats, rows, links, sums: MTLBuffer
  private let nodes, ancestors, parents, targets, forced: MTLBuffer
  private let teacherTiles: Int
  private let pipelines: Pipelines
  private var program: MetalBeamCommands?

  private struct Pipelines {
    let stats, top, advance, embed, attend, project, gather, beamAttention: MTLComputePipelineState
    let beam8, beam16, beam16Wide, teacher, teacherWide, norm2, norm4: MTLComputePipelineState
    init(_ gpu: MetalContext) throws {
      let library = try MetalContext.library(gpu.device)
      func make(_ name: String, indirect: Bool = false, stripes: UInt16? = nil) throws -> MTLComputePipelineState {
        let values = MTLFunctionConstantValues()
        if var stripes { values.setConstantValue(&stripes, type: .ushort, index: 10) }
        if name == "turnEmbed" || name == "turnTeacherProject" || name.hasPrefix("turnGemm") {
          var bits = name.hasPrefix("turnGemm") ? 8 : UInt16(gpu.weights["vocab"]!.spec.bits)
          values.setConstantValue(&bits, type: .ushort, index: 0)
        }
        let descriptor = MTLComputePipelineDescriptor()
        descriptor.computeFunction = try library.makeFunction(name: name, constantValues: values)
        descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = true
        #if !targetEnvironment(simulator)
          descriptor.supportIndirectCommandBuffers = indirect
        #endif
        let state = try gpu.device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
        guard state.threadExecutionWidth == 32 else { throw BenchError("Unsupported Metal SIMD width.") }
        return state
      }
      beamAttention = try make("turnBeamAttention", indirect: true)
      beam8 = try make("turnGemm8", indirect: true)
      beam16 = try make("turnGemm16", indirect: true)
      beam16Wide = try make("turnGemm16Wide", indirect: true)
      teacher = try make("turnGemmTeacher")
      teacherWide = try make("turnGemmTeacherWide")
      norm2 = try make("turnResidualNorm", indirect: true, stripes: 2)
      norm4 = try make("turnResidualNorm", indirect: true, stripes: 4)
      stats = try make("turnStats", indirect: true)
      top = try make("turnTop", indirect: true)
      advance = try make("turnAdvance", indirect: true)
      embed = try make("turnEmbed")
      attend = try make("turnTreeAttention")
      project = try make("turnTeacherProject")
      gather = try make("turnGather")
    }
  }

  struct Product {
    let state: MTLComputePipelineState
    let columns, threads: Int
  }

  func product(_ s: MetalSpec.Tensor, rows: Int, stripes: Int) -> Product? {
    guard rows >= 8, s.bits == 8, s.cols == s.stride, s.group == s.cols,
          s.rows.isMultiple(of: 8), s.cols.isMultiple(of: (rows <= 16 ? 128 : 64) * stripes)
    else { return nil }
    if rows == 8 { return Product(state: pipelines.beam8, columns: 8, threads: 32) }
    guard s.rows.isMultiple(of: 16), rows <= 32 || s.rows <= 1024 else { return nil }
    // The two large FFN projections benefit from a second 8-column tile.
    // The 768-wide outputs need more independent work groups instead.
    let wide = rows <= 16 ? max(s.rows, s.cols) >= 3072 : rows > 32 || s.rows > 1024
    let state = rows <= 16 ? (wide ? pipelines.beam16Wide : pipelines.beam16)
                           : (wide ? pipelines.teacherWide : pipelines.teacher)
    return Product(state: state, columns: wide ? 16 : 8, threads: 64)
  }


  func residualNorm(width: Int, stripes: Int) -> MTLComputePipelineState? {
    guard width == 768 else { return nil }
    return stripes == 2 ? pipelines.norm2 : (stripes == 4 ? pipelines.norm4 : nil)
  }

  // Preparation is permitted only before a take. Day zero is the earliest
  // training affine in the T15 export used by the Python background scorer.
  init(runtime: CausalStreamingEngine.V2d, prepareBeam: Int? = nil) throws {
    guard let session = runtime.kernels as? MetalSession, session.m.pureMetal,
          let day = session.m.dayAffines.dayIds.min() else {
      throw BenchError("Turn-end scoring needs a trained Metal model.")
    }
    let gpu = session.gpu, m = session.m, prefix = session.meta.prefixTokens
    let budget = min(48, m.cacheSize - prefix.count)
    let capacity = session.turnTreeCapacity
    let teacherTiles = (session.meta.eosId + 32) / 32
    let mask = session.turnMask.contents().assumingMemoryBound(to: UInt8.self)
    guard !prefix.isEmpty, (1..<m.vocabSize).contains(session.meta.eosId),
          (0..<session.meta.eosId).lazy.filter({ mask[$0] & 2 != 0 }).prefix(Self.maxBeam).count == Self.maxBeam,
          m.dModel == 64 * m.nHeads, m.dModel >= 512, m.vocabSize.isMultiple(of: 8),
          teacherTiles * 32 <= m.vocabSize,
          m.vocabSize <= 65536, m.maxSourcePositions <= 4096, m.neuralCapacity >= Self.silenceBins,
          m.prefixSinkBins + Self.silenceBins <= 128, prefix.count + budget <= 65,
          budget >= 2, capacity >= prefix.count + budget, session.options.gpuSearch
    else { throw BenchError("This Whisper export does not support turn-end scoring.") }
    self.session = session
    self.tokenizer = runtime.tokenizer
    self.budget = budget
    self.capacity = capacity
    self.teacherTiles = teacherTiles
    self.treeStride = prefix.count + budget
    pipelines = try Pipelines(gpu)
    let tileCount = (m.vocabSize + 127) / 128
    let maxRows = Self.maxBeam * treeStride
    prompt = try gpu.buffer(4 * prefix.count, "Turn prompt", shared: true)
    for (i, token) in prefix.enumerated() { prompt.u32[i] = UInt32(token) }
    ancestry = try gpu.buffer(4 * treeStride * 2 * Self.maxBeam, "Turn beam ancestry", shared: true)
    let needed = max(4 * Self.maxBeam * m.vocabSize, 8 * capacity * teacherTiles)
    logits = session.turnScratch.length >= needed ? session.turnScratch : try gpu.buffer(needed, "Turn projections")
    stats = try gpu.buffer(24 * Self.maxBeam * tileCount, "Turn probability tiles")
    rows = try gpu.buffer(4 * (2 + 3 * Self.maxBeam) * Self.maxBeam, "Turn top tokens")
    links = try gpu.buffer(4 * 5 * budget * Self.maxBeam, "Turn finished paths", shared: true)
    sums = try gpu.buffer(4 * 32, "Turn beam bounds", shared: true)
    nodes = try gpu.buffer(8 * maxRows, "Silence teacher tokens", shared: true)
    ancestors = try gpu.buffer(4 * maxRows * treeStride, "Silence teacher attention", shared: true)
    parents = try gpu.buffer(4 * maxRows, "Silence teacher parents", shared: true)
    targets = try gpu.buffer(4 * maxRows * Self.maxBeam, "Silence teacher targets", shared: true)
    forced = try gpu.buffer(4 * maxRows, "Silence log probabilities", shared: true)

    try Task.checkCancellation()
    try runtime.reset(day: day)
    let zeros = try V2dRecording(Data(count: 2 * m.inChannels * Self.silenceBins),
                                 frames: Self.silenceBins, channels: m.inChannels, dtype: .fp16)
    for start in stride(from: 0, to: Self.silenceBins, by: 16) {
      try Task.checkCancellation()
      try runtime.append(zeros, start: start, count: 16)
    }
    let source = try session.turnSource()
    guard source.visible == Self.silenceBins + m.prefixSinkBins else { throw BenchError("Missing silence frames.") }
    silence = try source.cache.snapshot(m, count: source.visible)
    // Record the invariant decoder commands off the first release path.
    // Only the cross-attention grid may need resizing at an endpoint.
    if let prepareBeam {
      try prepare(prepareBeam)
      _ = try commands(beam: prepareBeam)
    }
  }

  private func arguments(beam: Int) -> [Int] {
    [m.vocabSize, meta.eosId, beam, (m.vocabSize + 127) / 128,
     meta.prefixTokens.count, treeStride, budget]
  }

  private func summarize(_ e: MetalDispatch, _ args: [Int], input: MTLBuffer, output: MTLBuffer, count: Int) {
    e.setComputePipelineState(pipelines.stats)
    e.bind(input, 0)
    e.bind(session.turnMask, 1)
    e.bind(stats, 2)
    e.args(args, 3)
    e.groups(args[3], count)
    e.setComputePipelineState(pipelines.top)
    e.bind(input, 0)
    e.bind(session.turnMask, 1)
    e.bind(stats, 2)
    e.args(args, 3)
    e.bind(output, 4)
    e.groups(count)
  }

  private func encode(_ e: MetalDispatch, step: Int, beam: Int) {
    let args = arguments(beam: beam)
    session.turnBeamStep(e, self, step: step, beam: beam)
    summarize(e, args, input: logits, output: rows, count: step == 0 ? 1 : beam)
    e.setComputePipelineState(pipelines.advance)
    e.bind(rows, 0)
    e.bind(ancestry, 1)
    e.bind(links, 2)
    e.args(args, 3)
    e.bind(sums, 4)
    e.groups(1)
  }

  // Only borrowed page addresses and the current visible length may change
  // between turns. Keep the live decoder's own indirect program intact.
  private func commands(beam: Int) throws -> MetalBeamCommands? {
    let source = try session.turnSource()
    #if targetEnvironment(simulator)
      return nil
    #else
      guard source.end <= source.cache.capacity, source.cache.capacity.isMultiple(of: 32) else { return nil }
      let span = min(source.cache.capacity, (source.end + 255) / 256 * 256)
      let key = MetalBeamCommands.Key(selfBuffer: ObjectIdentifier(cache!.buffer),
        sourceBuffer: ObjectIdentifier(source.cache.buffer(0)), sourceCapacity: source.cache.capacity,
        sourceSpan: span, beam: beam)
      if let program, program.key != key, source.cache.page > 0 {
        let recording = MetalDispatch(recording: program)
        _ = try program.resize(key) { session.turnResizeCross(recording, layer: $0, rows: $1) }
      }
      if program?.key != key {
        let next = try MetalBeamCommands(gpu, key: key, layers: session.spec.nDecLayers)
        encode(MetalDispatch(recording: next), step: 1, beam: beam)
        try next.finishVariant(0)
        program = next
      }
      program?.prepare([], prefix: meta.prefixTokens.count, visible: source.visible)
      return program
    #endif
  }

  private func prepare(_ beam: Int) throws {
    try Task.checkCancellation()
    guard beam == 8 || beam == 16 else { throw BenchError("Choose 8 or 16 turn-end paths.") }
    if cache?.width != beam {
      program = nil
      cache = nil
      let size = 8 * treeStride * m.dModel * session.spec.nDecLayers * beam
      cache = (beam, try gpu.buffer(size, "Turn self KV"))
    }
  }

  func attend(_ e: MetalDispatch, qkv: MTLBuffer, output: MTLBuffer, rows: Int, layer: Int, prefill: Bool) {
    let state = cache!
    e.setComputePipelineState(pipelines.beamAttention)
    e.bind(qkv, 0)
    e.bind(state.buffer, 1)
    e.bind(ancestry, 2)
    e.bind(output, 3)
    e.args([m.dModel, layer, state.width, treeStride, meta.prefixTokens.count, prefill ? 1 : 0], 4)
    e.groups(m.nHeads, rows)
  }

  private func begin(_ beam: Int) throws -> MetalBeamCommands? {
    try prepare(beam)
    let control = gpu.control
    memset(control.contents(), 0, 32 * 4)
    control.u32[1] = 1
    memset(ancestry.contents(), 0, treeStride * 4)
    sums.fp32.update(repeating: 0, count: 16)
    (sums.fp32 + 16).update(repeating: -.infinity, count: 16)
    return try commands(beam: beam)
  }

  func finishedPaths(beam: Int) throws -> [Path] {
    let indirect = try begin(beam)
    // Slice across short command buffers on the same serial queue so CoreAnimation
    // can preempt during a long Beam-8/16 search without changing any result.
    let chunk = 4
    let slices = (budget + chunk - 1) / chunk
    let duration = try gpu.submitSliced("Turn-end Whisper beam", slices: slices) { slice, e in
      let first = slice * chunk
      let end = min(budget, first + chunk)
      if slice == 0 {
        encode(e, step: 0, beam: beam)
        if end > 1 {
          if let indirect {
            indirect.execute(e, steps: end - 1, first: 1)
          } else {
            for step in 1..<end { encode(e, step: step, beam: beam) }
          }
        }
      } else if let indirect {
        indirect.execute(e, steps: end - first, first: first)
      } else {
        for step in first..<end { encode(e, step: step, beam: beam) }
      }
    }
    #if os(macOS)
      searchGPUms = duration
      searchSteps = Int(gpu.control.u32[2])
    #endif
    return try finished(beam)
  }

  private func finished(_ beam: Int) throws -> [Path] {
    let control = gpu.control
    let steps = Int(control.u32[2])
    guard control.u32[0] == 1, (1...budget).contains(steps) else { throw BenchError("Invalid turn-end beam.") }
    // Terminals are ordered by native beam score, with earlier parents first
    // on ties. Return the *unnormalized* allowed log probability, including EOS.
    let scores = links.fp32, history = links.u32
    let finished = (0..<(steps * beam)).filter { scores[$0 * 5].isFinite }.sorted {
      let a = scores[$0 * 5], b = scores[$1 * 5]
      return a == b ? $0 < $1 : a > b
    }
    return try finished.prefix(beam).map { stop in
      var parent = stop % beam
      var score = Double(scores[stop * 5 + 1])
      var ids = [Int](repeating: 0, count: stop / beam)
      for i in ids.indices.reversed() {
        let at = (i * beam + parent) * 5
        score += Double(scores[at + 2])
        ids[i] = Int(history[at + 3])
        parent = Int(history[at + 4])
        guard parent < beam, ids[i] < meta.eosId else { throw BenchError("Invalid turn token ancestry.") }
      }
      guard score.isFinite else { throw BenchError("Invalid turn probability.") }
      return Path(tokens: ids, rawLogProb: score, text: tokenizer.text(ids))
    }
  }

  // Each batch is a forest of possible continuations from a single prompt.
  // Split only when a pathological set of disjoint paths exceeds the reusable
  // activation scratch. All batches share one command buffer and one wait.
  struct Tree {
    let silence: MetalCache
    let visible: Int
    let owner: MetalTurnSearch
    var base = 0, count = 0, firstEdge = 0, edgeCount = 0

    func embed(_ e: MetalDispatch, positions: MTLBuffer, output: MTLBuffer, rows: Int) {
      let vocab = owner.gpu.weights["vocab"]!
      let s = vocab.spec
      e.setComputePipelineState(owner.pipelines.embed)
      e.bind(vocab, 0)
      e.bind(owner.nodes, 1, offset: base * 8)
      e.bind(positions, 2)
      e.bind(output, 3)
      e.args([s.cols, s.rows, s.stride, s.group, rows, 0, 0], 4)
      e.groups((s.cols + 127) / 128, rows)
    }

    func attend(_ e: MetalDispatch, qkv: MTLBuffer, output: MTLBuffer, rows: Int) {
      e.setComputePipelineState(owner.pipelines.attend)
      e.bind(qkv, 0)
      e.bind(owner.nodes, 1, offset: base * 8)
      e.bind(owner.ancestors, 2, offset: base * owner.treeStride * 4)
      e.bind(output, 3)
      e.args([owner.m.dModel, owner.treeStride], 4)
      e.groups(owner.m.nHeads, rows)
    }
  }

  func backgroundLogProbs(_ paths: [[Int]]) throws -> [Double] {
    try teacher(paths, source: silence, visible: Self.silenceBins + m.prefixSinkBins)
  }

  func projectTeacher(_ e: MetalDispatch, input: MTLBuffer, tree: Tree) {
    let vocab = gpu.weights["vocab"]!, width = tree.count > 32 ? 64 : 32
    let s = vocab.spec
    var trace: MTLBuffer?
    #if os(macOS)
      trace = teacherTrace
    #endif
    e.setComputePipelineState(pipelines.project)
    e.bind(vocab, 0)
    e.bind(input, 1)
    e.bind(session.turnMask, 2)
    e.bind(logits, 3)
    e.bind(targets, 4, offset: tree.base * Self.maxBeam * 4)
    e.bind(forced, 5, offset: tree.firstEdge * 4)
    e.args([s.cols, s.rows, s.stride, s.group, tree.count, 0, 0,
            meta.eosId, meta.prefixTokens.count, teacherTiles, trace == nil ? 0 : 1], 6)
    e.bind(trace ?? logits, 8)
    e.groups(teacherTiles, (tree.count + width - 1) / width, threads: width * 2)
  }

  private func teacher(_ paths: [[Int]], source: MetalCache, visible: Int) throws -> [Double] {
    try Task.checkCancellation()
    guard !paths.isEmpty, paths.count <= Self.maxBeam else { throw BenchError("Invalid Whisper path count.") }
    let mask = session.turnMask.contents().assumingMemoryBound(to: UInt8.self)
    var batches = [Tree]()
    var tree = Tree(silence: source, visible: visible, owner: self)
    var children = [SIMD2<UInt32>: (node: Int, edge: Int)]()
    var degree = [Int](repeating: 0, count: paths.count * treeStride)
    var indices = [[Int]]()
    indices.reserveCapacity(paths.count)
    let nodeData = nodes.u32, targetData = targets.u32, upstream = ancestors.u32, parentData = parents.u32
    let prefix = meta.prefixTokens
    func append(_ token: Int, parent: Int, position: Int) -> Int {
      let row = tree.count, absolute = tree.base + row
      nodeData[absolute * 2] = UInt32(token)
      nodeData[absolute * 2 + 1] = UInt32(position)
      (targetData + absolute * Self.maxBeam).update(repeating: 0, count: Self.maxBeam)
      let ancestry = upstream + absolute * treeStride
      if position > 0 {
        ancestry.update(from: upstream + (tree.base + parent) * treeStride, count: position)
      }
      ancestry[position] = UInt32(row)
      tree.count += 1
      return row
    }
    func edge(_ parent: Int, _ token: Int) -> Int {
      let i = tree.firstEdge + tree.edgeCount
      let row = tree.base + parent
      // Each path can contribute at most one transition per parent.
      parentData[i] = UInt32(parent)
      targetData[row * Self.maxBeam + degree[row]] = UInt32((tree.edgeCount + 1) << 16 | token)
      degree[row] += 1
      tree.edgeCount += 1
      return i
    }
    for path in paths {
      guard path.count < budget, path.enumerated().allSatisfy({ i, token in
        (0..<meta.eosId).contains(token) && mask[token] & (i == 0 ? 2 : 1) != 0
      }) else { throw BenchError("Invalid or suppressed Whisper teacher token.") }
      var needed = path.count
      if tree.count + needed > capacity {
        // Near the row limit charge only the new suffix. Sharing can keep
        // even long, very similar alternatives in one projection batch.
        var node = prefix.count - 1
        for token in path {
          guard let child = children[SIMD2(UInt32(node), UInt32(token))] else { break }
          node = child.node
          needed -= 1
        }
      }
      if tree.count + needed > capacity {
        batches.append(tree)
        tree.base += tree.count
        tree.firstEdge += tree.edgeCount
        tree.count = 0
        tree.edgeCount = 0
        children.removeAll(keepingCapacity: true)
      }
      if tree.count == 0 {
        for (i, token) in prefix.enumerated() { _ = append(token, parent: i - 1, position: i) }
      }
      var parent = prefix.count - 1
      var pathEdges = [Int]()
      pathEdges.reserveCapacity(path.count + 1)
      for (i, token) in path.enumerated() {
        let key = SIMD2(UInt32(parent), UInt32(token))
        if let child = children[key] {
          pathEdges.append(child.edge)
          parent = child.node
        } else {
          let node = append(token, parent: parent, position: prefix.count + i)
          let index = edge(parent, token)
          children[key] = (node, index)
          pathEdges.append(index)
          parent = node
        }
      }
      pathEdges.append(edge(parent, meta.eosId))
      indices.append(pathEdges)
    }
    batches.append(tree)
    gpu.control.u32[0] = 0
    let duration = try gpu.submit("Whisper silence teacher forcing") { e in
      for batch in batches {
        session.turnTeacher(e, self, tree: batch, rows: batch.count)
        e.setComputePipelineState(pipelines.gather)
        e.bind(logits, 0)
        e.bind(parents, 1, offset: batch.firstEdge * 4)
        e.args([teacherTiles], 2)
        e.bind(forced, 3, offset: batch.firstEdge * 4)
        e.groups(batch.edgeCount)
      }
    }
    #if os(macOS)
      teacherGPUms = duration
      teacherRows = tree.base + tree.count
      teacherBatches = batches.count
    #endif
    let logProbs = forced.fp32
    return try indices.map { path in
      let lp = path.reduce(0.0) { $0 + Double(logProbs[$1]) }
      guard lp.isFinite else { throw BenchError("Nonfinite Whisper background score.") }
      return lp
    }
  }

  #if os(macOS)
    private(set) var searchGPUms = 0.0, teacherGPUms = 0.0
    var teacherTrace: MTLBuffer?
    private(set) var searchSteps = 0, teacherRows = 0, teacherBatches = 0
    var backgroundCacheForVerification: MetalCache { silence }
    var beamBufferForVerification: MTLBuffer? { cache?.buffer }

    // The cohort verifier alternates beam widths on each recording. Exclude
    // reconfiguration from the measurement, as Studio fixes a width per pack.
    func prepareForVerification(beam: Int) throws {
      try prepare(beam)
      _ = try commands(beam: beam)
    }
    func distributionForVerification(_ values: [Float], first: Bool) throws -> (Double, [Int], [Double]) {
      guard values.count == m.vocabSize else { throw BenchError("Invalid verification logits") }
      let input = try gpu.buffer(4 * values.count, "Verify allowed vocabulary", shared: true)
      let output = try gpu.buffer(rows.length / Self.maxBeam, "Verify top tokens", shared: true)
      values.withUnsafeBufferPointer { input.fp32.update(from: $0.baseAddress!, count: values.count) }
      gpu.control.u32[0] = 0
      gpu.control.u32[2] = first ? 0 : 1
      try gpu.submit("Verify allowed vocabulary") { e in
        summarize(e, arguments(beam: Self.maxBeam), input: input, output: output, count: 1)
      }
      let ids = (0..<Self.maxBeam).map { Int(output.u32[2 + Self.maxBeam * 2 + $0]) }
      let raw = (0..<Self.maxBeam).map { Double(output.fp32[2 + Self.maxBeam + $0]) }
      return (Double(output.fp32[1]), ids, raw)
    }

    // Replay the same indirect program one step per submission for the
    // independent log-softmax check. Only the Mac test harness can trace.
    func traceForVerification(beam: Int, save: (MTLBuffer, Int) throws -> Void) throws -> [Path] {
      let indirect = try begin(beam)
      for step in 0..<budget {
        try gpu.submit("Verify turn probabilities") { e in
          if step > 0, let indirect { indirect.execute(e, steps: 1, first: step) }
          else { encode(e, step: step, beam: beam) }
        }
        try save(logits, step == 0 ? 1 : beam)
        if gpu.control.u32[0] != 0 { break }
      }
      return try finished(beam)
    }

    func teacherRowsForVerification() -> [[Int]] {
      precondition(teacherBatches == 1)
      return (0..<teacherRows).map { row in
        (0...Int(nodes.u32[2 * row + 1])).map { i in
          Int(nodes.u32[2 * Int(ancestors.u32[row * treeStride + i])])
        }
      }
    }
    // Independent teacher forcing on the same arrived features for verification.
    func acousticForVerification(_ paths: [[Int]]) throws -> [Double] {
      let source = try session.turnSource()
      return try teacher(paths, source: source.cache, visible: source.visible)
    }
    var backgroundBytes: Int { silence.bytes }
  #endif
}
