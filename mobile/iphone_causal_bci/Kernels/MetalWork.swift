import Foundation
import Metal

// Algorithmic work, independent of clocks. Count useful dense, convolution,
// attention, temporal filter and physical-array dot products. One MAC is two
// FLOPs. Scalar epilogues, nonlinear functions, masking, padding, integer
// unpacking and beam selection are outside this convention.
struct MetalOperands: Encodable {
  var linearMacs = 0, attentionMacs = 0
  var weightBytes = 0, kvReadBytes = 0, kvWriteBytes = 0
  var macs: Int { linearMacs + attentionMacs }
  var readBytes: Int { weightBytes + kvReadBytes }

  mutating func add(_ b: Self) {
    linearMacs += b.linearMacs
    attentionMacs += b.attentionMacs
    weightBytes += b.weightBytes
    kvReadBytes += b.kvReadBytes
    kvWriteBytes += b.kvWriteBytes
  }
}

// Weight traffic counts each matrix plus its packed scales, offsets and
// biases once per invocation, excluding inter-tensor gaps. Count lookup rows
// individually. Each attention invocation consumes one visible KV sequence,
// shared across queries, and one logical self path per beam on expansion.
// These are exact payload sizes for that reuse convention. Cache-line fills,
// evictions, speculative loads and physical DRAM transactions are different.
struct MetalWorkPlan {
  let width, layers, decoderLayers, encoderRow, crossRow, selfRow: Int
  let encoder: MetalOperands
  let decoderMacsPerRow, decoderWeightBytes, decoderMatrixBytes, embeddingBytes: Int
  var vocabMacs, vocabWeightBytes: Int
  private let frontendPerRow, stackPerRow, stackBytes, turnWeightBytes, crossTileBytes: Int
  private let frontendLevels: [Int]

  mutating func omitVocabularyRows(_ count: Int) {
    vocabMacs -= count * width
    vocabWeightBytes -= count * (embeddingBytes + 2)
  }

  init(_ m: V2dManifest, kv: MetalKVMode) {
    let spec = m.metal!
    let d = m.dModel, c = m.inChannels
    width = d
    layers = spec.nEncLayers
    decoderLayers = spec.nDecLayers
    func bytes(_ packed: Bool) -> Int {
      guard packed else { return 4 * d }
      return kv == .q11 ? 2 * 90 * m.nHeads : 2 * d + 4 * m.nHeads * kv.blocksPerHead
    }
    encoderRow = bytes(kv.packsEncoder) * spec.nEncLayers
    crossRow = bytes(kv.packsCross) * spec.nDecLayers
    selfRow = bytes(kv.packsSelf) * spec.nDecLayers
    let vocab = spec.tensors["vocab"]!
    vocabMacs = vocab.rows * vocab.cols
    vocabWeightBytes = vocab.bytes
    embeddingBytes = vocab.bytes / vocab.rows - 2  // no row bias for embed

    // The encoder runs a full quantum even on a partial or final call.
    // Only complete, non-final, 16-bin calls enter the live statistics.
    let calibrationBytes = (m.dayAffines.dtype == "<f4" ? 4 : 2) * c * 129
    var front = MetalOperands(linearMacs: 16 * c * (7 + 128), weightBytes: calibrationBytes)
    let depth = spec.widths.count
    let stationary = spec.unetCausalMode == "frame_ln_stationary"
    var decMacs = 0, decBytes = 0, matrixBytes = 0
    var stack = 0, encodedBytes = 0, turnBytes = front.weightBytes, other = [Int](repeating: 0, count: depth + 1)
    frontendPerRow = c * (7 + 128)
    crossTileBytes = spec.tensors["cross_kv"]?.bytes ?? 0
    for (name, tensor) in spec.tensors where name != "vocab" {
      let matrix = tensor.raw ? 0 : tensor.rows * tensor.cols
      if name.hasPrefix("dec.") {
        decMacs += matrix
        decBytes += tensor.bytes
        if !tensor.raw { matrixBytes += tensor.bytes }
        continue
      }
      var level = 0
      if !stationary {
        let parts = name.split(separator: ".")
        switch parts[0] {
        case "down": level = Int(parts[1])!
        case "mid": level = depth
        case "refine": level = depth - 1 - Int(parts[1])!
        case "up": level = depth - Int(parts[1])!
        default: break
        }
      }
      front.linearMacs += (16 >> level) * matrix
      front.weightBytes += tensor.bytes
      if name == "ctc" || name == "ctc.ln" { continue }
      if name.hasPrefix("enc.") || name == "cross_kv" {
        stack += matrix
        encodedBytes += tensor.bytes
      } else {
        other[level] += matrix
      }
      turnBytes += tensor.bytes
    }
    encoder = front
    frontendLevels = other
    stackPerRow = stack
    stackBytes = encodedBytes
    turnWeightBytes = turnBytes
    decoderMacsPerRow = decMacs
    decoderWeightBytes = decBytes
    decoderMatrixBytes = matrixBytes
  }

  func revision(frames: Int, sequence n: Int, crossTiles: Int, reuse: Bool) -> MetalOperands {
    // No CTC and no decoder prompt in the offline encoder. The U-Net has
    // no sinks. The bidirectional stack includes the raw prefix. Count
    // K/V in the local FP32 QKV projection, not a second live cache.
    var macs = frames * frontendPerRow + n * stackPerRow
    for (level, matrix) in frontendLevels.enumerated() {
      let stride = 1 << level
      macs += ((frames + stride - 1) / stride) * matrix
    }
    if reuse { macs = n * stackPerRow }
    let weights = reuse ? stackBytes : turnWeightBytes
    let attentionBytes = 8 * width * layers * n
    return MetalOperands(linearMacs: macs, attentionMacs: 2 * width * layers * n * n,
                         weightBytes: weights + (crossTiles - 1) * crossTileBytes,
                         kvReadBytes: attentionBytes, kvWriteBytes: attentionBytes + crossRow * n)
  }

  func chunk(visible: Int) -> MetalOperands {
    var result = encoder
    // Query i sees the prior frames and the first i+1 frames of this chunk.
    result.attentionMacs = 2 * width * layers * (16 * visible - 120)
    result.kvReadBytes = encoderRow * visible
    result.kvWriteBytes = (encoderRow + crossRow) * 16
    return result
  }

  func prompt(_ tokens: Int, visible: Int, projected: Int = 1, depth: Int = 0) -> MetalOperands {
    // Three sibling queries at each offered depth. Charge every row,
    // including a miss or early stop, but never charge sibling attention.
    let added = 3 * depth
    let count = tokens + added
    let pairs = tokens * (tokens + 1) / 2 + added * tokens + 3 * depth * (depth + 1) / 2 + count * visible
    // Larger prompts use separate SIMD groups for GEMM and the three
    // expansion GEMVs in one dispatch. Charge both weight streams even
    // though the device can serve the second pass from its caches.
    let reload = depth > 0 && tokens >= 6 ? decoderMatrixBytes : 0
    return MetalOperands(
      linearMacs: decoderMacsPerRow * count + vocabMacs * (projected + added),
      attentionMacs: 2 * width * decoderLayers * pairs,
      weightBytes: decoderWeightBytes + reload + embeddingBytes * count
        + vocabWeightBytes * ((projected + 7) / 8),
      kvReadBytes: selfRow * count + crossRow * visible, kvWriteBytes: selfRow * count)
  }

  func expansion(_ beam: Int, path: Int, visible: Int) -> MetalOperands {
    MetalOperands(
      linearMacs: (decoderMacsPerRow + vocabMacs) * beam,
      attentionMacs: 2 * width * decoderLayers * beam * (path + visible),
      weightBytes: decoderWeightBytes + embeddingBytes * beam + vocabWeightBytes,
      kvReadBytes: selfRow * path * beam + crossRow * visible, kvWriteBytes: selfRow * beam)
  }
}

// Count real command buffers, encoders, dispatches and explicit blocking
// waits at their call sites. An empty ICB range is not a compute dispatch.
struct MetalLaunches: Encodable {
  var submissions = 0, computeEncoders = 0, cpuGpuWaits = 0
  var dispatches = 0, directDispatches = 0, indirectDispatches = 0
  var indirectRanges = 0, emptyRanges = 0
  var gpuMs = 0.0

  mutating func add(_ b: Self) {
    submissions += b.submissions
    computeEncoders += b.computeEncoders
    cpuGpuWaits += b.cpuGpuWaits
    dispatches += b.dispatches
    directDispatches += b.directDispatches
    indirectDispatches += b.indirectDispatches
    indirectRanges += b.indirectRanges
    emptyRanges += b.emptyRanges
    gpuMs += b.gpuMs
  }
}

// Use frequency counts for integer work. Do not retain a per-token copy of
// every constant matrix size or materialize a trace of private transcripts.
private struct WorkHistogram {
  private var counts = [Int: Int]()
  private var sum = 0
  mutating func add(_ value: Int) {
    counts[value, default: 0] += 1
    sum += value
  }
  func summary(_ count: Int) -> MetalWork.Quantity {
    let keys = counts.keys.sorted()
    func percentile(_ p: Int) -> Int {
      var left = (count - 1) * p / 100
      for k in keys {
        left -= counts[k]!
        if left < 0 { return k }
      }
      return 0
    }
    return .init(total: sum, p50: percentile(50), p95: percentile(95), p99: percentile(99))
  }
}

private struct WorkSamples {
  private(set) var count = 0
  private var total = MetalOperands()
  private var macs = WorkHistogram(), reads = WorkHistogram()
  private var weights = WorkHistogram(), kv = WorkHistogram()

  mutating func add(_ sample: MetalOperands) {
    total.add(sample)
    count += 1
    macs.add(sample.macs)
    reads.add(sample.readBytes)
    weights.add(sample.weightBytes)
    kv.add(sample.kvReadBytes)
  }

  var summary: MetalWork.Distribution? {
    guard count > 0 else { return nil }
    let m = macs.summary(count)
    return .init(count: count, operands: total, macs: m, flops: m.doubled, readBytes: reads.summary(count),
                 weightBytes: weights.summary(count), kvReadBytes: kv.summary(count))
  }
}

// Optional Mac audit. No token IDs, text or feature values. Keep each
// completion interval intact, including a joined encoder/search command.
// The normal benchmark retains histograms only.
private struct MetalTrace {
  var commands = [MetalLaunches]()
  var chunks = [MetalWork.Chunk]()
}

struct MetalWork: Encodable {
  struct Detail: Encodable {
    let macs, flops, weightBytes, kvReadBytes, readBytes, kvWriteBytes: Int
    init(_ cost: MetalOperands) {
      macs = cost.macs
      flops = 2 * cost.macs
      weightBytes = cost.weightBytes
      kvReadBytes = cost.kvReadBytes
      readBytes = cost.readBytes
      kvWriteBytes = cost.kvWriteBytes
    }
  }
  struct Step: Encodable {
    let parents, dispatches: Int
    let cost: Detail
  }
  struct Tail: Encodable {
    let tokens, projected: Int
    let cost: Detail
  }
  struct Chunk: Encodable {
    let visible, prefix, beam: Int
    let closed: Bool
    let beamDraft, secondDraft, thirdDraft, fourthDraft: Bool?
    let wallMs: Double
    let commands: [MetalLaunches]
    let fullChunk, encoder: Detail
    let prefill: Detail?
    let expansion: [Step]
    let forced: [Tail]
  }
  struct DraftCounts: Encodable {
    var attempted = 0, accepted = 0
  }
  let beamDrafts, secondDrafts, thirdDrafts, fourthDrafts: DraftCounts?
  let liveTrace: [Chunk]?
  struct Quantity: Encodable {
    let total, p50, p95, p99: Int
    var doubled: Self {
      .init(total: 2 * total, p50: 2 * p50, p95: 2 * p95, p99: 2 * p99)
    }
  }
  struct Distribution: Encodable {
    let count: Int
    let operands: MetalOperands
    let macs, flops, readBytes, weightBytes, kvReadBytes: Quantity
  }
  struct LaunchDistribution: Encodable {
    let totals: MetalLaunches
    let submissions, dispatches, cpuGpuWaits: Quantity
    let gpuMs: Percentiles
  }
  struct Revision: Encodable {
    let turn, encoder: Distribution
    let prefill, expansion, verification: Distribution?
  }
  let version = 1
  let byteConvention = "packed_tensor_and_visible_kv_payload"
  let allLaunches: MetalLaunches
  let fullChunkLaunches: LaunchDistribution?
  let activeLaunches, silentLaunches, revisionLaunches: LaunchDistribution?
  let revision: Revision?
  // An early terminal can win after several longer paths were explored.
  // A beam-three turn therefore needs the observed widths for an independent recount.
  let revisionBeam3Rows: [[Int]]?
  // For a checked turn, record whether the entire live transcript was
  // verified and the number of decisions consumed before any continuation.
  let revisionDraftRows: [Int]?
  let revisionDraftChecks: [Bool?]?
  let fullChunk, encoder, prefill, expansion, forced, activeChunk, silentChunk: Distribution?
  let expansionDispatches, expansionRows: Quantity?
  let sampledPeakAllocatedBytes, processPeakPhysFootprintBytes: Int
}

private struct LaunchSamples {
  private var totals = MetalLaunches()
  private var submissions = WorkHistogram(), dispatches = WorkHistogram(), waits = WorkHistogram()
  private var times = [Double]()

  mutating func add(_ sample: MetalLaunches) {
    totals.add(sample)
    submissions.add(sample.submissions)
    dispatches.add(sample.dispatches)
    waits.add(sample.cpuGpuWaits)
    times.append(sample.gpuMs)
  }

  var summary: MetalWork.LaunchDistribution? {
    guard !times.isEmpty else { return nil }
    let n = times.count
    return .init(totals: totals, submissions: submissions.summary(n), dispatches: dispatches.summary(n),
                 cpuGpuWaits: waits.summary(n), gpuMs: Percentiles(times))
  }
}

// The inner timing window records only launch counts, GPU timestamps and
// scalar shapes. Calculate and aggregate operand traffic after the timer.
final class MetalAccounting {
  private var plan: MetalWorkPlan?
  private(set) var all = MetalLaunches()
  private var current = MetalLaunches(), full = LaunchSamples(), revisions = LaunchSamples()
  private var openGate = LaunchSamples(), closedGate = LaunchSamples()
  private var turns = WorkSamples(), turnEncoder = WorkSamples(), turnPrompts = WorkSamples()
  private var turnExpansions = WorkSamples(), verifications = WorkSamples()
  private var revisionDraftChecks = [Bool?]()
  private var revisionDraftRows = [Int]()
  private var draft: (tokens: Int, projected: Int, used: Int, accepted: Bool)?
  private var revisionBeam3Rows = [[Int]]()
  private var turnFrames = 0, crossTiles = 0
  private var expansionDispatches = WorkHistogram(), expansionRows = WorkHistogram()
  private var pruned = SIMD4<UInt32>.zero
  private var chunks = WorkSamples(), encoder = WorkSamples(), prompts = WorkSamples()
  private var expansions = WorkSamples(), forced = WorkSamples()
  private var active = WorkSamples(), silent = WorkSamples()
  private var offered = 0, accepted = 0
  private var proposals = [MetalWork.DraftCounts](repeating: .init(), count: 4)
  private var prefix = 0, width = 0, steps = 0, visible = 0
  private var tails = [(Int, Int)]()
  private var peak = 0
  private var stepDispatches = [Int]()
  private var tracingArrival = false
  private var trace: MetalTrace?
  var enabled = false, classifyGate = false

  init(_ m: V2dManifest, _ mode: MetalKVMode) {
    plan = m.pureMetal ? MetalWorkPlan(m, kv: mode) : nil
    #if os(macOS)
      if ProcessInfo.processInfo.arguments.contains("--trace-work") { trace = MetalTrace() }
    #endif
  }

  func omitVocabularyRows(_ n: Int) { plan?.omitVocabularyRows(n) }

  func startArrival() {
    current = MetalLaunches()
    prefix = 0
    steps = 0
    turnFrames = 0
    draft = nil
    offered = 0
    accepted = 0
    tracingArrival = true
    trace?.commands.removeAll(keepingCapacity: true)
    stepDispatches.removeAll(keepingCapacity: true)
    tails.removeAll(keepingCapacity: true)
  }
  func recordStep(_ dispatches: Int) {
    if tracingArrival { stepDispatches.append(dispatches) }
  }

  func append(visible: Int) { self.visible = visible }
  func tail(_ n: Int, projected: Int) { tails.append((n, projected)) }
  func search(prefix: Int, beam: Int, steps: Int, offered: Int = 0, accepted: Int = 0,
              pruned: SIMD4<UInt32> = .zero) {
    self.offered = offered
    self.accepted = accepted
    self.prefix = prefix
    self.width = beam
    self.steps = steps
    self.pruned = pruned
  }

  func submit(_ encoded: MetalDispatch, gpuMs: Double, control: MTLBuffer) {
    guard enabled else { return }
    let slots = encoded.indirectRanges
    // Each verified expansion consumed rows projected during the prompt.
    // The corresponding ICB ranges at the end therefore stay empty.
    let folded = Int(control.u32[7])
    let done = slots == 0 ? 0 : min(slots, max(0, Int(control.u32[2]) - encoded.firstStep - folded))
    let indirect = done * encoded.indirectWidth
    let launch = MetalLaunches(
      submissions: 1, computeEncoders: 1, cpuGpuWaits: 1, dispatches: encoded.dispatches + indirect,
      directDispatches: encoded.dispatches, indirectDispatches: indirect, indirectRanges: slots,
      emptyRanges: slots - done, gpuMs: gpuMs)
    all.add(launch)
    current.add(launch)
    if tracingArrival { trace?.commands.append(launch) }
    if tracingArrival && done > 0 {
      stepDispatches.append(contentsOf: repeatElement(encoded.indirectWidth, count: done))
    }
  }

  func sampleMemory(_ allocated: Int) { peak = max(peak, allocated) }

  private var savedFrontend = false
  func revise(frames: Int, sequence: Int, tiles: Int, reuse: Bool) {
    savedFrontend = reuse
    turnFrames = frames
    visible = sequence
    crossTiles = tiles
  }

  private func survivingRows(_ i: Int) -> Int {
    i < 64 ? width - Int((pruned[i / 16] >> (2 * (i % 16))) & 3) : width
  }

  // Accumulate the GPU intervals for the entire arrived turn, including
  // decoding. Core ML's own encoder buffers are unobservable.
  func verification(tokens: Int, projected: Int, used: Int, accepted: Bool) {
    if enabled { draft = (tokens, projected, used, accepted) }
  }

  func endRevision() {
    tracingArrival = false
    revisions.add(current)
    guard let plan, turnFrames > 0, prefix > 0 || draft?.accepted == true else { return }
    var turn = plan.revision(frames: turnFrames, sequence: visible, crossTiles: crossTiles, reuse: savedFrontend)
    turnEncoder.add(turn)
    revisionDraftChecks.append(draft?.accepted)
    revisionDraftRows.append(draft?.used ?? 0)
    if let draft {
      let check = plan.prompt(draft.tokens, visible: visible, projected: draft.projected)
      verifications.add(check)
      turn.add(check)
    }
    if prefix > 0 && draft == nil {
      let prompt = plan.prompt(prefix, visible: visible)
      turnPrompts.add(prompt)
      turn.add(prompt)
    }
    if prefix > 0 && width == 3 { revisionBeam3Rows.append((0..<steps).map(survivingRows)) }
    for i in 0..<steps {
      let step = plan.expansion(survivingRows(i), path: prefix + i + (draft?.used ?? 1), visible: visible)
      turnExpansions.add(step)
      turn.add(step)
    }
    turns.add(turn)
  }

  func endArrival(fullChunk: Bool, closed: Bool, wallMs: Double) {
    tracingArrival = false
    guard fullChunk, let plan else { return }
    full.add(current)
    if classifyGate {
      if closed { closedGate.add(current) } else { openGate.add(current) }
    }
    var work = plan.chunk(visible: visible)
    encoder.add(work)
    if prefix > 0 {
      for level in 0..<offered {
        proposals[level].attempted += 1
        if level < accepted { proposals[level].accepted += 1 }
      }
      let prompt = plan.prompt(prefix, visible: visible, depth: offered)
      prompts.add(prompt)
      work.add(prompt)
      let first = accepted
      for i in first..<steps {
        let rows = survivingRows(i)
        let step = plan.expansion(rows, path: prefix + i + 1, visible: visible)
        expansions.add(step)
        expansionRows.add(rows)
        expansionDispatches.add(stepDispatches[i - first])
        work.add(step)
      }
    }
    for (n, rows) in tails {
      let tail = plan.prompt(n, visible: visible, projected: rows)
      forced.add(tail)
      work.add(tail)
    }
    if trace != nil { record(work, plan, closed: closed, wallMs: wallMs) }
    chunks.add(work)
    if closed { silent.add(work) } else { active.add(work) }
  }

  private func record(_ total: MetalOperands, _ plan: MetalWorkPlan, closed: Bool, wallMs: Double) {
    let first = accepted
    let expansion = (first..<steps).map { i in
      let parents = i < 64 ? width - Int((pruned[i / 16] >> (2 * (i % 16))) & 3) : width
      let step = plan.expansion(parents, path: prefix + i + 1, visible: visible)
      return MetalWork.Step(parents: parents, dispatches: stepDispatches[i - first], cost: MetalWork.Detail(step))
    }
    let forced = tails.map { n, rows in
      let step = plan.prompt(n, visible: visible, projected: rows)
      return MetalWork.Tail(tokens: n, projected: rows, cost: MetalWork.Detail(step))
    }
    let chunk = MetalWork.Chunk(
      visible: visible, prefix: prefix, beam: prefix > 0 ? width : 0, closed: closed,
      beamDraft: offered > 0 ? accepted > 0 : nil, secondDraft: offered >= 2 ? accepted >= 2 : nil,
      thirdDraft: offered >= 3 ? accepted >= 3 : nil, fourthDraft: offered >= 4 ? accepted >= 4 : nil,
      wallMs: wallMs, commands: trace!.commands,
      fullChunk: .init(total), encoder: .init(plan.chunk(visible: visible)),
      prefill: prefix > 0 ? .init(plan.prompt(prefix, visible: visible, depth: offered)) : nil,
      expansion: expansion, forced: forced)
    trace?.chunks.append(chunk)
  }

  var summary: MetalWork {
    var revision: MetalWork.Revision?
    if let turn = turns.summary, let encoder = turnEncoder.summary {
      revision = .init(turn: turn, encoder: encoder, prefill: turnPrompts.summary,
                       expansion: turnExpansions.summary, verification: verifications.summary)
    }
    func counts(_ index: Int) -> MetalWork.DraftCounts? {
      proposals[index].attempted == 0 ? nil : proposals[index]
    }
    return MetalWork(
      beamDrafts: counts(0), secondDrafts: counts(1), thirdDrafts: counts(2), fourthDrafts: counts(3),
      liveTrace: trace?.chunks, allLaunches: all, fullChunkLaunches: full.summary, activeLaunches: openGate.summary,
      silentLaunches: closedGate.summary, revisionLaunches: revisions.summary,
      revision: revision, revisionBeam3Rows: revisionBeam3Rows.isEmpty ? nil : revisionBeam3Rows,
      revisionDraftRows: verifications.count == 0 ? nil : revisionDraftRows,
      revisionDraftChecks: verifications.count == 0 ? nil : revisionDraftChecks,
      fullChunk: chunks.summary, encoder: encoder.summary, prefill: prompts.summary,
      expansion: expansions.summary, forced: forced.summary, activeChunk: active.summary,
      silentChunk: silent.summary,
      expansionDispatches: expansions.count > 0 ? expansionDispatches.summary(expansions.count) : nil,
      expansionRows: expansions.count > 0 ? expansionRows.summary(expansions.count) : nil,
      sampledPeakAllocatedBytes: peak, processPeakPhysFootprintBytes: Int((footprint().peak * 1e6).rounded()))
  }
}
