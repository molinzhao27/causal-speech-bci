import Foundation
import Metal

// Only a dual-mode pack contains the raw sink embeddings needed for Pass 2.
// Keep the live mode and live cache entirely outside the revision graph.
struct MetalRevisionInputs {
  let position: Data
  let mode: [Float]
  let prefix: [Float]
  let day: [String: V2dBuffer]

  init(_ m: V2dManifest, archive: [String: NumpyTensor], day: [String: V2dBuffer]) throws {
    let d = m.dModel
    guard let sink = archive["prefix_sink"], sink.shape == [m.prefixSinkBins, d], sink.dtype == "<f4",
      let pos = archive["enc_embed_positions"], pos.shape == [m.maxSourcePositions, d], pos.dtype == "<f4",
      let modes = archive["mode_embedding"], modes.shape == [2, d], modes.dtype == "<f4"
    else { throw BenchError("Missing native Pass-2 prefix or mode embedding") }
    self.day = day
    prefix = sink.bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    position = pos.bytes
    mode = modes.bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self).suffix(d)) }
    guard mode.allSatisfy(\.isFinite), prefix.allSatisfy(\.isFinite) else {
      throw BenchError("Invalid native Pass-2 embedding")
    }
  }
}

private struct RevisionFrontend {
  let raw, valid: V2dBuffer
  let rawBuffer, validBuffer: MTLBuffer
  let skips: [MTLBuffer]

  init(_ gpu: MetalContext, _ m: V2dManifest, _ n: Int) throws {
    raw = try V2dBuffer(.init(shape: [n, m.inChannels], dtype: "float16"))
    valid = try V2dBuffer(.init(shape: [n], dtype: "float16"))
    rawBuffer = try gpu.alias(raw)
    validBuffer = try gpu.alias(valid)
    skips = try m.metal!.widths.map { try gpu.buffer(n * $0 * 4, "Revision U-Net skip") }
  }
}

private final class RevisionWorkspace {
  let capacity, crossTile: Int
  let residual, normalized, work: MTLBuffer
  let frontend: RevisionFrontend?

  init(_ gpu: MetalContext, _ m: V2dManifest, length: Int, reuse: Bool) throws {
    let spec = m.metal!
    let n = (length + 31) / 32 * 32
    capacity = n
    frontend = reuse ? nil : try RevisionFrontend(gpu, m, n)
    let d = m.dModel
    let middle = 2 * spec.widths.last!
    let large = reuse ? d : max(m.inChannels, spec.widths.max()!, middle, d)
    // The U-Net uses both buffers alternately. In a transformer block,
    // the input to QKV is dead by the time attention writes its result.
    residual = try gpu.buffer(4 * n * large, "Revision residual / coarse")
    normalized = try gpu.buffer(4 * n * large, "Revision normalized", shared: true)
    // Only the im2col windows span the concatenated pair of skip maps.
    let width = max(3 * large, reuse ? 0 : 6 * spec.widths.max()!, spec.ffnDim)
    let perFrame = 2 * d * spec.nDecLayers
    crossTile = gpu.projectTurn == nil ? max(16, min(256, n * width / perFrame / 16 * 16)) : 0
    work = try gpu.buffer(4 * max(n * width, crossTile * perFrame), "Revision windows / QKV / FFN / cross")
  }
}

final class MetalRevision {
  static let page = 128
  enum Source {
    case recording(V2dRecording)
    case pages([MTLBuffer])
  }
  let cross: MetalCache
  private let m: V2dManifest
  private let gpu: MetalContext
  private let position, blocks, bias, order: MTLBuffer
  private var workspace: RevisionWorkspace?
  private(set) var gpuMs = 0.0

  init(_ gpu: MetalContext, _ m: V2dManifest, inputs: MetalRevisionInputs, compact: Bool) throws {
    self.gpu = gpu
    self.m = m
    cross = MetalCache(gpu, m, layers: m.decoderLayers, packed: compact, label: "Revision cross KV")
    blocks = try gpu.alias(inputs.day["day_blocks"]!)
    bias = try gpu.alias(inputs.day["day_bias"]!)
    order = try gpu.buffer(4 * m.inChannels, "Revision channel order", shared: true)
    for (i, j) in m.dayAffines.channelOrder!.enumerated() { order.u32[i] = UInt32(j) }
    let positions = try gpu.buffer(inputs.position.count, "Revision positions", shared: true)
    try inputs.position.withUnsafeBytes { bytes in
      let dst = positions.fp32
      for i in 0..<(bytes.count / 4) {
        let entry = bytes.loadUnaligned(fromByteOffset: i * 4, as: Float.self)
        let value = (i < inputs.prefix.count ? inputs.prefix[i] : 0) + entry + inputs.mode[i % m.dModel]
        guard value.isFinite else { throw BenchError("Invalid revision position") }
        dst[i] = value
      }
    }
    position = positions
  }

  func releaseTurn() {
    workspace = nil
    cross.release()
  }

  func encode(_ count: Int, source: Source) throws {
    let n = count + m.prefixSinkBins
    let reuse: Bool
    switch source {
    case .pages: reuse = true
    case .recording: reuse = false
    }
    if (workspace?.capacity ?? 0) < n || (workspace?.frontend == nil) != reuse {
      workspace = nil
      let length = min(m.maxSourcePositions, (n + 127) / 128 * 128)
      workspace = try RevisionWorkspace(gpu, m, length: length, reuse: reuse)
    }
    let b = workspace!
    try cross.reserve(n)
    let tiles = b.crossTile == 0 ? 1 : (n + b.crossTile - 1) / b.crossTile
    gpu.accounting.revise(frames: count, sequence: n, tiles: tiles, reuse: reuse)
    let frames = (count + 15) / 16 * 16
    if case .recording(let recording) = source {
      guard let front = b.frontend else { throw BenchError("Missing revision frontend") }
      recording.fill(from: 0, count: count, width: frames, bc: false, spikes: front.raw, valid: front.valid)
    }
    gpu.control.u32[0] = 0
    gpuMs = try gpu.submit("Arrived turn, bidirectional encoder") { e in
      switch source {
      case .recording: frontend(e, b, b.frontend!, frames: frames, n: n)
      case .pages(let pages): restore(e, b, pages, n: n)
      }
      let d = m.dModel, h = m.nHeads, hd = d / h
      let x = b.residual, y = b.normalized
      // The matrix kernel masks the final 32-key tile. Write every padded
      // QKV row as well, so that a stale NaN cannot enter a zero-mass product.
      let padded = hd == 64 ? (n + 31) / 32 * 32 : n
      for layer in 0..<m.nLayers {
        let name = "enc." + String(layer) + "."
        gpu.norm(e, name + "self_ln", x, y, padded)
        gpu.linear(e, name + "qkv", y, b.work, padded)
        e.setComputePipelineState(gpu.programs[hd == 64 ? "revisionFlash" : "revisionGeneric"]!)
        e.bind(b.work, 0)
        e.bind(y, 1)
        e.args([d, n, hd, 0], 2)
        e.groups(h, hd == 64 ? (n + 31) / 32 : n, threads: hd == 64 ? 128 : 32)
        gpu.linear(e, name + "out", y, x, n, fusion: 1)
        gpu.norm(e, name + "ff_ln", x, y, n)
        gpu.linear(e, name + "fc1", y, b.work, n, fusion: 2)
        gpu.linear(e, name + "fc2", b.work, x, n, fusion: 1)
      }
      gpu.norm(e, "enc.ln", x, y, n)
      if let pipeline = gpu.projectTurn {
        gpu.crossTurn(e, input: y, cache: cross, m: m, count: n, pipeline: pipeline)
        return
      }
      // Bound peak memory independently of decoder depth. Never allocate the
      // full [time, layers, K/V, hidden] projection in addition to its cache.
      for start in stride(from: 0, to: n, by: b.crossTile) {
        let rows = min(n - start, b.crossTile)
        gpu.linear(e, "cross_kv", y, b.work, rows, start: start)
        gpu.ingest(e, src: b.work, cache: cross, m: m, start: start, count: rows)
      }
    }
  }

  private func restore(_ e: MetalDispatch, _ b: RevisionWorkspace, _ pages: [MTLBuffer], n: Int) {
    let d = m.dModel, sinks = m.prefixSinkBins
    for (i, page) in pages.enumerated() {
      let start = i == 0 ? 0 : sinks + i * Self.page
      let end = i + 1 == pages.count ? (n + 31) / 32 * 32 : sinks + (i + 1) * Self.page
      e.setComputePipelineState(gpu.programs["revisionSaved"]!)
      e.bind(page, 0)
      e.bind(position, 1)
      e.bind(b.residual, 2)
      e.args([start * d, i == 0 ? sinks * d : 0, n * d, end * d], 3)
      e.groups(((end - start) * d + 127) / 128, threads: 128)
    }
  }

  private func frontend(_ e: MetalDispatch, _ b: RevisionWorkspace, _ input: RevisionFrontend, frames: Int, n: Int) {
    let spec = m.metal!, c = m.inChannels, widths = spec.widths
    let stationary = spec.unetCausalMode == "frame_ln_stationary"
    let alpha = spec.centerTau > 0 ? -expm1(-1 / spec.centerTau) : Float(0)
    e.setComputePipelineState(gpu.programs["revisionSmooth"]!)
    e.bind(input.rawBuffer, 0)
    e.bind(input.validBuffer, 1)
    e.bind(gpu.weights["smooth"]!, 2)
    e.bind(b.normalized, 3)
    e.args([c, frames, Int(alpha.bitPattern), 0], 4)
    e.groups(c / 128, alpha == 0 ? frames : 1, threads: 128)
    e.setComputePipelineState(gpu.programs["revisionAffine"]!)
    e.bind(b.normalized, 0)
    e.bind(blocks, 1)
    e.bind(bias, 2)
    e.bind(order, 3)
    e.bind(input.validBuffer, 4)
    e.bind(b.residual, 5)
    e.args([c], 6)
    e.groups(c, frames / 4)

    func pair(_ key: String, _ level: Int, _ input: MTLBuffer, _ output: MTLBuffer, skip: MTLBuffer? = nil) {
      let rows = stationary ? frames : frames >> level
      let mode = skip != nil ? (stationary ? 2 : 3) : (level > 0 && !stationary ? 1 : 0)
      for i in 0..<2 {
        let name = key + "." + String(i)
        let channels = gpu.weights[name]!.spec.cols / 3
        e.setComputePipelineState(gpu.programs["revisionWindows"]!)
        e.bind(i == 0 ? input : b.normalized, 0)
        e.bind(skip ?? input, 1)
        e.bind(b.work, 2)
        e.args([channels, rows, stationary ? 1 << level : 1, i == 0 ? mode : 0], 3)
        e.groups((channels + 127) / 128, rows, threads: 128)
        // revisionWindows has finished with this convolution's input.
        // The first activation can replace the coarse map. The second
        // can replace the first normalized output. Skip maps stay live.
        let activation = i == 0 ? b.residual : b.normalized
        gpu.linear(e, name, b.work, activation, rows)
        gpu.norm(e, name + ".ln", activation, i == 0 ? b.normalized : output, rows, gelu: true)
      }
    }
    for i in widths.indices {
      pair("down." + String(i), i, i == 0 ? b.residual : input.skips[i - 1], input.skips[i])
    }
    pair("mid", widths.count, input.skips.last!, b.residual)
    for i in widths.indices {
      let level = widths.count - 1 - i
      gpu.linear(e, "up." + String(i), b.residual, b.normalized, stationary ? frames : frames >> (level + 1))
      pair("refine." + String(i), level, b.normalized, b.residual, skip: input.skips[level])
    }
    gpu.linear(e, "project", b.residual, b.normalized, frames)
    e.setComputePipelineState(gpu.programs["revisionEntry"]!)
    e.bind(b.normalized, 0)
    e.bind(position, 1)
    e.bind(b.residual, 2)
    let padded = ((n + 31) / 32 * 32) * m.dModel
    e.args([n * m.dModel, m.prefixSinkBins * m.dModel, spec.neuralEntryMode == "single_gelu" ? 1 : 0, padded], 3)
    e.groups((padded + 127) / 128, threads: 128)
  }

  #if os(macOS)
    func hidden(_ n: Int) -> [Float] {
      Array(UnsafeBufferPointer(start: workspace!.normalized.fp32, count: n * m.dModel))
    }
  #endif
}
