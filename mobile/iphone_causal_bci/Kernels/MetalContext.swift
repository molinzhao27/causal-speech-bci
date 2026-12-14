import CryptoKit
import Darwin
import Foundation
import Metal

extension MetalBackgroundError {
  // Access revoked, timeouts and GPU faults are real failures. Only retry an
  // explicit permission refusal, including one wrapped by the driver.
  static func matches(_ error: Error?) -> Bool {
    var cause = error as NSError?
    for _ in 0..<8 {
      guard let current = cause else { break }
      if current.domain == MTLCommandBufferErrorDomain {
        if current.code == MTLCommandBufferError.notPermitted.rawValue { return true }
        if current.code == MTLCommandBufferError.internal.rawValue {
          let message = current.localizedDescription.lowercased().filter(\.isLetter)
          if message.contains("backgroundexecution") ||
             (message.contains("background") &&
              (message.contains("insufficientpermission") || message.contains("notpermitted"))) {
            return true
          }
        }
      }
      cause = current.userInfo[NSUnderlyingErrorKey] as? NSError
    }
    return false
  }
}

struct MetalWeight {
  let buffer: MTLBuffer
  let offset: Int
  let spec: MetalSpec.Tensor
}

// A read-only view of the on-disk codes. MAP_PRIVATE keeps the backing file
// immutable even on platforms requiring a writable mapping for bytesNoCopy.
// The GPU never receives an expanded copy of a quantized weight matrix.
private func mapWeights(_ url: URL, device: MTLDevice, spec: MetalSpec) throws -> [String: MetalWeight] {
  let fd = open(url.path, O_RDONLY | O_CLOEXEC)
  guard fd >= 0 else { throw BenchError("Missing Metal weights") }
  defer { close(fd) }
  var st = stat()
  guard fstat(fd, &st) == 0, st.st_size == spec.weightBytes,
    st.st_mode & S_IFMT == S_IFREG
  else { throw BenchError("Incorrect Metal weight size") }
  let size = spec.weightBytes
  let page = Int(getpagesize())
  guard size.isMultiple(of: page) else { throw BenchError("Unsupported weight page size") }
  let entries = spec.tensors.sorted { $0.value.offset < $1.value.offset }
  var result = [String: MetalWeight]()
  var i = 0
  var hashed = 0
  var sha = SHA256()
  // Some iPhones limit an individual buffer to less than a Medium pack.
  // Group whole tensors under that limit and permit a read-only shared page.
  while i < entries.count {
    let start = entries[i].value.offset / page * page
    let maxEnd = min(size, start + min(size, device.maxBufferLength) / page * page)
    var j = i
    while j < entries.count && entries[j].value.offset + entries[j].value.bytes <= maxEnd { j += 1 }
    guard j > i else { throw BenchError("A matrix exceeds the GPU buffer limit") }
    let last = entries[j - 1].value
    let end = (last.offset + last.bytes + page - 1) / page * page
    let length = end - start
    guard let ptr = mmap(nil, length, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, off_t(start)),
      ptr != MAP_FAILED
    else { throw BenchError("Cannot map Metal weight file") }
    guard
      let buffer = device.makeBuffer(
        bytesNoCopy: ptr, length: length, options: .storageModeShared,
        deallocator: { address, bytes in munmap(address, bytes) })
    else {
      munmap(ptr, length)
      throw BenchError("Cannot share Metal weight pages with GPU")
    }
    sha.update(
      bufferPointer: UnsafeRawBufferPointer(start: ptr.advanced(by: hashed - start), count: end - hashed))
    hashed = end
    buffer.label = "Speech BCI packed weights"
    for (name, t) in entries[i..<j] {
      result[name] = MetalWeight(buffer: buffer, offset: t.offset - start, spec: t)
    }
    i = j
  }
  let digest = sha.finalize().map { String(format: "%02x", $0) }.joined()
  guard hashed == size, digest == spec.weightSha256 else { throw BenchError("Damaged Metal weights") }
  return result
}

extension MTLBuffer {
  var u32: UnsafeMutablePointer<UInt32> { contents().assumingMemoryBound(to: UInt32.self) }
  var fp32: UnsafeMutablePointer<Float> { contents().assumingMemoryBound(to: Float.self) }
  var fp16: UnsafeMutablePointer<Float16> { contents().assumingMemoryBound(to: Float16.self) }
}

final class MetalContext {
  let device: MTLDevice
  private let queue: MTLCommandQueue
  let weights: [String: MetalWeight]
  let control: MTLBuffer
  let accounting: MetalAccounting
  let blocksPerHead: Int
  var scaleBytes: Int { 2 * blocksPerHead }
  let q11: Bool
  private let partials: MTLBuffer
  private(set) var programs: [String: MTLComputePipelineState]
  let projection: [MTLComputePipelineState]
  private struct Products {
    let mv, alignedMV: [MTLComputePipelineState]
    let compactQKV, compactFFN: MTLComputePipelineState?
    let mm, longMM, alignedMM, narrowMM, shortMM, shortNarrowMM: MTLComputePipelineState
  }
  private let products: [Int: Products]
  private let cacheProjection: [Int: MTLComputePipelineState]
  private(set) var projectTurn: MTLComputePipelineState?
  private var revisionBuilder: (() throws -> [String: MTLComputePipelineState])?
  var projectsIntoCache: Bool { !cacheProjection.isEmpty }
  private let halfMM: MTLComputePipelineState

  static func library(_ device: MTLDevice) throws -> MTLLibrary {
    #if os(macOS)
      let url = Bundle.main.executableURL!.deletingLastPathComponent().appendingPathComponent(
        "Sirloin.metallib")
      return try device.makeLibrary(URL: url)
    #else
      return try device.makeDefaultLibrary(bundle: .main)
    #endif
  }

  init(_ m: V2dManifest, directory: URL, options: MetalOptions) throws {
    let kv = options.kv, beamDraft = options.beamDraft, revisionDraft = options.revisionDraft
    guard let spec = m.metal, let device = MTLCreateSystemDefaultDevice(),
      let queue = device.makeCommandQueue(),
      let partials = device.makeBuffer(length: 4 * 16 * 1024 * 4, options: .storageModePrivate),
      let control = device.makeBuffer(length: 4 * (32 + m.cacheSize + (beamDraft ? 45 : 0)), options: .storageModeShared)
    else { throw BenchError("Cannot initialize the Metal device, queue or scratch buffers") }
    #if !targetEnvironment(simulator)
      guard device.supportsFamily(.apple7) else {
        throw BenchError("Metal requires an Apple GPU with SIMD-group matrix support")
      }
    #endif
    self.device = device
    q11 = kv == .q11
    blocksPerHead = kv.blocksPerHead
    self.queue = queue
    accounting = MetalAccounting(m, kv)
    self.control = control
    for i in 0..<m.cacheSize {
      control.fp32[32 + i] = Float(pow(Double(i + 1), 0.2))
    }
    self.partials = partials
    self.weights = try mapWeights(
      directory.appendingPathComponent("metal_weights.bin"), device: device, spec: spec)
    let library = try Self.library(device)
    let weightBits = weights["vocab"]!.spec.bits
    func pipeline(_ name: String, _ bits: Int = 0, _ rows: Int = 0, short: Bool = false, packed: Bool = false) throws
      -> MTLComputePipelineState
    {
      let constants = MTLFunctionConstantValues()
      if bits > 0 {
        var b = UInt16(bits)
        constants.setConstantValue(&b, type: .ushort, index: 0)
      }
      if name == "gemmAligned" {
        var narrow = rows == 8
        constants.setConstantValue(&narrow, type: .bool, index: 3)
        var shortBatch = short
        constants.setConstantValue(&shortBatch, type: .bool, index: 4)
      } else if rows > 0 {
        var n = UInt16(rows)
        constants.setConstantValue(&n, type: .ushort, index: 1)
      }
      if name == "flash" || name == "mergeFlash" {
        var h = UInt16(m.dModel / m.nHeads)
        constants.setConstantValue(&h, type: .ushort, index: 2)
      }
      if ["flash", "flashMatrix", "appendKV", "ingest", "ingestANE", "projectCache", "revisionCross"].contains(name) {
        var compact = packed
        constants.setConstantValue(&compact, type: .bool, index: 5)
        var grouped = packed && kv.blocksPerHead > 1
        constants.setConstantValue(&grouped, type: .bool, index: 9)
        var wide = packed && kv == .q11
        constants.setConstantValue(&wide, type: .bool, index: 7)
      }
      if ["smoothCausal", "dayAffine", "revisionSmooth", "revisionAffine"].contains(name) {
        var precise = m.dayAffines.dtype == "<f4"
        constants.setConstantValue(&precise, type: .bool, index: 6)
      }
      if ["embed", "appendKV", "flash", "expandBeam", "followGreedy", "gemmAligned"].contains(name) {
        var enabled = beamDraft
        constants.setConstantValue(&enabled, type: .bool, index: 8)
      }
      let f = try library.makeFunction(name: name, constantValues: constants)
      let descriptor = MTLComputePipelineDescriptor()
      descriptor.computeFunction = f
      descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = name != "expandBeam" && name != "followGreedy"
      #if !targetEnvironment(simulator)
        // Only arrival kernels can enter an ICB. Long projections and
        // bidirectional revision run directly. Their wider tiles should
        // never set the temporary storage requirement of a beam program.
        descriptor.supportIndirectCommandBuffers =
          options.gpuSearch && name != "gemmLong" && name != "ingestANE" && name != "projectCache"
          && !name.hasPrefix("revision")
      #endif
      let p = try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
      guard p.threadExecutionWidth == 32, p.maxTotalThreadsPerThreadgroup >= (name == "projectTop" ? 256 : 128)
      else {
        throw BenchError("Unexpected SIMD width or threadgroup limit for " + name)
      }
      return p
    }
    projection = m.dModel % 32 == 0 ? try (Array(1...8) + (beamDraft ? [10, 13] : [])).map {
      try pipeline("projectTop", weightBits, $0)
    } : []
    var table = [Int: Products]()
    // Specializations have both code and driver state. Do not instantiate
    // eight generic beam kernels for every precision of an all-aligned pack.
    // Keep all eight widths for each path this model can actually invoke.
    let matrices = spec.tensors.filter { !$0.value.raw && $0.key != "ctc" }.values
    let compact = m.dModel <= 256 && m.dModel % 32 == 0
    for (bits, group) in Dictionary(grouping: matrices, by: { $0.bits }) {
      let aligned = group.contains { $0.cols % 32 == 0 }
      let irregular = group.contains { $0.cols % 32 != 0 }
      table[bits] = try Products(
        mv: irregular ? (1...8).map { try pipeline("gemv", bits, $0) } : [],
        alignedMV: aligned ? (1...(beamDraft || revisionDraft ? 16 : 8)).map { try pipeline("gemvAligned", bits, $0) } : [],
        compactQKV: compact ? pipeline("compactQKV", bits) : nil,
        compactFFN: compact ? pipeline("compactFFN", bits) : nil,
        mm: pipeline("gemm", bits),
        longMM: pipeline("gemmLong", bits),
        alignedMM: pipeline("gemmAligned", bits),
        narrowMM: pipeline("gemmAligned", bits, 8),
        shortMM: pipeline("gemmAligned", bits, 16, short: true),
        shortNarrowMM: pipeline("gemmAligned", bits, 8, short: true))
    }
    var packs = [Int: MTLComputePipelineState]()
    if m.pureMetal && m.dModel >= 512 && m.dModel / m.nHeads == 64 {
      for (name, spec) in spec.tensors where name == "cross_kv" || (name.hasPrefix("enc.") && name.hasSuffix(".qkv")) {
        let packed = name == "cross_kv" ? kv.packsCross : kv.packsEncoder
        let index = spec.bits + (packed ? 32 : 0)
        if packs[index] == nil { packs[index] = try pipeline("projectCache", spec.bits, packed: packed) }
      }
    }
    cacheProjection = packs
    if m.pureMetal && m.pass2MaxBins > 0 {
      let direct = !packs.isEmpty ? spec.tensors["cross_kv"] : nil
      revisionBuilder = {
        var revision = [String: MTLComputePipelineState]()
        for name in ["revisionSmooth", "revisionAffine", "revisionWindows", "revisionEntry",
                     m.dModel / m.nHeads == 64 ? "revisionFlash" : "revisionGeneric"] {
          revision[name] = try pipeline(name)
        }
        if options.reuseFrontend { revision["revisionSaved"] = try pipeline("revisionSaved") }
        if let direct { revision["revisionCross"] = try pipeline("revisionCross", direct.bits, packed: kv.packsCross) }
        if revisionDraft { revision["followGreedy"] = try pipeline("followGreedy") }
        return revision
      }
    }
    products = table
    halfMM = try pipeline("gemm", 16)
    var all = [String: MTLComputePipelineState]()
    for name in [
      "norm", "reduceLinear", "residualNorm", "normWindows", "reduceEntry", "appendKV", "flash", "mergeFlash", "flashMatrix", "mergeMatrix", "localTop",
      "reduceTop", "expandBeam",
      "smoothCausal", "dayAffine", "windows", "positioned", "saveEntry", "blankProb", "ingest", "ingestANE",
    ] {
      if name == "saveEntry" && !options.reuseFrontend { continue }
      if name == "ingestANE" && m.pureMetal { continue }
      if ["flash", "flashMatrix", "appendKV", "ingest", "ingestANE"].contains(name) {
        if kv != .q8 && kv != .q11 { all[name] = try pipeline(name) }
        if kv.packsCross { all[name + "Packed"] = try pipeline(name, packed: true) }
      } else {
        all[name] = try pipeline(name)
      }
    }
    all["embed"] = try pipeline("embed", weightBits)
    programs = all
  }

  // A session is serialized. Publish only a completely compiled set, so a
  // failed first attempt never leaves a partially initialized revision graph.
  func prepareRevision() throws {
    guard let revisionBuilder else { return }
    let pipelines = try revisionBuilder()
    projectTurn = pipelines["revisionCross"]
    programs.merge(pipelines) { _, revision in revision }
    self.revisionBuilder = nil
  }

  func buffer(_ bytes: Int, _ label: String, shared: Bool = false) throws -> MTLBuffer {
    guard bytes > 0, bytes <= device.maxBufferLength,
      let buffer = device.makeBuffer(length: bytes, options: shared ? .storageModeShared : .storageModePrivate)
    else { throw BenchError("Cannot allocate " + label + " (" + String(bytes) + " bytes)") }
    buffer.label = label
    // A growing slab may coexist with its predecessor until the copy ends.
    // Sampling only at arrival boundaries would miss that transient overlap.
    if accounting.enabled { accounting.sampleMemory(device.currentAllocatedSize) }
    return buffer
  }

  // Core ML output backings are already page-aligned. Holding the V2dBuffer
  // in the deallocator keeps its MLMultiArray alive through command completion.
  func alias(_ src: V2dBuffer) throws -> MTLBuffer {
    let page = Int(getpagesize())
    let length = (src.array.count * src.itemBytes + page - 1) / page * page
    guard
      let b = device.makeBuffer(
        bytesNoCopy: src.raw, length: length, options: .storageModeShared,
        deallocator: { [src] _, _ in withExtendedLifetime(src) {} })
    else { throw BenchError("Cannot share encoder output backing with Metal") }
    if accounting.enabled { accounting.sampleMemory(device.currentAllocatedSize) }
    return b
  }

  @discardableResult
  func submit(_ label: String, _ encode: (MetalDispatch) -> Void) throws -> Double {
    try autoreleasepool {
      guard let cmd = queue.makeCommandBuffer(), let e = cmd.makeComputeCommandEncoder(dispatchType: .serial) else {
        throw BenchError("Metal command allocation failed")
      }
      cmd.label = label
      e.setBuffer(control, offset: 0, index: 7)
      let encoded = MetalDispatch(e)
      encode(encoded)
      e.endEncoding()
      cmd.commit()
      cmd.waitUntilCompleted()
      guard cmd.status == .completed else {
        if MetalBackgroundError.matches(cmd.error) { throw MetalBackgroundError() }
        throw BenchError(label + " failed. " + (cmd.error?.localizedDescription ?? "GPU error"))
      }
      let gpuMs = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000
      accounting.submit(encoded, gpuMs: gpuMs, control: control)
      return gpuMs
    }
  }

  @discardableResult
  func submitSliced(_ label: String, slices: Int, _ encode: (Int, MetalDispatch) -> Void) throws -> Double {
    try autoreleasepool {
      var buffers = [MTLCommandBuffer]()
      buffers.reserveCapacity(slices)
      var dispatches = [MetalDispatch]()
      dispatches.reserveCapacity(slices)
      for slice in 0..<slices {
        guard let cmd = queue.makeCommandBuffer(), let e = cmd.makeComputeCommandEncoder(dispatchType: .serial) else {
          buffers.last?.waitUntilCompleted()
          throw BenchError("Metal command allocation failed")
        }
        cmd.label = label
        e.setBuffer(control, offset: 0, index: 7)
        let encoded = MetalDispatch(e)
        encode(slice, encoded)
        e.endEncoding()
        cmd.commit()
        buffers.append(cmd)
        dispatches.append(encoded)
      }
      buffers.last?.waitUntilCompleted()
      var gpuMs = 0.0
      for (cmd, encoded) in zip(buffers, dispatches) {
        guard cmd.status == .completed else {
          if MetalBackgroundError.matches(cmd.error) { throw MetalBackgroundError() }
          throw BenchError(label + " failed. " + (cmd.error?.localizedDescription ?? "GPU error"))
        }
        let sliceMs = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000
        gpuMs += sliceMs
        accounting.submit(encoded, gpuMs: sliceMs, control: control)
      }
      return gpuMs
    }
  }

  typealias Window = (halo: MTLBuffer, columns: MTLBuffer, dilation: Int, keep: Bool)

  @inline(__always) func linear(
    _ e: MetalDispatch, _ name: String,
    _ x: MTLBuffer, _ y: MTLBuffer, _ n: Int, fusion: Int = 0, start: Int = 0,
    next: (String, MTLBuffer)? = nil, position: MTLBuffer? = nil, draftDepth: Int = 0, asVectors: Bool = false,
    window: Window? = nil, turn: MetalTurnSearch? = nil
  ) {
    let w = weights[name]!
    let s = w.spec
    let kernels = products[s.bits]
    // Preserve the ordinary prompt's reduction order. Short prompts
    // and up to twelve sibling rows can share one vector pass.
    let prompt = asVectors ? 1 : n - 3 * draftDepth
    let short = (6...8).contains(prompt) && name != "vocab" && s.cols % 32 == 0 && s.rows % 16 == 0
    let useMV = prompt <= 8 && name != "ctc" && !short
    let long = n >= 48 && turn == nil && name != "ctc" && s.cols % 32 == 0 && s.rows % 32 == 0
    var tile = 16, threads = 32
    var stripes = 1
    if useMV {
      e.setComputePipelineState(s.cols % 32 == 0 ? kernels!.alignedMV[n - 1] : kernels!.mv[n - 1])
    } else if long {
      e.setComputePipelineState(kernels!.longMM)
    } else if name != "ctc" && s.cols % 32 == 0 && s.rows % 16 == 0 {
      // Eight columns give the FFN input projection enough independent
      // SIMD groups. Only narrow outputs need the additional K reduction.
      tile = s.rows <= 4096 ? 8 : 16
      if s.rows <= 1024 && n <= 16 && s.cols >= 768 { stripes = s.cols >= 1536 ? 4 : 2 }
      // A compact teacher tree is often just over 48 rows. A 64-row
      // panel leaves too few independent groups on the 768-wide layers.
      if turn != nil && n > 48 && s.rows > 1024 { tile = 16 }
      if let fast = turn?.product(s, rows: n, stripes: stripes) {
        tile = fast.columns
        threads = fast.threads
        e.setComputePipelineState(fast.state)
      } else {
        e.setComputePipelineState(tile == 8 ? (short ? kernels!.shortNarrowMM : kernels!.narrowMM) :
                                    (short ? kernels!.shortMM : kernels!.alignedMM))
      }
      e.bind(position ?? x, 8)
    } else {
      e.setComputePipelineState(s.bits == 16 ? halfMM : kernels!.mm)
    }
    e.bind(w, 0)
    e.bind(x, 1)
    e.bind(stripes == 1 ? y : partials, 2)
    e.args([s.cols, s.rows, s.stride, s.group, n, fusion, start], 3)
    if useMV {
      let outputs = s.cols % 32 == 0 ? 8 : 4
      e.groups((s.rows + outputs - 1) / outputs, threads: 128)
    } else if long {
      e.groups(s.rows / 32, (n + 63) / 64, threads: 128)
    } else {
      // Keep the original matrix reduction for prompt rows. Additional
      // SIMD groups share one matrix read across all the draft rows.
      let extra = draftDepth > 0 ? s.rows / (2 * stripes) : 0
      e.groups((s.rows + tile - 1) / tile + extra, (n + 15) / 16, stripes, threads: threads)
    }
    if let (halo, columns, dilation, keep) = window, let (ln, output) = next {
      e.setComputePipelineState(programs["normWindows"]!)
      e.bind(stripes == 1 ? y : partials, 0)
      e.bind(halo, 1)
      e.bind(weights[ln]!, 2)
      e.bind(output, 3)
      e.args([s.rows, dilation, stripes, keep ? 1 : 0], 4)
      e.bind(columns, 5)
      e.groups(n)
      return
    }
    if stripes > 1 {
      if let (ln, output) = next {
        let specialized = fusion == 1 ? turn?.residualNorm(width: s.rows, stripes: stripes) : nil
        e.setComputePipelineState(specialized ?? programs["residualNorm"]!)
        e.bind(partials, 0)
        e.bind(y, 1)
        e.bind(weights[ln]!, 2)
        e.bind(output, 3)
        // A plain convolution followed by frame norm has GELU instead of
        // a residual. Only the normalized output has another consumer.
        e.args([s.rows, n, stripes, fusion == 0 ? 1 : 0], 4)
        e.groups(n)
        return
      }
      e.setComputePipelineState(programs[position == nil ? "reduceLinear" : "reduceEntry"]!)
      e.bind(partials, 0)
      e.bind(y, 1)
      e.args([s.rows * n, stripes, fusion, 0], 2)
      if let position { e.bind(position, 3) }
      e.groups((s.rows * n + 127) / 128, threads: 128)
    }
    if let (ln, output) = next { norm(e, ln, y, output, n, gelu: fusion == 0) }
  }

  // The endpoint needs both the full-softmax beam rank and an independently
  // masked likelihood. Keep the beam projection in FP32 until both are known.
  func turnProjection(_ e: MetalDispatch, _ turn: MetalTurnSearch, input: MTLBuffer, output: MTLBuffer, rows: Int) {
    let vocab = weights["vocab"]!
    let s = vocab.spec
    let kernels = products[s.bits]!
    if rows == 1 {
      e.setComputePipelineState(kernels.alignedMV[0])
    } else {
      let fast = rows == 8 ? turn.product(s, rows: rows, stripes: 1)?.state : nil
      e.setComputePipelineState(fast ?? (rows <= 8 ? kernels.shortNarrowMM : kernels.narrowMM))
      e.bind(input, 8)
    }
    e.bind(vocab, 0)
    e.bind(input, 1)
    e.bind(output, 2)
    e.args([s.cols, s.rows, s.stride, s.group, rows, 0, 0], 3)
    if rows == 1 {
      e.groups(s.rows / 8, threads: 128)
    } else {
      e.groups(s.rows / 8, (rows + 15) / 16)
    }
  }

  func compactQKV(_ e: MetalDispatch, _ prefix: String, _ x: MTLBuffer, _ qkv: MTLBuffer, _ n: Int) {
    let weight = weights[prefix + "qkv"]!
    let s = weight.spec
    e.setComputePipelineState(products[s.bits]!.compactQKV!)
    e.bind(weight, 0)
    e.bind(weights[prefix + "self_ln"]!, 1)
    e.bind(x, 2)
    e.bind(qkv, 3)
    e.args([s.cols, s.rows, s.stride, s.group, n, 0, 0], 4)
    e.groups(n, threads: 128)
  }

  // Discard the intermediate only if a single threadgroup can hold all
  // hidden values without spilling or duplicating a projection.
  func compactFFN(_ e: MetalDispatch, _ prefix: String, _ src: MTLBuffer, _ x: MTLBuffer, _ n: Int) -> Bool {
    let up = weights[prefix + "fc1"]!, down = weights[prefix + "fc2"]!
    let a = up.spec, b = down.spec
    guard a.rows <= 512, a.rows % 32 == 0, a.bits == b.bits else { return false }
    e.setComputePipelineState(products[a.bits]!.compactFFN!)
    e.bind(up, 0)
    e.bind(down, 1)
    e.bind(src, 2)
    e.bind(x, 3)
    e.args([a.cols, a.rows, a.stride, a.group, n, 0, 0], 4)
    e.args([b.cols, b.rows, b.stride, b.group, n, 0, 0], 5)
    e.groups(n, threads: 128)
    return true
  }

  @inline(__always) func norm(
    _ e: MetalDispatch, _ name: String,
    _ x: MTLBuffer, _ y: MTLBuffer, _ n: Int, gelu: Bool = false, start: Int = 0
  ) {
    let w = weights[name]!
    e.setComputePipelineState(programs["norm"]!)
    e.bind(w, 0)
    e.bind(x, 1)
    e.bind(y, 2)
    e.args([w.spec.cols, gelu ? 1 : 0, start, 0], 3)
    e.groups(n)
  }
}

extension MetalContext {
  func projectCache(_ e: MetalDispatch, name: String, input: MTLBuffer, query: MTLBuffer,
                    cache: MetalCache, m: V2dManifest, layer first: Int? = nil,
                    start: Int, count: Int) -> Bool {
    guard !cacheProjection.isEmpty else { return false }
    let w = weights[name]!, s = w.spec
    e.setComputePipelineState(cacheProjection[s.bits + (cache.packed ? 32 : 0)]!)
    e.bind(w, 0)
    e.bind(input, 1)
    e.bind(query, 2)
    e.args([s.cols, s.rows, s.stride, s.group, 16, 0, 0], 3)
    if first == nil { cache.use(e, write: true) }
    for layer in stride(from: first ?? 0, to: first.map { $0 + 1 } ?? cache.layers, by: cache.slabDepth) {
      e.bind(cache.buffer(layer), 4)
      e.args([m.dModel, m.nHeads, first == nil ? layer : cache.local(layer), cache.capacity, 1,
              start, count, m.prefixSinkBins, 0, first == nil ? 3 : 2, 0, 0, cache.page], 5)
      e.groups((first == nil ? 2 : 3) * m.nHeads, 1,
               first == nil ? min(cache.slabDepth, cache.layers - layer) : 1, threads: 128)
    }
    return true
  }

  func crossTurn(_ e: MetalDispatch, input: MTLBuffer, cache: MetalCache,
                 m: V2dManifest, count: Int, pipeline: MTLComputePipelineState) {
    let w = weights["cross_kv"]!, s = w.spec
    e.setComputePipelineState(pipeline)
    e.bind(w, 0)
    e.bind(input, 1)
    e.args([s.cols, s.rows, s.stride, s.group, count, 0, 0], 3)
    cache.use(e, write: true)
    for layer in stride(from: 0, to: cache.layers, by: cache.slabDepth) {
      e.bind(cache.buffer(layer), 2)
      e.args([m.dModel, m.nHeads, layer, cache.capacity, 1, 0, count, m.prefixSinkBins,
              0, 3, 0, 0, cache.page], 4)
      e.groups(2 * m.nHeads, (count + 31) / 32, min(cache.slabDepth, cache.layers - layer), threads: 128)
    }
  }

  func ingest(_ e: MetalDispatch, src: MTLBuffer, cache: MetalCache, m: V2dManifest,
              start: Int, count: Int, sourceRow: Int = 0) {
    e.setComputePipelineState(programs[cache.packed ? "ingestPacked" : "ingest"]!)
    cache.use(e, write: true)
    e.bind(src, 0)
    for layer in stride(from: 0, to: cache.layers, by: cache.slabDepth) {
      e.bind(cache.buffer(layer), 1)
      e.args([m.dModel, m.nHeads, layer, cache.capacity, 1, start, count, m.prefixSinkBins, 0, 3,
              cache.layers, sourceRow, cache.page], 2)
      e.groups(((cache.packed ? 64 * m.nHeads : m.dModel * 2) + 127) / 128, count,
               min(cache.slabDepth, cache.layers - layer), threads: 128)
    }
  }
}
