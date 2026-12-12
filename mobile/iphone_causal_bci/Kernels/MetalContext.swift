import CryptoKit
import Darwin
import Foundation
import Metal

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
    buffer.label = "SIRLOIN packed weights"
    for (name, t) in entries[i..<j] {
      result[name] = MetalWeight(buffer: buffer, offset: t.offset - start, spec: t)
    }
    i = j
  }
  let digest = sha.finalize().map { String(format: "%02x", $0) }.joined()
  guard hashed == size, digest == spec.weightSha256 else { throw BenchError("Damaged Metal weights") }
  return result
}

extension MTLComputeCommandEncoder {
  @inline(__always) func bind(_ buffer: MTLBuffer, _ index: Int, offset: Int = 0) {
    setBuffer(buffer, offset: offset, index: index)
  }
  @inline(__always) func bind(_ w: MetalWeight, _ index: Int) { bind(w.buffer, index, offset: w.offset) }

  @inline(__always) func args(_ values: [Int], _ index: Int) {
    withUnsafeTemporaryAllocation(of: UInt32.self, capacity: values.count) { words in
      for i in values.indices { words[i] = UInt32(values[i]) }
      setBytes(words.baseAddress!, length: words.count * 4, index: index)
    }
  }

  @inline(__always) func groups(_ width: Int, _ height: Int = 1, _ depth: Int = 1, threads: Int = 32) {
    dispatchThreadgroups(
      MTLSize(width: width, height: height, depth: depth),
      threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
  }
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
  private let partials: MTLBuffer
  let programs: [String: MTLComputePipelineState]
  private let mv: [MTLComputePipelineState]
  let projection: [MTLComputePipelineState]
  private let alignedMV: [MTLComputePipelineState]
  private let shortMM, shortNarrowMM, narrowMM: MTLComputePipelineState
  private let alignedMM: MTLComputePipelineState
  private let mm: MTLComputePipelineState
  private let halfMM: MTLComputePipelineState

  init(_ m: V2dManifest, directory: URL) throws {
    guard let spec = m.metal, let device = MTLCreateSystemDefaultDevice(),
      let queue = device.makeCommandQueue(),
      let partials = device.makeBuffer(length: 4 * 16 * 1024 * 4, options: .storageModePrivate),
      let control = device.makeBuffer(length: 96, options: .storageModeShared)
    else { throw BenchError("Cannot initialize the Metal device, queue or scratch buffers") }
    #if !targetEnvironment(simulator)
      guard device.supportsFamily(.apple7) else {
        throw BenchError("Metal requires an Apple GPU with SIMD-group matrix support")
      }
    #endif
    self.device = device
    self.queue = queue
    self.control = control
    self.partials = partials
    self.weights = try mapWeights(
      directory.appendingPathComponent("metal_weights.bin"), device: device, spec: spec)
    let library: MTLLibrary
    #if os(macOS)
      let url = Bundle.main.executableURL!.deletingLastPathComponent().appendingPathComponent(
        "Sirloin.metallib")
      library = try device.makeLibrary(URL: url)
    #else
      library = try device.makeDefaultLibrary(bundle: .main)
    #endif
    let weightBits = weights["vocab"]!.spec.bits
    func pipeline(_ name: String, _ bits: Int = 0, _ rows: Int = 0, short: Bool = false) throws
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
      let f = try library.makeFunction(name: name, constantValues: constants)
      let p = try device.makeComputePipelineState(function: f)
      guard p.threadExecutionWidth == 32, p.maxTotalThreadsPerThreadgroup >= (name == "projectTop" ? 256 : 128)
      else {
        throw BenchError("Unexpected SIMD width or threadgroup limit for " + name)
      }
      return p
    }
    projection = try (1...8).map { try pipeline("projectTop", weightBits, $0) }
    alignedMM = try pipeline("gemmAligned", weightBits)
    narrowMM = try pipeline("gemmAligned", weightBits, 8)
    shortMM = try pipeline("gemmAligned", weightBits, 16, short: true)
    shortNarrowMM = try pipeline("gemmAligned", weightBits, 8, short: true)
    alignedMV = try (1...8).map { try pipeline("gemvAligned", weightBits, $0) }
    mm = try pipeline("gemm", weightBits)
    halfMM = try pipeline("gemm", 16)
    mv = try (1...8).map { try pipeline("gemv", weightBits, $0) }
    var all = [String: MTLComputePipelineState]()
    for name in [
      "norm", "reduceLinear", "appendKV", "flash", "mergeFlash", "flashMatrix", "mergeMatrix", "localTop",
      "reduceTop", "expandBeam",
      "smoothCausal", "dayAffine", "windows", "positioned", "blankProb", "ingest", "ingestANE",
    ] {
      all[name] = try pipeline(name)
    }
    all["embed"] = try pipeline("embed", weightBits)
    programs = all
  }

  func buffer(_ bytes: Int, _ label: String, shared: Bool = false) throws -> MTLBuffer {
    guard bytes > 0, bytes <= device.maxBufferLength,
      let buffer = device.makeBuffer(length: bytes, options: shared ? .storageModeShared : .storageModePrivate)
    else { throw BenchError("Cannot allocate " + label + " (" + String(bytes) + " bytes)") }
    buffer.label = label
    return buffer
  }

  // Core ML output backings are already page-aligned. Holding the V2dBuffer
  // in the deallocator keeps its MLMultiArray alive through command completion.
  func alias(_ src: V2dBuffer) throws -> MTLBuffer {
    let page = Int(getpagesize())
    let length = (src.array.count * 2 + page - 1) / page * page
    guard
      let b = device.makeBuffer(
        bytesNoCopy: src.raw, length: length, options: .storageModeShared,
        deallocator: { [src] _, _ in withExtendedLifetime(src) {} })
    else { throw BenchError("Cannot share encoder output backing with Metal") }
    return b
  }

  @discardableResult
  func submit(_ label: String, _ encode: (MTLComputeCommandEncoder) -> Void) throws -> Double {
    try autoreleasepool {
      guard let cmd = queue.makeCommandBuffer(), let e = cmd.makeComputeCommandEncoder() else {
        throw BenchError("Metal command allocation failed")
      }
      cmd.label = label
      e.bind(control, 7)
      encode(e)
      e.endEncoding()
      cmd.commit()
      cmd.waitUntilCompleted()
      guard cmd.status == .completed else {
        throw BenchError(label + " failed. " + (cmd.error?.localizedDescription ?? "GPU error"))
      }
      return (cmd.gpuEndTime - cmd.gpuStartTime) * 1000
    }
  }

  @inline(__always) func linear(
    _ e: MTLComputeCommandEncoder, _ name: String,
    _ x: MTLBuffer, _ y: MTLBuffer, _ n: Int, fusion: Int = 0, start: Int = 0
  ) {
    let w = weights[name]!
    let s = w.spec
    let short = (6...8).contains(n) && name != "vocab" && s.cols % 32 == 0 && s.rows % 16 == 0
    let useMV = n <= 8 && name != "ctc" && !short
    var tile = 16
    var stripes = 1
    if useMV {
      e.setComputePipelineState(s.cols % 32 == 0 ? alignedMV[n - 1] : mv[n - 1])
    } else if name != "ctc" && s.cols % 32 == 0 && s.rows % 16 == 0 {
      tile = s.rows <= 1024 ? 8 : 16
      if tile == 8 && n <= 16 && s.cols >= 768 { stripes = s.cols >= 1536 ? 4 : 2 }
      e.setComputePipelineState(tile == 8 ? (short ? shortNarrowMM : narrowMM) : (short ? shortMM : alignedMM))
    } else {
      e.setComputePipelineState(s.bits == 16 ? halfMM : mm)
    }
    e.bind(w, 0)
    e.bind(x, 1)
    e.bind(stripes == 1 ? y : partials, 2)
    e.args([s.cols, s.rows, s.stride, s.group, n, fusion, start], 3)
    if useMV {
      e.groups((s.rows + 3) / 4, threads: 128)
    } else {
      e.groups((s.rows + tile - 1) / tile, (n + 15) / 16, stripes)
    }
    if stripes > 1 {
      e.setComputePipelineState(programs["reduceLinear"]!)
      e.bind(partials, 0)
      e.bind(y, 1)
      e.args([s.rows * n, stripes, fusion, 0], 2)
      e.groups((s.rows * n + 127) / 128, threads: 128)
    }
  }

  @inline(__always) func norm(
    _ e: MTLComputeCommandEncoder, _ name: String,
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
