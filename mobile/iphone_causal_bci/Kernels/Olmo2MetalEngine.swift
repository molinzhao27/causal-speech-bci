import CryptoKit
import Darwin
import Foundation
import Metal

// Reuse Studio's packed products, trie, scratch buffers and command checks.
// Only the layer schedule and the OLMo-specific operations differ.
private struct OlmoManifest: Decodable {
  let modelName, revision, layout, split, val_index_sha256, weightSHA256, tokenizerSHA256: String
  let schema, hidden, intermediate, vocabulary, groupSize, weightBytes: Int
  let numAttentionHeads, numKeyValueHeads, headDim, ropeTheta, qkNormDim, eosTokenId: Int
  let rmsNormEps, partialRotaryFactor: Double
  let postNorm, tieWordEmbeddings: Bool
  let layerTypes: [String]
  let tensors: [String: QwenManifest.Tensor]

  func validate() throws {
    guard schema == 2, modelName == "allenai/OLMo-2-0425-1B", layout == "metal_simd", split == "val",
          val_index_sha256 == "bc7c6edc8f21d94bc0191062d2f3bcfe5c10c4f7b05fab462b8f3aa3b2dc10f4",
          hidden == 2048, intermediate == 8192, vocabulary == 100352, groupSize == 32,
          numAttentionHeads == 16, numKeyValueHeads == 16, headDim == 128, ropeTheta == 500000,
          qkNormDim == hidden, postNorm, !tieWordEmbeddings, partialRotaryFactor == 1,
          rmsNormEps == 1e-6, eosTokenId == 100257, !revision.isEmpty,
          layerTypes == Array(repeating: "full_attention", count: 16),
          let bits = tensors["0.in"]?.bits, [4, 8].contains(bits)
    else { throw Olmo2Error("Unsupported OLMo-2 pack") }
    var offset = 0, count = 0
    func check(_ key: String, _ rows: Int, _ cols: Int, _ precision: Int = 0) throws {
      offset = (offset + 255) / 256 * 256
      let bytes = precision == 0 ? rows * cols * 4 : (rows / 8) * (cols / 32) * (precision == 8 ? 272 : 160)
      guard let t = tensors[key], t.rows == rows, t.cols == cols, t.offset == offset,
            t.bits == precision, t.bytes == bytes else { throw Olmo2Error("Malformed tensor " + key) }
      offset += bytes
      count += 1
    }
    try check("vocab", vocabulary, hidden, 8)
    try check("lm_head", vocabulary, hidden, 8)
    try check("norm", 1, hidden)
    for i in layerTypes.indices {
      let p = "\(i)."
      try check(p + "post_attention", 1, hidden)
      try check(p + "post_feedforward", 1, hidden)
      try check(p + "in", 3 * hidden, hidden, bits)
      try check(p + "out", hidden, hidden, bits)
      try check(p + "qk", 1, hidden * 2)
      try check(p + "ff", intermediate * 2, hidden, bits)
      try check(p + "down", hidden, intermediate, bits)
    }
    guard count == tensors.count, weightBytes == (offset + 16383) / 16384 * 16384
    else { throw Olmo2Error("Unexpected OLMo-2 weight size or tensor count") }
  }
}

private func hex(_ digest: SHA256.Digest) -> String {
  digest.map { String(format: "%02x", $0) }.joined()
}

// Multiple whole matrices share each read-only file range. MAP_PRIVATE gives
// Metal writable virtual addresses without modifying the packed file. Retain
// no second Data object or expanded copy of any matrix.
private func mapOlmo(_ url: URL, _ manifest: OlmoManifest, _ device: MTLDevice, limitBytes: Int) throws
  -> [String: QwenWeight]
{
  let fd = open(url.path, O_RDONLY | O_CLOEXEC)
  guard fd >= 0 else { throw Olmo2Error("Cannot open OLMo weights") }
  defer { close(fd) }
  let page = Int(getpagesize()), size = manifest.weightBytes
  var st = stat()
  guard fstat(fd, &st) == 0, st.st_mode & S_IFMT == S_IFREG, st.st_size == size,
    size.isMultiple(of: page)
  else { throw Olmo2Error("Incorrect OLMo weight file size") }
  let limit = min(size, device.maxBufferLength, limitBytes) / page * page
  let entries = manifest.tensors.sorted { $0.value.offset < $1.value.offset }
  var result = [String: QwenWeight](), sha = SHA256()
  var i = 0, hashed = 0
  while i < entries.count {
    let start = entries[i].value.offset / page * page
    var endIndex = i
    while endIndex < entries.count, entries[endIndex].value.offset + entries[endIndex].value.bytes <= start + limit {
      endIndex += 1
    }
    guard endIndex > i else { throw Olmo2Error("An OLMo matrix exceeds the GPU buffer limit") }
    let last = entries[endIndex - 1].value
    let end = (last.offset + last.bytes + page - 1) / page * page
    guard let ptr = mmap(nil, end - start, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, off_t(start)),
      ptr != MAP_FAILED
    else { throw Olmo2Error("Cannot map OLMo weights") }
    guard let buffer = device.makeBuffer(bytesNoCopy: ptr, length: end - start, options: .storageModeShared,
                                        deallocator: { address, bytes in munmap(address, bytes) }) else {
      munmap(ptr, end - start)
      throw Olmo2Error("Cannot share OLMo weights with the GPU")
    }
    sha.update(bufferPointer: UnsafeRawBufferPointer(start: ptr.advanced(by: hashed - start), count: end - hashed))
    hashed = end
    for (key, t) in entries[i..<endIndex] {
      let weight = QwenWeight(buffer: buffer, offset: t.offset - start, spec: t)
      result[key] = weight
    }
    i = endIndex
  }
  guard hashed == size, hex(sha.finalize()) == manifest.weightSHA256 else {
    throw Olmo2Error("OLMo weight checksum mismatch")
  }
  return result
}

private extension MTLComputeCommandEncoder {
  func bindO(_ b: MTLBuffer, _ slot: Int) { setBuffer(b, offset: 0, index: slot) }
  func bindO(_ w: QwenWeight, _ slot: Int) { setBuffer(w.buffer, offset: w.offset, index: slot) }
  func argsO(_ slot: Int, _ a: Int, _ b: Int = 0, _ c: Int = 0, _ d: Int = 0) {
    var shape = SIMD4(UInt32(a), UInt32(b), UInt32(c), UInt32(d))
    setBytes(&shape, length: 16, index: slot)
  }
  func launchO(_ x: Int, _ y: Int = 1, _ z: Int = 1, threads: Int = 32) {
    dispatchThreadgroups(MTLSize(width: x, height: y, depth: z),
                         threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
  }
}

private struct OlmoPrograms {
  let kernels: [String: MTLComputePipelineState]
  let products: [QwenProduct: MTLComputePipelineState]

  init(_ device: MTLDevice, _ queue: MTLCommandQueue, _ manifest: OlmoManifest) throws {
    let lib, shared: MTLLibrary
    #if os(macOS)
      let url = Bundle.main.executableURL!.deletingLastPathComponent().appendingPathComponent("Qwen35.metallib")
      shared = try device.makeLibrary(URL: url)
      lib = try device.makeLibrary(URL: url.deletingLastPathComponent().appendingPathComponent("Olmo2.metallib"))
    #else
      lib = try device.makeDefaultLibrary(bundle: .main)
      shared = lib
    #endif
    func compile(_ name: String, _ values: [Int] = []) throws -> MTLComputePipelineState {
      let constants = MTLFunctionConstantValues()
      for (i, v) in values.enumerated() {
        var constant = UInt16(v)
        constants.setConstantValue(&constant, type: .ushort, index: i)
      }
      let descriptor = MTLComputePipelineDescriptor()
      descriptor.computeFunction = try (name.hasPrefix("q35") ? shared : lib).makeFunction(name: name, constantValues: constants)
      descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = true
      let p = try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
      let threads: Int
      switch name {
      case "olmoFinish", "olmoCommit": threads = 256
      case "olmoRotary", "olmoResidual", "q35Embed": threads = 128
      default: threads = 32
      }
      guard p.threadExecutionWidth == 32, p.maxTotalThreadsPerThreadgroup >= threads else {
        throw Olmo2Error("Unsupported GPU for " + name)
      }
      return p
    }
    let layout = try compile("q35Layout")
    guard let input = device.makeBuffer(length: 128, options: .storageModeShared),
      let output = device.makeBuffer(length: 128, options: .storageModeShared),
      let cmd = queue.makeCommandBuffer(), let encoder = cmd.makeComputeCommandEncoder()
    else { throw Olmo2Error("Cannot verify the OLMo SIMD layout") }
    for i in 0..<64 { input.contents().assumingMemoryBound(to: Float16.self)[i] = Float16(i) }
    encoder.setComputePipelineState(layout)
    encoder.bindO(input, 0)
    encoder.bindO(output, 1)
    encoder.launchO(1)
    encoder.endEncoding()
    cmd.commit()
    _ = try checkedCompletions([cmd])
    guard (0..<32).allSatisfy({ output.contents().assumingMemoryBound(to: UInt32.self)[$0] == 1 }) else {
      throw Olmo2Error("This GPU uses an incompatible matrix layout")
    }

    var kernels = [String: MTLComputePipelineState]()
    for name in ["olmoResidual", "olmoRotary", "olmoAttention", "olmoCommit", "olmoFinish"] {
      kernels[name] = try compile(name)
    }
    kernels["q35Embed"] = try compile("q35Embed", [8])
    self.kernels = kernels
    var products = [QwenProduct: MTLComputePipelineState]()
    for key in ["0.in", "0.out", "0.ff", "lm_head"] {
      let op: QwenProjection = key == "lm_head" ? .vocabulary : QwenProjection(key)
      let bits = manifest.tensors[key]!.bits
      for m in op.shapes {
        products[QwenProduct(bits: bits, m: m, op: op)] = try compile("q35Gemm", [bits, m, op.rawValue])
      }
    }
    self.products = products
  }
}

public final class Olmo2MetalEngine {
  public let modelName: String
  public let weightBytes: Int
  public let weightSHA256: String
  let tokenizer: Olmo2Tokenizer
  let device: MTLDevice
  let lock = NSLock()
  private let queue: MTLCommandQueue
  private let weights: [String: QwenWeight]
  private let programs: OlmoPrograms
  private var arena: QwenScratch?

  public init(directory: URL, device: MTLDevice? = nil) throws {
    let data = try Data(contentsOf: directory.appendingPathComponent("olmo2_manifest.json"))
    let m = try JSONDecoder().decode(OlmoManifest.self, from: data)
    try m.validate()
    let tok = try Data(contentsOf: directory.appendingPathComponent("olmo2_tokenizer.json"))
    guard hex(SHA256.hash(data: tok)) == m.tokenizerSHA256 else { throw Olmo2Error("Tokenizer checksum mismatch") }
    guard let gpu = device ?? MTLCreateSystemDefaultDevice(), gpu.supportsFamily(.apple7),
          let queue = gpu.makeCommandQueue() else { throw Olmo2Error("OLMo requires Apple GPU family 7 or later") }
    modelName = m.modelName
    weightSHA256 = m.weightSHA256
    weightBytes = m.weightBytes
    self.device = gpu
    self.queue = queue
    tokenizer = try Olmo2Tokenizer(data: tok)
    weights = try mapOlmo(directory.appendingPathComponent("olmo2_weights.bin"), m, gpu, limitBytes: .max)
    programs = try OlmoPrograms(gpu, queue, m)
  }

  public func score(candidates: [String], format: Qwen35Format) throws -> [Double] {
    try run(candidates, format: format).scores
  }

  public func makePrefixSession() throws -> Olmo2PrefixSession {
    try Olmo2PrefixSession(engine: self)
  }

  struct Run {
    let scores: [Double]
    let tokens: [[Float]]
    let nodes, rows: Int
    let gpuMs: Double
  }

  func run(_ candidates: [String], format: Qwen35Format, sharing: Bool = true,
           includeSuffix: Bool = true) throws -> Run {
    guard candidates.count <= 64, candidates.allSatisfy({ $0.utf8.count <= 4096 })
    else { throw Olmo2Error("Turn exceeds the candidate budget") }
    return try lock.withLock {
      try autoreleasepool {
        let seq = candidates.map { tokenizer.sequence($0, format: format, includeSuffix: includeSuffix) }
        return try execute(Qwen35Trie(seq, sharing: sharing))
      }
    }
  }

  // Called under the engine lock. The first advancing rows form a single
  // common chain and the optional last row carries the old boundary residual.
  func execute(_ trie: Qwen35Trie, cache: Olmo2PrefixCache? = nil,
               prefixLength: Int = 0, advancing: Int = 0) throws -> Run {
    let count = trie.nodes.count, rows = trie.gather.count
    if count == 0 && rows == 0 {
      return Run(scores: trie.paths.map { _ in -50 }, tokens: trie.paths.map { _ in [] },
                 nodes: 0, rows: 0, gpuMs: 0)
    }
    let capacity = max(count + 1, rows, trie.tokens.count)
    if (arena?.capacity ?? 0) < capacity { arena = try QwenScratch(device, capacity, 2048) }
    let b = arena!
    b.load(trie)
    guard let cmd = queue.makeCommandBuffer() else { throw Olmo2Error("Cannot allocate command buffer") }
    try cache?.ensureCapacity(prefixLength + advancing, preserving: prefixLength, command: cmd)
    if let cache, prefixLength > 0 {
      guard let blit = cmd.makeBlitCommandEncoder() else { throw Olmo2Error("Cannot restore residual") }
      blit.copy(from: cache.lastResidual, sourceOffset: 0, to: b.residual, destinationOffset: count * 8192, size: 8192)
      blit.endEncoding()
    }
    guard let e = cmd.makeComputeCommandEncoder(dispatchType: .serial) else { throw Olmo2Error("Cannot encode turn") }
    func kernel(_ name: String) { e.setComputePipelineState(programs.kernels[name]!) }
    func residual(_ mode: Int, _ key: String) {
      kernel("olmoResidual")
      e.bindO(b.residual, 0)
      e.bindO(b.factors, 1)
      e.bindO(weights[key]!, 2)
      e.bindO(b.normalized, 3)
      e.bindO(b.gather, 4)
      e.argsO(5, mode)
      e.launchO(mode == 2 ? rows : count, threads: 128)
    }
    func gemm(_ key: String, _ x: MTLBuffer, _ y: MTLBuffer) {
      let w = weights[key]!, a = w.spec
      let op: QwenProjection = key == "lm_head" ? .vocabulary : QwenProjection(key)
      let n = op == .vocabulary ? rows : count, m = op.tileRows(n)
      e.setComputePipelineState(programs.products[QwenProduct(bits: a.bits, m: m, op: op)]!)
      e.bindO(w, 0)
      e.bindO(x, 1)
      e.bindO(y, 2)
      e.argsO(3, a.cols, a.rows, n)
      if op == .vocabulary {
        e.bindO(b.starts, 4)
        e.bindO(b.tokens, 5)
        e.bindO(b.logp, 6)
      }
      e.launchO(a.rows / 16, (n + m * 8 - 1) / (m * 8))
    }
    if count > 0 {
      kernel("q35Embed")
      e.bindO(weights["vocab"]!, 0)
      e.bindO(b.nodes, 1)
      e.bindO(b.residual, 2)
      e.argsO(3, 2048, 0, 100352)
      e.launchO(count, threads: 128)
      residual(0, "norm")
      for i in 0..<16 {
        let p = String(i) + "."
        gemm(p + "in", b.normalized, b.work)
        kernel("olmoRotary")
        e.bindO(b.work, 0)
        e.bindO(b.nodes, 1)
        e.bindO(weights[p + "qk"]!, 2)
        e.launchO(2, count, threads: 128)
        kernel("olmoAttention")
        e.bindO(b.work, 0)
        e.bindO(b.nodes, 1)
        e.bindO(b.attention, 2)
        e.bindO(cache?.kv ?? b.work, 3)
        e.argsO(4, i, prefixLength)
        e.launchO(16, count)
        if let cache, advancing > 0 {
          kernel("olmoCommit")
          e.bindO(b.work, 0)
          e.bindO(cache.kv, 1)
          e.argsO(2, i, prefixLength)
          e.launchO(advancing, threads: 256)
        }
        gemm(p + "out", b.attention, b.factors)
        residual(1, p + "post_attention")
        gemm(p + "ff", b.normalized, b.work)
        gemm(p + "down", b.work, b.factors)
        residual(1, p + "post_feedforward")
      }
    }
    if rows > 0 {
      residual(2, "norm")
      gemm("lm_head", b.normalized, b.work)
      kernel("olmoFinish")
      e.bindO(b.work, 0)
      e.bindO(b.starts, 1)
      e.bindO(b.logp, 2)
      e.argsO(3, 100352 / 16)
      e.launchO(rows, threads: 256)
    }
    e.endEncoding()
    if let cache, advancing > 0 {
      guard let blit = cmd.makeBlitCommandEncoder() else { throw Olmo2Error("Cannot checkpoint residual") }
      blit.copy(from: b.residual, sourceOffset: (advancing - 1) * 8192, to: cache.lastResidual,
                destinationOffset: 0, size: 8192)
      blit.endEncoding()
    }
    cmd.commit()
    let gpuMs = try checkedCompletions([cmd])
    let values = b.logp.contents().assumingMemoryBound(to: Float.self)
    let terms = trie.paths.map { path in path.map { values[$0] } }
    let scores = terms.map { lp in lp.isEmpty ? -50.0 : lp.reduce(0.0) { $0 + Double($1) } }
    guard scores.allSatisfy({ $0.isFinite }) else { throw Olmo2Error("Nonfinite OLMo score") }
    return Run(scores: scores, tokens: terms, nodes: count, rows: rows, gpuMs: gpuMs)
  }
}
