import CryptoKit
import Darwin
import Foundation
import Metal

private struct QwenManifest: Decodable {
  struct Tensor: Decodable {
    let offset, bytes, rows, cols, bits: Int
  }
  let modelName, revision, weightSHA256, tokenizerSHA256: String
  let schema, hidden, intermediate, vocabulary, groupSize, weightBytes: Int
  let layerTypes: [String]
  let tensors: [String: Tensor]

  func validate() throws {
    let small = modelName == "Qwen/Qwen3.5-0.8B-Base"
    guard schema == 1, small || modelName == "Qwen/Qwen3.5-2B-Base",
      hidden == (small ? 1024 : 2048), intermediate == (small ? 3584 : 6144),
      vocabulary == 248320, groupSize == 32, layerTypes.count == 24,
      !revision.isEmpty, weightSHA256.count == 64, tokenizerSHA256.count == 64
    else { throw Qwen35Error("Unsupported Qwen text model") }
    var offset = 0, count = 0
    func check(_ key: String, _ rows: Int, _ cols: Int, packed: Bool = false) throws {
      offset = (offset + 255) / 256 * 256
      guard let t = tensors[key], t.rows == rows, t.cols == cols, t.offset == offset else {
        throw Qwen35Error("Invalid Qwen tensor geometry for " + key)
      }
      let tile = [4: 160, 6: 224, 8: 272, 16: 512][t.bits]
      guard packed ? tile != nil : t.bits == 0,
        t.bytes == (packed ? (rows / 8) * (cols / 32) * (tile ?? 0) : rows * cols * 4)
      else { throw Qwen35Error("Invalid Qwen tensor layout for " + key) }
      offset += t.bytes
      count += 1
    }
    try check("vocab", vocabulary, hidden, packed: true)
    try check("norm", 1, hidden)
    for i in 0..<24 {
      let p = "\(i).", delta = i % 4 != 3
      guard layerTypes[i] == (delta ? "linear_attention" : "full_attention") else {
        throw Qwen35Error("Unsupported Qwen layer order")
      }
      try check(p + "pre", 1, hidden)
      try check(p + "post", 1, hidden)
      try check(p + "in", delta ? 8192 : 5120, hidden, packed: true)
      try check(p + "out", hidden, 2048, packed: true)
      if delta {
        try check(p + "ab", 32, hidden)
        try check(p + "conv", 4, 6144)
        try check(p + "gate", 1, 160)
      } else {
        try check(p + "qk", 1, 512)
      }
      try check(p + "ff", 2 * intermediate, hidden, packed: true)
      try check(p + "down", hidden, intermediate, packed: true)
    }
    guard count == tensors.count, weightBytes == (offset + 16383) / 16384 * 16384 else {
      throw Qwen35Error("Unexpected Qwen weight size or extra tensors")
    }
  }
}

private struct QwenWeight {
  let buffer: MTLBuffer
  let offset: Int
  let spec: QwenManifest.Tensor
}

private func hex(_ digest: SHA256.Digest) -> String {
  digest.map { String(format: "%02x", $0) }.joined()
}

// Multiple whole matrices share each read-only file range. MAP_PRIVATE gives
// Metal writable virtual addresses without modifying the packed file. Retain
// no second Data object or expanded copy of any matrix.
private func mapQwen(_ url: URL, _ manifest: QwenManifest, _ device: MTLDevice, limitBytes: Int) throws
  -> (weights: [String: QwenWeight], vocabulary: [QwenWeight])
{
  let fd = open(url.path, O_RDONLY | O_CLOEXEC)
  guard fd >= 0 else { throw Qwen35Error("Cannot open Qwen weights") }
  defer { close(fd) }
  let page = Int(getpagesize()), size = manifest.weightBytes
  var st = stat()
  guard fstat(fd, &st) == 0, st.st_mode & S_IFMT == S_IFREG, st.st_size == size,
    size.isMultiple(of: page)
  else { throw Qwen35Error("Incorrect Qwen weight file size") }
  let limit = min(size, device.maxBufferLength, limitBytes) / page * page
  var entries = manifest.tensors.filter { $0.key != "vocab" }.sorted { $0.value.offset < $1.value.offset }
  // The tied table starts at offset zero. Every 512-row boundary is page
  // aligned even for W4. Use as few buffers as this GPU permits.
  let table = manifest.tensors["vocab"]!, strideBytes = table.bytes / table.rows
  let rowsPerPiece = (limit / strideBytes / 512) * 512
  guard rowsPerPiece > 0 else { throw Qwen35Error("Insufficient GPU buffer capacity") }
  for start in stride(from: 0, to: table.rows, by: rowsPerPiece) {
    let rows = min(table.rows - start, rowsPerPiece)
    entries.append(("vocab", QwenManifest.Tensor(offset: start * strideBytes, bytes: rows * strideBytes,
                                                  rows: rows, cols: table.cols, bits: table.bits)))
  }
  entries.sort { $0.value.offset < $1.value.offset }
  var result = [String: QwenWeight](), vocabulary = [QwenWeight](), sha = SHA256()
  var i = 0, hashed = 0
  while i < entries.count {
    let start = entries[i].value.offset / page * page
    var endIndex = i
    while endIndex < entries.count, entries[endIndex].value.offset + entries[endIndex].value.bytes <= start + limit {
      endIndex += 1
    }
    guard endIndex > i else { throw Qwen35Error("A Qwen matrix exceeds the GPU buffer limit") }
    let last = entries[endIndex - 1].value
    let end = (last.offset + last.bytes + page - 1) / page * page
    guard let ptr = mmap(nil, end - start, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, off_t(start)),
      ptr != MAP_FAILED
    else { throw Qwen35Error("Cannot map Qwen weights") }
    guard let buffer = device.makeBuffer(bytesNoCopy: ptr, length: end - start, options: .storageModeShared,
                                        deallocator: { address, bytes in munmap(address, bytes) }) else {
      munmap(ptr, end - start)
      throw Qwen35Error("Cannot share Qwen weights with the GPU")
    }
    sha.update(bufferPointer: UnsafeRawBufferPointer(start: ptr.advanced(by: hashed - start), count: end - hashed))
    hashed = end
    for (key, t) in entries[i..<endIndex] {
      let weight = QwenWeight(buffer: buffer, offset: t.offset - start, spec: t)
      if key == "vocab" { vocabulary.append(weight) } else { result[key] = weight }
    }
    i = endIndex
  }
  guard hashed == size, hex(sha.finalize()) == manifest.weightSHA256 else {
    throw Qwen35Error("Qwen weight checksum mismatch")
  }
  return (result, vocabulary)
}

// Every evaluated node owns one row of hidden states. The final target is
// just an edge, unless it also prefixes a longer candidate. A parent index
// is a persistent checkpoint into the current layer's KV and DeltaNet rows.
struct Qwen35Trie {
  let nodes: [SIMD4<UInt32>]      // token, parent, position, reserved
  let gather, starts, tokens: [UInt32]
  let paths: [[Int]]              // indexes into the flat scored-edge array

  init(_ sequences: [(ids: [Int], start: Int)], sharing: Bool = true) throws {
    var nodeMap = [UInt64: Int](), edgeMap = [UInt64: Int]()
    var states = [SIMD4<UInt32>](), edges = [[(Int, Int)]](), route = [[Int]]()
    var edgeCount = 0
    for (ids, start) in sequences {
      guard start >= 1, start <= ids.count, ids.count <= 257, ids.allSatisfy({ (0..<248320).contains($0) })
      else { throw Qwen35Error("Invalid or overlong Qwen turn") }
      var parent = UInt32.max, path = [Int]()
      if ids.count > start {
        for depth in 0..<(ids.count - 1) {
          let id = UInt32(ids[depth])
          let key = UInt64(parent) << 32 | UInt64(id)
          if sharing, let old = nodeMap[key] {
            parent = UInt32(old)
          } else {
            guard states.count < 4096 else { throw Qwen35Error("Qwen turn exceeds the node budget") }
            if sharing { nodeMap[key] = states.count }
            states.append(SIMD4(id, parent, UInt32(depth), 0))
            edges.append([])
            parent = UInt32(states.count - 1)
          }
          if depth + 1 >= start {
            let next = ids[depth + 1], edge = UInt64(parent) << 32 | UInt64(next)
            if let old = edgeMap[edge] {
              path.append(old)
            } else {
              edgeMap[edge] = edgeCount
              edges[Int(parent)].append((next, edgeCount))
              path.append(edgeCount)
              edgeCount += 1
            }
          }
        }
      }
      route.append(path)
    }
    var gather = [UInt32](), starts = [UInt32(0)], targets = [UInt32]()
    var permutation = [Int](repeating: 0, count: edgeCount)
    for (i, outgoing) in edges.enumerated() where !outgoing.isEmpty {
      gather.append(UInt32(i))
      for (next, edge) in outgoing {
        permutation[edge] = targets.count
        targets.append(UInt32(next))
      }
      starts.append(UInt32(targets.count))
    }
    self.nodes = states
    self.gather = gather
    self.starts = starts
    self.tokens = targets
    self.paths = route.map { path in path.map { permutation[$0] } }
  }
}

private struct QwenScratch {
  let capacity: Int
  let nodes, gather, starts, tokens, logp: MTLBuffer
  let residual, normalized, work, factors, params, attention: MTLBuffer

  init(_ device: MTLDevice, _ count: Int, _ hidden: Int) throws {
    let n = (count + 63) / 64 * 64
    capacity = n
    func allocate(_ bytes: Int, shared: Bool = false) throws -> MTLBuffer {
      guard bytes <= device.maxBufferLength,
        let b = device.makeBuffer(length: bytes, options: shared ? .storageModeShared : .storageModePrivate)
      else { throw Qwen35Error("Unable to allocate Qwen turn buffers") }
      return b
    }
    nodes = try allocate(n * 16, shared: true)
    gather = try allocate(n * 4, shared: true)
    starts = try allocate((n + 1) * 4, shared: true)
    tokens = try allocate(n * 4, shared: true)
    logp = try allocate(n * 4, shared: true)
    residual = try allocate(n * hidden * 4)
    normalized = try allocate(n * hidden * 2)
    // Packed QKV, fused SwiGLU and vocabulary partials have disjoint lifetimes.
    work = try allocate(n * (248320 / 16) * 8)
    // DeltaNet factors use 6,144 floats per node. The same buffer holds
    // the projected residuals. Only the 1,024-wide model splits K.
    factors = try allocate(n * (hidden == 1024 ? 8192 : 6144) * 4)
    params = try allocate(n * 16 * 8)
    attention = try allocate(n * 2048 * 2)
  }

  func load(_ trie: Qwen35Trie) {
    func copy<T>(_ values: [T], _ dst: MTLBuffer) {
      values.withUnsafeBytes { b in dst.contents().copyMemory(from: b.baseAddress!, byteCount: b.count) }
    }
    copy(trie.nodes, nodes)
    copy(trie.gather, gather)
    copy(trie.starts, starts)
    copy(trie.tokens, tokens)
  }
}

private extension MTLComputeCommandEncoder {
  func qbind(_ b: MTLBuffer, _ slot: Int) { setBuffer(b, offset: 0, index: slot) }
  func qbind(_ w: QwenWeight, _ slot: Int) { setBuffer(w.buffer, offset: w.offset, index: slot) }
  func qargs(_ slot: Int, _ a: Int, _ b: Int = 0, _ c: Int = 0, _ d: Int = 0) {
    var shape = SIMD4(UInt32(a), UInt32(b), UInt32(c), UInt32(d))
    setBytes(&shape, length: 16, index: slot)
  }
  func qlaunch(_ x: Int, _ y: Int = 1, _ z: Int = 1, threads: Int = 32) {
    dispatchThreadgroups(MTLSize(width: x, height: y, depth: z),
                         threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
  }
}

private func checkedCompletion(_ command: MTLCommandBuffer) throws {
  command.commit()
  _ = try checkedCompletions([command])
}

private func checkedCompletions(_ commands: [MTLCommandBuffer]) throws -> Double {
  commands.last?.waitUntilCompleted()
  var gpuMs = 0.0
  for command in commands {
    guard command.status == .completed else {
      if MetalBackgroundError.matches(command.error) { throw MetalBackgroundError() }
      if let error = command.error { throw error }
      throw Qwen35Error("Qwen GPU command failed")
    }
    gpuMs += (command.gpuEndTime - command.gpuStartTime) * 1000
  }
  return gpuMs
}

// Raw values select the matching Metal epilogue in q35Gemm.
private enum QwenProjection: Int {
  case input, residual, swiglu, vocabulary

  init(_ name: String) {
    if name == "vocab" { self = .vocabulary }
    else if name.hasSuffix(".ff") { self = .swiglu }
    else if name.hasSuffix(".in") { self = .input }
    else { self = .residual }
  }

  var shapes: [Int] {
    switch self {
    case .vocabulary, .residual: return [2, 3]
    default: return [1]
    }
  }

  func tileRows(_ count: Int) -> Int {
    let blocks = (count + 7) / 8
    // Compare the padded row counts, in units of 8. A 24-row tile can
    // never read past the allocation rounded up to a multiple of 64.
    let two = (blocks + 1) / 2 * 2, three = (blocks + 2) / 3 * 3
    switch self {
    case .vocabulary: return three < two ? 3 : 2
    case .residual: return three <= two ? 3 : 2
    default: return 1
    }
  }
}

private struct QwenProduct: Hashable {
  let bits, m: Int
  let op: QwenProjection
}

private struct QwenPrograms {
  let kernels: [String: MTLComputePipelineState]
  let products: [QwenProduct: MTLComputePipelineState]

  init(_ device: MTLDevice, _ queue: MTLCommandQueue, _ manifest: QwenManifest) throws {
    let lib: MTLLibrary
    #if os(macOS)
      let url = Bundle.main.executableURL!.deletingLastPathComponent().appendingPathComponent("Qwen35.metallib")
      lib = try device.makeLibrary(URL: url)
    #else
      lib = try device.makeDefaultLibrary(bundle: .main)
    #endif
    func compile(_ name: String, _ values: [Int] = []) throws -> MTLComputePipelineState {
      let constants = MTLFunctionConstantValues()
      for (i, v) in values.enumerated() {
        var constant = UInt16(v)
        constants.setConstantValue(&constant, type: .ushort, index: i)
      }
      let descriptor = MTLComputePipelineDescriptor()
      descriptor.computeFunction = try lib.makeFunction(name: name, constantValues: constants)
      descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = true
      let p = try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
      let threads = name == "q35Finish" ? 256 : ["q35Norm", "q35Embed", "q35Trace"].contains(name) ? 128 : 32
      guard p.threadExecutionWidth == 32, p.maxTotalThreadsPerThreadgroup >= threads else {
        throw Qwen35Error("Unsupported GPU for " + name)
      }
      return p
    }
    let layout = try compile("q35Layout")
    guard let input = device.makeBuffer(length: 128, options: .storageModeShared),
      let output = device.makeBuffer(length: 128, options: .storageModeShared),
      let cmd = queue.makeCommandBuffer(), let encoder = cmd.makeComputeCommandEncoder()
    else { throw Qwen35Error("Cannot verify the Qwen SIMD layout") }
    for i in 0..<64 { input.contents().assumingMemoryBound(to: Float16.self)[i] = Float16(i) }
    encoder.setComputePipelineState(layout)
    encoder.qbind(input, 0)
    encoder.qbind(output, 1)
    encoder.qlaunch(1)
    encoder.endEncoding()
    try checkedCompletion(cmd)
    guard (0..<32).allSatisfy({ output.contents().assumingMemoryBound(to: UInt32.self)[$0] == 1 }) else {
      throw Qwen35Error("This GPU uses an incompatible matrix layout")
    }
    var kernels = [String: MTLComputePipelineState]()
    var names = ["q35Norm", "q35DeltaPrep", "q35Delta", "q35Rotary", "q35GQA", "q35Finish"]
    #if QWEN35_VERIFY
      names += ["q35Trace", "q35Fold"]
    #endif
    for name in names { kernels[name] = try compile(name) }
    kernels["q35Embed"] = try compile("q35Embed", [manifest.tensors["vocab"]!.bits])
    self.kernels = kernels
    var products = [QwenProduct: MTLComputePipelineState]()
    for (name, w) in manifest.tensors where w.bits > 0 {
      let op = QwenProjection(name)
      for m in op.shapes {
        let key = QwenProduct(bits: w.bits, m: m, op: op)
        if products[key] != nil { continue }
        products[key] = try compile("q35Gemm", [w.bits, m, op.rawValue])
        #if QWEN35_VERIFY
          if op == .vocabulary {
            let plain = QwenProduct(bits: w.bits, m: m, op: .input)
            if products[plain] == nil {
              products[plain] = try compile("q35Gemm", [w.bits, m, plain.op.rawValue])
            }
          }
        #endif
      }
    }
    self.products = products
  }
}

/// A reusable, serialized text-only scorer. Create once, off the main thread.
/// The command buffer is complete before the method returns. On suspension
/// discard the turn and retry in the foreground, like the speech decoder.
public final class Qwen35MetalEngine {
  public let modelName: String
  public let weightBytes: Int
  let tokenizer: Qwen35Tokenizer
  let weightSHA256, revision: String
  private let lock = NSLock()
  private let device: MTLDevice
  private let queue: MTLCommandQueue
  private let hidden: Int
  private let weights: [String: QwenWeight]
  private let vocabulary: [QwenWeight]
  private let programs: QwenPrograms
  private var arena: QwenScratch?

  public convenience init(directory: URL, device: MTLDevice? = nil) throws {
    try self.init(directory: directory, device: device, limitBytes: .max)
  }

  init(directory: URL, device: MTLDevice?, limitBytes: Int) throws {
    let data = try Data(contentsOf: directory.appendingPathComponent("qwen35_manifest.json"))
    let manifest = try JSONDecoder().decode(QwenManifest.self, from: data)
    try manifest.validate()
    let tok = try Data(contentsOf: directory.appendingPathComponent("qwen35_tokenizer.json"))
    guard hex(SHA256.hash(data: tok)) == manifest.tokenizerSHA256 else {
      throw Qwen35Error("Qwen tokenizer checksum mismatch")
    }
    guard let gpu = device ?? MTLCreateSystemDefaultDevice(), let queue = gpu.makeCommandQueue() else {
      throw Qwen35Error("Unable to start the Qwen GPU queue")
    }
    #if !targetEnvironment(simulator)
      guard gpu.supportsFamily(.apple7) else { throw Qwen35Error("Qwen requires Apple GPU family 7 or later") }
    #endif
    self.modelName = manifest.modelName
    self.weightSHA256 = manifest.weightSHA256
    self.revision = manifest.revision
    self.weightBytes = manifest.weightBytes
    self.device = gpu
    self.queue = queue
    self.hidden = manifest.hidden
    self.tokenizer = try Qwen35Tokenizer(data: tok)
    (self.weights, self.vocabulary) = try mapQwen(directory.appendingPathComponent("qwen35_weights.bin"),
                                                 manifest, gpu, limitBytes: limitBytes)
    self.programs = try QwenPrograms(gpu, queue, manifest)
  }

  /// Returns unnormalized sums of natural log probabilities in caller order.
  /// An empty raw string receives the reference scorer's sentinel of -50.
  public func score(candidates: [String], format: Qwen35Format) throws -> [Double] {
    try run(candidates, format: format).scores
  }

  struct Run {
    let scores: [Double]
    let tokens: [[Float]]
    let nodes, rows: Int
    let gpuMs: Double
    let trace: [Float]
  }

  func run(_ candidates: [String], format: Qwen35Format, sharing: Bool = true,
           fused: Bool = true, trace: Bool = false) throws -> Run {
    guard candidates.count <= 64, candidates.allSatisfy({ $0.utf8.count <= 4096 }) else {
      throw Qwen35Error("Qwen turn exceeds the candidate budget")
    }
    lock.lock()
    defer { lock.unlock() }
    return try autoreleasepool {
      let trie = try Qwen35Trie(candidates.map { tokenizer.sequence($0, format: format) }, sharing: sharing)
      let count = trie.nodes.count, rows = trie.gather.count
      if count == 0 {
        return Run(scores: candidates.map { _ in -50 }, tokens: candidates.map { _ in [] },
                   nodes: 0, rows: 0, gpuMs: 0, trace: [])
      }
      let capacity = max(count, trie.tokens.count)
      if (arena?.capacity ?? 0) < capacity { arena = try QwenScratch(device, capacity, hidden) }
      let b = arena!
      b.load(trie)
      #if QWEN35_VERIFY
        let history = trace ? device.makeBuffer(length: 25 * count * hidden * 4, options: .storageModeShared) : nil
        let logits = fused ? nil : device.makeBuffer(length: rows * 16384 * 4, options: .storageModePrivate)
        guard (!trace || history != nil) && (fused || logits != nil) else {
          throw Qwen35Error("Cannot allocate Qwen verification buffers")
        }
      #endif
      var submitted = [MTLCommandBuffer]()
      submitted.reserveCapacity(32)
      guard var cmd = queue.makeCommandBuffer(),
            var e = cmd.makeComputeCommandEncoder(dispatchType: .serial) else {
        throw Qwen35Error("Unable to allocate a Qwen command buffer")
      }
      cmd.label = "Qwen turn scores"
      // Split across short command buffers on the same serial queue so CoreAnimation
      // can preempt between layers and vocabulary shards without changing results.
      func flush() throws {
        e.endEncoding()
        cmd.commit()
        submitted.append(cmd)
        guard let next = queue.makeCommandBuffer(),
              let encoder = next.makeComputeCommandEncoder(dispatchType: .serial) else {
          submitted.last?.waitUntilCompleted()
          throw Qwen35Error("Unable to allocate a Qwen command buffer")
        }
        next.label = "Qwen turn scores"
        cmd = next
        e = encoder
      }
      func kernel(_ name: String) { e.setComputePipelineState(programs.kernels[name]!) }
      // The split count is fixed per model so adding an unrelated branch
      // never changes the order of arithmetic for an existing score.
      // The wider model already has sufficient output parallelism.
      // Keep its reference accumulation order through the full dot product.
      let splits = hidden == 1024 ? 8 : 1
      let layersPerSlice = hidden == 1024 ? 2 : 1
      var pending = 0
      func norm(_ key: String, final: Bool = false) {
        kernel("q35Norm")
        e.qbind(b.residual, 0)
        e.qbind(weights[key]!, 1)
        e.qbind(b.normalized, 2)
        e.qargs(3, hidden, final ? 1 : 0, pending, count)
        e.qbind(b.gather, 4)
        e.qbind(b.factors, 5)
        pending = 0
        e.qlaunch(final ? rows : count, threads: 128)
      }
      func gemm(_ key: String, _ x: MTLBuffer, _ y: MTLBuffer,
                start: Int = 0, chunk: Int = 0, piece: Int = 0, weight: QwenWeight? = nil) {
        let projection = QwenProjection(key)
        let head = projection == .vocabulary
        let w = weight ?? (head ? vocabulary[piece] : weights[key]!), a = w.spec
        let tokens = head ? rows : count
        let m = projection.tileRows(tokens), z = projection == .residual ? splits : 1
        let width = chunk == 0 ? a.rows : chunk
        let op = chunk == 0 ? projection : .input
        let product = QwenProduct(bits: a.bits, m: m, op: op)
        e.setComputePipelineState(programs.products[product]!)
        e.qbind(w, 0)
        e.qbind(x, 1)
        if projection == .residual { pending = z }
        e.qbind(y, 2)
        e.qargs(3, a.cols, width, tokens, start)
        if op == .vocabulary {
          e.qbind(b.starts, 4)
          e.qbind(b.tokens, 5)
          e.qbind(b.logp, 6)
        }
        e.qlaunch(width / 16, (tokens + m * 8 - 1) / (m * 8), z)
      }
      #if QWEN35_VERIFY
        func record(_ index: Int) {
          if let history {
            kernel("q35Trace")
            e.qbind(b.residual, 0)
            e.setBuffer(history, offset: index * count * hidden * 4, index: 1)
            e.qbind(b.factors, 2)
            e.qargs(3, count * hidden / 4, pending)
            e.qlaunch(count * hidden / 512, threads: 128)
          }
        }
      #endif
      kernel("q35Embed")
      e.qbind(b.nodes, 1)
      e.qbind(b.residual, 2)
      var firstToken = 0
      for table in vocabulary {
        e.qbind(table, 0)
        e.qargs(3, hidden, firstToken, table.spec.rows)
        e.qlaunch(count, threads: 128)
        firstToken += table.spec.rows
      }
      #if QWEN35_VERIFY
        record(0)
      #endif
      for i in 0..<24 {
        let p = "\(i)."
        norm(p + "pre")
        gemm(p + "in", b.normalized, b.work)
        if i % 4 == 3 {
          kernel("q35Rotary")
          e.qbind(b.work, 0)
          e.qbind(b.nodes, 1)
          e.qbind(weights[p + "qk"]!, 2)
          e.qlaunch(10, count)
          kernel("q35GQA")
          e.qbind(b.attention, 2)
          e.qlaunch(8, count)
        } else {
          kernel("q35DeltaPrep")
          e.qbind(b.work, 0)
          e.qbind(b.nodes, 1)
          e.qbind(weights[p + "conv"]!, 2)
          e.qbind(b.normalized, 3)
          e.qbind(weights[p + "ab"]!, 4)
          e.qbind(weights[p + "gate"]!, 5)
          e.qbind(b.factors, 6)
          e.qbind(b.params, 7)
          e.qargs(8, hidden)
          e.qlaunch(16, count)
          kernel("q35Delta")
          e.qbind(b.factors, 0)
          e.qbind(b.params, 1)
          e.qbind(b.nodes, 2)
          e.qbind(b.work, 3)
          e.qbind(weights[p + "gate"]!, 4)
          e.qbind(b.attention, 5)
          e.qlaunch(16, count)
        }
        gemm(p + "out", b.attention, b.factors)
        norm(p + "post")
        gemm(p + "ff", b.normalized, b.work)
        gemm(p + "down", b.work, b.factors)
        #if QWEN35_VERIFY
          record(i + 1)
        #endif
        if (i + 1) % layersPerSlice == 0 { try flush() }
      }
      norm("norm", final: true)
      firstToken = 0
      for (piece, table) in vocabulary.enumerated() {
        #if QWEN35_VERIFY
          if let logits {
            // Control for the fused reduction. Bound logits to a single shard.
            for start in stride(from: 0, to: table.spec.rows, by: 16384) {
              let width = min(16384, table.spec.rows - start)
              gemm("vocab", b.normalized, logits, start: start, chunk: width, piece: piece)
              kernel("q35Fold")
              e.qbind(logits, 0)
              e.qbind(b.work, 1)
              e.qbind(b.starts, 2)
              e.qbind(b.tokens, 3)
              e.qbind(b.logp, 4)
              e.qargs(5, width, firstToken + start)
              e.qlaunch(width / 32, rows)
            }
            firstToken += table.spec.rows
            continue
          }
        #endif
        let strideBytes = table.spec.bytes / table.spec.rows
        for rowStart in stride(from: 0, to: table.spec.rows, by: 32768) {
          let width = min(32768, table.spec.rows - rowStart)
          let slice = QwenWeight(
            buffer: table.buffer,
            offset: table.offset + rowStart * strideBytes,
            spec: QwenManifest.Tensor(offset: table.spec.offset + rowStart * strideBytes,
                                      bytes: width * strideBytes, rows: width,
                                      cols: table.spec.cols, bits: table.spec.bits))
          gemm("vocab", b.normalized, b.work, start: firstToken + rowStart, weight: slice)
          if rowStart + width < table.spec.rows || piece + 1 < vocabulary.count { try flush() }
        }
        firstToken += table.spec.rows
      }
      kernel("q35Finish")
      e.qbind(b.work, 0)
      e.qbind(b.starts, 1)
      e.qbind(b.logp, 2)
      e.qargs(3, fused ? 248320 / 16 : 248320 / 32)
      e.qlaunch(rows, threads: 256)
      e.endEncoding()
      cmd.commit()
      submitted.append(cmd)
      let gpuMs = try checkedCompletions(submitted)
      let values = b.logp.contents().assumingMemoryBound(to: Float.self)
      let terms = trie.paths.map { path in path.map { values[$0] } }
      let scores = terms.map { lp in lp.isEmpty ? -50.0 : lp.reduce(0.0) { $0 + Double($1) } }
      guard scores.allSatisfy(\.isFinite) else { throw Qwen35Error("Nonfinite Qwen score") }
      var layers = [Float]()
      #if QWEN35_VERIFY
        if let history {
          layers = Array(UnsafeBufferPointer(start: history.contents().assumingMemoryBound(to: Float.self),
                                             count: 25 * count * hidden))
        }
      #endif
      return Run(scores: scores, tokens: terms, nodes: count, rows: rows,
                 gpuMs: gpuMs, trace: layers)
    }
  }
}
