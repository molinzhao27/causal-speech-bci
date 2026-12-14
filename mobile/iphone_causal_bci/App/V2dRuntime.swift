import CoreML
import Foundation

/// A suspension is recoverable. Discard the unfinished GPU turn before retrying.
struct MetalBackgroundError: LocalizedError {
  var errorDescription: String? { "GPU access paused while the app was in the background." }
}

// Dedicated zero-filled pages can be shared with Metal without exposing
// adjoining malloc storage. Release them even if MLMultiArray creation fails.
private final class V2dPages {
  let address: UnsafeMutableRawPointer
  let length: Int

  init(bytes: Int) throws {
    let page = Int(getpagesize())
    length = ((bytes + page - 1) / page) * page
    guard let storage = mmap(nil, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0),
      storage != MAP_FAILED else { throw BenchError("Cannot map model input pages") }
    address = storage
  }

  deinit { munmap(address, length) }
}

// The model and Swift see the same row-major allocation.
final class V2dBuffer {
  let array: MLMultiArray
  let raw: UnsafeMutableRawPointer
  var halves: UnsafeMutablePointer<Float16> { raw.assumingMemoryBound(to: Float16.self) }
  var ints: UnsafeMutablePointer<Int32> { raw.assumingMemoryBound(to: Int32.self) }

  init(_ spec: V2dManifest.Tensor) throws {
    guard !spec.shape.isEmpty, spec.shape.allSatisfy({ $0 > 0 }),
      ["int32", "float16"].contains(spec.dtype)
    else { throw BenchError("Invalid function tensor") }
    var strides = Array(repeating: 1, count: spec.shape.count)
    var count = 1
    for axis in spec.shape.indices.reversed() {
      strides[axis] = count
      guard spec.shape[axis] <= 268_435_456 / count else { throw BenchError("Tensor too large") }
      count *= spec.shape[axis]
    }
    let type: MLMultiArrayDataType = spec.dtype == "int32" ? .int32 : .float16
    let size = count * (type == .int32 ? 4 : 2)
    let pages = try V2dPages(bytes: size)
    raw = pages.address
    array = try MLMultiArray(
      dataPointer: pages.address, shape: spec.shape.map(NSNumber.init),
      dataType: type, strides: strides.map(NSNumber.init),
      deallocator: { [pages] _ in withExtendedLifetime(pages) {} })
  }
}

private final class V2dFunction {
  let model: MLModel
  let inputs, outputs: [String: V2dBuffer]
  let provider: MLDictionaryFeatureProvider
  let options = MLPredictionOptions()
  init(url: URL, schema: V2dManifest.Function, units: MLComputeUnits, shared: [String: V2dBuffer])
    throws
  {
    let config = MLModelConfiguration()
    config.computeUnits = units
    config.functionName = schema.functionName
    do { model = try MLModel(contentsOf: url, configuration: config) } catch {
      throw BenchError(
        "Could not load " + schema.functionName + " from " + url.lastPathComponent + ". "
          + error.localizedDescription)
    }
    let desc = model.modelDescription
    guard Set(desc.inputDescriptionsByName.keys) == Set(schema.inputs.keys),
      Set(desc.stateDescriptionsByName.keys) == Set(schema.states.keys)
    else { throw BenchError("Compiled function differs from manifest: " + schema.functionName) }
    for (name, spec) in schema.states {
      guard let constraint = desc.stateDescriptionsByName[name]?.stateConstraint,
        constraint.bufferShape == spec.shape, constraint.dataType == .float16
      else { throw BenchError("Incompatible compiled state " + name) }
    }
    var storage = [String: V2dBuffer]()
    for (name, spec) in schema.inputs {
      let buffer = try shared[name] ?? V2dBuffer(spec)
      guard let feature = desc.inputDescriptionsByName[name],
        feature.isAllowedValue(MLFeatureValue(multiArray: buffer.array))
      else { throw BenchError("Incompatible compiled input " + name) }
      storage[name] = buffer
    }
    inputs = storage
    provider = try MLDictionaryFeatureProvider(
      dictionary: inputs.mapValues { MLFeatureValue(multiArray: $0.array) })
    // Offer storage even for unused hidden/probe outputs. Only consumed outputs need a fallback transfer.
    let used = [
      "chunk_cross_k", "chunk_cross_v", "pass2_cross_k", "pass2_cross_v", "ctc_blank_prob",
      "logits",
    ]
    let backings = try schema.outputs.mapValues(V2dBuffer.init)
    outputs = backings.filter { used.contains($0.key) }
    for (name, buffer) in backings {
      guard
        desc.outputDescriptionsByName[name]?.isAllowedValue(
          MLFeatureValue(multiArray: buffer.array)) == true
      else { throw BenchError("Incompatible compiled output " + name) }
    }
    options.outputBackings = backings.mapValues { $0.array }
  }

  func run(_ state: MLState? = nil) throws {
    try autoreleasepool {
      let result: MLFeatureProvider
      if let state {
        result = try model.prediction(from: provider, using: state, options: options)
      } else {
        result = try model.prediction(from: provider, options: options)
      }
      for (name, buffer) in outputs {
        guard let value = result.featureValue(for: name)?.multiArrayValue else {
          throw BenchError("Missing output " + name)
        }
        // Core ML can decline an output backing. transfer handles strided outputs as well.
        if value !== buffer.array { value.transfer(to: buffer.array) }
      }
    }
  }
}

struct V2dMasks {
  static let blocked: Float16 = -10000

  // The encoder writes a full 16-slot quantum, even for the terminal partial write.
  static func chunk(
    _ output: UnsafeMutablePointer<Float16>, offset: Int, valid: Int,
    length: Int, sink: Int, fifo: Bool
  ) -> Range<Int> {
    let next = fifo ? length - 16 : offset
    let first = fifo ? max(sink, next - (offset - sink)) : sink
    for q in 0..<16 {
      let row = output.advanced(by: q * length)
      row.update(repeating: blocked, count: length)
      row.update(repeating: 0, count: sink)
      row.advanced(by: first).update(repeating: 0, count: min(next + valid, next + q + 1) - first)
    }
    return first..<next + valid
  }

  static func cross(
    _ output: UnsafeMutablePointer<Float16>, length: Int, sink: Int, neural: Range<Int>
  ) {
    output.update(repeating: blocked, count: length)
    output.update(repeating: 0, count: sink)
    output.advanced(by: neural.lowerBound).update(repeating: 0, count: neural.count)
  }

  static func promptTokens(
    _ output: UnsafeMutablePointer<Int32>, width: Int, ids: [Int], fifo: Bool
  ) {
    let n = min(ids.count, width)
    output.update(repeating: 0, count: width)
    for i in 0..<n { output[(fifo ? width - n : 0) + i] = Int32(ids[i]) }
  }

  static func prefill(_ output: UnsafeMutablePointer<Float16>, width: Int, capacity: Int, n: Int) {
    output.update(repeating: blocked, count: width * capacity)
    for row in (width - n)..<width {
      output.advanced(by: row * capacity + capacity - n).update(
        repeating: 0, count: row - (width - n) + 1)
    }
  }

  static func step(_ output: UnsafeMutablePointer<Float16>, capacity: Int, position: Int) {
    output.update(repeating: blocked, count: capacity - position - 1)
    output.advanced(by: capacity - position - 1).update(repeating: 0, count: position + 1)
  }

  static func parents(_ output: UnsafeMutablePointer<Float16>, _ slots: SIMD3<Int32>) {
    output.update(repeating: 0, count: 9)
    for i in 0..<3 { output[3 * i + Int(slots[i])] = 1 }
  }
}

public enum V2dSamples: String, Codable { case fp16, fp32 }

// A view onto a single mapped, frame-major validation recording. Logical frames beyond its
// end are the benchmark's zero-valued flush. Compare sentinels before the FP16 cast.
public struct V2dRecording {
  let data: Data
  let frames, channels: Int
  let dtype: V2dSamples

  public init(_ data: Data, frames: Int, channels: Int, dtype: V2dSamples) throws {
    guard (1...512).contains(channels) else { throw BenchError("Invalid recording channel count") }
    let stride = channels * (dtype == .fp32 ? 4 : 2)
    guard frames > 0, stride > 0, data.count % stride == 0, data.count / stride == frames
    else { throw BenchError("Invalid validation recording byte count") }
    self.data = data
    self.frames = frames
    self.channels = channels
    self.dtype = dtype
  }

  func fill(from start: Int, count: Int, width: Int, bc: Bool, spikes: V2dBuffer, valid: V2dBuffer)
  {
    data.withUnsafeBytes { raw in
      func pack<T: BinaryFloatingPoint>(_ type: T.Type) {
        let source = raw.bindMemory(to: T.self)
        for t in 0..<width {
          let present = t < count && start + t < frames
          var sentinel = present
          for c in 0..<channels {
            let v: T = present ? source[(start + t) * channels + c] : 0
            spikes.halves[bc ? c * width + t : t * channels + c] = Float16(v)
            if v != -100 { sentinel = false }
          }
          valid.halves[t] = t < count && !sentinel ? 1 : 0
        }
      }
      if dtype == .fp32 { pack(Float.self) } else { pack(Float16.self) }
    }
  }
}

// Compiled packages outlive both the one-at-a-time plan reads and the runtime functions.
final class V2dCompiledBundle {
  let manifest: V2dManifest
  let directory: URL
  let paths: [String: URL]
  private let temporary: [URL]

  convenience init(directory: URL) throws {
    let manifest = try v2dJSON(V2dManifest.self, directory.appendingPathComponent("bundle_manifest.json"))
    try manifest.validate()
    try self.init(directory: directory, validatedManifest: manifest)
  }

  init(directory: URL, validatedManifest manifest: V2dManifest) throws {
    self.directory = directory
    self.manifest = manifest
    var paths = [String: URL]()
    var temp = [URL]()
    var ready = false
    defer { if !ready { for url in temp { try? FileManager.default.removeItem(at: url) } } }
    for package in Set(manifest.functions.values.map(\.package)) {
      let source = directory.appendingPathComponent(package)
      let built = source.deletingPathExtension().appendingPathExtension("mlmodelc")
      if FileManager.default.fileExists(atPath: built.path) {
        paths[package] = built
      } else {
        let path = try MLModel.compileModel(at: source)
        temp.append(path)
        paths[package] = path
      }
    }
    self.paths = paths
    temporary = temp
    ready = true
  }

  deinit { for url in temporary { try? FileManager.default.removeItem(at: url) } }

  fileprivate func load(_ name: String, units: MLComputeUnits, sharing: [String: V2dBuffer] = [:])
    throws -> V2dFunction
  {
    let spec = manifest.functions[name]!
    return try autoreleasepool {
      try V2dFunction(url: paths[spec.package]!, schema: spec, units: units, shared: sharing)
    }
  }
}

// Both the CLI and the app use this boundary. The legacy target can still
// build without a Metal toolchain. A schema-3 pack must never silently fall
// back to other weights or a different compute implementation.
final class V2dKernelMetrics {
  var prefill = [Double](), step1 = [Double](), step3 = [Double](), step8 = [Double]()
  var batched = [Double]()
  var enabled = false
  var gpuMs = [String: [Double]]()
  var steps = 0, submissions = 0

  func record(_ operation: String, gpu: Double) {
    if enabled && gpu.isFinite && gpu > 0 { gpuMs[operation, default: []].append(gpu) }
  }
}

protocol V2dKernelSession: AnyObject {
  var metrics: V2dKernelMetrics { get }
  var allocatedBytes: Int { get }
  var selfKVBytes: Int { get }
  var blank: UnsafePointer<Float16> { get }
  var nonblank: UnsafePointer<Float> { get }
  var stepsPerSubmission: Int { get set }
  func reset(sinks: [String: NumpyTensor], revisionOnly: Bool) throws
  func append(_ recording: V2dRecording, start: Int, count: Int) throws
  func ingest(_ keys: V2dBuffer, _ values: V2dBuffer, width: Int, count: Int, revision: Bool) throws
  func endRevision()
  func search(committed: [Int], beam: Int, final: Bool, maxTokens: Int) throws -> V2dHypothesis
  func scoreTail(committed: [Int], tail: ArraySlice<Int>) throws -> Double
}

extension CausalStreamingEngine {
  // Synchronous, single-owner session. Predictions and MLState access are serialized.
  public final class V2d {
    let manifest: V2dManifest
    let meta: V2dTokens
    let tokenizer: BPETokenizer
    private let bundle: V2dCompiledBundle
    private let units: MLComputeUnits
    private let prompt: V2dFunction?
    private(set) var kernels: V2dKernelSession?
    private let metalPositions: V2dBuffer?
    var kernelReady: Bool { daySelected && (!revisionOnly || inMetalRevision) }
    private var inMetalRevision = false
    private let dayInputs: [String: V2dBuffer]
    private var stream: (encoder: V2dFunction, ingest: V2dFunction?)?
    private var pass2: V2dFunction?
    private var decoderStep: (beam: Int, function: V2dFunction)?
    private let sinks: [String: NumpyTensor]
    private let affines: DayAffines
    private let encPositions, decPositions: [Float16]
    private let inverseFrequency, mode: [Float]
    private var encState, liveState, revisionState: MLState?
    private var daySelected = false, revisionOnly = false
    private var decodingState: MLState? {
      guard daySelected else { return nil }
      return revisionState ?? (revisionOnly ? nil : liveState)
    }
    private var offset = 4, partial = false, nextPosition: Int?
    private var neuralSlots = 4..<4
    private(set) var ctcBlankCount = 0
    public var ctcBlankProb: UnsafeBufferPointer<Float16> {
      if manifest.pureMetal, let kernels { return UnsafeBufferPointer(start: kernels.blank, count: ctcBlankCount) }
      return UnsafeBufferPointer(start: stream?.encoder.outputs["ctc_blank_prob"]?.halves, count: ctcBlankCount)
    }
    /// Borrowed until the next append or reset. Core ML exposes only FP16 blanks.
    public var ctcNonblankProb: UnsafeBufferPointer<Float>? {
      guard manifest.pureMetal, let kernels else { return nil }
      return UnsafeBufferPointer(start: kernels.nonblank, count: ctcBlankCount)
    }
    var encoderMs = [Double](), step1Ms = [Double](), step3Ms = [Double]()
    var ingestMs = [Double](), prefillMs = [Double]()
    let searchSpace: V2dSearchSpace

    public convenience init(
      bundleDirectory: URL, computeUnits: MLComputeUnits = .cpuAndNeuralEngine
    ) throws {
      guard let compute = Compute.allCases.first(where: { $0.units == computeUnits }) else {
        throw BenchError("Unknown Core ML compute units")
      }
      try self.init(bundle: V2dCompiledBundle(directory: bundleDirectory), compute: compute)
    }

    init(bundle: V2dCompiledBundle, compute: Compute, cleanup: Bool = true) throws {
      self.bundle = bundle
      units = compute.units
      let m = bundle.manifest, directory = bundle.directory
      manifest = m
      try m.metal?.verifySidecars(directory)
      meta = try v2dJSON(V2dTokens.self, directory.appendingPathComponent("tokenizer_meta.json"))
      guard meta.prefixTokens.count < m.cacheSize else { throw BenchError("No decoder token slots") }
      tokenizer = try meta.byteDecoder(vocabSize: m.vocabSize, cleanup: cleanup)
      searchSpace = V2dSearchSpace(meta: meta, vocabulary: m.vocabSize, cache: m.cacheSize)
      let archive = try readNPZ(
        Data(
          contentsOf: directory.appendingPathComponent("sink_states.npz"), options: .mappedIfSafe))
      for key in ["enc_k_cache", "enc_v_cache", "cross_k_cache", "cross_v_cache"] {
        let shape = [key.hasPrefix("enc_") ? m.nLayers : m.decoderLayers,
                     m.nHeads, m.prefixSinkBins, m.dModel / m.nHeads]
        guard archive[key]?.shape == shape, archive[key]?.dtype == "<f2" else {
          throw BenchError("Invalid sink " + key)
        }
      }
      sinks = archive.filter { $0.key.hasSuffix("_cache") }
      func table(_ name: String, minimum: Int) throws -> [Float] {
        guard let tensor = archive[name], tensor.dtype == "<f4", tensor.shape.count == 2,
          tensor.shape[0] >= minimum, tensor.shape[1] == m.dModel
        else { throw BenchError("Invalid position table " + name) }
        return tensor.bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
      }
      if m.fifo {
        let modes = try table("mode_embedding", minimum: 2)
        mode = Array(modes.prefix(m.dModel))
        let positions = try table("enc_embed_positions", minimum: m.maxSourcePositions)
        encPositions = positions.enumerated().map {
          Float16($0.element + modes[$0.offset % m.dModel])
        }
        decPositions = try table("dec_embed_positions", minimum: m.cacheSize).map(Float16.init)
      } else {
        mode = []
        encPositions = []
        decPositions = []
      }
      let half = m.dModel / 2
      let scale = Float(-log(10000.0) / Double(max(1, half - 1)))
      inverseFrequency = (0..<half).map { exp(Float($0) * scale) }
      affines = try DayAffines(
        days: m.dayAffines.dayIds, channels: m.inChannels,
        data: Data(
          contentsOf: directory.appendingPathComponent("day_affines.bin"), options: .mappedIfSafe))
      let c = m.inChannels
      dayInputs = try [
        "day_blocks": V2dBuffer(.init(shape: [c/128,128,128], dtype: "float16")),
        "day_bias": V2dBuffer(.init(shape: [1,c,1,1], dtype: "float16")),
      ]
      metalPositions = m.pureMetal ? try V2dBuffer(.init(shape: [16,m.dModel], dtype: "float16")) : nil
      if m.metal != nil {
        prompt = nil
        #if SIRLOIN_METAL
          kernels = try MetalSession(m, directory: directory, meta: meta, positions: decPositions,
                                      day: dayInputs, encoderPositions: metalPositions)
        #else
          throw BenchError("This pack requires the Metal build.")
        #endif
      } else {
        prompt = try bundle.load("prefill", units: units)
      }
    }

    private func loadStream() throws {
      guard stream == nil, !manifest.pureMetal else { return }
      let encoder = try bundle.load("causal_step", units: units, sharing: dayInputs)
      var bridge = encoder.outputs
      bridge["write_offset"] = encoder.inputs["write_offset"]
      let ingest = kernels == nil ? try bundle.load("ingest_cross_chunk", units: units, sharing: bridge) : nil
      stream = (encoder, ingest)
    }

    private func revisionFunction() throws -> V2dFunction {
      guard manifest.functions["pass2_bidir"] != nil else { throw BenchError("Pack lacks Pass 2") }
      if let pass2 { return pass2 }
      let fn = try bundle.load("pass2_bidir", units: units, sharing: dayInputs)
      pass2 = fn
      return fn
    }

    private func stepFunction(_ beam: Int) throws -> V2dFunction {
      guard let prompt else { throw BenchError("No Core ML decoder in this pack") }
      if let decoderStep, decoderStep.beam == beam { return decoderStep.function }
      decoderStep = nil
      let fn = try bundle.load(beam == 1 ? "decode_step_b1" : "decode_step_b3", units: units,
                               sharing: ["cross_mask": prompt.inputs["cross_mask"]!])
      decoderStep = (beam, fn)
      return fn
    }

    // Prepare once per measured phase so package loading is outside the inference timers.
    func prepareBenchmarkMode(_ mode: V2dMode) throws {
      revisionState = nil
      daySelected = false
      ctcBlankCount = 0
      if mode == .pass2 {
        encState = nil
        stream = nil
      } else {
        pass2 = nil
      }
      if kernels == nil { _ = try stepFunction(mode == .beam3 ? 3 : 1) }
      if mode == .pass2 { _ = try revisionFunction() } else { try loadStream() }
    }

    func reserveSamples(frames: Int, flush: Int, maxTokens: Int) {
      // Reserve outside inference. Include two forced tails and long-prefix extension.
      let arrivals = (frames + 15) / 16 + 1
      func reserve(_ samples: inout [Double], _ additional: Int) {
        let needed = samples.count + additional
        if needed > samples.capacity { samples.reserveCapacity(max(needed, samples.capacity * 2)) }
      }
      reserve(&encoderMs, arrivals + (flush + 15) / 16)
      reserve(&ingestMs, arrivals + (flush + 15) / 16)
      if let metrics = kernels?.metrics {
        metrics.enabled = true
        reserve(&metrics.prefill, arrivals)
        return
      }
      reserve(&prefillMs, arrivals * 3)
      let steps = arrivals * 3 * (maxTokens + meta.prefixTokens.count)
      reserve(&step1Ms, steps)
      reserve(&step3Ms, steps)
    }

    public func reset(day: Int, revisionOnly: Bool = false) throws {
      revisionState = nil
      daySelected = false
      self.revisionOnly = revisionOnly
      inMetalRevision = false
      if let kernels {
        try kernels.reset(sinks: sinks, revisionOnly: revisionOnly)
      } else if let prompt {
        liveState = try resetState(liveState, function: prompt, seedSinks: !revisionOnly)
      } else { throw BenchError("Missing decoder") }
      if revisionOnly {
        encState = nil
        stream = nil
      } else {
        pass2 = nil
        try loadStream()
        if let stream { encState = try resetState(encState, function: stream.encoder, seedSinks: true) }
      }
      daySelected = true
      offset = manifest.prefixSinkBins
      partial = false
      nextPosition = nil
      neuralSlots = offset..<offset
      ctcBlankCount = 0
      bindRecordingDay(day)
      crossMask()
    }

    // Only a calibration from this model's immutable table. The Studio
    // owner calls between synchronous arrivals, with no GPU work in flight.
    // An external affine override still requires a fresh reset.
    func bindRecordingDay(_ day: Int) {
      affines.fill(
        day: day, blocks: dayInputs["day_blocks"]!.halves,
        bias: dayInputs["day_bias"]!.halves)
    }

    private func resetState(_ existing: MLState?, function: V2dFunction, seedSinks: Bool = false)
      throws -> MLState
    {
      // Core ML creates zeroed state. On reuse, clear halos and every KV slot, then seed
      // the live sinks through the same mutable view before releasing that state's buffer.
      let state = existing ?? function.model.makeState()
      for key in function.model.modelDescription.stateDescriptionsByName.keys {
        let sink = seedSinks ? sinks[key] : nil
        guard existing != nil || sink != nil else { continue }
        try autoreleasepool {
          try state.withMultiArray(for: key) { array in
            try array.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, strides in
              guard let start = buffer.baseAddress else { throw BenchError("Empty state " + key) }
              if existing != nil { memset(start, 0, buffer.count * MemoryLayout<Float16>.stride) }
              if let sink {
                try sink.bytes.withUnsafeBytes { source in
                  try copyPrefix(to: start, strides: strides, from: source.bindMemory(to: Float16.self).baseAddress!,
                                 width: manifest.prefixSinkBins, count: manifest.prefixSinkBins)
                }
              }
            }
          }
        }
      }
      return state
    }

    // Per-recording calibration. reset(day:) always restores the next recording's own affine.
    public func setDayAffineOverride(blocks: [Float16], bias: [Float16]) throws {
      guard blocks.count == manifest.inChannels * 128, bias.count == manifest.inChannels,
        blocks.allSatisfy(\.isFinite), bias.allSatisfy(\.isFinite),
        daySelected, offset == manifest.prefixSinkBins, revisionState == nil, !inMetalRevision
      else {
        throw BenchError("Day affine must have native geometry and be set before the first chunk")
      }

      blocks.withUnsafeBufferPointer {
        dayInputs["day_blocks"]!.halves.update(from: $0.baseAddress!, count: $0.count)
      }
      bias.withUnsafeBufferPointer {
        dayInputs["day_bias"]!.halves.update(from: $0.baseAddress!, count: $0.count)
      }
    }

    private func copyPrefix(to target: UnsafeMutablePointer<Float16>, strides: [Int],
                            from source: UnsafePointer<Float16>, width: Int, count: Int) throws {
      let m = manifest
      let d = m.dModel / m.nHeads
      guard strides.count == 4 else { throw BenchError("Invalid cache strides") }
      for layer in 0..<m.nLayers {
        for head in 0..<m.nHeads {
          let src = source.advanced(by: (layer * m.nHeads + head) * width * d)
          let dst = target.advanced(by: layer * strides[0] + head * strides[1])
          if strides[3] == 1 && strides[2] == d {
            dst.update(from: src, count: count * d)
          } else {
            for t in 0..<count {
              for j in 0..<d { dst[t * strides[2] + j * strides[3]] = src[t * d + j] }
            }
          }
        }
      }
    }

    private func crossMask() {
      guard let prompt else { return }
      V2dMasks.cross(
        prompt.inputs["cross_mask"]!.halves, length: manifest.maxSourcePositions,
        sink: manifest.prefixSinkBins, neural: neuralSlots)
    }

    private func positions(_ buf: V2dBuffer, width: Int, start: Int, n: Int, encoder: Bool) {
      let d = manifest.dModel
      let first = width - n
      if first > 0 { buf.halves.update(repeating: 0, count: width * d) }
      let rows = encoder ? encPositions : decPositions
      if !manifest.bc && start + n <= rows.count / d {
        rows.withUnsafeBufferPointer { values in
          buf.halves.advanced(by: first*d).update(from: values.baseAddress!.advanced(by: start*d), count: n*d)
        }
        return
      }
      for t in 0..<n {
        let pos = start + t
        for j in 0..<d {
          let value: Float16
          if pos < rows.count / d {
            value = rows[pos * d + j]
          } else {
            let angle = Float(pos) * inverseFrequency[j % (d / 2)]
            value = Float16((j < d / 2 ? sin(angle) : cos(angle)) + mode[j])
          }
          buf.halves[manifest.bc ? j * width + first + t : (first + t) * d + j] = value
        }
      }
    }

    public func append(_ recording: V2dRecording, start: Int, count: Int) throws {
      let m = manifest
      guard daySelected, !revisionOnly, !partial, (1...16).contains(count), offset <= Int(UInt32.max)-16,
        recording.channels == m.inChannels,
        (0...(Int.max - 16)).contains(start), m.fifo || offset + count <= m.maxSourcePositions
      else { throw BenchError("Invalid streaming append") }
      revisionState = nil
      pass2 = nil
      if inMetalRevision { endRevision() }
      let t = clockMs()
      if let kernels, let metalPositions {
        positions(metalPositions, width: 16, start: offset, n: 16, encoder: true)
        do {
          try kernels.append(recording, start: start, count: count)
        } catch {
          daySelected = false
          ctcBlankCount = 0
          throw error
        }
        if count == 16 && kernels.metrics.enabled { encoderMs.append(clockMs() - t) }
        offset += count
        partial = count < 16
        ctcBlankCount = count
        return
      }
      guard let stream, let encState else { throw BenchError("Missing streaming state") }
      let encoder = stream.encoder
      let inputs = encoder.inputs
      recording.fill(
        from: start, count: count, width: 16, bc: m.bc, spikes: inputs["chunk_spikes"]!,
        valid: inputs["valid_mask"]!)
      neuralSlots = V2dMasks.chunk(
        inputs["attn_mask"]!.halves, offset: offset, valid: count, length: m.maxSourcePositions,
        sink: m.prefixSinkBins, fifo: m.fifo)
      if m.fifo {
        positions(inputs["chunk_pos_embed"]!, width: 16, start: offset, n: 16, encoder: true)
      } else {
        inputs["write_offset"]!.ints[0] = Int32(offset)
      }
      do {
        try encoder.run(encState)
        if count == 16 && (kernels?.metrics.enabled ?? true) { encoderMs.append(clockMs() - t) }
        let ingestStart = clockMs()
        if let kernels {
          try kernels.ingest(encoder.outputs["chunk_cross_k"]!, encoder.outputs["chunk_cross_v"]!,
                             width: 16, count: count, revision: false)
        } else if let ingest = stream.ingest, let liveState {
          try ingest.run(liveState)
        } else { throw BenchError("Missing cross-attention state") }
        if kernels?.metrics.enabled ?? true { ingestMs.append(clockMs() - ingestStart) }
      } catch {
        // A failed ingest can leave the encoder one quantum ahead. Require a fresh reset.
        self.encState = nil
        self.liveState = nil
        daySelected = false
        ctcBlankCount = 0
        nextPosition = nil
        throw error
      }
      offset += count
      partial = count < 16
      nextPosition = nil
      ctcBlankCount = count
      crossMask()
    }

    public func beginRevision(_ recording: V2dRecording) throws {
      let m = manifest
      let count = recording.frames
      guard daySelected, recording.channels == m.inChannels, count <= min(1500, m.pass2MaxBins)
      else { throw BenchError("Ineligible Pass-2 window") }
      let pass2 = try revisionFunction()
      let inputs = pass2.inputs
      recording.fill(
        from: 0, count: count, width: m.pass2MaxBins, bc: m.bc, spikes: inputs["spikes"]!,
        valid: inputs["valid_mask"]!)
      let length = count + m.prefixSinkBins
      let width = m.pass2MaxBins + m.prefixSinkBins
      V2dMasks.cross(inputs["attn_mask"]!.halves, length: width, sink: 4, neural: 4..<length)
      try pass2.run()
      if let kernels {
        try kernels.ingest(pass2.outputs["pass2_cross_k"]!, pass2.outputs["pass2_cross_v"]!,
                           width: width, count: length, revision: true)
        inMetalRevision = true
        return
      }
      guard let prompt else { throw BenchError("Missing revision decoder") }
      // A standalone revision borrows the reusable decoder cache. An interactive revision
      // needs its own cache so endRevision() can resume the live recording.
      let state: MLState
      if revisionOnly, let liveState {
        state = liveState
      } else {
        state = try resetState(revisionState, function: prompt)
      }
      for axis in ["k", "v"] {
        let source = pass2.outputs["pass2_cross_" + axis]!.halves
        try autoreleasepool {
          try state.withMultiArray(for: "cross_" + axis + "_cache") { array in
            try array.withUnsafeMutableBufferPointer(ofType: Float16.self) { buffer, strides in
              guard let start = buffer.baseAddress else { throw BenchError("Empty revision cache") }
              try copyPrefix(to: start, strides: strides, from: source, width: width, count: length)
            }
          }
        }
      }
      revisionState = state
      nextPosition = nil
      V2dMasks.cross(
        prompt.inputs["cross_mask"]!.halves, length: m.maxSourcePositions, sink: 4,
        neural: 4..<length)
    }

    public func endRevision() {
      if inMetalRevision { kernels?.endRevision() }
      inMetalRevision = false
      revisionState = nil
      if !revisionOnly { pass2 = nil }
      nextPosition = nil
      crossMask()
    }

    public func decode(committed: [Int] = [], beam: Int = 1, final: Bool, maxTokens: Int = 48)
      throws -> V2dHypothesis
    {
      try search(committed: committed, beam: beam, final: final, maxTokens: maxTokens)
    }

    func prefill(_ ids: [Int], beam: Int) throws -> UnsafePointer<Float16> {
      let m = manifest
      guard let prompt, let state = decodingState, (1...m.cacheSize).contains(ids.count),
        ids.allSatisfy({ (0..<m.vocabSize).contains($0) })
      else { throw BenchError("Invalid decoder prefix") }
      let started = clockMs()
      let n = min(ids.count, m.prefillLen)
      let inputs = prompt.inputs
      let tokens = inputs["tokens"]!.ints
      V2dMasks.promptTokens(tokens, width: m.prefillLen, ids: ids, fifo: m.fifo)
      if m.fifo {
        positions(inputs["prefill_pos_embed"]!, width: m.prefillLen, start: 0, n: n, encoder: false)
        V2dMasks.prefill(
          inputs["self_mask"]!.halves, width: m.prefillLen, capacity: m.cacheSize, n: n)
      } else {
        inputs["prompt_len"]!.ints[0] = Int32(n)
      }
      nextPosition = nil
      try prompt.run(state)
      prefillMs.append(clockMs() - started)
      nextPosition = n
      var logits = UnsafePointer(prompt.outputs["logits"]!.halves)
      for id in ids.dropFirst(n) {
        logits = try step(SIMD3(repeating: Int32(id)), parents: .zero, beam: beam)
      }
      return logits
    }

    func step(_ tokens: SIMD3<Int32>, parents: SIMD3<Int32> = .zero, beam: Int) throws
      -> UnsafePointer<Float16>
    {
      let m = manifest
      guard let state = decodingState, let pos = nextPosition, pos < m.cacheSize,
        beam == 1 || beam == 3
      else { throw BenchError("Decoder step exceeds context or lacks prefill") }
      let fn = try stepFunction(beam)
      let inputs = fn.inputs
      let t = clockMs()
      for i in 0..<beam {
        guard tokens[i] >= 0, tokens[i] < m.vocabSize, (0..<3).contains(parents[i]) else {
          throw BenchError("Invalid beam token or parent")
        }
        inputs["tokens"]!.ints[i] = tokens[i]
      }
      if m.fifo {
        positions(inputs["pos_embed"]!, width: 1, start: pos, n: 1, encoder: false)
        V2dMasks.step(inputs["self_mask"]!.halves, capacity: m.cacheSize, position: pos)
        if beam == 3 { V2dMasks.parents(inputs["parent_matrix"]!.halves, parents) }
      } else {
        inputs["position"]!.ints[0] = Int32(pos)
        if beam == 3 { for i in 0..<3 { inputs["parent_indices"]!.ints[i] = parents[i] } }
      }
      nextPosition = nil
      try fn.run(state)
      nextPosition = pos + 1
      if beam == 1 { step1Ms.append(clockMs() - t) } else { step3Ms.append(clockMs() - t) }
      return UnsafePointer(fn.outputs["logits"]!.halves)
    }
  }
}
