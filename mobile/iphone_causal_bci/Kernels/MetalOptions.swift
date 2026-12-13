import CryptoKit
import Foundation

extension V2dManifest {
  var validRevisionLimit: Bool {
    if !pureMetal { return (16...neuralCapacity).contains(pass2MaxBins) && pass2MaxBins % 16 == 0 }
    return pass2MaxBins == 0 || (metal?.version == 2 && pass2MaxBins == neuralCapacity)
  }
  var revisionLimit: Int { pureMetal ? pass2MaxBins : min(1500, pass2MaxBins) }
}

public enum MetalKVMode: String, Sendable {
  case fp16
  case q8 = "q8_0"
  case q11 = "q11_0"
  case crossBlocks = "q8_cross_blocks"
  case decoder = "q8_decoder"
  case source = "q8_source"
  case cross = "q8_cross"
  var blocksPerHead: Int { self == .crossBlocks ? 2 : 1 }
  var packsEncoder: Bool { self == .q8 || self == .q11 || self == .source }
  var packsCross: Bool { self != .fp16 }
  var packsSelf: Bool { self == .q8 || self == .q11 || self == .decoder }
}

extension MetalSpec {
  private static let precisions = ["fp16": 16, "w8": 8, "w6": 6, "w4": 4]

  var validPrecisionProfile: Bool {
    if version == 1 {
      return Self.precisions[quantMode] != nil && quantOverrides == nil && kvCache == nil
    }
    guard version == 2, let kvCache, MetalKVMode(rawValue: kvCache) != nil,
      Self.precisions[quantMode] != nil || quantMode == "mixed_w4_w6", let quantOverrides
    else { return false }
    return quantOverrides.allSatisfy { name, bits in
      name != "ctc" && tensors[name]?.raw == false && Self.precisions.values.contains(bits)
    }
  }

  func expectedBits(_ name: String, protected: Bool) -> Int {
    if protected { return 16 }
    if let override = quantOverrides?[name] { return override }
    if quantMode == "mixed_w4_w6" {
      return name.hasSuffix(".fc1") || name.hasSuffix(".fc2") ? 4 : 6
    }
    return Self.precisions[quantMode] ?? -1
  }
}

// Wake only on an arrived frame. A wake stays latched until the next reset.
// CTC is a separate policy, never evidence that an AR decoder must emit WAIT.
struct MetalGate {
  let threshold: Float?
  let minFrames: Int
  private(set) var active = false
  private var history: UInt32 = 0

  init(threshold: Float?, minFrames: Int = 2) {
    self.threshold = threshold
    self.minFrames = minFrames
  }
  mutating func reset() { active = threshold == nil; history = 0 }
  mutating func observe(_ blanks: UnsafeBufferPointer<Float16>) throws {
    guard !active, let threshold else { return }
    for value in blanks {
      guard value.isFinite, (0...1).contains(value) else { throw BenchError("Invalid CTC probability") }
      history = (history << 1) | (1 - Float(value) >= threshold ? 1 : 0)
    }
    active = history.nonzeroBitCount >= minFrames
  }
  func skip(committed: [Int], final: Bool, revision: Bool) -> Bool {
    threshold != nil && !active && !revision && !final && committed.isEmpty
  }
}

/// Per-session controls for CausalStreamingEngine.V2d. Passing a configuration
/// selects these values independently of the benchmark's launch arguments.
public struct SirloinMetalConfiguration: Sendable {
  public enum Wake: Sendable {
    case always
    case gated(threshold: Float = 0.35, minFrames: Int = 2)
    case shadow(threshold: Float = 0.35, minFrames: Int = 2)
  }

  public var cache: MetalKVMode?
  public var gpuSearch, beamDraft, reuseFrontend, revisionDraft: Bool
  public var stepsPerSubmission: Int
  public var wake: Wake

  /// A nil cache uses the pack default. With GPU search, 1 means the whole
  /// search when eligible. Values 2 through 16 bound each submission.
  public init(cache: MetalKVMode? = nil, gpuSearch: Bool = true, beamDraft: Bool = false,
              stepsPerSubmission: Int = 1, wake: Wake = .always,
              reuseFrontend: Bool = false, revisionDraft: Bool = false) {
    self.cache = cache
    self.gpuSearch = gpuSearch
    self.beamDraft = beamDraft
    self.stepsPerSubmission = stepsPerSubmission
    self.wake = wake
    self.reuseFrontend = reuseFrontend
    self.revisionDraft = revisionDraft
  }
}

struct MetalOptions {
  let kv: MetalKVMode
  let revisionBeam: Int
  let revisionDraft, reuseFrontend: Bool
  let gate: Float?
  let minFrames: Int
  let gpuSearch, ctcGated, beamDraft: Bool

  init(_ m: V2dManifest, arguments: [String] = ProcessInfo.processInfo.arguments) throws {
    func option(_ key: String) throws -> String? {
      guard let i = arguments.firstIndex(of: key) else { return nil }
      guard i + 1 < arguments.count, arguments.lastIndex(of: key) == i else {
        throw BenchError("Invalid Metal option " + key)
      }
      return arguments[i + 1]
    }
    let requested = try option("--revision-beam")
    guard requested == nil || requested == "1" || requested == "3"
    else { throw BenchError("A native revision requires beam 1 or 3") }
    var cache: MetalKVMode?
    if let name = try option("--kv-cache") {
      guard let mode = MetalKVMode(rawValue: name) else { throw BenchError("Unknown KV cache format") }
      cache = mode
    }
    let threshold = try option("--ctc-threshold")
    let required = try option("--ctc-min-frames")
    let gated = arguments.contains("--ctc-gated")
    let shadow = arguments.contains("--ctc-shadow")
    guard !gated || !shadow else { throw BenchError("Choose either gated or shadow CTC") }
    var wake = SirloinMetalConfiguration.Wake.always
    if gated || shadow {
      guard let minimum = Int(required ?? "2"), let value = Float(threshold ?? "0.35") else {
        throw BenchError("Invalid CTC wake settings")
      }
      wake = gated ? .gated(threshold: value, minFrames: minimum) : .shadow(threshold: value, minFrames: minimum)
    } else if threshold != nil || required != nil {
      throw BenchError("CTC settings require --ctc-gated or --ctc-shadow")
    }
    let config = SirloinMetalConfiguration(
      cache: cache, gpuSearch: arguments.contains("--gpu-search"), beamDraft: arguments.contains("--beam-draft"),
      wake: wake, reuseFrontend: arguments.contains("--revision-reuse"),
      revisionDraft: arguments.contains("--revision-draft"))
    try self.init(m, configuration: config, revisionBeam: requested.map { $0 == "3" ? 3 : 1 })
  }

  init(_ m: V2dManifest, configuration config: SirloinMetalConfiguration, revisionBeam requested: Int? = nil) throws {
    guard m.metal != nil, let mode = config.cache ?? MetalKVMode(rawValue: m.metal?.kvCache ?? "fp16")
    else { throw BenchError("Expected a Metal pack with a supported KV format") }
    guard (mode != .q11 && mode.blocksPerHead == 1) || m.nHeads * 64 == m.dModel else {
      throw BenchError("Q11 and grouped cross KV require 64-wide attention heads")
    }
    kv = mode
    gpuSearch = config.gpuSearch
    guard (1...(gpuSearch ? 16 : 8)).contains(config.stepsPerSubmission) else {
      throw BenchError("Invalid Metal steps per submission")
    }
    let dual = m.pureMetal && m.revisionLimit > 0
    guard requested == nil || (dual && (requested == 1 || requested == 3))
    else { throw BenchError("A native revision requires beam 1 or 3") }
    revisionBeam = requested ?? 1
    reuseFrontend = config.reuseFrontend
    guard !reuseFrontend || dual else { throw BenchError("Frontend reuse requires a dual-mode Metal pack") }
    revisionDraft = config.revisionDraft
    guard !revisionDraft || (gpuSearch && dual && m.dModel % 32 == 0 && revisionBeam == 1)
    else { throw BenchError("Draft verification requires aligned native greedy revision and GPU search") }
    beamDraft = config.beamDraft
    guard !beamDraft || (gpuSearch && m.pureMetal) else {
      throw BenchError("A live draft requires native Metal and GPU search")
    }
    switch config.wake {
    case .always:
      gate = nil
      minFrames = 2
      ctcGated = false
    case .gated(let value, let minimum), .shadow(let value, let minimum):
      guard m.pureMetal, value > 0, value <= 1, (1...32).contains(minimum) else {
        throw BenchError("Expected a causal Metal encoder, wake probability in (0, 1] and 1 to 32 CTC frames")
      }
      gate = value
      minFrames = minimum
      if case .gated = config.wake { ctcGated = true } else { ctcGated = false }
    }
  }
}

struct MetalMeasurements: Encodable {
  let kvCache: String
  let fp32Preprocess, requestedGpuSearch, requestedBeamDraft: Bool
  let sourcePageBins: Int
  let indirectProgramBuilds, indirectProgramResizes, indirectCommandsEncoded: Int
  let projectedVocabRows: Int
  let encoderKvBytes, crossKvBytes, sourceCapacity, selfCapacity, scratchBytes: Int
  let ctcThreshold: Float?
  let ctcMinFrames: Int?
  let ctcGated: Bool
  let wakeMaskSha256: String?
  let gateAudit: MetalGateAudit.Summary?
  let gatedArrivals: Int
  let indirectSearches, indirectSteps: Int
  let active, silent: MetalArrivalStats.Summary?
  let revisionBeam: Int?
  let reuseFrontend, directRevisionKv: Bool
  let peakEntryBytes: Int
  let trimmedSourceBytes, trimmedTurns: Int
  let revisionEncoderMs: Percentiles
  let work: MetalWork?
}

// Task accounting samples stay outside the full-chunk timer. Preserve total
// CPU energy in the existing report and keep unavailable counters nullable.
struct MetalArrivalStats {
  struct Summary: Encodable {
    let fullChunkMs: Percentiles
    let joinedArrivals: Int
    // An arrival with one encoder/search command has no independent
    // decoder timer. Omit the statistic for a mixed group.
    let decoderMs: Percentiles?
    let totalDecoderMs, maxDecoderMs: Double?
    let cpuMjPerChunk: Double?
  }
  private var elapsed = [Double](), decoder = [Double]()
  private var energy: Double? = 0
  mutating func add(_ ms: Double, decoderMs: Double?, start: UInt64?, end: UInt64?) {
    elapsed.append(ms)
    if let decoderMs { decoder.append(decoderMs) }
    guard let start, let end, end > start, let previous = energy else { energy = nil; return }
    energy = previous + Double(end - start) / 1_000_000
  }
  var summary: Summary? {
    guard !elapsed.isEmpty else { return nil }
    let joined = elapsed.count - decoder.count
    return Summary(fullChunkMs: Percentiles(elapsed), joinedArrivals: joined,
                   decoderMs: joined == 0 ? Percentiles(decoder) : nil,
                   totalDecoderMs: joined == 0 ? decoder.reduce(0, +) : nil,
                   maxDecoderMs: joined == 0 ? decoder.max() : nil,
                   cpuMjPerChunk: energy.map { $0 / Double(elapsed.count) })
  }
}

// Hash complete, ordered full-arrival outputs without retaining text or
// neural data. Use length-prefixed 64-bit little-endian words so a token
// moved between two successive arrivals always changes the digest.
struct MetalGateAudit {
  struct Summary: Encodable {
    let count, closedNonemptyHypotheses, closedNonemptyDisplays, closedNonemptyCommits: Int
    let hypothesisSha256, displaySha256, committedSha256: String
    let arrivalDigests: Data?
  }
  // Four SHA-256 digests per full arrival. Keep individual results local
  // to diagnostic traces. Ordinary timing reports store only the full hashes.
  #if os(macOS)
    private var arrivalDigests: Data? = ProcessInfo.processInfo.arguments.contains("--trace-work") ? Data() : nil
  #else
    private let arrivalDigests: Data? = nil
  #endif
  private var hypothesis = SHA256(), display = SHA256(), committed = SHA256()
  private var count = 0, offered = 0, shown = 0, fixed = 0

  private static func add(_ hash: inout SHA256, _ tokens: [Int], _ scores: [Double] = []) {
    let n = 1 + tokens.count + scores.count
    withUnsafeTemporaryAllocation(of: UInt64.self, capacity: n) { buffer in
      buffer[0] = UInt64(tokens.count).littleEndian
      for i in tokens.indices { buffer[1+i] = UInt64(tokens[i]).littleEndian }
      for i in scores.indices { buffer[1+tokens.count+i] = scores[i].bitPattern.littleEndian }
      hash.update(bufferPointer: UnsafeRawBufferPointer(buffer))
    }
  }
  mutating func record(_ result: V2dHypothesis, _ state: V2dDisplay, closed: Bool) {
    count += 1
    if closed {
      if !result.ids.isEmpty { offered += 1 }
      if !state.display.isEmpty { shown += 1 }
      if !state.committed.isEmpty { fixed += 1 }
    }
    Self.add(&hypothesis, result.ids, result.logProbs)
    Self.add(&display, state.display)
    Self.add(&committed, state.committed)
    #if os(macOS)
      if arrivalDigests != nil {
        func digest(_ ids: [Int], _ scores: [Double] = []) -> SHA256.Digest {
          var hash = SHA256()
          Self.add(&hash, ids, scores)
          return hash.finalize()
        }
        arrivalDigests?.append(contentsOf: digest(result.ids))
        arrivalDigests?.append(contentsOf: digest(result.ids, result.logProbs))
        arrivalDigests?.append(contentsOf: digest(state.display))
        arrivalDigests?.append(contentsOf: digest(state.committed))
      }
    #endif
  }
  var summary: Summary? {
    guard count > 0 else { return nil }
    func digest(_ hash: SHA256) -> String {
      hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
    return Summary(count: count, closedNonemptyHypotheses: offered, closedNonemptyDisplays: shown,
                   closedNonemptyCommits: fixed, hypothesisSha256: digest(hypothesis),
                   displaySha256: digest(display), committedSha256: digest(committed),
                   arrivalDigests: arrivalDigests)
  }
}

final class MetalTelemetry {
  var audit = MetalGateAudit()
  let enabled: Bool
  private var start: UInt64?
  var silentArrival = false, joinedArrival = false
  private var decisions = Data()
  var wakeDigest: String? {
    guard !decisions.isEmpty else { return nil }
    return SHA256.hash(data: decisions).map { String(format: "%02x", $0) }.joined()
  }
  var decoderMs = 0.0, skippedTotal = 0
  var active = MetalArrivalStats(), silent = MetalArrivalStats()
  var revisions = [Double]()

  init(enabled: Bool) { self.enabled = enabled }
  func startArrival() {
    guard enabled else { return }
    silentArrival = false
    joinedArrival = false
    decoderMs = 0
    start = V2dTaskWork.cpuEnergyNj()
  }
  func endArrival(ms: Double, full: Bool) {
    guard enabled, full else { return }
    let end = V2dTaskWork.cpuEnergyNj()
    decisions.append(silentArrival ? 0 : 1)
    let separate = joinedArrival ? nil : decoderMs
    if silentArrival {
      silent.add(ms, decoderMs: separate, start: start, end: end)
    } else {
      active.add(ms, decoderMs: separate, start: start, end: end)
    }
  }
}

// Pure v2 packs can carry a ready-to-read byte-level vocabulary, checked
// against the original tokenizer sidecar. Avoid building a 50k-key Swift
// dictionary, then inverting it, each time an iPhone session is created.
struct MetalLexicon: Decodable {
  let prefixTokens: [Int]
  let eosId, waitId: Int
  let suppressTokens, beginSuppressTokens: [Int]
  let tokenizerSha256: String

  static func load(_ table: NumpyTensor, _ m: V2dManifest, cleanup: Bool) throws
    -> (BPETokenizer, V2dTokens)
  {
    let data = table.bytes
    guard m.pureMetal, m.metal?.version == 2, table.dtype == "|u1", table.shape == [data.count],
      let end = data.firstIndex(of: 0)
    else { throw BenchError("Invalid Metal byte decoder") }
    let reader = JSONDecoder()
    reader.keyDecodingStrategy = .convertFromSnakeCase
    let h = try reader.decode(Self.self, from: data[..<end])
    guard h.tokenizerSha256 == m.metal?.sidecarSha256["tokenizer_meta.json"],
      h.eosId > 0, h.eosId < h.waitId, h.waitId < m.vocabSize,
      !h.prefixTokens.isEmpty, h.prefixTokens.count < m.cacheSize,
      h.prefixTokens.allSatisfy({ (0..<m.vocabSize).contains($0) })
    else { throw BenchError("Invalid or stale Metal byte decoder") }
    var pieces = Array(repeating: Data(), count: m.vocabSize)
    var i = end + 1
    for id in 0..<h.eosId {
      guard i + 2 <= data.endIndex else { throw BenchError("Incomplete Metal vocabulary") }
      let size = Int(data[i]) | Int(data[i + 1]) << 8
      i += 2
      guard size > 0, size <= data.endIndex - i else { throw BenchError("Invalid Metal vocabulary piece") }
      pieces[id] = data.subdata(in: i..<(i + size))
      i += size
    }
    guard i == data.endIndex else { throw BenchError("Unexpected trailing Metal vocabulary bytes") }
    let meta = V2dTokens(prefixTokens: h.prefixTokens, eosId: h.eosId, waitId: h.waitId,
                         suppressTokens: h.suppressTokens, beginSuppressTokens: h.beginSuppressTokens,
                         tokenizer: .init(model: .init(vocab: [:]), decoder: .init(type: "ByteLevel")))
    return (BPETokenizer(bytes: pieces, cleanup: cleanup), meta)
  }
}
