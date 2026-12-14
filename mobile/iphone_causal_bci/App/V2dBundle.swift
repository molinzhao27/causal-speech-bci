import CryptoKit
import Foundation

func v2dJSON<T: Decodable>(_ type: T.Type, _ url: URL) throws -> T {
  let decoder = JSONDecoder()
  decoder.keyDecodingStrategy = .convertFromSnakeCase
  return try decoder.decode(type, from: Data(contentsOf: url))
}

struct V2dManifest: Decodable {
  struct Tensor: Decodable, Equatable {
    let shape: [Int]
    let dtype: String
  }
  struct Function: Decodable {
    let package, functionName: String
    let inputs, outputs, states: [String: Tensor]

    // Tensor names are literal ABI keys. JSONDecoder preserves dictionary keys.
  }
  struct Affines: Decodable {
    let dayIds: [Int]
    let dtype: String
    var channelOrder: [Int]? = nil
  }
  let schemaVersion, dModel, nLayers, nHeads, inChannels, chunkBins, prefixSinkBins: Int
  let maxSourcePositions, neuralCapacity, pass2MaxBins, prefillLen, cacheSize, vocabSize: Int
  let split, archVariant, quant, attnImpl, checkpointSha256, valIndexSha256: String
  let isArchitectureStub: Bool
  let functions: [String: Function]
  let dayAffines: Affines
  var metal: MetalSpec? = nil
  var lookaheadBins: Int? = nil
  var fifo: Bool { schemaVersion >= 2 }
  var pureMetal: Bool { archVariant == "metal" }
  var decoderLayers: Int { metal?.nDecLayers ?? nLayers }
  var bc: Bool { archVariant == "ane_bc1s" }

  func validate() throws {
    guard !(bc && attnImpl == "sdpa") else {
      throw BenchError("ane_bc1s with sdpa fails hardware causality validation. Use matmul4d.")
    }
    guard split == "val", (lookaheadBins ?? 0) == 0, [1, 2, 3].contains(schemaVersion),
      (schemaVersion == 3) == (metal != nil),
      bc || archVariant == "stateful_rank3" || (schemaVersion == 3 && pureMetal),
      dModel > 0, dModel <= 2048, nHeads > 0, dModel % nHeads == 0, dModel % 2 == 0,
      nLayers > 0, nLayers <= 32, [128, 256, 512].contains(inChannels),
      chunkBins == 16, (pureMetal ? (1...16).contains(prefixSinkBins) : prefixSinkBins == 4),
      (prefixSinkBins + 16...32768).contains(maxSourcePositions),
      neuralCapacity == maxSourcePositions - prefixSinkBins,
      (pureMetal ? pass2MaxBins == 0 : (16...neuralCapacity).contains(pass2MaxBins)),
      pass2MaxBins % 16 == 0,
      (1...2048).contains(cacheSize), (1...cacheSize).contains(prefillLen),
      (4...131072).contains(vocabSize), dayAffines.dtype == "<f2",
      Set(dayAffines.dayIds).count == dayAffines.dayIds.count
    else { throw BenchError("Invalid geometry or unsupported stateful validation export") }

    if let metal {
      try metal.validate(self)
      if pureMetal {
        guard functions.isEmpty, attnImpl == "flash" else { throw BenchError("Unexpected Metal ABI") }
        return
      }
      guard bc, attnImpl == "matmul4d", nLayers == decoderLayers else {
        throw BenchError("Incompatible hybrid encoder")
      }
    }
    let encoder = "CausalV2dEncoder.mlpackage"
    let decoder = "WhisperV2dDecoder.mlpackage"
    func tensor(_ s: [Int], _ type: String = "float16") -> Tensor { Tensor(shape: s, dtype: type) }
    func sequence(_ t: Int, _ d: Int) -> Tensor { tensor(bc ? [1, d, 1, t] : [1, t, d]) }
    let c = inChannels
    let l = maxSourcePositions
    let p = prefillLen
    let t = pass2MaxBins
    let cache = tensor([nLayers, nHeads, l, dModel / nHeads])
    let selfCache = tensor([nLayers * nHeads, 3, cacheSize, dModel / nHeads])
    let kv = tensor([nLayers, nHeads, 16, dModel / nHeads])
    let day = ["day_blocks": tensor([c / 128, 128, 128]), "day_bias": tensor([1, c, 1, 1])]
    let offset = tensor([1], "int32")
    let decStates = [
      "cross_k_cache": cache, "cross_v_cache": cache, "self_k_cache": selfCache,
      "self_v_cache": selfCache,
    ]
    let names = metal != nil ? ["causal_step", "pass2_bidir"] : [
      "causal_step", "pass2_bidir", "ingest_cross_chunk", "prefill", "decode_step_b1",
      "decode_step_b3",
    ]
    guard Set(functions.keys) == Set(names) else {
      throw BenchError("Unexpected set of Core ML functions")
    }
    for name in names {
      let entry = functions[name]!
      var inputs: [String: Tensor]
      var outputs: [String: Tensor] = [:]
      var states: [String: Tensor] = decStates
      switch name {
      case "causal_step", "pass2_bidir":
        let live = name == "causal_step"
        let width = live ? 16 : t
        inputs = day
        inputs[live ? "chunk_spikes" : "spikes"] = sequence(width, c)
        inputs["valid_mask"] = tensor([1, 1, 1, width])
        inputs["attn_mask"] = tensor(live ? [1, 1, 16, l] : [1, 1, 1, t + 4])
        if live {
          inputs[fifo ? "chunk_pos_embed" : "write_offset"] = fifo ? sequence(16, dModel) : offset
          outputs = ["chunk_cross_k": kv, "chunk_cross_v": kv, "ctc_blank_prob": tensor([1, 16])]
          states = entry.states
          guard Set(states.keys) == ["enc_k_cache", "enc_v_cache", "smooth_halo", "unet_halos"],
            states["enc_k_cache"] == cache, states["enc_v_cache"] == cache
          else { throw BenchError("Incompatible encoder states") }
        } else {
          let cross = tensor([nLayers, nHeads, t + 4, dModel / nHeads])
          outputs = ["pass2_cross_k": cross, "pass2_cross_v": cross]
          states = [:]
        }
      case "ingest_cross_chunk":
        inputs = ["chunk_cross_k": kv, "chunk_cross_v": kv]
        if !fifo { inputs["write_offset"] = offset }
      default:
        let pre = name == "prefill"
        let b3 = name == "decode_step_b3"
        inputs = [
          "cross_mask": tensor([1, 1, 1, l]), "tokens": tensor([pre ? p : (b3 ? 3 : 1)], "int32"),
        ]
        if fifo {
          inputs[pre ? "prefill_pos_embed" : "pos_embed"] = sequence(pre ? p : 1, dModel)
          inputs["self_mask"] = tensor([1, 1, pre ? p : 1, cacheSize])
        } else {
          inputs[pre ? "prompt_len" : "position"] = offset
        }
        if b3 {
          inputs[fifo ? "parent_matrix" : "parent_indices"] =
            fifo ? tensor([3, 3]) : tensor([3], "int32")
        }
        outputs["logits"] = tensor([b3 ? 3 : 1, vocabSize])
      }
      guard entry.functionName == name,
        entry.package == (names.prefix(2).contains(name) ? encoder : decoder),
        inputs == entry.inputs, outputs.allSatisfy({ entry.outputs[$0.key] == $0.value }),
        entry.states == states
      else { throw BenchError("Manifest ABI mismatch in " + name) }
    }
  }
}

// NumPy's savez writes STORED members, including Zip64 local headers even for small arrays.
// The central directory carries the actual sizes and offsets for these sub-4-GiB sidecars.
struct NumpyTensor {
  let shape: [Int]
  let dtype: String
  let bytes: Data

  init(npy: Data) throws {
    guard npy.count >= 10, npy.prefix(6).elementsEqual([0x93, 78, 85, 77, 80, 89]),
      (1...3).contains(npy[6]), npy[7] == 0
    else { throw BenchError("Invalid NPY signature") }
    let start = npy[6] == 1 ? 10 : 12
    let length = try npy.little(8, start - 8)
    guard length <= npy.count - start,
      let header = String(data: npy[start..<start + length], encoding: .utf8)
    else { throw BenchError("Invalid NPY header length") }
    func field(_ pattern: String) throws -> String {
      let regex = try NSRegularExpression(pattern: pattern)
      guard
        let match = regex.firstMatch(in: header, range: NSRange(header.startIndex..., in: header)),
        let range = Range(match.range(at: 1), in: header)
      else { throw BenchError("Invalid NPY header") }
      return String(header[range])
    }
    dtype = try field(#"'descr'\s*:\s*'([^']+)'"#)
    let order = try field(#"'fortran_order'\s*:\s*(\w+)"#)
    guard ["<f2", "<f4"].contains(dtype), order == "False" else {
      throw BenchError("Expected little-endian C-order FP16/FP32")
    }
    shape = try field(#"'shape'\s*:\s*\(([^)]*)\)"#).split(separator: ",").map {
      guard let dim = Int($0.trimmingCharacters(in: .whitespaces)), dim > 0 else {
        throw BenchError("Invalid NPY dimension")
      }
      return dim
    }
    var size = dtype == "<f2" ? 2 : 4
    for dim in shape {
      guard dim <= npy.count / size else { throw BenchError("NPY shape exceeds payload") }
      size *= dim
    }
    guard size == npy.count - start - length else { throw BenchError("NPY size mismatch") }
    bytes = npy.subdata(in: start + length..<npy.count)
  }
}

extension Data {
  fileprivate func little(_ offset: Int, _ width: Int) throws -> Int {
    guard offset >= 0, offset <= count - width else { throw BenchError("Truncated NumPy archive") }
    var n = 0
    for i in 0..<width { n |= Int(self[offset + i]) << (8 * i) }
    return n
  }
}

private let numpyCRC: [UInt32] = (0..<256).map { i in
  var x = UInt32(i)
  for _ in 0..<8 { x = (x >> 1) ^ (x & 1 == 0 ? 0 : 0xedb8_8320) }
  return x
}

func readNPZ(_ data: Data) throws -> [String: NumpyTensor] {
  let end = data.count - 22
  guard try data.little(end, 4) == 0x0605_4b50, try data.little(end + 4, 4) == 0,
    try data.little(end + 20, 2) == 0
  else { throw BenchError("Expected single-volume NumPy ZIP") }
  let count = try data.little(end + 10, 2)
  var at = try data.little(end + 16, 4)
  guard count <= 32, at <= end, try data.little(end + 12, 4) == end - at else {
    throw BenchError("Invalid ZIP directory")
  }
  var result = [String: NumpyTensor]()
  for _ in 0..<count {
    guard try data.little(at, 4) == 0x0201_4b50, try data.little(at + 8, 4) == 0 else {
      throw BenchError("Expected STORED NumPy member")
    }
    let size = try data.little(at + 24, 4)
    let local = try data.little(at + 42, 4)
    let names = try data.little(at + 28, 2)
    let extra = try data.little(at + 30, 2)
    let comment = try data.little(at + 32, 2)
    guard try data.little(at + 20, 4) == size, at + 46 + names + extra + comment <= end,
      try data.little(local, 4) == 0x0403_4b50, try data.little(local + 6, 4) == 0,
      let name = String(data: data[at + 46..<at + 46 + names], encoding: .utf8),
      name.hasSuffix(".npy")
    else { throw BenchError("Invalid ZIP member") }
    let start = try local + 30 + data.little(local + 26, 2) + data.little(local + 28, 2)
    let key = String(name.dropLast(4))
    guard start + size <= at, result[key] == nil else {
      throw BenchError("Invalid ZIP member bounds or duplicate name")
    }
    let member = data.subdata(in: start..<start + size)
    let crc = member.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
      ~raw.reduce(UInt32.max) { ($0 >> 8) ^ numpyCRC[Int(UInt8(truncatingIfNeeded: $0) ^ $1)] }
    }
    guard Int(crc) == (try data.little(at + 16, 4)) else {
      throw BenchError("Damaged NumPy member " + name)
    }
    result[key] = try NumpyTensor(npy: member)
    at += 46 + names + extra + comment
  }
  guard at == end else { throw BenchError("Invalid ZIP directory length") }
  return result
}

struct DayAffines {
  let channels: Int
  private let days: [Int]
  private let data: Data

  init(days: [Int], channels: Int, data: Data) throws {
    guard channels > 0, channels <= 512, channels % 128 == 0,
      data.count % (258 * channels) == 0, data.count / (258 * channels) == days.count
    else { throw BenchError("Invalid day_affines.bin size") }
    self.days = days
    self.channels = channels
    self.data = data
  }

  func fill(day: Int, blocks: UnsafeMutablePointer<Float16>, bias: UnsafeMutablePointer<Float16>) {
    let n = channels * 128
    if let i = days.firstIndex(of: day) {
      data.withUnsafeBytes { raw in
        let start = raw.baseAddress!.advanced(by: 2 * i * (n + channels))
        memcpy(blocks, start, 2 * n)
        memcpy(bias, start.advanced(by: 2 * n), 2 * channels)
      }
    } else {
      blocks.update(repeating: 0, count: n)
      for i in 0..<channels { blocks[i * 128 + i % 128] = 1 }
      bias.update(repeating: 0, count: channels)
    }
  }
}

struct V2dTokens: Decodable {
  struct Backend: Decodable {
    struct Model: Decodable { let vocab: [String: Int] }
    struct Decoder: Decodable { let type: String }
    let model: Model
    let decoder: Decoder
  }
  let prefixTokens: [Int]
  let eosId, waitId: Int
  let suppressTokens, beginSuppressTokens: [Int]
  let tokenizer: Backend

  func byteDecoder(vocabSize: Int, cleanup: Bool) throws -> BPETokenizer {
    guard tokenizer.decoder.type == "ByteLevel", eosId > 0, eosId < vocabSize,
      (eosId + 1..<vocabSize).contains(waitId), !prefixTokens.isEmpty,
      prefixTokens.allSatisfy({ (0..<vocabSize).contains($0) })
    else { throw BenchError("Invalid Whisper tokenizer metadata") }
    // Invert the GPT-2 byte-to-Unicode alphabet used by Whisper BPE.
    var inverse = [Unicode.Scalar: UInt8]()
    var escaped: UInt32 = 256
    for b in UInt8.min...UInt8.max {
      let literal = (33...126).contains(b) || (161...172).contains(b) || b >= 174
      inverse[Unicode.Scalar(literal ? UInt32(b) : escaped)!] = b
      if !literal { escaped += 1 }
    }
    var table = Array(repeating: Data(), count: vocabSize)
    for (piece, id) in tokenizer.model.vocab where id < eosId {
      guard id >= 0, table[id].isEmpty else { throw BenchError("Invalid BPE vocabulary") }
      table[id] = try Data(
        piece.unicodeScalars.map {
          guard let byte = inverse[$0] else { throw BenchError("Invalid byte-level BPE token") }
          return byte
        })
    }
    guard table[..<eosId].allSatisfy({ !$0.isEmpty }) else {
      throw BenchError("Incomplete lexical vocabulary")
    }
    return BPETokenizer(bytes: table, cleanup: cleanup)
  }
}

// Schema 3 describes the complete Metal ABI. Validate every extent and every
// tensor before exposing mapped pages to a shader. No graph names from a pack
// are passed to makeFunction or interpreted as paths.
struct MetalSpec: Decodable {
  struct Tensor: Decodable {
    let rows, cols, offset, bytes, bits, group: Int
    let raw: Bool
    var stride: Int { (cols + 31) / 32 * 32 }
  }
  let version, nEncLayers, nDecLayers, ffnDim, decoderFfnDim: Int
  let quantMode, encoderQuant, unetCausalMode, ctcTap: String
  let neuralEntryMode: String?
  let widths: [Int]
  let ctcClasses, blankId, lookaheadBins, weightBytes: Int
  let centerTau: Float
  let weightSha256: String
  let sidecarSha256: [String:String]

  func verifySidecars(_ directory: URL) throws {
    for (name,expected) in sidecarSha256 {
      let bytes = try Data(contentsOf: directory.appendingPathComponent(name), options: .mappedIfSafe)
      let digest = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
      guard digest == expected else { throw BenchError("Damaged Metal sidecar " + name) }
    }
  }

  // TX electrodes and their corresponding SBP channels stay in the same
  // physical array. T12's superior and inferior 6v arrays wrap at channel 96.
  static func channelOrder(_ channels: Int) -> [Int] {
    let half = channels / 2
    var tx = Array(0..<half)
    if channels == 256 { tx = Array(32..<96) + Array(0..<32) + Array(96..<128) }
    var order = [Int]()
    for i in stride(from: 0, to: half, by: 64) {
      let group = tx[i..<(i+64)]
      order.append(contentsOf: group)
      order.append(contentsOf: group.map { $0 + half })
    }
    return order
  }
  let tensors: [String: Tensor]

  func validate(_ m: V2dManifest) throws {
    let invalid = BenchError("Invalid Metal model geometry or weight layout")
    let d = m.dModel
    func digest(_ hash: String) -> Bool {
      hash.utf8.count == 64 && hash.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) }
    }
    guard let bits = ["fp16":16, "w8":8, "w6":6, "w4":4][quantMode],
      quantMode == m.quant, version == 1, nEncLayers == m.nLayers, (1...64).contains(nDecLayers),
      (1...16384).contains(ffnDim), (1...16384).contains(decoderFfnDim),
      (1...4).contains(widths.count), widths.allSatisfy({ (1...4096).contains($0) }),
      d / m.nHeads <= 256, d / m.nHeads > 0,
      (1...4096).contains(ctcClasses), (0..<ctcClasses).contains(blankId),
      ["frame_ln", "frame_ln_stationary"].contains(unetCausalMode),
      ["double_gelu", "single_gelu"].contains(neuralEntryMode ?? "double_gelu"),
      ["adapter", "encoder"].contains(ctcTap), centerTau.isFinite, centerTau >= 0,
      lookaheadBins == 0, weightBytes > 0, weightBytes <= Int(UInt32.max), weightBytes % 16384 == 0,
      2*m.maxSourcePositions*d*max(nEncLayers,nDecLayers) <= Int(UInt32.max)+1,
      digest(weightSha256), Set(sidecarSha256.keys) == ["day_affines.bin","tokenizer_meta.json","sink_states.npz"],
      sidecarSha256.values.allSatisfy(digest), !m.dayAffines.dayIds.isEmpty,
      m.dayAffines.channelOrder == Self.channelOrder(m.inChannels),
      !m.checkpointSha256.isEmpty, !m.valIndexSha256.isEmpty
    else { throw invalid }
    var names = Set<String>()
    func tensor(_ name: String, _ r: Int, _ c: Int, raw: Bool = false, fp16: Bool = false) throws {
      guard let t = tensors[name], t.rows == r, t.cols == c, t.raw == raw,
        t.bits == (raw || fp16 ? 16 : bits), t.offset >= 0, t.offset % 256 == 0,
        t.group == (t.bits == 16 ? 0 : (t.bits == 8 ? t.stride : 32))
      else { throw BenchError("Invalid Metal tensor " + name) }
      let groups = t.group > 0 ? t.stride / t.group : 0
      let size = raw ? r*c*2 : r*(t.stride*t.bits/8 + 4*groups + 2)
      guard t.bytes == size, t.offset <= weightBytes - size else { throw invalid }
      names.insert(name)
    }
    func norm(_ name: String, _ width: Int) throws { try tensor(name, 2, width, raw: true) }
    func layers(_ prefix: String, _ count: Int, _ ff: Int) throws {
      for i in 0..<count {
        let k = prefix + "." + String(i) + "."
        try norm(k+"self_ln", d)
        try tensor(k+"qkv", 3*d, d)
        try tensor(k+"out", d, d)
        if prefix == "dec" {
          try norm(k+"cross_ln", d)
          try tensor(k+"cross_q", d, d)
          try tensor(k+"cross_out", d, d)
        }
        try norm(k+"ff_ln", d)
        try tensor(k+"fc1", ff, d)
        try tensor(k+"fc2", d, ff)
      }
      try norm(prefix+".ln", d)
    }
    try tensor("vocab", m.vocabSize, d)
    try layers("dec", nDecLayers, decoderFfnDim)
    if m.pureMetal {
      guard encoderQuant == m.quant else { throw invalid }
      try layers("enc", nEncLayers, ffnDim)
      try tensor("cross_kv", 2*d*nDecLayers, d)
      try tensor("smooth", 1, 7, raw: true)
      func pair(_ key: String, _ c: Int, _ width: Int) throws {
        for i in 0..<2 {
          let name = key+"."+String(i)
          try tensor(name, width, 3*(i == 0 ? c : width))
          try norm(name+".ln", width)
        }
      }
      var c = m.inChannels
      for (i, width) in widths.enumerated() {
        try pair("down."+String(i), c, width)
        c = width
      }
      try pair("mid", c, c*2)
      c *= 2
      for (i, width) in widths.reversed().enumerated() {
        try tensor("up."+String(i), width, c)
        try pair("refine."+String(i), 2*width, width)
        c = width
      }
      try tensor("project", d, c)
      try norm("ctc.ln", d)
      try tensor("ctc", ctcClasses, d, fp16: true)
    }
    guard names.count == tensors.count else { throw invalid }
    var end = 0
    for t in tensors.values.sorted(by: { $0.offset < $1.offset }) {
      guard t.offset == (end + 255) / 256 * 256 else { throw invalid }
      end = t.offset + t.bytes
    }
    guard (end + 16383) / 16384 * 16384 == weightBytes else { throw invalid }
  }
}
