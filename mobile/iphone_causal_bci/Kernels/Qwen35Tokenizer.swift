import Foundation

/// Candidates are already normalized by the speech decoder. The prompt is
/// conditioning context. Only the body and the punctuation suffix are scored.
public enum Qwen35Format: String, Codable, CaseIterable, Sendable {
  case rawLower, sentPeriod, spokenPrompt
}

struct Qwen35Error: LocalizedError {
  let errorDescription: String?
  init(_ message: String) { errorDescription = message }
}

/// Byte-level BPE. The exporter resolves all pairs to integer IDs so startup
/// needs neither a large string vocabulary nor a Unicode-to-byte reverse map.
final class Qwen35Tokenizer {
  private struct Specification: Decodable {
    let schema, bos: Int
    let regex: String
    let byteIDs: [Int]
    let added: [String: Int]
    let merges: Data
  }

  private let bytes: [Int]
  private let ranks: [UInt64: UInt64]
  private let split, pronoun, special: NSRegularExpression
  private let added: [String: Int]
  private var bookends = [Qwen35Format: (prefix: [Int], suffix: [Int])]()

  convenience init(directory: URL) throws {
    try self.init(data: Data(contentsOf: directory.appendingPathComponent("qwen35_tokenizer.json")))
  }

  init(data: Data) throws {
    let spec = try JSONDecoder().decode(Specification.self, from: data)
    guard spec.schema == 1, spec.bos == 248044, spec.byteIDs.count == 256,
      Set(spec.byteIDs).count == 256, spec.byteIDs.allSatisfy({ (0..<248044).contains($0) }),
      spec.added["<|endoftext|>"] == spec.bos, spec.added.keys.allSatisfy({ $0.hasPrefix("<") }),
      spec.added.values.allSatisfy({ (248044..<248320).contains($0) }),
      spec.merges.count == 247587 * 12
    else { throw Qwen35Error("Unsupported Qwen tokenizer") }
    bytes = spec.byteIDs
    added = spec.added
    split = try NSRegularExpression(pattern: spec.regex)
    pronoun = try NSRegularExpression(pattern: #"(?<![\p{L}\p{N}_])i(?![\p{L}\p{N}_])"#)
    special = try NSRegularExpression(pattern: spec.added.keys.sorted { $0.count > $1.count }
      .map(NSRegularExpression.escapedPattern(for:)).joined(separator: "|"))
    var map = [UInt64: UInt64](minimumCapacity: spec.merges.count / 12)
    try spec.merges.withUnsafeBytes { buffer in
      for offset in stride(from: 0, to: buffer.count, by: 12) {
        let a = buffer.loadUnaligned(fromByteOffset: offset, as: UInt32.self)
        let b = buffer.loadUnaligned(fromByteOffset: offset + 4, as: UInt32.self)
        let c = buffer.loadUnaligned(fromByteOffset: offset + 8, as: UInt32.self)
        let pair = UInt64(a) << 32 | UInt64(b)
        let entry = UInt64(offset / 12) << 32 | UInt64(c)
        guard max(a, b, c) < 248044, map.updateValue(entry, forKey: pair) == nil else {
          throw Qwen35Error("Invalid Qwen merge table")
        }
      }
    }
    ranks = map
    for (format, prefix, suffix) in [
      (Qwen35Format.rawLower, "", ""), (.sentPeriod, "\n", "."), (.spokenPrompt, "The person said: \"", ".\"")
    ] {
      bookends[format] = ([spec.bos] + encode(prefix), encode(suffix))
    }
  }

  private func merge(_ piece: String, into ids: inout [Int]) {
    let start = ids.count
    for byte in piece.utf8 { ids.append(bytes[Int(byte)]) }
    // Each pre-tokenized word is short. Scan its adjacent pairs in order,
    // resolving equal ranks at the leftmost occurrence, as HF BPE does.
    while ids.count > start + 1 {
      var best = UInt64.max, index = start
      for i in start..<(ids.count - 1) {
        if let entry = ranks[UInt64(ids[i]) << 32 | UInt64(ids[i + 1])], entry < best {
          index = i
          best = entry
        }
      }
      if best == UInt64.max { break }
      ids[index] = Int(best & 0xffff_ffff)
      ids.remove(at: index + 1)
    }
  }

  private func ordinary(_ text: String, into ids: inout [Int]) {
    let nfc = text.precomposedStringWithCanonicalMapping
    let source = nfc as NSString
    // NSString ranges are UTF-16, so an isolated number or punctuation
    // sequence can end inside a Swift extended grapheme cluster.
    for m in split.matches(in: nfc, range: NSRange(location: 0, length: source.length)) {
      merge(source.substring(with: m.range), into: &ids)
    }
  }

  func encode(_ text: String) -> [Int] {
    var ids = [Int]()
    if text.utf8.contains(60) {
      let source = text as NSString
      var cursor = 0
      for m in special.matches(in: text, range: NSRange(location: 0, length: source.length)) {
        ordinary(source.substring(with: NSRange(location: cursor, length: m.range.location - cursor)), into: &ids)
        ids.append(added[source.substring(with: m.range)]!)
        cursor = NSMaxRange(m.range)
      }
      ordinary(source.substring(from: cursor), into: &ids)
    } else {
      ordinary(text, into: &ids)
    }
    return ids
  }

  func sequence(_ candidate: String, format: Qwen35Format) -> (ids: [Int], start: Int) {
    let ends = bookends[format]!
    var text = candidate
    if format != .rawLower, !text.isEmpty {
      text = pronoun.stringByReplacingMatches(in: text, range: NSRange(location: 0, length: text.utf16.count),
                                             withTemplate: "I")
      let scalars = text.unicodeScalars
      text = String(scalars.first!).uppercased() + String(scalars.dropFirst())
    }
    return (ends.prefix + encode(text) + ends.suffix, ends.prefix.count)
  }
}
