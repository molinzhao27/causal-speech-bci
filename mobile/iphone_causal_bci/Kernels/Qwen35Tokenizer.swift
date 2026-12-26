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

  private struct Patterns {
    let split, pronoun, special: NSRegularExpression

    init(regex: String, added: [String: Int]) throws {
      split = try NSRegularExpression(pattern: regex)
      pronoun = try NSRegularExpression(pattern: #"(?<![\p{L}\p{N}_])i(?![\p{L}\p{N}_])"#)
      special = try NSRegularExpression(pattern: added.keys.sorted { $0.count > $1.count }
        .map(NSRegularExpression.escapedPattern(for:)).joined(separator: "|"))
    }
  }

  private let bytes: [Int]
  private let ranks: [UInt64: UInt64]
  private let patterns: () -> Patterns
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
    let compiled = try Patterns(regex: spec.regex, added: spec.added)
    patterns = { compiled }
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
    setBookends(bos: spec.bos, encode: encode)
  }

  #if QWEN35_VERIFY
  // With no merges the ASCII bookends map directly to bytes. Defer ICU
  // startup until a fixture first needs Unicode or special-token matching.
  private static let syntheticPatterns = try! Patterns(
    regex: #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#,
    added: ["<|endoftext|>": 248044])

  init(syntheticByteIDs: [Int], bos: Int = 248044) {
    precondition(syntheticByteIDs.count == 256)
    bytes = syntheticByteIDs
    ranks = [:]
    added = ["<|endoftext|>": bos]
    patterns = { Qwen35Tokenizer.syntheticPatterns }
    setBookends(bos: bos) { text in text.utf8.map { syntheticByteIDs[Int($0)] } }
  }
  #endif

  private func setBookends(bos: Int, encode: (String) -> [Int]) {
    for (format, prefix, suffix) in [
      (Qwen35Format.rawLower, "", ""), (.sentPeriod, "\n", "."), (.spokenPrompt, "The person said: \"", ".\"")
    ] {
      bookends[format] = ([bos] + encode(prefix), encode(suffix))
    }
  }

  private func merge(_ piece: String, into ids: inout [Int]) {
    let start = ids.count
    for byte in piece.utf8 { ids.append(bytes[Int(byte)]) }
    combine(from: start, into: &ids)
  }

  private func combine(from start: Int, into ids: inout [Int]) {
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
    for m in patterns().split.matches(in: nfc, range: NSRange(location: 0, length: source.length)) {
      merge(source.substring(with: m.range), into: &ids)
    }
  }

  func encode(_ text: String) -> [Int] {
    var ids = [Int]()
    if text.utf8.contains(60) {
      let source = text as NSString
      var cursor = 0
      for m in patterns().special.matches(in: text, range: NSRange(location: 0, length: source.length)) {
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

  // Decoder-normalized input consists of lowercase ASCII words separated
  // by a single space, with apostrophes and hyphens. Implement the same
  // contraction / optional leading byte / punctuation alternatives directly
  // for these hot inputs. Leave everything else to the Unicode tokenizer.
  private func normalized(_ candidate: String, capitalized: Bool) -> [Int]? {
    var a = Array(candidate.utf8)
    let space = UInt8(ascii: " "), apostrophe = UInt8(ascii: "'")
    let lower = UInt8(ascii: "a")...UInt8(ascii: "z")
    let caseBit = UInt8(ascii: "a") ^ UInt8(ascii: "A")
    func letter(_ c: UInt8) -> Bool { lower.contains(c | caseBit) }
    guard a.first != space && a.last != space else { return nil }
    for (i, c) in a.enumerated() {
      if c == space {
        if a[i - 1] == space { return nil }
      } else if c != apostrophe && c != UInt8(ascii: "-") && !lower.contains(c) { return nil }
    }
    if capitalized {
      for i in a.indices where a[i] == UInt8(ascii: "i") {
        if (i == 0 || !letter(a[i - 1])) && (i + 1 == a.count || !letter(a[i + 1])) {
          a[i] = UInt8(ascii: "I")
        }
      }
      if !a.isEmpty && letter(a[0]) { a[0] &= ~caseBit }
    }
    var ids = [Int](), i = 0
    ids.reserveCapacity(a.count / 3 + 8)
    while i < a.count {
      let start = i
      if a[i] == apostrophe && i + 1 < a.count {
        switch a[i + 1] {
        case UInt8(ascii: "s"), UInt8(ascii: "t"), UInt8(ascii: "m"), UInt8(ascii: "d"):
          i += 2
        case UInt8(ascii: "r"), UInt8(ascii: "v"):
          if i + 2 < a.count && a[i + 2] == UInt8(ascii: "e") { i += 3 }
        case UInt8(ascii: "l"):
          if i + 2 < a.count && a[i + 2] == UInt8(ascii: "l") { i += 3 }
        default: break
        }
      }
      if start == i {
        if letter(a[i]) || (i + 1 < a.count && letter(a[i + 1])) {
          i += 1
          while i < a.count && letter(a[i]) { i += 1 }
        } else {
          if a[i] == space { i += 1 }
          while i < a.count && a[i] != space && !letter(a[i]) { i += 1 }
        }
      }
      let at = ids.count
      for j in start..<i { ids.append(bytes[Int(a[j])]) }
      combine(from: at, into: &ids)
    }
    return ids
  }

  func prefixTokens(for format: Qwen35Format) -> [Int] { bookends[format]!.prefix }

  func sequence(_ candidate: String, format: Qwen35Format, includeSuffix: Bool = true) -> (ids: [Int], start: Int) {
    let ends = bookends[format]!
    if let body = normalized(candidate, capitalized: format != .rawLower) {
      return (ends.prefix + body + (includeSuffix ? ends.suffix : []), ends.prefix.count)
    }
    return unicodeSequence(candidate, format: format, includeSuffix: includeSuffix)
  }

  func unicodeSequence(_ candidate: String, format: Qwen35Format, includeSuffix: Bool = true) -> (ids: [Int], start: Int) {
    let ends = bookends[format]!
    var text = candidate
    if format != .rawLower, !text.isEmpty {
      text = patterns().pronoun.stringByReplacingMatches(
        in: text, range: NSRange(location: 0, length: text.utf16.count), withTemplate: "I")
      let scalars = text.unicodeScalars
      text = String(scalars.first!).uppercased() + String(scalars.dropFirst())
    }
    return (ends.prefix + encode(text) + (includeSuffix ? ends.suffix : []), ends.prefix.count)
  }
}
