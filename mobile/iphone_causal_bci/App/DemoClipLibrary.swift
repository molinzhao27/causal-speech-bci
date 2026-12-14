import CryptoKit
import Foundation

enum ClipKind: String, Codable, CaseIterable {
    case speech, listening, silence
}

struct TrialBrowserIndex {
    let ordered: [DemoClip]
    let dates: [String]

    init(_ clips: [DemoClip]) {
        ordered = clips.sorted { $0.segments[0].trial < $1.segments[0].trial }
        dates = Set(clips.compactMap(\.date)).sorted()
    }

    func matches(query: String, date: String?, hidden: Bool) -> [DemoClip] {
        let text = query.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        var number = text[...]
        for prefix in ["trial", "val-", "#"] where number.hasPrefix(prefix) {
            number = number.dropFirst(prefix.count).drop(while: \.isWhitespace)
        }
        let trial = number.count <= 3 ? Int(number) : nil
        let session = text.replacingOccurrences(of: "-", with: ".").replacingOccurrences(of: "/", with: ".")
        return ordered.filter { clip in
            if let date, clip.date != date { return false }
            if text.isEmpty { return true }
            if let trial { return clip.segments[0].trial == trial }
            if clip.date?.contains(session) == true { return true }
            return !hidden && clip.cue.lowercased().contains(text)
        }
    }
}

struct DemoClip: Decodable, Identifiable, Equatable {
    struct Word: Decodable, Equatable {
        let text: String
        let startBin, endBin: Int
    }

    struct Segment: Decodable, Equatable {
        let trial, block, startBin, bins: Int
    }

    let id: String
    let kind: ClipKind
    let day: Int
    let date: String?
    let normalization: String
    let offsetBins, bins: Int
    let segments: [Segment]
    let words: [Word]

    var cue: String { words.map(\.text).joined(separator: " ") }
    var source: String { date ?? "Day \(day)" }
    var isContinuous: Bool { segments.count == 1 }

    // The export ends each complete pre-onset donor just 10 bins before
    // aligned speech. Preparation activity there can wake the decoder just
    // after a splice. Leave another 40 bins (800 ms) on each joined donor.
    // Continuous controls and the April 7 inter-trial rest are unchanged.
    // This is an edit to the recording, never a mask on the CTC signal.
    var playbackRanges: [Range<Int>] {
        guard kind == .silence, day >= 0, !isContinuous else { return [0..<bins] }
        var start = 0
        return segments.compactMap { segment in
            defer { start += segment.bins }
            let length = segment.bins - 40
            return length >= 16 ? start..<(start + length) : nil
        }
    }

    func validate(at offset: Int, available: Int) throws {
        let isolated = day == -1
        guard !id.isEmpty, offsetBins == offset, bins > 0, bins <= available,
            isolated ? date == "2024.04.07" : (0...44).contains(day),
            normalization == (isolated ? "past_block12" : "released_t15"),
            kind != .listening || isolated, words.isEmpty == (kind == .silence),
            !segments.isEmpty
        else { throw BenchError("Invalid T15 validation clip \(id)") }
        var left = bins
        for s in segments {
            guard s.trial >= 0, s.startBin >= 0, s.bins > 0, s.bins <= left,
                !isolated || s.block == (kind == .speech ? 19 : 15)
            else { throw BenchError("Invalid source interval in \(id)") }
            left -= s.bins
        }
        guard left == 0, !playbackRanges.isEmpty else { throw BenchError("Incomplete recording \(id)") }
        var previous = 0
        for w in words {
            guard w.startBin >= previous, w.startBin < w.endBin, w.endBin <= bins,
                normalizedWords(w.text).count == 1
            else { throw BenchError("Invalid word timing in \(id)") }
            previous = w.endBin
        }
    }
}

/// Immutable source library. Only the timeline cursor can request recording slices.
/// The decoder receives owned, at-most-16-frame copies, never the mapped archive.
struct DemoClipLibrary {
    static let frameBytes = 512 * 2
    private static let binary = "conversation_pack.bin"
    private struct Index: Decodable {
        struct Stats: Decodable { let statsBehavior: String; let statsBlocks: [Int] }
        let schemaVersion, channels, binMs, chunkBins: Int
        let split, participant, valIndexSha256, dtype, file, sha256: String
        let clips: [DemoClip]
        let isolated: Stats?
    }

    let clips: [DemoClip]
    let valIndexSha256: String
    private let data: Data
    private let byID: [String: DemoClip]
    let t15Speech: [DemoClip]
    let listening: [DemoClip]
    var hasPartner: Bool { !listening.isEmpty }

    func donor(day: Int) -> DemoClip? {
        clips.first { $0.kind == .silence && $0.day == day }
    }

    init(resources: URL) throws {
        // Xcode flattens an optional resource group. Local verification also
        // accepts the original on-disk layout without copying it into a bundle.
        let pack = FileManager.default.fileExists(atPath: resources.appendingPathComponent(Self.binary).path)
            ? resources : resources.appendingPathComponent("Conversation")
        if FileManager.default.fileExists(atPath: pack.appendingPathComponent(Self.binary).path) {
            try self.init(directory: pack)
        } else {
            try self.init(historical: resources)
        }
    }

    init(directory: URL) throws {
        let index = try v2dJSON(Index.self, directory.appendingPathComponent("conversation_pack.json"))
        guard index.schemaVersion == 1, index.split == "val", index.participant == "T15",
            index.channels == 512, index.binMs == 20, index.chunkBins == 16, index.dtype == "<f2",
            index.file == Self.binary, index.valIndexSha256.count == 64,
            index.valIndexSha256.allSatisfy(\.isHexDigit),
            !index.clips.contains(where: { $0.day == -1 }) ||
                (index.isolated?.statsBehavior == "attempted" && index.isolated?.statsBlocks == [12])
        else { throw BenchError("Expected a T15 validation-only conversation pack") }
        let url = directory.appendingPathComponent(Self.binary)
        let size = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize
        guard let size, (1..<900_000_000).contains(size), size.isMultiple(of: Self.frameBytes) else {
            throw BenchError("Invalid conversation recording size")
        }
        // The local read-only recording is hundreds of MB. Keep it file
        // backed so the OS can evict pages during a long take.
        let payload = try Data(contentsOf: url, options: .alwaysMapped)
        guard payload.count == size else { throw BenchError("Incomplete conversation recording") }
        var hasher = SHA256()
        let chunk = 4 * 1024 * 1024
        var cursor = payload.startIndex
        while cursor < payload.endIndex {
            let next = payload.index(cursor, offsetBy: min(chunk, payload.distance(from: cursor, to: payload.endIndex)))
            hasher.update(data: payload[cursor..<next])
            cursor = next
        }
        guard hasher.finalize().map({ String(format: "%02x", $0) }).joined() == index.sha256
        else { throw BenchError("Conversation recording checksum mismatch") }
        try self.init(clips: index.clips, data: payload, valIndexSha256: index.valIndexSha256)
    }

    private init(clips: [DemoClip], data: Data, valIndexSha256: String) throws {
        let ids = Set(clips.map(\.id))
        guard !clips.isEmpty, ids.count == clips.count,
            clips.contains(where: { $0.kind == .speech && $0.day >= 0 })
        else { throw BenchError("Duplicate or missing T15 trials") }
        var offset = 0
        for clip in clips {
            try clip.validate(at: offset, available: data.count / Self.frameBytes - offset)
            offset += clip.bins
        }
        guard offset * Self.frameBytes == data.count else { throw BenchError("Unexpected recording length") }
        self.clips = clips
        self.data = data
        self.byID = Dictionary(uniqueKeysWithValues: clips.map { ($0.id, $0) })
        self.t15Speech = clips.filter { $0.kind == .speech && $0.day >= 0 }
        self.listening = clips.filter { $0.kind == .listening }
        self.valIndexSha256 = valIndexSha256
    }

    // No pack installed. Decode only trial metadata, never benchmark hypotheses.
    init(historical resources: URL) throws {
        struct Historical: Decodable {
            struct Item: Decodable {
                let trialId, day, bins: Int
                let ref, spikesFile: String
                let split: String?
                let wordIntervalsMs: [[Int]]
            }
            let split, valIndexSha256: String
            let dtype: String?
            let schemaVersion, maxDay, binMs, chunkBins: Int
            let trials: [Item]
        }
        let corpus = try v2dJSON(Historical.self, resources.appendingPathComponent("iphone_benchmark_bundle.json"))
        guard corpus.split == "val", corpus.maxDay == 33, corpus.schemaVersion == 2,
            corpus.binMs == 20, corpus.chunkBins == 16, corpus.valIndexSha256.count == 64,
            corpus.valIndexSha256.allSatisfy(\.isHexDigit), (corpus.dtype ?? "fp16") == "fp16"
        else { throw BenchError("Expected historical T15 validation recordings") }
        var bytes = Data(), clips = [DemoClip]()
        for t in corpus.trials {
            let tokens = normalizedWords(t.ref)
            guard (t.split ?? "val") == "val", (0...33).contains(t.day), t.trialId >= 0, (1...1500).contains(t.bins),
                t.spikesFile == "Spikes/trial_\(t.trialId).bin",
                !tokens.isEmpty, tokens.count == t.wordIntervalsMs.count,
                t.wordIntervalsMs.allSatisfy({ $0.count == 2 })
            else { throw BenchError("Invalid historical T15 validation trial") }
            let samples = try Data(contentsOf: resources.appendingPathComponent(t.spikesFile))
            guard samples.count == t.bins * Self.frameBytes else { throw BenchError("Invalid trial length") }
            let words = zip(tokens, t.wordIntervalsMs).map {
                DemoClip.Word(text: $0, startBin: $1[0] / 20, endBin: $1[1] / 20)
            }
            func add(_ id: String, _ kind: ClipKind, _ n: Int) {
                clips.append(DemoClip(id: id, kind: kind, day: t.day, date: nil, normalization: "released_t15",
                    offsetBins: bytes.count / Self.frameBytes, bins: n,
                    segments: [.init(trial: t.trialId, block: -1, startBin: 0, bins: n)],
                    words: kind == .speech ? words : []))
                bytes.append(samples.prefix(n * Self.frameBytes))
            }
            add("val-\(t.trialId)", .speech, t.bins)
            let lead = min(750, words[0].startBin - 10)
            if lead >= 16 && !clips.contains(where: { $0.kind == .silence && $0.day == t.day }) {
                add("pause-\(t.day)", .silence, lead)
            }
        }
        try self.init(clips: clips, data: bytes, valIndexSha256: corpus.valIndexSha256)
    }

    func read(_ clip: DemoClip, from start: Int, count: Int) throws -> Data {
        guard (1...16).contains(count), start >= 0, start <= clip.bins - count,
            byID[clip.id] == clip
        else { throw BenchError("Invalid frame request") }
        let first = (clip.offsetBins + start) * Self.frameBytes
        let bytes = data.subdata(in: first..<(first + count * Self.frameBytes))
        guard bytes.withUnsafeBytes({ $0.bindMemory(to: Float16.self).allSatisfy(\.isFinite) }) else {
            throw BenchError("Invalid neural value in \(clip.id)")
        }
        return bytes
    }
}
