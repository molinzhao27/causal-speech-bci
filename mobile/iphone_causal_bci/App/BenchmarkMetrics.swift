import Foundation

enum Policy: String, Codable, CaseIterable, Identifiable {
    case la3, unconstrained, offline
    var id: Self { self }
    var title: String {
        switch self {
        case .la3: "Live · LA-3"
        case .unconstrained: "Live · unconstrained"
        case .offline: "Offline · FETTUCCINE"
        }
    }
}

struct Trial: Decodable {
    let trialId, day, bins: Int
    let ref, spikesFile: String
    let wordIntervalsMs: [[Int]]?
    let referenceTokens: [String: [[Int]]]
    let referenceText: [String: String]
    let referenceChunkText: [String: [String]]
    let referenceWer: [String: Double]
}

struct TokenConfig: Decodable {
    let prefixTokens, suppressTokens, beginSuppressTokens: [Int]
    let eosId, waitId: Int
    let cleanUpTokenizationSpaces: Bool
    let prefixSinkBins: Int?
}

struct Corpus: Decodable {
    let split: String
    let schemaVersion, maxDay, chunkBins, binMs, flushBins, maxBins, bucketBins, offlineBins,
        cacheSize, maxTokens: Int
    let checkpointSha256, modelPackageSha256: [String: String]
    let config: TokenConfig
    let trials: [Trial]
}

enum EncoderMode: String {
    case prefixReencode = "prefix_reencode"
    case incrementalO1 = "incremental_o1"

    static let benchmarkKey = "benchmarkEncoderMode"
    static var benchmarkSelection: Self {
        UserDefaults.standard.string(forKey: benchmarkKey).flatMap(Self.init(rawValue:)) ?? .prefixReencode
    }
}

func normalizedWords(_ text: String) -> [String] {
    text.replacingOccurrences(of: "[^a-zA-Z' -]", with: "", options: .regularExpression)
        .replacingOccurrences(of: "- ", with: " ").lowercased()
        .replacingOccurrences(of: "--", with: "").replacingOccurrences(of: " '", with: "'")
        .split(separator: " ").map(String.init)
}

func prefixCount<T: Equatable>(_ a: [T], _ b: [T]) -> Int {
    zip(a, b).prefix(while: { $0.0 == $0.1 }).count
}

// Match the project's Levenshtein tie break: more exact hits, diagonal, deletion, insertion.
// For an incomplete display, align to the best reference prefix, breaking ties by length proximity.
func align(_ ref: [String], _ hyp: [String], partial: Bool = false) -> (
    edits: Int, pairs: [(Int, Int)]
) {
    // Only the traceback needs the full grid. Keep one byte per direction
    // so opening word-lag details on a long take doesn't allocate three
    // machine integers for each reference/hypothesis pair.
    struct Cell { var edits = 0, hits = 0 }
    let width = hyp.count + 1
    var direction = Array(repeating: UInt8(2), count: (ref.count + 1) * width)
    var row = (0...hyp.count).map { Cell(edits: $0) }
    var best = row[hyp.count], i = 0
    for (ri, r) in ref.enumerated() {
        let offset = (ri + 1) * width
        var diagonal = row[0]
        row[0] = Cell(edits: ri + 1)
        direction[offset] = 1
        for (hj, h) in hyp.enumerated() {
            let up = row[hj + 1], left = row[hj]
            let match = r == h
            var cell = Cell(edits: diagonal.edits + (match ? 0 : 1), hits: diagonal.hits + (match ? 1 : 0))
            var op: UInt8 = 0
            // A strict improvement leaves ties in diagonal, up, left order.
            if (up.edits + 1, -up.hits) < (cell.edits, -cell.hits) {
                cell = Cell(edits: up.edits + 1, hits: up.hits)
                op = 1
            }
            if (left.edits + 1, -left.hits) < (cell.edits, -cell.hits) {
                cell = Cell(edits: left.edits + 1, hits: left.hits)
                op = 2
            }
            direction[offset + hj + 1] = op
            diagonal = up
            row[hj + 1] = cell
        }
        let end = row[hyp.count]
        if !partial || (end.edits, -end.hits, abs(ri + 1 - hyp.count)) < (best.edits, -best.hits, abs(i - hyp.count)) {
            i = ri + 1
            best = end
        }
    }
    var j = hyp.count
    var pairs = [(Int, Int)]()
    while i > 0 || j > 0 {
        switch direction[i * width + j] {
        case 0:
            i -= 1
            j -= 1
            pairs.append((i, j))
        case 1: i -= 1
        default: j -= 1
        }
    }
    return (best.edits, pairs.reversed())
}

struct BPETokenizer {
    let bytes: [Data]
    let cleanup: Bool

    func text(_ ids: [Int]) -> String {
        var utf8 = Data()
        for id in ids { utf8.append(bytes[id]) }
        // WhisperTokenizerFast's English byte-level decoder, joined before UTF-8 replacement.
        let decoded = String(decoding: utf8, as: UTF8.self)
        guard cleanup else { return decoded }
        let replacements = [
            (" .", "."), (" ?", "?"), (" !", "!"), (" ,", ","), (" ' ", "'"),
            (" n't", "n't"), (" 'm", "'m"), (" 's", "'s"), (" 've", "'ve"), (" 're", "'re"),
        ]
        return replacements.reduce(decoded) { $0.replacingOccurrences(of: $1.0, with: $1.1) }
    }

    func commitLength(_ ids: [Int], _ history: [[Int]]) -> Int {
        guard history.count == 3 else { return 0 }
        let limit = history.dropFirst().map { prefixCount(history[0], $0) }.min() ?? 0
        var previous = [String]()
        var safe = 0
        for i in ids.indices {
            let words = normalizedWords(text(Array(ids[...i])))
            if words.count > previous.count {
                if !previous.isEmpty && i <= limit { safe = i }
                if words.count > previous.count + 1 && i + 1 <= limit { safe = i + 1 }
                previous = words
            } else if let last = words.last, let old = previous.last, last != old {
                // Tokenizer cleanup can merge the last two words, e.g. "do n" + "'t".
                previous = words
            }
        }
        return safe
    }
}

// Encode unavailable device readings as JSON null, including on a headless Mac.
@propertyWrapper struct Nullable<Value: Encodable>: Encodable {
    var wrappedValue: Value?
    init(wrappedValue: Value?) { self.wrappedValue = wrappedValue }
    func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(wrappedValue)
    }
}

struct Percentiles: Codable {
    let count: Int
    let p50, p95, p99: Double?
    init(_ values: [Double]) {
        count = values.count
        let sorted = values.sorted()
        func value(_ q: Double) -> Double? {
            guard !sorted.isEmpty else { return nil }
            let ix = Double(sorted.count - 1) * q
            let lo = Int(ix)
            let hi = Int(ceil(ix))
            return sorted[lo] + (ix - Double(lo)) * (sorted[hi] - sorted[lo])
        }
        p50 = value(0.5)
        p95 = value(0.95)
        p99 = value(0.99)
    }
}

struct Chunk: Codable {
    let arrivalMs, encoderInputBins: Int
    let encodeMs, decodeMs, totalChunkMs, completionMs, backlogCompletionMs: Double
    let sleepJitterMs, publishMs: Double?
    let overrunMs: Double
    let stepTimesMs: [Double]
    let tokens: [Int]
    let text: String
    let exactTokens, exactText: Bool
}

// Keep the same onset and substitution gates in live feedback and saved metrics.
struct WordTimeline {
    let ref: [String]
    let intervals: [[Int]]?
    var previous: [String] = []
    var stabilized: [Int] = []
    var arrivals: [Int] = []
    var first: [Int: Int] = [:], firstCorrect: [Int: Int] = [:]
    var erased = 0

    mutating func append(text: String, arrival: Int, final: Bool) -> Int? {
        let words = normalizedWords(text)
        let index = arrivals.count
        arrivals.append(arrival)
        let common = prefixCount(words, previous)
        erased += previous.count - common
        stabilized =
            Array(stabilized.prefix(common)) + Array(repeating: index, count: words.count - common)
        previous = words
        let started =
            final ? ref.count : intervals?.prefix(while: { $0[0] < arrival }).count ?? ref.count
        var latest: Int?
        for (r, h) in align(Array(ref.prefix(started)), words, partial: !final).pairs {
            let exact = words[h] == ref[r]
            if exact && firstCorrect[r] == nil { firstCorrect[r] = index }
            if exact || intervals == nil || arrivals[stabilized[h]] > intervals![r][0] {
                if first[r] == nil { first[r] = index }
                latest = r
            }
        }
        return latest
    }
}

struct WordLatency: Codable {
    let word: String
    let onsetMs, endMs: Int
    let firstDisplayLagMs, stabilizedLagMs: Double?
    let firstDisplayAnyLatencyMs, firstCorrectDisplayLatencyMs, stabilizedCorrectLatencyMs: Double?
    let backlogFirstCorrectLatencyMs, backlogStabilizedCorrectLatencyMs: Double?
    let offlineAllWordsLatencyMs, observedFirstMs, observedCorrectMs: Double?
}

struct TrialResult: Codable {
    let trialId, day, durationMs, referenceWords, wordEdits, erasedWords, preOnsetChunks,
        preOnsetNonempty: Int
    let mode: Policy
    let encoderMode: String?
    let endPhysFootprintMb: Double?
    let backgroundedDuringTrial: Bool
    let reference, expectedText: String
    let expectedWer: Double
    let exactFinalTokens, exactFinalText: Bool
    let chunks: [Chunk]
    let words: [WordLatency]

    init(
        trial: Trial, policy: Policy, chunks: [Chunk], timeline: WordTimeline, binMs: Int,
        backgrounded: Bool, endPhysFootprintMb: Double? = nil, encoderMode: String? = nil
    ) {
        trialId = trial.trialId
        day = trial.day
        reference = trial.ref
        durationMs = trial.bins * binMs
        mode = policy
        self.encoderMode = encoderMode
        self.endPhysFootprintMb = endPhysFootprintMb
        backgroundedDuringTrial = backgrounded
        self.chunks = chunks
        referenceWords = timeline.ref.count
        let final = align(timeline.ref, timeline.previous)
        wordEdits = final.edits
        erasedWords = timeline.erased
        let onset = trial.wordIntervalsMs?.first?.first ?? -1
        let pre = chunks.dropLast().filter { $0.arrivalMs <= onset }
        preOnsetChunks = pre.count
        preOnsetNonempty = pre.filter { !normalizedWords($0.text).isEmpty }.count
        exactFinalTokens = chunks.last!.exactTokens
        expectedText = trial.referenceText[policy.rawValue]!
        expectedWer = trial.referenceWer[policy.rawValue]!
        exactFinalText = expectedText == chunks.last!.text
        var correct = [Int: Int]()
        for (r, h) in final.pairs where timeline.ref[r] == timeline.previous[h] {
            correct[r] = timeline.stabilized[h]
        }
        words = (trial.wordIntervalsMs ?? []).enumerated().map { r, interval in
            let end = Double(interval[1])
            func lag(_ i: Int?, _ key: KeyPath<Chunk, Double>) -> Double? {
                i.map { chunks[$0][keyPath: key] - end }
            }
            func observed(_ i: Int?) -> Double? { i.flatMap { chunks[$0].publishMs }.map { $0 - end } }
            let first = timeline.first[r]
            let exact = timeline.firstCorrect[r]
            let stable = correct[r]
            return WordLatency(
                word: timeline.ref[r], onsetMs: interval[0], endMs: interval[1],
                firstDisplayLagMs: first.map { Double(chunks[$0].arrivalMs) - end },
                stabilizedLagMs: stable.map { Double(chunks[$0].arrivalMs) - end },
                firstDisplayAnyLatencyMs: lag(first, \.completionMs),
                firstCorrectDisplayLatencyMs: lag(exact, \.completionMs),
                stabilizedCorrectLatencyMs: lag(stable, \.completionMs),
                backlogFirstCorrectLatencyMs: lag(exact, \.backlogCompletionMs),
                backlogStabilizedCorrectLatencyMs: lag(stable, \.backlogCompletionMs),
                offlineAllWordsLatencyMs: policy == .offline ? lag(0, \.completionMs) : nil,
                observedFirstMs: observed(first), observedCorrectMs: observed(stable))
        }
    }
}

struct Summary: Encodable, Identifiable {
    var id: Policy { mode }
    let mode: Policy
    let wer, expectedWer, normalizedErasure, realTimeFactor: Double
    let preOnsetHallucinationRate: Double?
    let exactTextChunks, exactTokenChunks, chunkCount, exactFinalTrials, exactTextTrials,
        trialCount: Int
    let werDeltaPp: Double
    let finalParityPassed: Bool
    let encodeMs, decodeMs, totalChunkMs, tokenStepMs: Percentiles
    let firstDisplayAnyLatencyMs, firstCorrectDisplayLatencyMs,
        stabilizedCorrectLatencyMs: Percentiles
    let observedFirstMs, observedCorrectMs, backlogFirstCorrectLatencyMs,
        backlogStabilizedCorrectLatencyMs: Percentiles
    let offlineAllWordsLatencyMs, offlineMatchedToLa3LatencyMs,
        offlineMatchedToUnconstrainedLatencyMs: Percentiles
    let overrunChunkCount: Int
    let maxOverrunMs: Double
    @Nullable var maxSleepJitterMs: Double?
    init(_ policy: Policy, _ rows: [TrialResult]) {
        mode = policy
        let runs = rows.filter { $0.mode == policy }
        let chunks = runs.flatMap(\.chunks)
        let words = runs.flatMap(\.words)
        let n = Double(runs.map(\.referenceWords).reduce(0, +))
        wer = Double(runs.map(\.wordEdits).reduce(0, +)) / n
        expectedWer = runs.reduce(0) { $0 + $1.expectedWer * Double($1.referenceWords) } / n
        normalizedErasure = Double(runs.map(\.erasedWords).reduce(0, +)) / n
        let pre = runs.map(\.preOnsetChunks).reduce(0, +)
        preOnsetHallucinationRate =
            pre == 0 ? nil : Double(runs.map(\.preOnsetNonempty).reduce(0, +)) / Double(pre)
        realTimeFactor =
            chunks.map(\.totalChunkMs).reduce(0, +) / Double(runs.map(\.durationMs).reduce(0, +))
        exactTextChunks = chunks.filter(\.exactText).count
        exactTokenChunks = chunks.filter(\.exactTokens).count
        chunkCount = chunks.count
        exactFinalTrials = runs.filter(\.exactFinalTokens).count
        trialCount = runs.count
        exactTextTrials = runs.filter(\.exactFinalText).count
        werDeltaPp = (wer - expectedWer) * 100
        finalParityPassed =
            exactFinalTrials == trialCount && exactTextTrials == trialCount && abs(werDeltaPp) < 1e-10
        encodeMs = Percentiles(chunks.map(\.encodeMs))
        decodeMs = Percentiles(chunks.map(\.decodeMs))
        totalChunkMs = Percentiles(chunks.map(\.totalChunkMs))
        tokenStepMs = Percentiles(chunks.flatMap(\.stepTimesMs))
        overrunChunkCount = chunks.filter { $0.overrunMs > 0 }.count
        maxOverrunMs = chunks.map(\.overrunMs).max() ?? 0
        maxSleepJitterMs = chunks.compactMap(\.sleepJitterMs).max()
        offlineAllWordsLatencyMs = Percentiles(words.compactMap(\.offlineAllWordsLatencyMs))
        func matched(_ livePolicy: Policy) -> Percentiles {
            var samples = [Double]()
            for offline in runs where offline.mode == .offline {
                guard
                    let live = rows.first(where: { $0.mode == livePolicy && $0.trialId == offline.trialId })
                else { continue }
                for (off, word) in zip(offline.words, live.words)
                where word.stabilizedCorrectLatencyMs != nil {
                    if let value = off.offlineAllWordsLatencyMs { samples.append(value) }
                }
            }
            return Percentiles(samples)
        }
        offlineMatchedToLa3LatencyMs = matched(.la3)
        offlineMatchedToUnconstrainedLatencyMs = matched(.unconstrained)
        firstDisplayAnyLatencyMs = Percentiles(words.compactMap(\.firstDisplayAnyLatencyMs))
        firstCorrectDisplayLatencyMs = Percentiles(words.compactMap(\.firstCorrectDisplayLatencyMs))
        stabilizedCorrectLatencyMs = Percentiles(words.compactMap(\.stabilizedCorrectLatencyMs))
        backlogFirstCorrectLatencyMs = Percentiles(words.compactMap(\.backlogFirstCorrectLatencyMs))
        backlogStabilizedCorrectLatencyMs = Percentiles(
            words.compactMap(\.backlogStabilizedCorrectLatencyMs))
        observedFirstMs = Percentiles(words.compactMap(\.observedFirstMs))
        observedCorrectMs = Percentiles(words.compactMap(\.observedCorrectMs))
    }
}
