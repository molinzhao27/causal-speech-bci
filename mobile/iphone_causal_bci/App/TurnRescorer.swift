import Foundation

#if QWEN35_METAL
// The standalone engine exports its own identical Qwen35Format.
extension Qwen35MetalEngine: ExternalTurnRescorer {}
#else
enum Qwen35Format: String, Codable {
    case rawLower, sentPeriod, spokenPrompt
}
#endif

/// Receives only normalized hypotheses. Neither neural samples, cue text nor a
/// preceding partner message are available to the language model.
protocol ExternalTurnRescorer: AnyObject {
    var modelName: String { get }
    var weightBytes: Int { get }
    func score(candidates: [String], format: Qwen35Format) throws -> [Double]
}

protocol IncrementalTurnRescorer: ExternalTurnRescorer {
    func resetTurn()
    func prefillPrefix(committedWords: [String], format: Qwen35Format) throws
    func scoreIncremental(candidates: [String], format: Qwen35Format, includeSuffix: Bool,
                          commitCommittedWords: [String]?) throws -> [Double]
}

#if QWEN35_METAL
extension Qwen35PrefixSession: IncrementalTurnRescorer {
    func score(candidates: [String], format: Qwen35Format) throws -> [Double] {
        try score(candidates: candidates, format: format, includeSuffix: true, commitCommittedWords: nil)
    }

    func scoreIncremental(candidates: [String], format: Qwen35Format, includeSuffix: Bool,
                          commitCommittedWords: [String]?) throws -> [Double] {
        try score(candidates: candidates, format: format, includeSuffix: includeSuffix,
                  commitCommittedWords: commitCommittedWords)
    }
}
#endif

struct LiveRescoreConfig: Equatable {
    var format: Qwen35Format
    var lambda, beta: Double
    var hysteresisDelta: Double = 0.15
    var commitConfidence: Double = 0.75

    static let qwen08B = Self(format: .spokenPrompt, lambda: 0.60, beta: 0.0)
    static let qwen2B = Self(format: .sentPeriod, lambda: 0.60, beta: 0.0)

    func validate() throws {
        guard lambda.isFinite, lambda >= 0, beta.isFinite,
              hysteresisDelta.isFinite, hysteresisDelta >= 0,
              commitConfidence.isFinite, commitConfidence > 0, commitConfidence <= 1
        else { throw BenchError("Invalid live scoring settings.") }
    }
}

struct LiveRescoreCandidate {
    let hypothesis: V2dHypothesis
    let acousticTailSum: Double
    let text: String
}

struct LiveRescoreDecision {
    let hypothesis: V2dHypothesis
    let acceptedRewrite: Bool
    let bypassedAcousticHysteresis: Bool
    let candidateCount: Int
    let lmMs: Double
}

final class LiveIncrementalRescorer {
    let config: LiveRescoreConfig
    let lm: IncrementalTurnRescorer

    init(config: LiveRescoreConfig, lm: IncrementalTurnRescorer) throws {
        try config.validate()
        self.config = config
        self.lm = lm
    }

    static func deduplicate(_ candidates: [LiveRescoreCandidate]) throws -> [LiveRescoreCandidate] {
        // Use the same path deduplication, log marginal and tie order as at
        // release. Recover the representative's original stop and token scores.
        let finished = candidates.filter { $0.hypothesis.stop != nil }
        let paths = try TurnRescorer.deduplicate(finished.map {
            .init(tokens: $0.hypothesis.ids, rawLogProb: $0.acousticTailSum, text: $0.text)
        })
        return paths.map { path in
            let representative = finished.first { $0.hypothesis.ids == path.tokens }!
            return .init(hypothesis: representative.hypothesis, acousticTailSum: path.rawLogProb, text: path.text)
        }
    }

    func select(candidates: [LiveRescoreCandidate], committed: [Int], committedWords: [String],
                currentDisplay: [Int], currentDisplayText: String?,
                displayTailAcoustic: (() throws -> Double)?) throws -> LiveRescoreDecision? {
        try Task.checkCancellation()
        let paths = try Self.deduplicate(candidates)
        guard let first = paths.first else { return nil }
        guard paths.allSatisfy({ $0.hypothesis.ids.starts(with: committed) &&
                                $0.hypothesis.logProbs.count == $0.hypothesis.ids.count })
        else { throw BenchError("Invalid live beam prefix or token scores.") }

        let oldWords = currentDisplayText.map(normalizedWords) ?? []
        let words = paths.map { $0.text.split(separator: " ").map(String.init) }
        let compareDisplay = !oldWords.isEmpty && currentDisplay.starts(with: committed)
            && words.contains { !$0.starts(with: oldWords) }
        if paths.count == 1 && !compareDisplay {
            return .init(hypothesis: first.hypothesis, acceptedRewrite: true,
                         bypassedAcousticHysteresis: false, candidateCount: 1, lmMs: 0)
        }

        // A missing display is a comparator only. Score it in the same batch,
        // but never include it in the beam posterior or the candidate count.
        var texts = paths.map(\.text)
        let displayText = oldWords.joined(separator: " ")
        let displayIndex = texts.firstIndex(of: displayText)
        var displayAcoustic: Double?
        if compareDisplay, displayIndex == nil, let displayTailAcoustic {
            displayAcoustic = try displayTailAcoustic()
            texts.append(displayText)
        }
        let start = clockMs()
        let scores = try lm.scoreIncremental(candidates: texts, format: config.format, includeSuffix: false,
                                             commitCommittedWords: committedWords)
        let lmMs = clockMs() - start
        try Task.checkCancellation()
        guard scores.count == texts.count else { throw BenchError("Incomplete live scores.") }
        func jointScore(_ acoustic: Double, _ index: Int, _ count: Int) throws -> Double {
            let value = acoustic + config.lambda * scores[index] + config.beta * Double(count)
            guard value.isFinite else { throw BenchError("Nonfinite live score.") }
            return value
        }
        let joint = try paths.indices.map { try jointScore(paths[$0].acousticTailSum, $0, words[$0].count) }
        let winner = joint.indices.max { joint[$0] < joint[$1] }!
        let best = paths[winner].hypothesis
        let displayJoint = try displayIndex.map { joint[$0] }
            ?? displayAcoustic.map { try jointScore($0, paths.count, oldWords.count) }
        if compareDisplay && !words[winner].starts(with: oldWords) {
            let length = max(1, best.ids.count - committed.count + 1)
            guard let displayJoint, (joint[winner] - displayJoint) / Double(length) >= config.hysteresisDelta else {
                return .init(hypothesis: displayIndex.map { paths[$0].hypothesis } ?? best,
                             acceptedRewrite: false, bypassedAcousticHysteresis: true,
                             candidateCount: paths.count, lmMs: lmMs)
            }
        }

        // Once a path diverges it contributes no mass to any longer prefix.
        let weights = joint.map { exp($0 - joint[winner]) }
        let total = weights.reduce(0, +)
        var logProbs = best.logProbs
        var matching = Array(paths.indices)
        for t in committed.count..<best.ids.count {
            matching.removeAll {
                let ids = paths[$0].hypothesis.ids
                return ids.count <= t || ids[t] != best.ids[t]
            }
            let mass = matching.reduce(0.0) { $0 + weights[$1] } / total
            logProbs[t] = max(logProbs[t], log(max(mass, 1e-12)))
        }
        return .init(hypothesis: V2dHypothesis(ids: best.ids, logProbs: logProbs, stop: best.stop),
                     acceptedRewrite: true, bypassedAcousticHysteresis: true,
                     candidateCount: paths.count, lmMs: lmMs)
    }
}

struct TurnRescoreConfig: Equatable {
    var format: Qwen35Format
    var beam: Int
    var gamma, lambda, beta: Double
    /// nil selects MAP. Positive temperatures minimize posterior word edits.
    var mbrTemperature: Double?

    static let qwen08B = Self(format: .spokenPrompt, beam: 8, gamma: 0.15, lambda: 0.60, beta: 3.0)
    static let qwen2B = Self(format: .sentPeriod, beam: 16, gamma: 0.22, lambda: 0.60, beta: -1.0)

    func validate() throws {
        guard (beam == 8 || beam == 16), gamma.isFinite, lambda.isFinite, beta.isFinite,
              mbrTemperature.map({ $0.isFinite && $0 > 0 }) ?? true
        else { throw BenchError("Invalid turn-end scoring settings.") }
    }
}

/// Tokens omit the prompt and EOS. Both Whisper scores include the EOS decision
/// and use allowed-vocabulary log softmax, with no length penalty.
struct TurnRescoreCandidate: Equatable {
    let tokens: [Int]
    let rawLogProb: Double
    let text: String
}

struct TurnRescoreResult: Equatable {
    var liveText: String
    var whisperTop1: String
    var winningText: String
    let candidateCount: Int
    let nBestMs, ilmeMs, lmMs, totalMs: Double
    var changed: Bool { liveText != winningText }
    var whisperMs: Double { nBestMs + ilmeMs }
}

/// Keep the timing and text payload out of every ordinary streaming update.
/// The prediction and its released bubble share one immutable allocation.
enum TurnRescoreOutcome: Equatable {
    indirect case scored(TurnRescoreResult)
    case unavailable

    var result: TurnRescoreResult? {
        if case let .scored(result) = self { return result }
        return nil
    }
}

/// A single inference owner serializes both scorers. The encoder prepares its
/// 64-bin background once, before a take, and lends its live KV at a release.
protocol WhisperTurnScorer: AnyObject {
    func nBest(beam: Int) throws -> [TurnRescoreCandidate]
    func backgroundLogProbs(_ paths: [[Int]]) throws -> [Double]
}

#if SIRLOIN_METAL
extension MetalTurnSearch: WhisperTurnScorer {
    func nBest(beam: Int) throws -> [TurnRescoreCandidate] {
        try finishedPaths(beam: beam).map { .init(tokens: $0.tokens, rawLogProb: $0.rawLogProb, text: $0.text) }
    }
}
#endif

final class TurnRescorer {
    let config: TurnRescoreConfig
    let whisper: WhisperTurnScorer
    let lm: ExternalTurnRescorer

    init(config: TurnRescoreConfig, whisper: WhisperTurnScorer, lm: ExternalTurnRescorer) throws {
        try config.validate()
        self.config = config
        self.whisper = whisper
        self.lm = lm
    }

    /// Match the validation protocol. Marginalize distinct tokenizations in
    /// acoustic probability space, but subtract the background of the strongest
    /// individual path. Keep first occurrence order for deterministic ties.
    static func deduplicate(_ paths: [TurnRescoreCandidate]) throws -> [TurnRescoreCandidate] {
        var index = [String: Int]()
        var best = [TurnRescoreCandidate]()
        var sums = [Double]()
        var seen = Set<[Int]>()
        for path in paths {
            guard path.rawLogProb.isFinite else { throw BenchError("Invalid Whisper score.") }
            guard seen.insert(path.tokens).inserted else { continue }
            let text = normalizedWords(path.text).joined(separator: " ")
            guard !text.isEmpty else { continue } // Never erase a visible turn with an empty EOS.
            if let i = index[text] {
                let a = sums[i], b = path.rawLogProb
                sums[i] = max(a, b) + log1p(exp(-abs(a - b)))
                if b > best[i].rawLogProb { best[i] = .init(tokens: path.tokens, rawLogProb: b, text: text) }
            } else {
                index[text] = best.count
                best.append(.init(tokens: path.tokens, rawLogProb: path.rawLogProb, text: text))
                sums.append(path.rawLogProb)
            }
        }
        return zip(best, sums).map { TurnRescoreCandidate(tokens: $0.tokens, rawLogProb: $1, text: $0.text) }
    }

    // MBR needs distances only. Remove the shared prefix and suffix, then
    // reuse one DP row across all 120 pairs of a 16-path beam.
    static func wordEdits(_ a: [Substring], _ b: [Substring], row: inout [Int]) -> Int {
        var start = 0, m = a.count, n = b.count
        while start < min(m, n) && a[start] == b[start] { start += 1 }
        while start < min(m, n) && a[m - 1] == b[n - 1] { m -= 1; n -= 1 }
        if start == min(m, n) { return max(m, n) - start }
        for j in start...n { row[j] = j - start }
        for i in start..<m {
            var diagonal = row[start]
            row[start] += 1
            for j in start..<n {
                let previous = row[j + 1]
                row[j + 1] = a[i] == b[j] ? diagonal : 1 + min(diagonal, previous, row[j])
                diagonal = previous
            }
        }
        return row[n]
    }

    static func winner(_ candidates: [TurnRescoreCandidate], background: [Double],
                       external: [Double], config: TurnRescoreConfig) throws -> Int {
        try config.validate()
        guard !candidates.isEmpty, candidates.count == background.count, candidates.count == external.count
        else { throw BenchError("Incomplete turn-end scores.") }
        let words = candidates.map { $0.text.split(separator: " ") }
        var scores = [Double]()
        for i in candidates.indices {
            let score = candidates[i].rawLogProb - config.gamma * background[i]
                + config.lambda * external[i] + config.beta * Double(words[i].count)
            guard score.isFinite else { throw BenchError("Nonfinite turn-end score.") }
            scores.append(score)
        }
        let top = scores.indices.max { scores[$0] < scores[$1] }!
        guard let temperature = config.mbrTemperature, scores.count > 1 else { return top }
        // The common posterior normalizer cancels when minimizing risk.
        let mass = scores.map { exp(($0 - scores[top]) / temperature) }
        var risk = [Double](repeating: 0, count: scores.count)
        var row = [Int](repeating: 0, count: 1 + (words.map(\.count).max() ?? 0))
        for i in scores.indices {
            for j in 0..<i {
                let edits = Double(wordEdits(words[i], words[j], row: &row))
                risk[i] += edits * mass[j]
                risk[j] += edits * mass[i]
            }
        }
        return risk.indices.min { risk[$0] < risk[$1] }!
    }

    func rescore(liveText: String) throws -> TurnRescoreResult? {
        try Task.checkCancellation()
        let start = clockMs()
        let paths = try whisper.nBest(beam: config.beam)
        let candidates = try Self.deduplicate(paths)
        guard !candidates.isEmpty else { return nil }
        let searched = clockMs()
        try Task.checkCancellation()
        let background = try whisper.backgroundLogProbs(candidates.map(\.tokens))
        let subtracted = clockMs()
        try Task.checkCancellation()
        let scores = try lm.score(candidates: candidates.map(\.text), format: config.format)
        let scored = clockMs()
        try Task.checkCancellation()
        let index = try Self.winner(candidates, background: background, external: scores, config: config)
        return TurnRescoreResult(liveText: liveText, whisperTop1: candidates[0].text,
            winningText: candidates[index].text, candidateCount: candidates.count,
            nBestMs: searched - start, ilmeMs: subtracted - searched, lmMs: scored - subtracted,
            totalMs: clockMs() - start)
    }
}

/// Lightweight discovery only. The engine validates tensor layout and digests
/// when the user opts in. Never map weights or tokenize in a settings view.
struct Qwen35Pack: Equatable {
    enum Model: String, Decodable {
        case small = "Qwen/Qwen3.5-0.8B-Base"
        case large = "Qwen/Qwen3.5-2B-Base"

        var config: TurnRescoreConfig { self == .small ? .qwen08B : .qwen2B }
        var label: String { self == .small ? "Qwen3.5-0.8B" : "Qwen3.5-2B" }
    }

    let directory: URL
    let model: Model
    let weightBytes: Int

    var subtitle: String {
        model.label + " · " + ByteCountFormatter.string(fromByteCount: Int64(weightBytes), countStyle: .file)
    }

    static func available(in documents: URL = .documentsDirectory, resources: URL? = Bundle.main.resourceURL) -> [Self] {
        var byModel = [Model: Self]()
        for root in [resources, documents].compactMap({ $0 }) {
            for folder in ["Qwen35", "Qwen35-0.8B", "Qwen35-2B", "Qwen35-0.8B-Base-W8", "Qwen35-2B-Base-W8"] {
                if let pack = try? inspect(root.appendingPathComponent(folder, isDirectory: true)),
                   byModel[pack.model] == nil {
                    byModel[pack.model] = pack
                }
            }
        }
        return [Model.small, Model.large].compactMap { byModel[$0] }
    }

    static func installed(in documents: URL = .documentsDirectory, resources: URL? = Bundle.main.resourceURL) -> Self? {
        available(in: documents, resources: resources).first
    }

    static func inspect(_ directory: URL) throws -> Self {
        struct Header: Decodable {
            let schema, weightBytes: Int
            let modelName: Model
        }
        let scoped = directory.startAccessingSecurityScopedResource()
        defer { if scoped { directory.stopAccessingSecurityScopedResource() } }
        func size(_ name: String) throws -> Int {
            let url = directory.appendingPathComponent(name)
            let attrs = try url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            guard attrs.isRegularFile == true, let bytes = attrs.fileSize, bytes > 0
            else { throw BenchError("Incomplete Qwen3.5 pack.") }
            return bytes
        }
        let name = "qwen35_manifest.json"
        guard try size(name) <= 1_048_576,
              let header = try? JSONDecoder().decode(Header.self, from: Data(contentsOf: directory.appendingPathComponent(name))),
              header.schema == 1, try size("qwen35_weights.bin") == header.weightBytes,
              try size("qwen35_tokenizer.json") > 0
        else { throw BenchError("Choose a complete Qwen3.5 Base model folder.") }
        return .init(directory: directory, model: header.modelName, weightBytes: header.weightBytes)
    }

    func load() throws -> ExternalTurnRescorer {
        try loadIncremental()
    }

    func loadIncremental() throws -> IncrementalTurnRescorer {
        #if QWEN35_METAL
        return try Qwen35MetalEngine(directory: directory).makePrefixSession()
        #else
        throw BenchError("This build does not include the Qwen3.5 engine. Turn-end scoring is off.")
        #endif
    }
}
