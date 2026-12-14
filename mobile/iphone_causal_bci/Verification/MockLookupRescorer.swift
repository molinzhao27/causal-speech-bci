import CryptoKit
import Foundation

/// Validation-only inputs. Read only the two pinned T15 caches. In particular
/// the lookup never sees a trial ID, cue, neural frame, or fallback score.
struct ValidationBeamCache: Decodable {
    static let digest = "542793fa5be30e434166673d6898f37d2e99fac8228c90bf5fe033e620b6db3f"
    static let checkpoint = "de1ec049977a1040403bc26a1a8bda082ed725f8d427dba1d3470174fa6bf49b"
    struct Path: Decodable {
        let tokens: [Int]
        let text: String
        let raw_logp: Double
        var candidate: TurnRescoreCandidate { .init(tokens: tokens, rawLogProb: raw_logp, text: text) }
    }
    struct Trial: Decodable {
        let trial: Int
        let fold, ref: String
        let b8, b16: [Path]
        func beam(_ width: Int) -> [Path] { width == 8 ? b8 : b16 }
    }
    let rows: [Trial]
    let checkpoint_sha256: String
    private var bg = [String: Double]()
    private enum CodingKeys: CodingKey { case rows, checkpoint_sha256 }

    static func read(_ directory: URL) throws -> Self {
        func pinned<T: Decodable>(_ name: String, _ sha: String) throws -> T {
            let data = try Data(contentsOf: directory.appendingPathComponent(name))
            guard SHA256.hash(data: data).map({ String(format: "%02x", $0) }).joined() == sha else {
                throw BenchError("Expected the pinned soup3 validation export for \(name)")
            }
            return try JSONDecoder().decode(T.self, from: data)
        }
        var cache: Self = try pinned("soup3_nbest_b16_val.json", digest)
        cache.bg = try pinned("soup3_bg_logp.json", "73f642df8040f7703c294b48087481da7b7a58f409ebc0b1fa34984b87a26389")
        guard cache.checkpoint_sha256 == checkpoint, cache.rows.map(\.trial) == Array(0..<713) else {
            throw BenchError("Expected soup3 and all 713 validation trials")
        }
        return cache
    }

    func background(_ ids: [Int]) throws -> Double {
        guard let score = bg[String(describing: ids)], score.isFinite else {
            throw BenchError("Missing pinned Whisper background score")
        }
        return score
    }
}

/// Replay the PyTorch scorer over exactly the requested strings. Missing live
/// alternatives must be scored by the same model before an integration run.
final class MockLookupRescorer: ExternalTurnRescorer {
    let model: Qwen35Pack.Model
    let weightBytes: Int
    var modelName: String { model.rawValue }
    let values: [String: Double]
    private(set) var calls = 0
    var failNext: Error?

    init(model: Qwen35Pack.Model, values: [String: Double], weightBytes: Int = 0) {
        self.model = model
        self.values = values
        self.weightBytes = weightBytes
    }

    static func read(_ directory: URL) throws -> MockLookupRescorer {
        struct Texts: Decodable {
            let split, source: String
            let texts: [String]
        }
        struct Scores: Decodable {
            let split, source: String
            let model: Qwen35Pack.Model
            let format: Qwen35Format
            let scores: [Double]
        }
        func read<T: Decodable>(_ name: String) throws -> T {
            try JSONDecoder().decode(T.self, from: Data(contentsOf: directory.appendingPathComponent(name)))
        }
        // Each directory contains one model's reference. Allow the format
        // sweep to coexist with the app default, selected by the model name.
        let texts: Texts = try read("candidates.json")
        let source = ValidationBeamCache.digest
        guard texts.split == "val", texts.source == source, !texts.texts.isEmpty else {
            throw BenchError("Expected candidates from the pinned validation cache")
        }
        var scores: Scores?
        for name in ["spokenPrompt.json", "sentPeriod.json"] where
            FileManager.default.fileExists(atPath: directory.appendingPathComponent(name).path) {
            let file: Scores = try read(name)
            if file.format == file.model.config.format && name == file.format.rawValue + ".json" {
                scores = file
                break
            }
        }
        guard let scores, scores.source == source, scores.split == "val",
              scores.scores.count == texts.texts.count, Set(texts.texts).count == texts.texts.count else {
            throw BenchError("Expected matching Qwen3.5 validation scores")
        }
        var values = Dictionary(uniqueKeysWithValues: zip(texts.texts, scores.scores))
        let extraName = "live_scores.json"
        if FileManager.default.fileExists(atPath: directory.appendingPathComponent(extraName).path) {
            let extra: Texts = try read(extraName)
            let live: Scores = try read(extraName)
            guard live.model == scores.model, live.format == scores.format, live.source == source,
                  live.split == "val", live.scores.count == extra.texts.count else {
                throw BenchError("Live lookup model or validation provenance differs")
            }
            for (text, value) in zip(extra.texts, live.scores) {
                guard values.updateValue(value, forKey: text) == nil else {
                    throw BenchError("Refusing to overwrite a cached score")
                }
            }
        }
        return MockLookupRescorer(model: scores.model, values: values)
    }

    func score(candidates: [String], format: Qwen35Format) throws -> [Double] {
        if let failure = failNext { failNext = nil; throw failure }
        guard model.config.format == format else { throw BenchError("Wrong LM lookup format") }
        calls += 1
        return try candidates.map { text in
            guard let value = values[text], value.isFinite else {
                throw BenchError("Missing \(format.rawValue) validation score for '\(text)'")
            }
            return value
        }
    }
}
