// Run with --val-only. See the endpoint verification section in the kit README.
// No path to validation scores, fixtures or reference text enters the app target.
import Foundation

@main
struct TurnRescoreTests {
    private static var checks = 0
    static func check(_ ok: Bool, _ label: String) throws {
        guard ok else { throw BenchError("Turn-end check failed: \(label)") }
        checks += 1
    }

    static func rejects(_ label: String, _ action: () throws -> Void) throws {
        do { try action() } catch { checks += 1; return }
        throw BenchError("Expected rejection: \(label)")
    }

    struct Arguments {
        var cache, lookup, pack, capture, scoreCued: URL?
        var expectedLive: String?
        var replay = false, exportKV = false, exportLogits = false, allCued = false
        var iterations = 0

        init(_ input: [String]) throws {
            let usage = BenchError("Expected --val-only [--cache DIR] [--lookup DIR | --pack DIR] [--replay [--expect-live SHA256]] [--capture DIR [--all-cued | --iterations N --export-kv --export-logits] | --score-cued DIR]")
            var args = input.makeIterator()
            guard args.next() == "--val-only" else { throw usage }
            while let key = args.next() {
                switch key {
                case "--replay": replay = true
                case "--export-kv": exportKV = true
                case "--export-logits": exportLogits = true
                case "--all-cued": allCued = true
                case "--expect-live":
                    guard let sha = args.next(), sha.utf8.count == 64, sha.allSatisfy(\.isHexDigit) else { throw usage }
                    expectedLive = sha.lowercased()
                case "--iterations":
                    guard let n = args.next().flatMap(Int.init), (1...1000).contains(n) else { throw usage }
                    iterations = n
                case "--cache", "--lookup", "--pack", "--capture", "--score-cued":
                    guard let arg = args.next(), !arg.hasPrefix("--") else { throw usage }
                    let dir = URL(fileURLWithPath: arg, isDirectory: true)
                    switch key {
                    case "--cache": cache = dir
                    case "--lookup": lookup = dir
                    case "--pack": pack = dir
                    case "--score-cued": scoreCued = dir
                    default: capture = dir
                    }
                default: throw usage
                }
            }
            guard (lookup == nil || pack == nil), (pack == nil || replay || scoreCued != nil),
                  (scoreCued == nil || cache != nil && pack != nil && !replay && capture == nil),
                  (expectedLive == nil || replay),
                  (!replay || lookup != nil || pack != nil),
                  (!allCued || capture != nil && !exportKV && !exportLogits && iterations == 0),
                  (capture == nil || cache != nil), (!exportKV && !exportLogits && iterations == 0 || capture != nil),
                  (lookup == nil || replay || cache != nil) else { throw usage }
        }
    }

    private final class FixedWhisper: WhisperTurnScorer {
        var paths: [TurnRescoreCandidate] = []
        var scored = [[Int]]()
        var width: Int?
        func nBest(beam: Int) -> [TurnRescoreCandidate] { width = beam; return paths }
        func backgroundLogProbs(_ paths: [[Int]]) -> [Double] {
            scored = paths
            return paths.map { _ in -4 }
        }
    }

    private static func math() throws {
        let cfg = TurnRescoreConfig.qwen08B, large = TurnRescoreConfig.qwen2B
        try check(cfg.format == .spokenPrompt && cfg.beam == 8 && cfg.gamma == 0.15 &&
                  cfg.lambda == 0.6 && cfg.beta == 3 && cfg.mbrTemperature == nil, "0.8B defaults")
        try check(large.format == .sentPeriod && large.beam == 16 && large.gamma == 0.22 &&
                  large.lambda == 0.6 && large.beta == -1 && large.mbrTemperature == nil, "2B defaults")
        let whisper = FixedWhisper()
        let lm = MockLookupRescorer(model: .small, values: ["left": -8, "right": -1])
        let scorer = try TurnRescorer(config: cfg, whisper: whisper, lm: lm)
        let first = TurnRescoreCandidate(tokens: [1], rawLogProb: -1002, text: " LEFT.")
        whisper.paths = [first, .init(tokens: [4], rawLogProb: -1003, text: "right"),
                         .init(tokens: [2, 3], rawLogProb: -1000, text: "left!"), first,
                         .init(tokens: [], rawLogProb: 0, text: " ")]
        let paths = try TurnRescorer.deduplicate(whisper.paths)
        try check(paths.map(\.text) == ["left", "right"], "text normalization and first occurrence order")
        try check(paths[0].tokens == [2, 3] && abs(paths[0].rawLogProb - (-1000 + log1p(exp(-2.0)))) < 1e-12,
                  "underflow-safe marginal and strongest background representative, once per path")
        let result = try scorer.rescore(liveText: "left")
        try check(result?.winningText == "right" && result?.changed == true && result?.whisperTop1 == "left",
                  "external score and visible correction")
        try check(result?.candidateCount == 2 && whisper.scored == [[2, 3], [4]] && whisper.width == 8 &&
                  lm.calls == 1, "one batched call per scorer")
        try check(try scorer.rescore(liveText: "right")?.changed == false, "compare winner to actual live text")
        whisper.paths = [.init(tokens: [], rawLogProb: 0, text: "")]
        try check(try scorer.rescore(liveText: "right") == nil && lm.calls == 2, "empty EOS cannot erase a turn")
        try rejects("missing lookup") { _ = try lm.score(candidates: ["other"], format: .spokenPrompt) }
        try rejects("wrong format") { _ = try lm.score(candidates: ["left"], format: .sentPeriod) }
        try rejects("nonfinite path") {
            _ = try TurnRescorer.deduplicate([.init(tokens: [0], rawLogProb: .nan, text: "bad")])
        }
        var neutral = TurnRescoreConfig(format: .rawLower, beam: 8, gamma: 0, lambda: 1, beta: 0)
        let words = ["a", "a b", "a b c"].enumerated().map {
            TurnRescoreCandidate(tokens: [$0.offset], rawLogProb: 0, text: $0.element)
        }
        let zero = [0.0, 0, 0]
        func best(_ cfg: TurnRescoreConfig, _ lm: [Double], _ bg: [Double]) throws -> Int {
            try TurnRescorer.winner(words, background: bg, external: lm, config: cfg)
        }
        let lp = [0.40, 0.35, 0.25].map { log($0) }
        try check(try best(neutral, lp, zero) == 0, "MAP")
        try check(try best(neutral, zero, zero) == 0, "deterministic first tie")
        neutral.mbrTemperature = 1
        try check(try best(neutral, lp, zero) == 1, "LM posterior mean word edit risk")
        neutral.mbrTemperature = 0.01
        try check(try best(neutral, lp, zero) == 0, "cold posterior")
        try check(try best(cfg, zero, zero) == 2, "word bonus")
        try check(try best(large, zero, zero) == 0, "word penalty")
        try check(try best(large, zero, [-1, -2, -20]) == 2, "subtract internal language score")
        // Exhaust every pair of short strings with repeats, insertions and
        // shared suffixes. The full aligner computes an independent edit path.
        let strings = (1..<32).map { String($0, radix: 2).dropFirst().map { String($0) } }
        var scratch = [Int](repeating: -1, count: 5)
        for a in strings {
            for b in strings {
                let count = TurnRescorer.wordEdits(a.map { $0[...] }, b.map { $0[...] }, row: &scratch)
                try check(count == align(a, b).edits, "rolling word-edit distance")
            }
        }
        try rejects("invalid LM count") { _ = try best(cfg, [], zero) }
        try rejects("invalid background count") { _ = try best(cfg, zero, [0]) }
        try rejects("nonfinite LM") { _ = try best(cfg, [0, .infinity, 0], zero) }
        for bad in [0.0, -1, .infinity, .nan] {
            neutral.mbrTemperature = bad
            try rejects("invalid temperature") { try neutral.validate() }
        }
        neutral = cfg
        neutral.beam = 3
        try rejects("invalid width") { try neutral.validate() }
    }

    private static func discovery() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        let bundled = root.appendingPathComponent("Bundle", isDirectory: true)
        let documents = root.appendingPathComponent("Documents", isDirectory: true)
        defer { try? fm.removeItem(at: root) }
        func install(_ root: URL, _ model: Qwen35Pack.Model, _ count: Int) throws -> URL {
            let dir = root.appendingPathComponent("Qwen35", isDirectory: true)
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            let header: [String: Any] = ["schema": 1, "weightBytes": count, "modelName": model.rawValue]
            try JSONSerialization.data(withJSONObject: header).write(to: dir.appendingPathComponent("qwen35_manifest.json"))
            try Data(count: count).write(to: dir.appendingPathComponent("qwen35_weights.bin"))
            try Data("{}".utf8).write(to: dir.appendingPathComponent("qwen35_tokenizer.json"))
            return dir
        }
        func select() -> Qwen35Pack? { Qwen35Pack.installed(in: documents, resources: bundled) }
        try check(!StudioConfiguration().useTurnRescore && select() == nil, "fresh install is off")
        let picked = try install(documents, .large, 512)
        try check(try Qwen35Pack.inspect(picked) == select() && select()?.weightBytes == 512, "folder and documents")
        let included = try install(bundled, .small, 127)
        try check(select()?.model == .small && select()?.subtitle.contains("0.8B") == true, "bundled preference")
        let config = StudioConfiguration.installed(index: "unused", in: documents, resources: bundled)
        try check(!config.useTurnRescore && config.turnPack != nil && config.activeTurnPack == nil, "discovery cannot opt in")
        try Data(count: 1).write(to: included.appendingPathComponent("qwen35_weights.bin"))
        try check(select()?.model == .large, "incomplete bundle falls through")
        try fm.removeItem(at: picked.appendingPathComponent("qwen35_tokenizer.json"))
        try check(select() == nil, "missing tokenizer")
        try Data(count: 127).write(to: included.appendingPathComponent("qwen35_weights.bin"))
        let header = included.appendingPathComponent("qwen35_manifest.json")
        try JSONSerialization.data(withJSONObject: ["schema": 1, "modelName": "Other", "weightBytes": 127])
            .write(to: header)
        try check(select() == nil, "unknown pack cannot select model settings")
        try Data(count: 1_048_577).write(to: header)
        try rejects("oversized manifest") { _ = try Qwen35Pack.inspect(included) }
        try rejects("no explicit validation flag") { _ = try Arguments([]) }
        try rejects("lookup and pack cannot both supply scores") {
            _ = try Arguments(["--val-only", "--lookup", "a", "--pack", "b", "--replay"])
        }
        try rejects("no unbounded full-cohort traces") {
            _ = try Arguments(["--val-only", "--cache", "a", "--capture", "b", "--all-cued", "--export-logits"])
        }
        try rejects("packed validation needs the pinned trial order and a real engine") {
            _ = try Arguments(["--val-only", "--lookup", "a", "--score-cued", "b"])
        }
    }

    private final class MockIncrementalRescorer: IncrementalTurnRescorer {
        let modelName = "Mock incremental", weightBytes = 0
        var resetCalls = 0, prefillCalls = 0, scoreCalls = 0
        var lastCommittedWords: [String]?
        var lastIncludeSuffix: Bool?
        var lastCandidates = [String]()
        var values = [Bool: [String: Double]]()

        func resetTurn() {
            resetCalls += 1
            lastCommittedWords = nil
        }

        func prefillPrefix(committedWords: [String], format: Qwen35Format) {
            prefillCalls += 1
            lastCommittedWords = committedWords
        }

        func score(candidates: [String], format: Qwen35Format) throws -> [Double] {
            try scoreIncremental(candidates: candidates, format: format, includeSuffix: true,
                                 commitCommittedWords: nil)
        }

        func scoreIncremental(candidates: [String], format: Qwen35Format, includeSuffix: Bool,
                              commitCommittedWords: [String]?) throws -> [Double] {
            scoreCalls += 1
            lastIncludeSuffix = includeSuffix
            lastCommittedWords = commitCommittedWords
            lastCandidates = candidates
            return try candidates.map { text in
                guard let score = values[includeSuffix]?[text] else {
                    throw BenchError("Missing mock score for \(text), suffix \(includeSuffix)")
                }
                return score
            }
        }
    }

    private static func incremental() throws {
        let config = LiveRescoreConfig.qwen08B
        for (cfg, format) in [(config, Qwen35Format.spokenPrompt), (.qwen2B, .sentPeriod)] {
            try cfg.validate()
            try check(cfg.format == format && cfg.lambda == 0.6 && cfg.beta == 0 &&
                      cfg.hysteresisDelta == 0.15 && cfg.commitConfidence == 0.75, "live defaults \(format)")
        }
        for (key, invalid) in [(\LiveRescoreConfig.lambda, [-1.0, .nan]), (\.beta, [.nan]),
                               (\.hysteresisDelta, [-0.1, .nan]), (\.commitConfidence, [0, 1.01, .nan])] {
            for value in invalid {
                var bad = config
                bad[keyPath: key] = value
                try rejects("invalid live \(key)") { try bad.validate() }
            }
        }

        let tokenizer = BPETokenizer(bytes: ["also", "ozone", " depletion", " layer", "the ", " OZONE depletion!"].map {
            Data($0.utf8)
        }, cleanup: false)
        let ozone = V2dHypothesis(ids: [1, 2], logProbs: [log(0.55), -1], stop: .wait)
        let also = V2dHypothesis(ids: [0, 2], logProbs: [log(0.45), -0.5], stop: .eos)
        let layer = V2dHypothesis(ids: [1, 3], logProbs: [log(0.55), -1.5], stop: .wait)
        func path(_ hyp: V2dHypothesis, _ sum: Double) -> LiveRescoreCandidate {
            .init(hypothesis: hyp, acousticTailSum: sum, text: tokenizer.text(hyp.ids))
        }
        let weak = path(.init(ids: [5], logProbs: [-1], stop: .eos), -1002)
        let unfinished = path(.init(ids: [1], logProbs: [0]), 0)
        let merged = try LiveIncrementalRescorer.deduplicate([unfinished, weak, path(also, -1001),
                                                             path(ozone, -1000), weak])
        try check(merged.map(\.text) == ["ozone depletion", "also depletion"], "only finished normalized paths")
        try check(merged[0].hypothesis.ids == ozone.ids && merged[0].hypothesis.stop == ozone.stop &&
                  merged[0].hypothesis.logProbs == ozone.logProbs &&
                  abs(merged[0].acousticTailSum - (-1000 + log1p(exp(-2.0)))) < 1e-12,
                  "live log marginal counts each path once and preserves the strongest hypothesis")

        let lm = MockIncrementalRescorer()
        let scorer = try LiveIncrementalRescorer(config: config, lm: lm)
        // Without the WAIT term the shorter tail wins (-0.2 vs -0.5).
        // The already committed token and length-normalized rank are excluded.
        let short = LiveBeamCandidate(hypothesis: .init(ids: [4, 1], logProbs: [-9, -0.2], stop: .wait),
                                      stopLogProb: -4, rankScore: -1, committedCount: 1)
        let long = LiveBeamCandidate(hypothesis: .init(ids: [4, 1, 2], logProbs: [-9, -0.2, -0.3], stop: .eos),
                                     stopLogProb: -0.1, rankScore: -2, committedCount: 1)
        try check(abs(short.acousticTailSum + 4.2) < 1e-12 && abs(long.acousticTailSum + 0.6) < 1e-12,
                  "preserve exact stop evidence in acoustic tail")
        lm.values[false] = ["the ozone": -1, "the ozone depletion": -1]
        let stopped = try scorer.select(candidates: [short, long].map { path($0.hypothesis, $0.acousticTailSum) },
                                        committed: [4], committedWords: ["the"], currentDisplay: [],
                                        currentDisplayText: nil, displayTailAcoustic: nil)
        try check(stopped?.hypothesis.ids == long.hypothesis.ids && lm.lastCommittedWords == ["the"] &&
                  lm.lastIncludeSuffix == false, "stop evidence prevents premature truncation")

        // The current display is missing from the beam. Its acoustic score
        // leads by 0.78 nats, but the LM favors the correction by 16.26.
        lm.values[false] = ["ozone depletion": -1, "ozone layer": -12, "also depletion": -17.26]
        let before = lm.scoreCalls
        var forced = 0
        let correction = try scorer.select(candidates: [path(ozone, -2.78), path(layer, -3)],
            committed: [], committedWords: [], currentDisplay: also.ids, currentDisplayText: "also depletion",
            displayTailAcoustic: { forced += 1; return -2 })
        try check(correction?.acceptedRewrite == true && correction?.bypassedAcousticHysteresis == true &&
                  correction?.hypothesis.ids == ozone.ids && correction?.candidateCount == 2,
                  "joint score rewrites also depletion to ozone depletion")
        try check(lm.scoreCalls == before + 1 && forced == 1 && lm.lastIncludeSuffix == false &&
                  lm.lastCandidates == ["ozone depletion", "ozone layer", "also depletion"],
                  "missing display joins the same open-ended LM batch")

        // A 0.36 nat gain over two tokens and a stop is only 0.12 per token.
        lm.values[false] = ["ozone depletion": -1, "also depletion": -2.9]
        let noisy = try scorer.select(candidates: [path(also, -2), path(ozone, -2.78)],
            committed: [], committedWords: [], currentDisplay: also.ids, currentDisplayText: "also depletion",
            displayTailAcoustic: { throw BenchError("Forced an in-beam display") })
        try check(noisy?.acceptedRewrite == false && lm.lastIncludeSuffix == false &&
                  lm.lastCandidates == ["also depletion", "ozone depletion"], "reject small joint rewrite gain")

        // No individual path clears 0.75. Only the shared first token has
        // enough posterior mass (0.60 + 0.38) to commit after three updates.
        lm.values[false] = ["ozone depletion": log(0.60) / config.lambda,
                            "ozone layer": log(0.38) / config.lambda, "also depletion": log(0.02) / config.lambda]
        guard let decision = try scorer.select(candidates: [path(ozone, -3), path(layer, -3), path(also, -3)],
            committed: [], committedWords: [], currentDisplay: [], currentDisplayText: nil, displayTailAcoustic: nil)
        else { throw BenchError("Missing joint live decision") }
        let winner = decision.hypothesis
        try check(lm.lastIncludeSuffix == false && winner.ids == ozone.ids && winner.logProbs.count == 2 &&
                  ozone.logProbs[0] < log(0.75) && winner.logProbs[0] >= log(0.75) &&
                  abs(winner.logProbs[0] - log(0.98)) < 1e-12 && abs(winner.logProbs[1] - log(0.60)) < 1e-12,
                  "posterior follows complete prefixes, including before and after divergence")
        var joint = V2dDisplay(.confidence), raw = V2dDisplay(.confidence)
        for step in 1...3 {
            try raw.update(ozone, final: false, tokenizer: tokenizer) { _ in 0 }
            try joint.update(winner, final: false, tokenizer: tokenizer) { _ in 0 }
            try check(raw.committed.isEmpty && joint.committed == (step == 3 ? [1] : []),
                      "only joint confidence commits ozone on update three")
        }
    }

    private static func archived(_ cache: ValidationBeamCache, lm: MockLookupRescorer) throws {
        let config = lm.model.config
        var fixed = 0, cv = 0, mbr = 0, total = 0
        for row in cache.rows {
            let paths = try TurnRescorer.deduplicate(row.beam(config.beam).map(\.candidate))
            let bg = try paths.map { try cache.background($0.tokens) }
            let ext = try lm.score(candidates: paths.map(\.text), format: config.format)
            func winner(_ c: TurnRescoreConfig) throws -> String {
                paths[try TurnRescorer.winner(paths, background: bg, external: ext, config: c)].text
            }
            let truth = normalizedWords(row.ref)
            total += truth.count
            let chosen = try winner(config)
            fixed += align(truth, normalizedWords(chosen)).edits
            // The paper's parity split uses the opposite fold's tuned gamma.
            // The app uses one fixed number and never receives a fold.
            var held = config
            if lm.model == .large { held.gamma = row.fold == "A" ? 0.15 : 0.30 }
            cv += align(truth, normalizedWords(try winner(held))).edits
            if lm.model == .large {
                held.mbrTemperature = 0.6
                if row.fold == "B" { held.beta = 0.5 }
            } else if row.fold == "B" {
                held.mbrTemperature = 0.6
                held.lambda = 0.4
            } else {
                held.mbrTemperature = 1
                held.gamma = 0
            }
            mbr += align(truth, normalizedWords(try winner(held))).edits
            if row.trial == 231 {
                try check(chosen == row.ref && paths[0].text.contains("also depletion"), "archived val-231")
            }
        }
        print("Archived \(lm.modelName) · b\(config.beam) · \(cache.rows.count) trials · \(total) words · fixed \(fixed), parity CV \(cv), CV MBR \(mbr) edits")
        try check(total == 4675 && fixed == (lm.model == .small ? 199 : 178), "fixed app MAP")
        try check(cv == (lm.model == .small ? 199 : 185), "archived CV MAP")
        try check(mbr == (lm.model == .small ? 216 : 189), "archived CV MBR")
    }

    static func main() async {
        do {
            let options = try Arguments(Array(CommandLine.arguments.dropFirst()))
            try math()
            try discovery()
            try incremental()
            let cache = try options.cache.map(ValidationBeamCache.read)
            let lm = try options.lookup.map(MockLookupRescorer.read)
            if let cache, let lm { try archived(cache, lm: lm) }
            if let cache, let out = options.capture {
                try autoreleasepool { try capture(cache, directory: out, options: options) }
            }
            if let cache, let dir = options.scoreCued, let pack = options.pack {
                try scoreCued(cache, directory: dir, pack: Qwen35Pack.inspect(pack))
            }
            if options.replay {
                let pack = try options.pack.map(Qwen35Pack.inspect)
                try await replay(lookup: lm, pack: pack, expectedLive: options.expectedLive)
            }
            print("Turn-end passed \(checks) checks")
        } catch {
            FileHandle.standardError.write(Data("\(error.localizedDescription)\n".utf8))
            exit(1)
        }
    }
}
