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
