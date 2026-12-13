import CoreML
import Foundation

enum ConversationEndpoint: String {
    case eos = "EOS"
    case quiet = "Quiet tail"
    case rollover = "Window limit"
}

struct ConversationPrediction: Equatable {
    var score: Double
    var fired: Bool
    var awake: Bool
    var words = [String]()
    var stable = 0
    var endpoint: ConversationEndpoint?
    var hold = 0
    var holdGoal = 0
}

/// A rollover replays exactly four neural quanta. Suppress only duplicates
/// already visible in that replay, never a later repetition of the same word.
struct ConversationWindow {
    private(set) var carry = [String]()
    private var overlap = [String]()
    private var last = [String]()
    private var replayed = [Bool]()

    private func shared(_ words: [String], with tail: [String]) -> Int {
        for n in stride(from: min(tail.count, words.count), through: 1, by: -1)
            where words.prefix(n).elementsEqual(tail.suffix(n)) { return n }
        return 0
    }

    mutating func roll(_ previous: [String], replay: [String]) -> [String] {
        carry = previous
        last = replay
        replayed = Array(repeating: true, count: replay.count)
        overlap = Array(replay.prefix(shared(replay, with: carry)))
        return carry + replay.dropFirst(overlap.count)
    }

    mutating func merge(_ words: [String], stable: Int) -> (words: [String], stable: Int) {
        guard !carry.isEmpty else { return (words, stable) }
        var retained = Array(repeating: false, count: words.count)
        for (i, j) in survivingWords(last, words) { retained[j] = replayed[i] }
        last = words
        replayed = retained
        let eligible = Array(words.prefix(retained.prefix(while: { $0 }).count))
        let skip = shared(eligible, with: overlap)
        return (carry + words.dropFirst(skip), carry.count + max(0, stable - skip))
    }
}

/// Same right-edge, trailing-32 CTC statistic and autonomous transitions as
/// ConversationalRollingController. No clip kind, text or duration enters the gate.
struct ConversationGate {
    enum Stop { case wait, eos }
    private(set) var speaking = false
    private var eos = 0, quiet = 0, empty = 0
    private var previous = [String](), previousDisplay = [String]()
    let eosHold: Int
    let quietHold: Int

    init(extendedHold: Bool = false) {
        eosHold = extendedHold ? 12 : 5
        quietHold = extendedHold ? 12 : 8
    }

    static func score(_ blanks: [Float16]) throws -> Double {
        var first = 0.0, second = 0.0
        for blank in blanks.suffix(32) {
            guard blank.isFinite, blank >= 0, blank <= 1 else { throw BenchError("Invalid CTC output") }
            let value = 1 - Double(blank)
            if value >= first { second = first; first = value } else { second = max(second, value) }
        }
        return second
    }

    mutating func rollover(replay: [String], display: [String]) {
        if display != previousDisplay { quiet = 0 }
        previous = replay
        previousDisplay = display
        eos = 0
        empty = 0
    }

    mutating func observe(score: Double, threshold: Double, words: [String], stable: Int,
                          stop: Stop?, displayed: [String]? = nil, hasCarry: Bool = false) -> ConversationPrediction {
        let fired = score >= threshold
        var result = ConversationPrediction(score: score, fired: fired, awake: speaking || fired)
        guard result.awake else { return result }
        let unchanged = !words.isEmpty && words == previous
        eos = unchanged && stop == .eos ? eos + 1 : 0
        let visible = displayed ?? words
        quiet = speaking && !visible.isEmpty && visible == previousDisplay && stop != nil && !fired ? quiet + 1 : 0
        empty = words.isEmpty ? empty + 1 : 0
        previous = words
        previousDisplay = visible
        speaking = true
        result.words = visible
        result.stable = stable
        if eos > 0 || quiet > 0 {
            let useEOS = eos * quietHold >= quiet * eosHold
            result.hold = useEOS ? eos : quiet
            result.holdGoal = useEOS ? eosHold : quietHold
        }
        if eos >= eosHold { result.endpoint = .eos }
        else if quiet >= quietHold { result.endpoint = .quiet }
        else if hasCarry && empty >= 4 { result.endpoint = .rollover }
        if result.endpoint != nil || empty >= 4 {
            speaking = false
            result.awake = false
            previous.removeAll()
            previousDisplay.removeAll()
            eos = 0
            quiet = 0
            empty = 0
        }
        return result
    }
}

/// One synchronous owner per replay. The Core ML API takes neural frames plus
/// the recording day only. Transcript, targets and block annotations stay in the UI.
final class ConversationDecoder {
    private let runtime: CausalStreamingEngine.V2d
    private let capacity, budget: Int
    private let extendedHold: Bool
    private var gate: ConversationGate
    private var history = [V2dRecording]()
    private var blanks = [Float16]()
    private var display = V2dDisplay(.confidence)
    private var day: Int?
    private var encoded = 0
    private var window = ConversationWindow()
    let threshold: Double
    let modelName: String

    // Training-only CTC calibrations for audited T15 checkpoints.
    private static let calibratedThresholds: [String: Double] = [
        "6f2126fcc51a9522b9393a40cb71d2f60a2855d5dc4b1a571c55df3db0562c8b": 0.0006946921348571778,
        "de1ec049977a1040403bc26a1a8bda082ed725f8d427dba1d3470174fa6bf49b": 0.0013289451599121096,
    ]

    init(directory: URL, valIndexSha256: String, compute: Compute = .ane,
         fixedThreshold: Bool = true, extendedHold: Bool = true) throws {
        let m = try v2dJSON(V2dManifest.self, directory.appendingPathComponent("bundle_manifest.json"))
        try m.validate()
        guard !m.isArchitectureStub, m.inChannels == 512, m.valIndexSha256 == valIndexSha256,
            m.neuralCapacity >= 160, !m.dayAffines.dayIds.contains(-1)
        else { throw BenchError("Choose a trained, validation-matched 512-channel T15 export.") }
        let bundle = try V2dCompiledBundle(directory: directory, validatedManifest: m)
        runtime = try CausalStreamingEngine.V2d(bundle: bundle, compute: compute)
        try runtime.prepareBenchmarkMode(.greedy)
        self.extendedHold = extendedHold
        budget = min(96, m.cacheSize - runtime.meta.prefixTokens.count)
        capacity = min(1488, m.neuralCapacity / 16 * 16)
        gate = ConversationGate(extendedHold: extendedHold)
        threshold = !fixedThreshold ? (Self.calibratedThresholds[m.checkpointSha256] ?? 0.35) : 0.35
        let name = m.dModel == 1024 ? "Medium" : m.dModel == 768 ? "Small" : m.dModel == 512 ? "Base" : "\(m.dModel)d"
        modelName = m.pureMetal ? "\(name) · \(m.quant.uppercased()) Metal" : "\(name) · \(m.quant.uppercased())"
    }

    // Retain compiled functions across takes. The next arrival reseeds both states.
    func rewind() {
        day = nil
        gate = ConversationGate(extendedHold: extendedHold)
        history.removeAll()
        window = ConversationWindow()
        runtime.encoderMs.removeAll(keepingCapacity: true)
        runtime.step1Ms.removeAll(keepingCapacity: true)
    }

    private func append(_ part: V2dRecording) throws {
        try runtime.append(part, start: 0, count: part.frames)
        encoded += part.frames
        // The runtime lends its output only until the next append/reset.
        blanks.append(contentsOf: runtime.ctcBlankProb)
        if blanks.count > 32 { blanks.removeFirst(blanks.count - 32) }
    }

    private func restart(day: Int, tail: [V2dRecording]) throws {
        try runtime.reset(day: day)
        self.day = day
        encoded = 0
        display = V2dDisplay(.confidence)
        blanks.removeAll(keepingCapacity: true)
        for part in tail {
            try Task.checkCancellation()
            try append(part)
        }
    }

    private func propose() throws -> (words: [String], stable: Int, stop: ConversationGate.Stop?) {
        let prefix = display.committed
        let hyp = try runtime.decode(committed: prefix, beam: 1, final: false, maxTokens: budget)
        try display.update(hyp, final: false, tokenizer: runtime.tokenizer) {
            try runtime.scoreTail(committed: prefix, tail: $0)
        }
        let words = normalizedWords(runtime.tokenizer.text(display.display))
        let stable = normalizedWords(runtime.tokenizer.text(display.committed)).count
        // V2dHypothesis omits the terminal. Re-score the chosen prefix against the
        // same occupied cache to distinguish WAIT from EOS. A rejected rewrite or
        // length cap carries no stop evidence. Never ask for a forced final decode.
        var stop: ConversationGate.Stop?
        if !words.isEmpty, display.display == hyp.ids, hyp.ids.count < budget {
            let meta = runtime.meta
            #if SIRLOIN_METAL
            if let metal = runtime.kernels as? MetalSession {
                stop = try metal.stopPrefersWait(committed: hyp.ids) ? .wait : .eos
            } else {
                let scores = try runtime.prefill(meta.prefixTokens + hyp.ids, beam: 1)
                stop = scores[meta.waitId] > scores[meta.eosId] ? .wait : .eos
            }
            #else
            let scores = try runtime.prefill(meta.prefixTokens + hyp.ids, beam: 1)
            stop = scores[meta.waitId] > scores[meta.eosId] ? .wait : .eos
            #endif
        }
        return (words, stable, stop)
    }

    func consume(_ samples: Data, day recordingDay: Int) throws -> ConversationPrediction {
        let count = samples.count / DemoClipLibrary.frameBytes
        guard (1...16).contains(count),
            recordingDay == -1 || runtime.manifest.dayAffines.dayIds.contains(recordingDay)
        else { throw BenchError("Unexpected neural quantum or recording day") }
        let part = try V2dRecording(samples, frames: count, channels: 512, dtype: .fp16)
        history.append(part)
        if history.count > 9 { history.removeFirst() }
        // Idle uses the exact 144-bin moving preroll. Rebuild only on eviction
        // or a new recording day. Speaking retains the wake day's transform and
        // uninterrupted decoder state through all edits, including pauses.
        if !gate.speaking && (day != recordingDay || encoded + count > 144) {
            try restart(day: recordingDay, tail: history)
        } else {
            try append(part)
        }
        let score = try ConversationGate.score(blanks)
        guard gate.speaking || score >= threshold else {
            return ConversationPrediction(score: score, fired: false, awake: false)
        }
        let proposal = try propose()
        let visible = window.merge(proposal.words, stable: proposal.stable)
        var result = gate.observe(score: score, threshold: threshold, words: proposal.words,
                                  stable: visible.stable, stop: proposal.stop, displayed: visible.words,
                                  hasCarry: !window.carry.isEmpty)
        if !gate.speaking {
            day = nil
            if result.endpoint != nil { history.removeAll(keepingCapacity: true) }
            window = ConversationWindow()
        } else if encoded >= capacity && count == 16 {
            // A long monologue can exceed the encoder. Preserve the text and
            // identify only word overlap actually decoded in the replayed 64 bins.
            try restart(day: day ?? recordingDay, tail: Array(history.suffix(4)))
            let replay = try propose().words
            result.stable = result.words.count
            result.words = window.roll(result.words, replay: replay)
            gate.rollover(replay: replay, display: result.words)
            result.hold = 0
        }
        return result
    }
}
