import CoreML
import Foundation

enum ConversationEndpoint: String {
    case eos = "EOS"
    case quiet = "Quiet tail"
    case rollover = "max length"
}

struct ConversationPrediction: Equatable {
    var score: Double
    var fired: Bool
    var awake: Bool
    var woke = false
    var words = [String]()
    var stable = 0
    var endpoint: ConversationEndpoint?
    var hold = 0
    var holdGoal = 0
}

/// A rollover replays up to four same-day quanta. Suppress only duplicates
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
    typealias Stop = V2dHypothesis.Stop
    private(set) var speaking = false
    private var eos = 0, quiet = 0, empty = 0
    private var previous = [String](), previousDisplay = [String]()
    var extendedHold = false
    var eosHold: Int { extendedHold ? 12 : 5 }
    var quietHold: Int { extendedHold ? 12 : 8 }

    init(extendedHold: Bool = false) { self.extendedHold = extendedHold }

    static func score(_ blanks: [Float16]) throws -> Double {
        try score(nonblank: blanks.suffix(32).map { 1 - Float($0) })
    }

    static func score(nonblank: [Float]) throws -> Double {
        var first: Float = 0, second: Float = 0
        for value in nonblank.suffix(32) {
            guard value.isFinite, (0...1).contains(value) else { throw BenchError("Invalid CTC output") }
            if value >= first { second = first; first = value } else { second = max(second, value) }
        }
        return Double(second)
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
        result.woke = !speaking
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

/// One synchronous owner per replay. Only neural frames and their recording
/// day reach the model. Cues and block annotations stay in the observer.
final class ConversationDecoder {
    private let runtime: CausalStreamingEngine.V2d
    private let capacity, budget: Int
    private var gate: ConversationGate
    private var history = [(day: Int, recording: V2dRecording, dayStart: Int)]()
    private var nonblank = [Float]()
    private var display = V2dDisplay(.confidence)
    private var day: Int?
    private var encoded = 0
    private var window = ConversationWindow()
    private(set) var threshold: Double
    private(set) var beam: Int
    let model: StudioModel

    #if os(macOS)
    // The verification executable can independently rescore every winning
    // prefix. There is no probe, re-prefill or metrics collection on iOS.
    var verifySearch: ((V2dHypothesis) throws -> Void)?
    var verificationRuntime: CausalStreamingEngine.V2d { runtime }
    var verificationState: (day: Int?, frames: Int, hold: Int, budget: Int) {
        (day, encoded, gate.eosHold, budget)
    }
    #endif

    init(directory: URL, valIndexSha256: String, compute: Compute = .ane,
         fixedThreshold: Bool = true, extendedHold: Bool = true, beam: Int = 1) throws {
        let m = try StudioModel.manifest(at: directory, index: valIndexSha256)
        model = StudioModel(directory: directory, manifest: m)
        let bundle = try V2dCompiledBundle(directory: directory, validatedManifest: m)
        guard beam == 1 || beam == 3 else { throw BenchError("Expected greedy or Beam-3 search.") }
        self.beam = beam
        #if SIRLOIN_METAL
        // ConversationGate is the only wake controller. Never inherit CLI
        // gating or draft flags, even when this decoder runs inside a probe.
        let configuration = m.metal == nil ? nil : SirloinMetalConfiguration(gpuSearch: true, wake: .always)
        runtime = try CausalStreamingEngine.V2d(bundle: bundle, compute: compute, metalConfiguration: configuration)
        #else
        runtime = try CausalStreamingEngine.V2d(bundle: bundle, compute: compute)
        #endif
        try runtime.prepareBenchmarkMode(beam == 3 ? .beam3 : .greedy)
        budget = min(m.metal == nil ? 96 : 48, m.cacheSize - runtime.meta.prefixTokens.count)
        capacity = min(1488, m.neuralCapacity / 16 * 16)
        gate = ConversationGate(extendedHold: extendedHold)
        threshold = fixedThreshold ? 0.35 : (model.calibratedThreshold ?? 0.35)
    }

    func updateGate(fixedThreshold: Bool, extendedHold: Bool) {
        threshold = fixedThreshold ? 0.35 : (model.calibratedThreshold ?? 0.35)
        gate.extendedHold = extendedHold
    }

    func selectBeam(_ width: Int) throws {
        guard width == 1 || width == 3 else { throw BenchError("Expected greedy or Beam-3 search.") }
        if width == beam { return }
        try runtime.prepareBenchmarkMode(width == 3 ? .beam3 : .greedy)
        beam = width
    }

    // Exercise both the encoder and the indirect search once. The editor
    // never sees a synthetic prediction and the next arrival reseeds the KV.
    func warmUp() throws {
        #if SIRLOIN_METAL
        guard model.pureMetal, let firstDay = runtime.manifest.dayAffines.dayIds.first else { return }
        defer { rewind() }
        try runtime.reset(day: firstDay)
        let input = try V2dRecording(Data(count: 16 * DemoClipLibrary.frameBytes), frames: 16, channels: 512, dtype: .fp16)
        _ = try runtime.appendAndDecode(input, start: 0, count: 16, beam: beam, final: false, maxTokens: budget)
        #endif
    }

    func rewind() {
        day = nil
        encoded = 0
        display = V2dDisplay(.confidence)
        gate = ConversationGate(extendedHold: gate.extendedHold)
        history.removeAll(keepingCapacity: true)
        nonblank.removeAll(keepingCapacity: true)
        window = ConversationWindow()
        runtime.encoderMs.removeAll(keepingCapacity: true)
        runtime.ingestMs.removeAll(keepingCapacity: true)
        runtime.prefillMs.removeAll(keepingCapacity: true)
        runtime.step1Ms.removeAll(keepingCapacity: true)
        runtime.step3Ms.removeAll(keepingCapacity: true)
    }

    private func append(_ part: V2dRecording, decoding: Bool = false, dayStart: Int = 0) throws -> V2dHypothesis? {
        var hypothesis: V2dHypothesis?
        #if SIRLOIN_METAL
        if decoding && model.pureMetal {
            // The turn is already awake. Join the encoder and search without
            // an intervening CPU wait. The gate still observes every frame.
            hypothesis = try runtime.appendAndDecode(part, start: 0, count: part.frames,
                committed: display.committed, beam: beam, final: false, maxTokens: budget)
        } else {
            try runtime.append(part, start: 0, count: part.frames)
        }
        #else
        try runtime.append(part, start: 0, count: part.frames)
        #endif
        encoded += part.frames
        // Both buffers are borrowed until the next append or reset.
        if let values = runtime.ctcNonblankProb {
            nonblank.append(contentsOf: values.dropFirst(dayStart))
        } else {
            nonblank.append(contentsOf: runtime.ctcBlankProb.dropFirst(dayStart).lazy.map { 1 - Float($0) })
        }
        if nonblank.count > 32 { nonblank.removeFirst(nonblank.count - 32) }
        return hypothesis
    }

    private func restart(day: Int, limit: Int) throws {
        try runtime.reset(day: day)
        self.day = day
        encoded = 0
        display = V2dDisplay(.confidence)
        nonblank.removeAll(keepingCapacity: true)
        // Filtering the entire history by day would join discontiguous runs
        // of A across A -> B -> A. Only the most recent run is eligible.
        let tail = history.suffix(limit).reversed().prefix { $0.day == day }
        for entry in tail.reversed() {
            try Task.checkCancellation()
            _ = try append(entry.recording, dayStart: entry.dayStart)
        }
    }

    private func propose(_ joined: V2dHypothesis? = nil) throws -> (words: [String], stable: Int, stop: ConversationGate.Stop?) {
        let prefix = display.committed
        let hyp = try joined ?? runtime.decode(committed: prefix, beam: beam, final: false, maxTokens: budget)
        #if os(macOS)
        try verifySearch?(hyp)
        #endif
        try display.update(hyp, final: false, tokenizer: runtime.tokenizer) {
            try runtime.scoreTail(committed: prefix, tail: $0, beam: beam)
        }
        let words = normalizedWords(runtime.tokenizer.text(display.display))
        let stable = normalizedWords(runtime.tokenizer.text(display.committed)).count
        // A rejected rewrite, empty proposal or length cap supplies no stop
        // evidence. In particular, never force a final decode at an edit.
        let stop = !words.isEmpty && display.display == hyp.ids && hyp.ids.count < budget ? hyp.stop : nil
        return (words, stable, stop)
    }

    func consume(_ samples: Data, day recordingDay: Int, dayStart: Int = 0) throws -> ConversationPrediction {
        let count = samples.count / DemoClipLibrary.frameBytes
        guard (1...16).contains(count), (0..<count).contains(dayStart),
            recordingDay == -1 || runtime.manifest.dayAffines.dayIds.contains(recordingDay)
        else { throw BenchError("Unexpected neural quantum or recording day") }
        let part = try V2dRecording(samples, frames: count, channels: 512, dtype: .fp16)
        var preroll = part
        if dayStart > 0 {
            // Preserve the acquisition grid without replaying any other day's
            // signal. V2dRecording masks a row when every channel is -100.
            // A currently open turn still observes the unmodified arrival.
            var isolated = samples
            isolated.withUnsafeMutableBytes { bytes in
                bytes.bindMemory(to: Float16.self).baseAddress!.update(repeating: -100, count: dayStart * part.channels)
            }
            preroll = try V2dRecording(isolated, frames: count, channels: part.channels, dtype: .fp16)
            history.removeAll(keepingCapacity: true)
        }
        history.append((recordingDay, preroll, dayStart))
        if history.count > 9 { history.removeFirst() }
        // Idle uses at most 144 bins. Speaking keeps the wake day's transform
        // until a release or rollover, including through a thinking pause.
        var joined: V2dHypothesis?
        if !gate.speaking && (dayStart > 0 || day != recordingDay || encoded + count > 144) {
            try restart(day: recordingDay, limit: 9)
        } else {
            joined = try append(part, decoding: gate.speaking)
        }
        let score = try ConversationGate.score(nonblank: nonblank)
        guard gate.speaking || score >= threshold else {
            return ConversationPrediction(score: score, fired: false, awake: false)
        }
        let proposal = try propose(joined)
        let visible = window.merge(proposal.words, stable: proposal.stable)
        var result = gate.observe(score: score, threshold: threshold, words: proposal.words,
                                  stable: visible.stable, stop: proposal.stop, displayed: visible.words,
                                  hasCarry: !window.carry.isEmpty)
        if !gate.speaking {
            day = nil
            if result.endpoint != nil { history.removeAll(keepingCapacity: true) }
            window = ConversationWindow()
        } else if encoded >= capacity && count == 16 {
            // A rollover preserves text and deduplicates only the words
            // actually decoded in up to 64 trailing same-day bins.
            try restart(day: recordingDay, limit: 4)
            let replay = try propose().words
            result.stable = result.words.count
            result.words = window.roll(result.words, replay: replay)
            gate.rollover(replay: replay, display: result.words)
            result.hold = 0
        }
        return result
    }
}
