import CoreML
import Foundation

enum ConversationEndpoint: String {
    case eos = "EOS"
    case quiet = "Quiet tail"
}

struct ConversationPrediction: Equatable {
    var score: Double
    var fired: Bool
    var awake: Bool
    var woke = false
    var words = [String]()
    var stable = 0
    var endpoint: ConversationEndpoint?
    var rolled = false
    var refreshed = false
    var hold = 0
    var holdGoal = 0
    // Keep words, stable counts and the gate strictly live. Only a released
    // message can display the optional second decision.
    var turnOutcome: TurnRescoreOutcome?
    var rescore: TurnRescoreResult? { turnOutcome?.result }
}

/// A rollover replays recent same-day quanta. Suppress only duplicates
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
        // A replay can start inside a word. If it recovers the last
        // displayed word after a fragment, both belong to the overlap.
        var matched = shared(replay, with: carry)
        if matched == 0, carry.count > 1, replay.count > 1 {
            let afterFragment = shared(Array(replay.dropFirst()), with: carry)
            if afterFragment > 0 { matched = afterFragment + 1 }
        }
        overlap = Array(replay.prefix(matched))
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

/// Right-edge, trailing-32 CTC statistic. No clip kind, reference text or
/// duration enters the gate. WAIT alone can persist through a long hesitation.
struct ConversationGate {
    typealias Stop = V2dHypothesis.Stop
    private(set) var speaking = false
    private var eos = 0, quiet = 0, inactive = 0, still = 0, empty = 0
    private var activeArrivals = 0
    private var previous = [String](), previousDisplay = [String]()
    var extendedHold = false
    var eosHold: Int { extendedHold ? 12 : 5 }
    var quietHold: Int {
        guard extendedHold else { return 8 }
        // One CTC hit followed by one isolated draft word can be the
        // beginning of a long hesitation. Allow one extra hold for that
        // ambiguous onset. A second hit or word restores the usual hold.
        return activeArrivals == 1 && previousDisplay.count == 1 ? 48 : 24
    }
    var stableHold: Int { extendedHold ? 12 : 8 }

    // Even when a new proposal disagrees with the stable display, an
    // extended CTC gap is an opportunity to refresh an aging window.
    // This signal can never release a turn.
    var gapCarry: [String]? {
        inactive >= 6 && still >= 4 && !previousDisplay.isEmpty ? previousDisplay : nil
    }

    // During established quiet, replaying the end of the last word can
    // decode that word a second time. Replay the quiet tail alone then.
    func replayLimit(_ maximum: Int) -> Int {
        quiet >= 4 ? min(quiet, maximum) : maximum
    }

    func updateHold(_ prediction: inout ConversationPrediction) {
        let progress = quiet == 0 ? 0 : min(inactive, quiet + quietHold - stableHold)
        let useEOS = eos * quietHold >= progress * eosHold
        prediction.hold = useEOS ? eos : progress
        prediction.holdGoal = prediction.hold == 0 ? 0 : (useEOS ? eosHold : quietHold)
    }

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
        if display != previousDisplay {
            quiet = 0
            still = 0
        }
        previous = replay
        previousDisplay = display
        eos = 0
        empty = 0
    }

    mutating func observe(score: Double, threshold: Double, words: [String], stable: Int,
                          stop: Stop?, displayed: [String]? = nil, verifiedQuietStop: Stop? = nil) -> ConversationPrediction {
        let fired = score >= threshold
        var result = ConversationPrediction(score: score, fired: fired, awake: speaking || fired)
        guard result.awake else { return result }
        result.woke = !speaking
        let unchanged = !words.isEmpty && words == previous
        // Search can still prefer the previous sentence's EOS at the
        // first phoneme of a new one. A fresh CTC onset invalidates the
        // votes from before it, even if the text hasn't changed yet.
        let renewed = fired && inactive > 0
        if fired { activeArrivals = min(2, activeArrivals + 1) }
        eos = unchanged && stop == .eos && !renewed ? eos + 1 : 0
        let visible = displayed ?? words
        inactive = fired ? 0 : inactive + 1
        still = speaking && !visible.isEmpty && visible == previousDisplay && !fired ? still + 1 : 0
        quiet = still > 0 && (stop != nil || verifiedQuietStop != nil) ? quiet + 1 : 0
        // Four empty proposals can cancel a spurious initial wake. An
        // empty *new window* is not an empty turn when text was carried.
        empty = visible.isEmpty ? empty + 1 : 0
        previous = words
        previousDisplay = visible
        speaking = true
        result.words = visible
        result.stable = stable
        updateHold(&result)
        if eos >= eosHold { result.endpoint = .eos }
        else if inactive >= quietHold && quiet >= stableHold { result.endpoint = .quiet }
        if result.endpoint != nil || empty >= 4 {
            speaking = false
            result.awake = false
            previous.removeAll()
            previousDisplay.removeAll()
            eos = 0
            quiet = 0
            inactive = 0
            still = 0
            empty = 0
            activeArrivals = 0
        }
        return result
    }
}

/// One synchronous owner per replay. Only neural frames and their recording
/// day reach the model. Cues and block annotations stay in the observer.
final class ConversationDecoder {
    /// A quiet endpoint guarantees at least eight consecutive inactive
    /// arrivals. Keep only that observed context for the next idle window.
    struct QuietContext {
        fileprivate let samples: [(day: Int, recording: V2dRecording, dayStart: Int)]
    }

    private let runtime: CausalStreamingEngine.V2d
    private let capacity, budget: Int
    private let overlap: Int
    private var gate: ConversationGate
    private var history = [(day: Int, recording: V2dRecording, dayStart: Int)]()
    private var nonblank = [Float]()
    private var display = V2dDisplay(.confidence)
    private var day: Int?
    private var boundDay: Int?
    private var encoded = 0
    private var window = ConversationWindow()
    private(set) var threshold: Double
    private(set) var beam: Int
    let model: StudioModel
    private(set) var turnRescorer: TurnRescorer?
    private(set) var liveRescorer: LiveIncrementalRescorer?
    private var prefetchedHoldKey = -1
    private var incrementalLM: IncrementalTurnRescorer? {
        liveRescorer?.lm ?? (turnRescorer?.lm as? IncrementalTurnRescorer)
    }

    #if SIRLOIN_METAL
    private var metalSession: MetalSession? { runtime.kernels as? MetalSession }
    #endif

    #if os(macOS)
    // The verification executable can independently rescore every winning
    // prefix. There is no probe, re-prefill or metrics collection on iOS.
    var verifySearch: ((V2dHypothesis) throws -> Void)?
    var verificationRuntime: CausalStreamingEngine.V2d { runtime }
    var verificationBoundDay: Int? { boundDay }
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
        capacity = m.neuralCapacity / 16 * 16
        // Leave space for another full arrival even on a short export.
        overlap = min(12, capacity / 16 - 1)
        gate = ConversationGate(extendedHold: extendedHold)
        threshold = fixedThreshold ? 0.35 : (model.calibratedThreshold ?? 0.35)
    }

    /// Must run between takes. Silence preparation borrows the encoder once,
    /// then rewind/restart reseeds the live stream from its own recording day.
    func enableTurnRescore(lm: ExternalTurnRescorer, config: TurnRescoreConfig) throws {
        guard day == nil, !gate.speaking else { throw BenchError("Finish the current take before changing the LM.") }
        #if SIRLOIN_METAL
        try config.validate()
        defer { rewind() }
        let scorer = try MetalTurnSearch(runtime: runtime, prepareBeam: config.beam)
        turnRescorer = try TurnRescorer(config: config, whisper: scorer, lm: lm)
        #else
        throw BenchError("Turn-end scoring requires the Metal build.")
        #endif
    }

    func disableTurnRescore() { turnRescorer = nil }

    func enableLiveIncrementalRescore(lm: IncrementalTurnRescorer, config: LiveRescoreConfig) throws {
        guard day == nil, !gate.speaking else { throw BenchError("Finish the current take before changing the LM.") }
        guard beam == 3 else { throw BenchError("Live scoring requires Beam-3 search.") }
        #if SIRLOIN_METAL
        guard metalSession != nil else { throw BenchError("Live scoring requires a Metal decoder.") }
        liveRescorer = try LiveIncrementalRescorer(config: config, lm: lm)
        #else
        throw BenchError("Live scoring requires the Metal build.")
        #endif
    }

    func disableLiveIncrementalRescore() {
        liveRescorer = nil
        #if SIRLOIN_METAL
        metalSession?.captureLiveNBest = false
        #endif
    }

    private func resetIncrementalTurn() {
        let active = incrementalLM
        active?.resetTurn()
        // The two modes can share a session or use different model packs.
        if let other = turnRescorer?.lm as? IncrementalTurnRescorer, other !== active {
            other.resetTurn()
        }
        prefetchedHoldKey = -1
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
        if width != 3 { disableLiveIncrementalRescore() }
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

    var quietContext: QuietContext? {
        guard !gate.speaking, day == nil, !history.isEmpty else { return nil }
        return QuietContext(samples: history)
    }

    func rewind(after quiet: QuietContext? = nil) {
        resetIncrementalTurn()
        day = nil
        boundDay = nil
        encoded = 0
        display = V2dDisplay(.confidence)
        gate = ConversationGate(extendedHold: gate.extendedHold)
        history = quiet?.samples ?? []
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
        resetIncrementalTurn()
        try runtime.reset(day: day)
        self.day = day
        boundDay = day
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

    private func propagateInterruption(_ error: Error) throws {
        if error is CancellationError || error is MetalBackgroundError { throw error }
        #if SIRLOIN_METAL
        if MetalBackgroundError.matches(error) { throw MetalBackgroundError() }
        #endif
    }

    private func prefillDuringHold(_ result: ConversationPrediction) throws {
        // A hold can break and approach release again at a later frame.
        // Latch the first attempt until the turn or encoder window resets.
        guard liveRescorer == nil, gate.speaking, result.endpoint == nil,
              result.holdGoal > 0, result.hold == result.holdGoal - 1, prefetchedHoldKey == -1,
              let scorer = turnRescorer, let lm = scorer.lm as? IncrementalTurnRescorer else { return }
        let words = normalizedWords(runtime.tokenizer.text(display.committed))
        guard !words.isEmpty else { return }
        prefetchedHoldKey = encoded
        do {
            try lm.prefillPrefix(committedWords: words, format: scorer.config.format)
        } catch {
            try propagateInterruption(error)
            // A speculative prefill failure still permits a cold endpoint pass.
            lm.resetTurn()
        }
    }

    #if SIRLOIN_METAL
    private func liveDecision(prefix: [Int]) throws -> LiveRescoreDecision? {
        guard let liveRescorer, beam == 3, let metalSession else { return nil }
        let candidates = metalSession.lastLiveCandidates.map {
            LiveRescoreCandidate(hypothesis: $0.hypothesis, acousticTailSum: $0.acousticTailSum,
                                 text: runtime.tokenizer.text($0.hypothesis.ids))
        }
        let visible = display.display
        do {
            return try liveRescorer.select(candidates: candidates, committed: prefix,
                committedWords: normalizedWords(runtime.tokenizer.text(prefix)),
                currentDisplay: visible, currentDisplayText: runtime.tokenizer.text(visible),
                displayTailAcoustic: { [runtime, beam] in
                    let tail = visible.dropFirst(prefix.count)
                    return try runtime.scoreTail(committed: prefix, tail: tail, beam: beam) * Double(tail.count + 1)
                })
        } catch {
            try propagateInterruption(error)
            disableLiveIncrementalRescore()
            return nil
        }
    }
    #endif

    private func propose(_ joined: V2dHypothesis? = nil) throws
        -> (words: [String], stable: Int, stop: ConversationGate.Stop?, capped: Bool) {
        let prefix = display.committed
        let whisper = try joined ?? runtime.decode(committed: prefix, beam: beam, final: false, maxTokens: budget)
        #if os(macOS)
        try verifySearch?(whisper)
        #endif
        #if SIRLOIN_METAL
        let decision = try liveDecision(prefix: prefix)
        #else
        let decision: LiveRescoreDecision? = nil
        #endif
        let hyp = decision?.hypothesis ?? whisper
        let accepted = decision?.acceptedRewrite ?? true
        let capped = hyp.stop == nil || hyp.ids.count >= budget
        if accepted && !capped {
            var previous = true
            try display.update(hyp, final: false, tokenizer: runtime.tokenizer) { tail in
                if decision?.bypassedAcousticHysteresis == true {
                    // update scores the old tail first, then the new one.
                    // A finite positive margin preserves the joint decision.
                    defer { previous = false }
                    return previous ? 0 : 1
                }
                return try runtime.scoreTail(committed: prefix, tail: tail, beam: beam)
            }
        }
        let words = normalizedWords(runtime.tokenizer.text(display.display))
        let stable = normalizedWords(runtime.tokenizer.text(display.committed)).count
        // A rejected rewrite or length cap supplies no stop evidence. An
        // empty local WAIT can support quiet on the visible carried text.
        let stop = accepted && !capped && display.display == hyp.ids ? hyp.stop : nil
        return (words, stable, stop, capped)
    }

    // Confidence hysteresis may keep a different tail than search proposed.
    // Ask the model whether it would stop immediately after the *visible*
    // tokens. This extra search neither commits text nor votes for EOS.
    private func verifyQuietStop() throws -> ConversationGate.Stop? {
        let prefix = display.display
        guard !prefix.isEmpty else { return nil }
        let check = try runtime.decode(committed: prefix, beam: beam, final: false, maxTokens: budget)
        #if os(macOS)
        try verifySearch?(check)
        #endif
        return check.ids == prefix ? check.stop : nil
    }

    private func rescore(_ scorer: TurnRescorer, _ words: [String], displayed: [String]) throws -> TurnRescoreOutcome? {
        do {
            guard var score = try scorer.rescore(liveText: words.joined(separator: " ")) else { return nil }
            if !window.carry.isEmpty {
                // A continuation can revise only the last cache window.
                func withCarry(_ text: String) -> String {
                    var preview = window
                    return preview.merge(normalizedWords(text), stable: 0).words.joined(separator: " ")
                }
                score.liveText = displayed.joined(separator: " ")
                score.whisperTop1 = withCarry(score.whisperTop1)
                score.winningText = withCarry(score.winningText)
            }
            return .scored(score)
        } catch {
            try propagateInterruption(error)
            // A failed optional pass must never erase a completed live turn
            // or the preceding conversation.
            disableTurnRescore()
            return .unavailable
        }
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
        if history.count > max(9, overlap) { history.removeFirst() }
        // Idle uses at most 144 bins. During speech a mixed arrival keeps
        // the outgoing transform. The first whole quantum from a new session
        // uses its frozen calibration without discarding attention or text.
        #if SIRLOIN_METAL
        // Covers both joined append/search and separate wake or replay decoding.
        metalSession?.captureLiveNBest = liveRescorer != nil && beam == 3
        #endif
        var joined: V2dHypothesis?
        if !gate.speaking && (dayStart > 0 || day != recordingDay || encoded + count > 144) {
            try restart(day: recordingDay, limit: 9)
        } else {
            if gate.speaking && boundDay != recordingDay && dayStart == 0 {
                runtime.bindRecordingDay(recordingDay)
                boundDay = recordingDay
            }
            joined = try append(part, decoding: gate.speaking)
        }
        let score = try ConversationGate.score(nonblank: nonblank)
        guard gate.speaking || score >= threshold else {
            return ConversationPrediction(score: score, fired: false, awake: false)
        }
        // On renewed activity after a gap, a half-full window may lack
        // room for another sentence. Refresh stale cross-day context too.
        // Keep all visible text and the original gate score.
        // Only already observed frames from this day can enter the restart.
        var refreshed = false
        if score >= threshold, let carry = gate.gapCarry, day != recordingDay || encoded >= capacity / 2 {
            try restart(day: recordingDay, limit: 9)
            _ = window.roll(carry, replay: [])
            gate.rollover(replay: [], display: carry)
            joined = nil
            refreshed = true
        }
        let proposal = try propose(joined)
        let verify = gate.extendedHold && gate.speaking && score < threshold && proposal.stop == nil && !proposal.capped
        let quietStop = verify ? try verifyQuietStop() : nil
        let visible = window.merge(proposal.words, stable: proposal.stable)
        var result = gate.observe(score: score, threshold: threshold, words: proposal.words,
                                  stable: visible.stable, stop: proposal.stop, displayed: visible.words,
                                  verifiedQuietStop: quietStop)
        result.refreshed = refreshed
        if !gate.speaking {
            // Release must score with the current prefix before clearing it.
            // Also clear on four empty proposals and interrupted releases.
            defer { resetIncrementalTurn() }
            if let turnRescorer, result.endpoint == .eos || result.endpoint == .quiet {
                // Score only the observed cross KV, before releasing this turn.
                result.turnOutcome = try rescore(turnRescorer, proposal.words, displayed: result.words)
            }
            day = nil
            if result.endpoint == .quiet {
                // A fresh encoder with only one or two quiet arrivals can
                // create a false onset. Re-prime on the same recorded rest.
                // restart() still excludes any preceding recording day.
                history = Array(history.suffix(8))
            } else if result.endpoint != nil {
                history.removeAll(keepingCapacity: true)
            }
            window = ConversationWindow()
        } else if count == 16 && (encoded >= capacity ||
                  (encoded > overlap * 16 && (proposal.capped || display.committed.count >= max(1, budget - 4)))) {
            // A window change is not an endpoint. Keep the visible prefix
            // and re-encode only the already observed, contiguous day tail.
            try restart(day: recordingDay, limit: gate.replayLimit(overlap))
            let replay = try propose().words
            result.rolled = true
            result.stable = result.words.count
            result.words = window.roll(result.words, replay: replay)
            gate.rollover(replay: replay, display: result.words)
            gate.updateHold(&result)
        }
        try prefillDuringHold(result)
        return result
    }
}
