// Verification/build/ConversationMetalTests --val-only [--ctc-gated]
// Or --val-only --audit [--beam-3 | --paired-search] [--calibrated] [--short-hold]
//                       [--scenes-only | --with-rest | --stress | --cover-random]
// Real Studio path, including the same patched app sources as the iPhone.
import Foundation
import Metal

private extension StudioInference {
    func identity() throws -> (ObjectIdentifier, Double, Int, Int?) {
        guard let decoder else { throw BenchError("Missing prepared decoder") }
        let state = decoder.verificationState
        return (ObjectIdentifier(decoder), decoder.threshold, state.hold, state.day)
    }

    func denyNextSearch() throws {
        guard let decoder else { throw BenchError("Missing prepared decoder") }
        decoder.verifySearch = { [weak decoder] _ in
            // Inject after a real append and search, when KV is already dirty.
            decoder?.verifySearch = nil
            throw MetalBackgroundError()
        }
    }
}

@main
struct ConversationMetalTests {
    private static var checks = 0
    private static func check(_ ok: Bool, _ label: String) throws {
        guard ok else { throw BenchError("Conversation Metal check failed: " + label) }
        checks += 1
    }

    private static func discovery(_ url: URL, index: String) throws {
        let files = FileManager.default
        let root = URL(fileURLWithPath: "Verification/build/ModelSelection-\(UUID())", isDirectory: true)
        let embedded = root.appendingPathComponent("Embedded", isDirectory: true)
        let documents = root.appendingPathComponent("CausalV2d", isDirectory: true)
        try files.createDirectory(at: embedded, withIntermediateDirectories: true)
        defer { try? files.removeItem(at: root) }
        try files.createSymbolicLink(at: documents, withDestinationURL: url.absoluteURL)
        // Only the disposable manifest changes. The large export stays read-only.
        for name in ["metal_weights.bin", "day_affines.bin", "tokenizer_meta.json", "sink_states.npz"] {
            try files.linkItem(at: url.appendingPathComponent(name), to: embedded.appendingPathComponent(name))
        }
        let corpus = "iphone_benchmark_bundle.json"
        try files.copyItem(at: URL(fileURLWithPath: "Resources/\(corpus)"), to: embedded.appendingPathComponent(corpus))
        let spikes = embedded.appendingPathComponent("Spikes")
        try files.createSymbolicLink(at: spikes, withDestinationURL: URL(fileURLWithPath: "Resources/Spikes").absoluteURL)
        let manifest = "bundle_manifest.json"
        let original = try Data(contentsOf: url.appendingPathComponent(manifest))
        guard var metadata = try JSONSerialization.jsonObject(with: original) as? [String: Any] else {
            throw BenchError("Expected an object manifest")
        }
        func select() throws -> (StudioConfiguration, V2dBenchmarkPack?) {
            try JSONSerialization.data(withJSONObject: metadata).write(to: embedded.appendingPathComponent(manifest))
            return (.installed(index: index, in: root, resources: embedded),
                    .installed(in: root, resources: embedded))
        }
        var (settings, sample) = try select()
        try check(settings.directory == embedded && sample?.model == settings.model && sample?.trialCount == 12,
                  "both screens prefer the embedded validation pack")
        try check(settings.model?.source == "Selected Model (soup3)" && settings.meterPosition(0.35) == 0.35,
                  "fixed gate and actual model identity")
        settings.useFixedGate = false
        settings.beam = 3
        try check(settings.modeLabel == "Beam-3 · Calibrated 0.00133" &&
                  (0.4...0.6).contains(settings.meterPosition(settings.threshold)), "log-scale soup3 gate")
        metadata["checkpoint_sha256"] = "6f2126fcc51a9522b9393a40cb71d2f60a2855d5dc4b1a571c55df3db0562c8b"
        (settings, _) = try select()
        try check(settings.model?.calibratedLabel == "0.000695", "v2g calibration")
        metadata["checkpoint_sha256"] = "de1ec049" + String(repeating: "0", count: 56)
        (settings, _) = try select()
        settings.useFixedGate = false
        try check(settings.model?.calibratedThreshold == nil && settings.modeLabel == "Greedy · Fixed 0.35"
                  && settings.threshold == 0.35, "digest prefix cannot enable calibration")
        for (key, value) in ["is_architecture_stub": true, "val_index_sha256": "wrong", "lookahead_bins": 1] as [String: Any] {
            let saved = metadata[key]
            metadata[key] = value
            (settings, sample) = try select()
            try check(settings.directory == documents && sample?.model == settings.model, "skip invalid \(key)")
            metadata[key] = saved
        }
        try files.removeItem(at: embedded.appendingPathComponent("metal_weights.bin"))
        (settings, sample) = try select()
        try check(settings.directory == documents && sample?.model == settings.model, "skip incomplete embedded pack")
        try files.removeItem(at: spikes)
        (settings, sample) = try select()
        try check(settings.directory == documents && sample == nil, "never advertise a missing benchmark recording")
    }

    private static func probabilities(_ session: MetalSession) throws {
        let gpu = session.gpu, c = session.spec.ctcClasses, blank = session.spec.blankId
        let logits = try gpu.buffer(4 * 16 * c, "CTC precision test", shared: true)
        let scores = try gpu.buffer(16 * (2 + 4), "CTC probability test", shared: true)
        let column = (blank + 1) % c
        for threshold in [0.0013289, 0.0013289451599121096, 0.35] {
            // Identical pairs make the second-highest score straddle the
            // threshold even where both FP16 blank values are identical.
            let offsets: [Double] = [-0.00002, -0.00001, -0.000005, -0.000001,
                                      0.000001, 0.000005, 0.00001, 0.00002]
            var expected = [Float]()
            for i in 0..<16 {
                let p = threshold + offsets[i / 2]
                let row = logits.fp32 + i * c
                row.update(repeating: -100, count: c)
                row[blank] = 0
                row[column] = Float(log(p / (1 - p)))
                expected.append(1 - 1 / (1 + exp(row[column])))
            }
            try gpu.submit("Verify FP32 nonblank resolution") { e in
                e.setComputePipelineState(gpu.programs["blankProb"]!)
                e.bind(logits, 0)
                e.bind(scores, 1)
                e.args([c, blank], 2)
                e.bind(scores, 3, offset: 32)
                e.groups(16)
            }
            let actual = Array(UnsafeBufferPointer(start: scores.fp32 + 8, count: 16))
            try check(scores.fp16[7] == scores.fp16[8], "fixture straddles a single FP16 step")
            for i in stride(from: 0, to: 16, by: 2) {
                let score = try ConversationGate.score(nonblank: Array(actual[i...i+1]))
                try check(abs(score - Double(expected[i])) < 3e-7, "FP32 softmax at \(threshold)")
                try check((score >= threshold) == (i >= 8), "wake side of \(threshold) at row \(i)")
            }
            try check(Set(actual).count == 8, "eight distinct near-threshold probabilities")
        }
        try check((try? ConversationGate.score(nonblank: [.nan])) == nil, "nonfinite probability rejected")
        try check((try? ConversationGate.score(nonblank: [-0.1])) == nil, "negative probability rejected")
    }

    private static func stops(_ session: MetalSession) throws {
        let m = session.meta, v = session.m.vocabSize
        var row = [Float16](repeating: -100, count: v)
        row[m.eosId] = 2
        for beam in [1, 3] {
            for score: Float16 in [1, 2, 3] {
                row[m.waitId] = score
                let result = try session.replayScoresForVerification([row], beam: beam, final: false)
                try check(result.ids.isEmpty && result.stop == (score > 2 ? .wait : .eos),
                          "strict WAIT > EOS for beam \(beam)")
            }
            let final = try session.replayScoresForVerification([row], beam: beam, final: true)
            try check(final.stop == .eos, "final ignores WAIT")
            var lexical = row
            lexical[100] = 50
            let capped = try session.replayScoresForVerification([lexical], beam: beam, final: false)
            try check(capped.ids == [100] && capped.stop == nil, "length cap is not a terminal")
        }
        // The best terminal is WAIT on the prompt. A later EOS triggers the
        // bound and must not overwrite the earlier winner's stop.
        row[100] = 3.1
        row[m.waitId] = 3
        var later = [Float16](repeating: -100, count: 3 * v)
        for i in 0..<3 {
            later[i * v + m.eosId] = 2
            later[i * v + 100] = 1.8
        }
        let earlier = try session.replayScoresForVerification([row, later], beam: 3, final: false)
        try check(earlier.ids.isEmpty && earlier.stop == .wait, "winning ancestor keeps its own stop")
    }

    private static func daySwitches(_ decoder: ConversationDecoder, _ library: DemoClipLibrary) throws {
        let a = try library.read(library.donor(day: 25)!, from: 0, count: 16)
        let b = try library.read(library.donor(day: -1)!, from: 0, count: 16)
        func fresh(_ data: Data, _ day: Int) throws -> ConversationPrediction {
            decoder.rewind()
            return try decoder.consume(data, day: day)
        }
        let baselineB = try fresh(b, -1)
        let baselineA = try fresh(a, 25)
        try check(!baselineA.awake && !baselineB.awake, "idle donor controls")
        _ = try decoder.consume(a, day: 25)
        try check(decoder.verificationState.frames == 32, "contiguous same-day preroll")
        let switched = try decoder.consume(b, day: -1)
        try check(switched == baselineB && decoder.verificationState.frames == 16,
                  "identity affine rejects the preceding day")
        let returned = try decoder.consume(a, day: 25)
        try check(returned == baselineA && decoder.verificationState.frames == 16,
                  "returning to day 25 does not reconnect discontiguous history")
        let blockA = ConversationBlock(library.donor(day: 25)!)
        let blockB = ConversationBlock(library.donor(day: -1)!)
        let stride = DemoClipLibrary.frameBytes
        let mixed = ConversationChunk(samples: a.prefix(4 * stride) + b.prefix(6 * stride) + a.suffix(6 * stride),
            endBin: 32, slices: [.init(block: blockA, local: 0..<4), .init(block: blockB, local: 0..<6),
                                .init(block: blockA, local: 10..<14), .init(block: blockA, local: 14..<16)])
        try check(mixed.dayStart == 10, "a day can change twice within a single arrival")
        func suffix(_ samples: Data) throws -> [ConversationPrediction] {
            _ = try fresh(a, 25)
            let initial = try decoder.consume(samples, day: mixed.arrival.clip.day, dayStart: mixed.dayStart)
            try check(decoder.verificationState.frames == 16, "a within-arrival switch breaks preroll continuity")
            return [initial, try decoder.consume(a, day: 25)]
        }
        let original = try suffix(mixed.samples)
        let changed = try suffix(Data(count: 10 * stride) + a.suffix(6 * stride))
        try check(original == changed, "changing foreign frames affects neither the day reset nor the next score")
        let last = try decoder.consume(b, day: -1, dayStart: 15)
        try check(last.score == 0, "one eligible row cannot fire a two-row wake")
        try check((try? decoder.consume(b, day: -1, dayStart: 16)) == nil, "reject empty same-day suffix")
        decoder.rewind()
    }

    private struct Take {
        var predictions = [ConversationPrediction]()
        var timings = [Double]()
        var transcript = ConversationTranscript()
        var speechWakes = 0
        var nonspeechWakes = [String]()
        var words: [[String]] { transcript.messages.filter { !$0.isPartner }.map(\.words) }
    }

    private static func replay(_ timeline: ConversationTimelineModel, _ decoder: ConversationDecoder,
                               perturbAfter: Int? = nil, originalPause: Bool = false, skipLead: Int = 0) throws -> Take {
        var stream = ConversationFrameStream(timeline)
        var take = Take()
        decoder.rewind()
        // Change the acquisition phase by trimming actual introductory
        // rest. No padding, oracle input or decoder priming is involved.
        if skipLead > 0 {
            guard skipLead < 16, let skipped = try stream.next(limit: skipLead), skipped.count == skipLead,
                  skipped.slices.allSatisfy({ s in
                      s.block.words.allSatisfy { $0.startBin >= s.block.firstBin + s.local.upperBound }
                  }) else { throw BenchError("Phase check would skip an aligned word") }
        }
        while let packet = try stream.next() {
            let samples: Data
            if originalPause {
                guard timeline.blocks.count == 1, packet.arrival.clip.kind == .silence else {
                    throw BenchError("Expected one unedited pause")
                }
                samples = try timeline.library.read(packet.arrival.clip, from: packet.endBin - packet.count,
                                                    count: packet.count)
            } else {
                samples = packet.endBin > (perturbAfter ?? Int.max) ? Data(count: packet.samples.count) : packet.samples
            }
            let started = clockMs()
            let y = try autoreleasepool {
                try decoder.consume(samples, day: packet.arrival.clip.day, dayStart: packet.dayStart)
            }
            let ms = clockMs() - started
            take.timings.append(ms)
            take.predictions.append(y)
            take.transcript.observe(packet, y, computeMs: ms)
            if y.woke && packet.arrival.clip.kind == .speech { take.speechWakes += 1 }
            if y.woke && packet.arrival.clip.kind != .speech {
                take.nonspeechWakes.append("\(packet.arrival.clip.kind) at bin \(packet.endBin), score \(y.score)")
            }
        }
        try check(stream.position == timeline.bins, "all recording bins consumed")
        return take
    }

    private static func presets(_ library: DemoClipLibrary, _ decoder: ConversationDecoder,
                                _ session: MetalSession) throws -> [ConversationPrediction] {
        var timeline = ConversationTimelineModel(library: library)
        var baseline = [ConversationPrediction]()
        for width in [1, 3] {
            try decoder.selectBeam(width)
            try decoder.warmUp()
            try check(decoder.verificationState.day == nil && decoder.verificationState.frames == 0,
                      "warmup cannot contribute a turn")
            var verified = 0, waits = 0, eos = 0
            for preset in ConversationPreset.allCases {
                try check(timeline.load(preset), "required preset \(preset)")
                let before = session.measurements(complete: false).indirectSearches
                let first = try replay(timeline, decoder)
                let indirect = session.measurements(complete: false).indirectSearches - before
                let feed = first.transcript, times = Percentiles(first.timings)
                let timing = String(format: "%.3f/%.3f", times.p50!, times.p95!)
                print("Beam \(width) · \(preset.rawValue) · \(first.timings.count) chunks · p50/p95 \(timing) ms ·",
                      "\(indirect) GPU searches · \(feed.releases) releases · \(feed.deliveredEdits)/\(feed.referenceCount) edits ·",
                      "\(feed.listeningWakes)/\(feed.silenceWakes) listening/quiet wakes ·",
                      "\(feed.listeningFalseWords)/\(feed.listeningCarryoverWords) listening/carryover words ·",
                      "\(first.timings.filter { $0 > 320 }.count) over 320 ms")
                print(first.words.map { $0.joined(separator: " ") })
                try check(first.speechWakes > 0 && feed.releases > 0 && !feed.pending, "speech woke and released")
                try check(feed.listeningWakes == 0 && feed.silenceWakes == 0,
                          "no nonspeech wakes in \(preset): \(first.nonspeechWakes)")
                try check(feed.deliveredEdits == 0 && feed.releases == (preset == .partner ? 2 : 1),
                          "preset delivers every word in the expected turns")
                try check(feed.leakedBlocks == 0 && feed.silenceFalseWords == 0, "no listening or pause insertions")
                try check(indirect > 0, "GPU search active in \(preset)")
                let initial = verified
                decoder.verifySearch = { hypothesis in
                    guard let stop = hypothesis.stop else { throw BenchError("Unexpected capped preset") }
                    let wait = try session.stopPrefersWait(committed: hypothesis.ids)
                    try check(wait == (stop == .wait), "prefill stop parity at \(preset) proposal \(verified - initial)")
                    verified += 1
                    if wait { waits += 1 } else { eos += 1 }
                }
                defer { decoder.verifySearch = nil }
                let again = try replay(timeline, decoder)
                try check(verified - initial == indirect, "every preset proposal used the indirect path")
                try check(first.predictions == again.predictions && first.words == again.words,
                          "repeatable scores, wake, hypotheses, holds and endpoints")
                decoder.verifySearch = nil
                if preset == .pause && width == 1 {
                    baseline = first.predictions
                    let boundary = timeline.blocks[0].bins / 16 * 16
                    let altered = try replay(timeline, decoder, perturbAfter: boundary)
                    let n = boundary / 16
                    try check(n > 0 && baseline.prefix(n).contains(where: \.awake), "causal prefix includes speech")
                    try check(zip(baseline, altered.predictions).prefix(n).allSatisfy {
                        $0 == $1 && $0.score.bitPattern == $1.score.bitPattern
                    }, "future perturbation preserves all earlier bits")
                    try check(baseline.dropFirst(n) != altered.predictions.dropFirst(n), "future control changes a later output")
                    print("Perturbed future · \(n) bit-identical arrivals through bin \(boundary)")
                }
            }
            print("Beam \(width) · \(verified) independent stop checks · \(waits) WAIT, \(eos) EOS")
        }
        return baseline
    }

    private static func controls(_ decoder: ConversationDecoder, _ library: DemoClipLibrary) throws {
        try decoder.selectBeam(1)
        var chunks = 0, clips = 0, finerScores = 0
        for clip in library.clips where clip.kind == .listening || (clip.kind == .silence && clip.bins == 750) {
            decoder.rewind()
            var nonblank = [Float](), blanks = [Float16]()
            for i in stride(from: 0, to: clip.bins, by: 16) {
                let input = try library.read(clip, from: i, count: min(16, clip.bins - i))
                let y = try decoder.consume(input, day: clip.day)
                try check(!y.woke && !y.awake && y.words.isEmpty, "isolated control \(clip.id), bin \(i)")
                // Until the first sliding-window reset, independently gather
                // all CTC rows directly from the encoder's two output buffers.
                if i < 144 {
                    guard let values = decoder.verificationRuntime.ctcNonblankProb else {
                        throw BenchError("Metal encoder did not publish FP32 CTC probabilities")
                    }
                    nonblank.append(contentsOf: values)
                    blanks.append(contentsOf: decoder.verificationRuntime.ctcBlankProb)
                    let sorted = nonblank.suffix(32).sorted(by: >)
                    try check(y.score == (sorted.count > 1 ? Double(sorted[1]) : 0), "live gate reads FP32 scores")
                    if y.score != (try ConversationGate.score(blanks)) { finerScores += 1 }
                }
                chunks += 1
            }
            clips += 1
        }
        try check(clips >= 4, "standalone passive and continuous silence recordings")
        try check(finerScores > 0, "live encoder captures changes lost to FP16 rounding")
        print("Standalone controls · \(clips) clips · \(chunks) arrivals · zero wakes · \(finerScores) refined scores")

        // The original 14 controls excluded every 500-bin donor, including
        // the spliced pause that woke in the middle of the day-16 preset.
        var timeline = ConversationTimelineModel(library: library)
        for clip in library.clips where clip.kind == .silence && clip.bins != 750 {
            try check(timeline.solo(clip), "select \(clip.id)")
            let take = try replay(timeline, decoder)
            try check(take.predictions.allSatisfy { !$0.woke && !$0.awake && $0.words.isEmpty },
                      "composed \(clip.id): \(take.nonspeechWakes)")
            // Positive control for the donor fix. The untouched file and
            // the edited playback go through exactly the same wake gate.
            if clip.id == "pause-16", clip.segments.map(\.bins) == [206, 202, 92] {
                let source = try replay(timeline, decoder, originalPause: true)
                let bins = source.predictions.indices.filter { source.predictions[$0].woke }.map { ($0 + 1) * 16 }
                try check(decoder.threshold == 0.35 && bins == [224, 416], "uncut day-16 donor remains detectable")
                print("Day-16 source · \(source.nonspeechWakes) · edited peak \(take.predictions.map(\.score).max() ?? 0)")
            }
            clips += 1
            chunks += take.predictions.count
        }
        print("All Studio controls · \(clips) clips · \(chunks) arrivals · zero wakes")
    }

    private static func calibratedPresets(_ decoder: ConversationDecoder, _ library: DemoClipLibrary) throws {
        try decoder.selectBeam(1)
        decoder.updateGate(fixedThreshold: false, extendedHold: true)
        defer { decoder.updateGate(fixedThreshold: true, extendedHold: true) }
        var timeline = ConversationTimelineModel(library: library)
        // A different operating point can change both transcripts and false
        // wakes. Check the actual decision on each arrival and report both.
        for preset in ConversationPreset.allCases {
            try check(timeline.load(preset), "calibrated preset \(preset)")
            let take = try replay(timeline, decoder)
            try check(!take.predictions.isEmpty && take.predictions.allSatisfy {
                $0.fired == ($0.score >= 0.0013289451599121096)
            }, "calibrated gate applied throughout \(preset)")
            let feed = take.transcript
            print("Calibrated · \(preset.rawValue) · \(feed.releases) releases ·",
                  "\(feed.deliveredEdits)/\(feed.referenceCount) edits ·",
                  "\(feed.listeningWakes)/\(feed.silenceWakes) listening/quiet wakes ·",
                  "\(feed.listeningFalseWords)/\(feed.listeningCarryoverWords) listening/carryover words ·",
                  "\(feed.silenceFalseWords) pause words")
            for event in take.nonspeechWakes { print("Calibrated wake · \(event)") }
        }
    }

    private struct RolloverReplay {
        let timeline: ConversationTimelineModel
        let predictions: [ConversationPrediction]
    }

    @MainActor
    private static func playback(_ library: DemoClipLibrary, _ url: URL, baseline: [ConversationPrediction],
                                 rollover: RolloverReplay?) async throws {
        let studio = StudioPlayback(index: library.valIndexSha256)
        try check(studio.selectModel(url), "select Studio pack")
        await studio.prewarm()
        try check(studio.phase == .editing && studio.timings.isEmpty && studio.position == 0, "prewarm outside timing")
        let actor = studio.worker
        let id = try await actor.identity().0
        var options = studio.configuration
        options.useFixedGate = false
        options.extendedHold = false
        options.beam = 3
        studio.configure(options)
        try await actor.prepare(studio.configuration, index: library.valIndexSha256)
        let calibrated = try await actor.identity()
        try check(calibrated.0 == id && calibrated.1 == 0.0013289451599121096 && calibrated.2 == 5,
                  "gate and hold update without loading another model")
        let calibratedOptions = options
        options.useFixedGate = true
        options.extendedHold = true
        options.beam = 1
        studio.configure(options)
        studio.speed = 1.5
        var timeline = ConversationTimelineModel(library: library)
        try check(timeline.load(.pause), "interruption timeline")
        func step() async {
            studio.start(timeline, step: true)
            await studio.job?.value
        }
        var interrupted = false
        for (i, expected) in baseline.enumerated() {
            if i == 1 {
                studio.configure(calibratedOptions)
                try check(studio.configuration == options && !studio.selectModel(url),
                          "paused take rejects model and gate changes")
            }
            if !interrupted && studio.transcript.pending && expected.awake {
                let words = studio.transcript.messages
                let position = studio.position, samples = studio.timings
                try await actor.denyNextSearch()
                await step()
                let reset = try await actor.identity()
                try check(studio.needsRecovery && studio.phase == .paused && studio.error == nil, "suspension pauses")
                try check(studio.transcript.messages == words && studio.timings == samples && studio.position == position,
                          "failed arrival remains unobserved")
                try check(reset.0 == id && reset.3 == nil, "failed session invalidated without unloading weights")
                interrupted = true
            }
            await step()
            try check(studio.prediction == expected && studio.timings.count == i + 1, "resume parity at \(i)")
            let frames = min(16, timeline.bins - i * 16)
            try check(studio.lastBudgetMs == Double(frames * 20) / 1.5, "speed-adjusted partial chunk budget")
        }
        let restored = try await actor.identity()
        try check(interrupted && !studio.needsRecovery && studio.phase == .finished && studio.transcript.releases == 1,
                  "restored turn delivered exactly once")
        try check(restored.0 == id && restored.1 == 0.35 && restored.2 == 12, "fixed threshold restored in place")
        await step()
        try check(studio.phase == .paused && studio.chunks == 1 && studio.position == 16 &&
                  studio.transcript.releases == 0 && studio.prediction == baseline[0], "step after EOF starts a clean take")
        await studio.releaseIdleModel()
        let unloaded = await actor.decoder == nil
        try check(unloaded && studio.needsRecovery && studio.position == 16, "memory warning drops only idle model state")
        await step()
        try check(!studio.needsRecovery && studio.prediction == baseline[1] && studio.position == 32,
                  "reconstruct displayed prefix after unloading")
        studio.start(timeline)
        studio.pause()
        await studio.job?.value
        try check(studio.phase == .paused && studio.position == 32 && studio.chunks == 2,
                  "immediate pause does not publish an extra arrival")
        studio.speed = 1
        await step()
        try check(studio.position == 48 && studio.prediction == baseline[2] && studio.lastBudgetMs == 320,
                  "one step resumes at the next arrival under the new speed")
        try check(timeline.load(.pause), "replaced timeline")
        await step()
        try check(studio.position == 16 && studio.prediction == baseline[0] && studio.chunks == 1,
                  "a replacement timeline cannot inherit the paused cursor")
        studio.start(timeline)
        studio.reset()
        await studio.job?.value
        try check(studio.phase == .editing && studio.position == 0 && studio.prediction == nil &&
                  studio.timings.isEmpty && studio.transcript.messages.isEmpty, "no stale callbacks after reset")
        studio.configure(calibratedOptions)
        await step()
        let changed = try await actor.identity()
        try check(studio.configuration == calibratedOptions && changed.1 == 0.0013289451599121096 && changed.2 == 5,
                  "between-take options take effect on the first chunk")

        // Rapid transport and menu changes must never publish an arrival
        // from a cancelled take into the next one.
        for i in 0..<12 {
            studio.reset()
            studio.configure(i.isMultiple(of: 2) ? options : calibratedOptions)
            studio.start(timeline, step: true)
            studio.reset()
        }
        await studio.job?.value
        try check(studio.phase == .editing && studio.position == 0 && studio.timings.isEmpty &&
                  studio.transcript.messages.isEmpty && studio.error == nil, "rapid reset leaves a clean editor")

        if let rollover {
            timeline = rollover.timeline
            options.beam = 3
            studio.configure(options)
            for (i, expected) in rollover.predictions.enumerated() {
                if i == 159 {
                    let messages = studio.transcript.messages
                    try await actor.denyNextSearch()
                    await step()
                    try check(studio.position == 2544 && studio.needsRecovery && studio.transcript.rollovers == 1 &&
                              studio.transcript.messages == messages, "interruption keeps the rolled prefix intact")
                } else if i == 172 {
                    await studio.releaseIdleModel()
                    try check(studio.needsRecovery, "evict a paused model with a carried prefix")
                }
                await step()
                try check(studio.prediction == expected && studio.timings.count == i + 1 &&
                          studio.chunks == i + 1 && !studio.needsRecovery, "Beam-3 rollover recovery at \(i)")
            }
            try check(studio.phase == .finished && studio.position == timeline.bins &&
                      studio.transcript.rollovers == 1 && studio.transcript.messages.last?.words.last == "depletion",
                      "finish once with the complete tail after two interruptions")
            print("Beam 3 · \(studio.chunks) identical arrivals after suspension and memory pressure across rollover")
        }
        if library.t15Speech.count == 713 {
            studio.reset()
            options.beam = 1
            studio.configure(options)
            try check(timeline.load(.pause), "post-release recovery fixture")
            var evicted = false
            for (i, expected) in baseline.enumerated() {
                if studio.prediction?.endpoint == .quiet {
                    await studio.releaseIdleModel()
                    evicted = true
                }
                await step()
                try check(studio.prediction == expected && studio.chunks == i + 1,
                          "restore exactly the observed quiet frames at \(i)")
            }
            try check(evicted && studio.phase == .finished && studio.transcript.releases == 1,
                      "memory pressure at a quiet release preserves the next gate decision")
        }
        await studio.close()
    }

    private static func backgroundErrors() throws {
        let denial = NSError(domain: MTLCommandBufferErrorDomain, code: Int(MTLCommandBufferError.notPermitted.rawValue))
        let wrapped = NSError(domain: "Test", code: 1, userInfo: [NSUnderlyingErrorKey: denial])
        try check(MetalBackgroundError.matches(denial) && MetalBackgroundError.matches(wrapped), "Metal permission denial")
        for detail in ["Background execution not permitted", "Insufficient permission to run in the background"] {
            let internalError = NSError(domain: MTLCommandBufferErrorDomain, code: Int(MTLCommandBufferError.internal.rawValue),
                                        userInfo: [NSLocalizedDescriptionKey: detail])
            try check(MetalBackgroundError.matches(internalError), "explicit background rejection in internal error")
        }
        for code: MTLCommandBufferError.Code in [.internal, .accessRevoked, .timeout, .pageFault, .outOfMemory] {
            try check(!MetalBackgroundError.matches(NSError(domain: MTLCommandBufferErrorDomain, code: Int(code.rawValue))),
                      "GPU faults must remain visible")
        }
    }

    private static func longSentence(_ decoder: ConversationDecoder, _ library: DemoClipLibrary) throws -> RolloverReplay? {
        guard let clip = library.clips.first(where: { $0.id == "val-231" }) else { return nil }
        var rollover: RolloverReplay?
        try decoder.selectBeam(1)
        var timeline = ConversationTimelineModel(library: library)
        timeline.clear()
        timeline.insert(clip)
        let take = try replay(timeline, decoder)
        try check(take.transcript.rollovers == 0, "long trial avoids legacy 1488 rollover")
        try check(take.words.count == 1 && take.words[0].last == "depletion" &&
                  take.transcript.releases == 1 && take.transcript.deliveredEdits <= 1,
                  "val-231 releases the complete turn with its tail intact")
        print("Long trial · \(clip.id) (\(clip.bins) bins) · \(take.transcript.deliveredEdits)/\(take.transcript.referenceCount) edits · no rollover")

        // Keep speaking across a mixed quantum, one whole arrival using
        // the identity transform, then a return to the initial session.
        decoder.rewind()
        guard let wake = take.predictions.firstIndex(where: \.woke) else { throw BenchError("Missing long-trial wake") }
        for index in 0...wake {
            _ = try decoder.consume(library.read(clip, from: index * 16, count: 16), day: clip.day)
        }
        let before = decoder.verificationState.frames
        let rest = try library.read(library.donor(day: -1)!, from: 0, count: 16)
        let speech = try library.read(clip, from: (wake + 1) * 16, count: 16)
        let half = DemoClipLibrary.frameBytes * 8
        _ = try decoder.consume(Data(speech.prefix(half)) + rest.suffix(half), day: -1, dayStart: 8)
        try check(decoder.verificationBoundDay == clip.day && decoder.verificationState.frames == before + 16,
                  "a mixed arrival keeps its outgoing affine")
        _ = try decoder.consume(rest, day: -1)
        try check(decoder.verificationBoundDay == -1 && decoder.verificationState.frames == before + 32,
                  "switch affine without resetting open attention")
        _ = try decoder.consume(speech, day: clip.day)
        try check(decoder.verificationBoundDay == clip.day && decoder.verificationState.frames == before + 48,
                  "restore initial session during the same turn")
        decoder.rewind()

        for id in ["val-7", "val-81", "val-485"] {
            guard let item = library.t15Speech.first(where: { $0.id == id }) else { continue }
            try check(timeline.solo(item), "solo \(id)")
            let solo = try replay(timeline, decoder)
            let feed = solo.transcript
            try check(feed.pending && feed.releases == 0 && feed.rollovers == 0 &&
                      feed.headline(finished: true).wer == feed.liveWER && feed.liveEdits < feed.deliveredEdits,
                      "honest EOF \(id)")
            try check(timeline.appendRecordedRest(), "append recorded rest for \(id)")
            let extended = try replay(timeline, decoder)
            let prefix = item.bins / 16
            try check(extended.predictions.prefix(prefix) == solo.predictions.prefix(prefix),
                      "rest cannot change completed solo arrivals for \(id)")
            try check(extended.transcript.releases == 1 && !extended.transcript.pending &&
                      extended.transcript.deliveredEdits <= feed.liveEdits,
                      "recorded rest releases the turn without increasing edits for \(id)")
            print("Recorded rest · \(id) · \(prefix) unchanged complete arrivals ·",
                  "\(extended.transcript.releases) releases · \(extended.transcript.liveEdits) displayed edits")
        }

        // These are ordinary editor operations. No test capacity override,
        // padded frames or change to the model manifest.
        func splice(first: Int, skip: Int = 0) throws {
            try check(timeline.solo(clip) && timeline.split(timeline.blocks[0].id, after: first, pause: 75),
                      "construct a real over-capacity stream")
            timeline.remove(timeline.blocks[2].id)
            timeline.remove(timeline.blocks[1].id)
            timeline.insert(clip)
            if skip > 0 {
                try check(timeline.split(timeline.blocks[1].id, after: skip, pause: 75), "trim the second onset")
                timeline.remove(timeline.blocks[2].id)
                timeline.remove(timeline.blocks[1].id)
            }
        }
        for width in [1, 3] {
            try decoder.selectBeam(width)
            if library.t15Speech.count == 713 {
                guard let late = library.t15Speech.first(where: { $0.id == "val-358" }),
                      let rest = library.donor(day: late.day), timeline.solo(late),
                      timeline.insert(rest, pause: 250) != nil else { throw BenchError("Missing late-turn fixture") }
                let brief = try replay(timeline, decoder)
                try check(brief.transcript.pending && brief.transcript.releases == 0,
                          "a short existing pause can end before a release")
                try check(timeline.appendRecordedRest() && !timeline.appendRecordedRest(),
                          "offer one explicit rest replay after a short pause")
                let longer = try replay(timeline, decoder)
                try check(longer.predictions.prefix(brief.predictions.count).elementsEqual(brief.predictions) &&
                          longer.transcript.releases == 1 && !longer.transcript.pending &&
                          longer.transcript.silenceWakes == 0, "extend the take without changing any earlier arrival")
                guard let trial = library.t15Speech.first(where: { $0.id == "val-7" }),
                      timeline.solo(trial), timeline.split(timeline.blocks[0].id, after: 7, pause: 400),
                      timeline.appendRecordedRest() else { throw BenchError("Missing day-14 pause fixture") }
                let gap = try replay(timeline, decoder)
                let before = gap.predictions[1712 / 16 - 1], after = gap.predictions[1744 / 16 - 1]
                try check(before.endpoint == .quiet && !after.awake && after.score < 0.35 &&
                          gap.transcript.silenceWakes == 0 && gap.transcript.releases == 2 &&
                          gap.transcript.deliveredEdits == 0, "no cold-start wake inside continuous day-14 rest")
                print("Beam \(width) · day-14 post-release score \(after.score) · no quiet wake")
                // The grid of a preceding take can expose a single CTC
                // hit before the long hesitation inside trial 292.
                timeline.clear()
                for name in ["val-466", "heard-0-1", "pause-isolated", "val-292"] {
                    guard let clip = library.clips.first(where: { $0.id == name }),
                          timeline.insert(clip, pause: 150) != nil else { throw BenchError("Missing \(name)") }
                }
                try check(timeline.appendRecordedRest(), "same-day tail after the long hesitation")
                let hesitation = try replay(timeline, decoder)
                try check(hesitation.predictions[1488 / 16 - 1].endpoint == nil &&
                          hesitation.predictions[(1086 / 16)..<(2066 / 16)].allSatisfy { $0.endpoint == nil } &&
                          hesitation.transcript.releases == 2 && !hesitation.transcript.pending,
                          "one active arrival cannot release inside the hesitation in trial 292")
                guard let longGap = library.t15Speech.first(where: { $0.id == "val-292" }),
                      let end = longGap.words.last?.endBin, timeline.solo(longGap), timeline.appendRecordedRest()
                else { throw BenchError("Missing long hesitation") }
                for shift in 0..<16 {
                    let shifted = try replay(timeline, decoder, skipLead: shift)
                    let first = shifted.predictions.firstIndex { $0.endpoint != nil }
                    try check(shifted.transcript.releases == 1 && !shifted.transcript.pending &&
                              shift + ((first ?? -1) + 1) * 16 >= end && shifted.transcript.silenceWakes == 0,
                              "trial 292 releases once after speech at phase \(shift)")
                }
                print("Beam \(width) · val-292 · one release after speech at all 16 arrival phases")
                // A held EOS used to win at 2864 while CTC was already
                // firing on the fourth sentence of this unpadded stream.
                timeline.clear()
                for id in [176, 254, 405, 470] {
                    guard let sentence = library.t15Speech.first(where: { $0.id == "val-\(id)" }) else {
                        throw BenchError("Missing day-16 sentence \(id)")
                    }
                    timeline.insert(sentence)
                }
                let joined = try replay(timeline, decoder)
                try check(timeline.bins == 3872 && joined.transcript.referenceCount == 32,
                          "full day-16 stress stream")
                let active = joined.predictions[2864 / 16 - 1]
                try check(active.fired && active.awake && active.endpoint == nil,
                          "day-16 renewed activity overrides a stale EOS")
                try check(joined.predictions[(2844 / 16)..<(3736 / 16)].allSatisfy { $0.endpoint == nil } &&
                          joined.transcript.liveEdits <= 1,
                          "no release inside the fourth sentence")
                print("Beam \(width) · day-16 bin 2864 · score \(active.score) · \(joined.transcript.liveEdits)/\(joined.transcript.referenceCount) edits")
            }
            try splice(first: 8)
            let resumed = try replay(timeline, decoder)
            try check(resumed.transcript.refreshes == 1 && resumed.transcript.releases == 1 &&
                      resumed.words.count == 1 && resumed.words[0].last == "depletion",
                      "a pause can refresh a window without ending the turn")
            try check(resumed.predictions.filter(\.refreshed).allSatisfy { !$0.woke && $0.endpoint == nil },
                      "a context refresh is neither a wake nor a release")

            // The actual 2,544-bin boundary now falls during active speech.
            try splice(first: 11, skip: 2)
            let stream = try replay(timeline, decoder)
            if width == 3 { rollover = RolloverReplay(timeline: timeline, predictions: stream.predictions) }
            let rolls = stream.predictions.indices.filter { stream.predictions[$0].rolled }
            try check(rolls == [2544 / 16 - 1] && stream.predictions[rolls[0]].endpoint == nil &&
                      stream.predictions[rolls[0]].fired, "roll once during speech at 2544 without releasing")
            try check(stream.words.count == 1 && stream.words[0].last == "depletion", "preserve rollover tail")
            let altered = try replay(timeline, decoder, perturbAfter: 2544)
            try check(stream.predictions.prefix(159) == altered.predictions.prefix(159) &&
                      stream.predictions.dropFirst(159) != altered.predictions.dropFirst(159),
                      "post-rollover perturbation preserves every arrival through 2544")
            print("Beam \(width) · \(timeline.bins) bins · one rollover · \(stream.transcript.liveEdits)/\(stream.transcript.referenceCount) displayed edits · tail retained")

            try splice(first: 7)
            let quiet = try replay(timeline, decoder)
            let at = 2544 / 16 - 1
            try check(quiet.predictions.count > at && quiet.predictions[at].rolled &&
                      quiet.predictions[at].words == quiet.predictions[at - 1].words &&
                      quiet.predictions[at].hold > quiet.predictions[at - 1].hold,
                      "a rollover in quiet neither repeats the last word nor discards the hold")
        }
        return rollover
    }

    private static func run(_ library: DemoClipLibrary, _ url: URL) throws -> ([ConversationPrediction], RolloverReplay?) {
        let decoder = try ConversationDecoder(directory: url, valIndexSha256: library.valIndexSha256)
        let runtime = decoder.verificationRuntime
        guard let session = runtime.kernels as? MetalSession else { throw BenchError("Expected native Metal") }
        try check(decoder.model.name == "Small · W8/Q8 Metal · de1ec049" && decoder.model.lookaheadMs == 0,
                  "staged soup3 pack")
        try check(session.options.gpuSearch && session.options.gate == nil && !session.options.ctcGated
                  && decoder.verificationState.budget == 48, "independent GPU search settings")
        try check(session.gpu.projectTurn == nil && session.gpu.programs["saveEntry"] == nil &&
                  !session.gpu.programs.keys.contains { $0.hasPrefix("revision") },
                  "no revision pipelines at launch")
        try probabilities(session)
        try stops(session)
        try daySwitches(decoder, library)
        let rollover = try longSentence(decoder, library)
        try controls(decoder, library)
        let baseline = try presets(library, decoder, session)
        try calibratedPresets(decoder, library)
        try check(session.gpu.projectTurn == nil && session.gpu.programs["revisionEntry"] == nil, "live-only revision isolation")
        runtime.encoderMs = [1]; runtime.ingestMs = [2]; runtime.prefillMs = [3]
        runtime.step1Ms = [4]; runtime.step3Ms = [5]
        decoder.rewind()
        try check([runtime.encoderMs, runtime.ingestMs, runtime.prefillMs, runtime.step1Ms, runtime.step3Ms]
            .allSatisfy(\.isEmpty), "reset all per-take timing arrays")
        // First actual Pass 2 must still work after a live-only session.
        try runtime.prepareBenchmarkMode(.pass2)
        let donor = library.donor(day: 25)!
        let arrived = try library.read(donor, from: 0, count: 16) + library.read(donor, from: 16, count: 16)
        let recording = try V2dRecording(arrived, frames: 32, channels: 512, dtype: .fp16)
        try runtime.reset(day: 25, revisionOnly: true)
        try runtime.beginRevision(recording)
        _ = try runtime.decode(beam: 1, final: true, maxTokens: 8)
        try check(session.gpu.projectTurn != nil && session.gpu.programs["revisionEntry"] != nil, "lazy revision materialized")
        runtime.endRevision()
        return (baseline, rollover)
    }

    // Retrospective attribution only, after the entire decode. Keep every
    // observed pause addition in the total even if it was later corrected.
    private static func pauseAdditions(_ timeline: ConversationTimelineModel, _ take: Take) throws
        -> (late: Int, early: Int, errors: Int, retracted: Int) {
        let total = take.transcript.silenceFalseWords
        guard total > 0 else { return (0, 0, 0, 0) }
        var offset = 0, pauses = [Range<Int>](), references = [String](), ends = [Int]()
        for block in timeline.blocks {
            if block.clip.kind == .silence { pauses.append(offset..<(offset + block.bins)) }
            if block.clip.kind == .speech {
                for word in block.words {
                    references.append(word.text.lowercased())
                    ends.append(offset + word.endBin - block.firstBin)
                }
            }
            offset += block.bins
        }
        var draft = [String](), origins = [Int](), words = [String](), arrivals = [Int]()
        for (i, prediction) in take.predictions.enumerated() {
            if prediction.words != draft {
                let end = min(16 * (i + 1), offset)
                let inPause = pauses.contains { $0.contains(end - 1) }
                var next = Array(repeating: inPause ? end : 0, count: prediction.words.count)
                for (before, after) in survivingWords(draft, prediction.words) { next[after] = origins[before] }
                draft = prediction.words
                origins = next
            }
            if prediction.endpoint != nil {
                words += draft
                arrivals += origins
                draft = []
                origins = []
            }
        }
        words += draft
        arrivals += origins
        let survived = arrivals.filter { $0 != 0 }.count
        let alignment = align(references, words)
        try check(survived <= total && alignment.edits == take.transcript.liveEdits, "pause attribution parity")
        var late = 0, early = 0
        for (r, h) in alignment.pairs where references[r] == words[h] && arrivals[h] != 0 {
            if arrivals[h] >= ends[r] { late += 1 } else { early += 1 }
        }
        return (late, early, survived - late - early, total - survived)
    }

    /// Opt-in real-time path audit, unpaced. Output contains identifiers
    /// and measurements only. Pool timings across arrivals, not clip medians.
    private static func audit(_ library: DemoClipLibrary, _ url: URL, flags: Set<String>) throws {
        let beam = flags.contains("--beam-3") ? 3 : 1
        let extended = !flags.contains("--short-hold")
        let decoder = try ConversationDecoder(directory: url, valIndexSha256: library.valIndexSha256,
            fixedThreshold: !flags.contains("--calibrated"), extendedHold: extended, beam: beam)
        try check(decoder.model.pureMetal && decoder.model.lookaheadMs == 0 &&
                  decoder.model.checkpoint.hasPrefix("de1ec049") && decoder.model.calibratedThreshold != nil,
                  "expected the trained soup3 pack")
        let paired = flags.contains("--paired-search")
        if paired {
            try decoder.selectBeam(3)
            try decoder.warmUp()
            try decoder.selectBeam(1)
        }
        try decoder.warmUp()
        var timeline = ConversationTimelineModel(library: library)
        func record(_ name: String, group: String, originalPause: Bool) throws {
            var peak = 0, capped = 0
            let budget = decoder.verificationState.budget
            decoder.verifySearch = { h in
                peak = max(peak, h.ids.count)
                if h.stop == nil || h.ids.count >= budget { capped += 1 }
            }
            defer { decoder.verifySearch = nil }
            let take = try replay(timeline, decoder, originalPause: originalPause)
            let feed = take.transcript
            let additions = try pauseAdditions(timeline, take)
            let ends = take.predictions.indices.compactMap { i in
                take.predictions[i].endpoint.map { _ in min((i + 1) * 16, timeline.bins) }
            }
            var intervals = [String: ClosedRange<Int>]()
            var offset = 0
            for b in timeline.blocks {
                if b.clip.kind == .speech, let first = b.words.first, let last = b.words.last {
                    let lo = intervals[b.clip.id]?.lowerBound ?? (offset + first.startBin - b.firstBin)
                    intervals[b.clip.id] = lo...(offset + last.endBin - b.firstBin)
                }
                offset += b.bins
            }
            let early = ends.filter { end in
                intervals.values.contains { (group == "validation" || $0.lowerBound <= end) && end < $0.upperBound }
            }
            var row: [String: Any] = [
                "split": "val", "checkpoint": decoder.model.checkpoint, "id": name, "group": group,
                "beam": decoder.beam, "threshold": decoder.threshold, "extended": extended,
                "blocks": timeline.blocks.map { "\($0.clip.id)/\($0.firstBin)/\($0.bins)" },
                "bins": timeline.bins, "words": feed.referenceCount, "displayed": feed.liveEdits,
                "released": feed.deliveredEdits, "pending": feed.pending, "turns": feed.releases,
                "stops": take.predictions.compactMap { $0.endpoint?.rawValue },
                "endBins": ends, "earlyBins": early, "rollovers": feed.rollovers, "refreshes": feed.refreshes,
                "maxTokens": peak, "caps": capped,
                "speechWakes": take.speechWakes, "listeningWakes": feed.listeningWakes, "quietWakes": feed.silenceWakes,
                "listeningWords": feed.listeningFalseWords, "carryover": feed.listeningCarryoverWords,
                "quietWords": feed.silenceFalseWords, "quietLate": additions.late, "quietEarly": additions.early,
                "quietEdits": additions.errors, "quietRetracted": additions.retracted,
                "wakeEvents": take.nonspeechWakes, "ms": take.timings,
            ]
            if group == "splice" {
                let target = timeline.blocks.last(where: { $0.clip.kind == .speech })?.words.last
                row["tailMatched"] = target != nil && target?.text.lowercased() == take.words.last?.last
            }
            try FileHandle.standardOutput.write(contentsOf: JSONSerialization.data(withJSONObject: row,
                options: [.sortedKeys, .withoutEscapingSlashes]) + Data([10]))
        }
        // Pair adjacent takes to limit bias from changes in system load.
        // Alternate which search goes first. Preparation stays outside timing.
        var first = 1
        func measure(_ name: String, group: String, originalPause: Bool = false) throws {
            for width in paired ? [first, 4 - first] : [beam] {
                try decoder.selectBeam(width)
                try record(name, group: group, originalPause: originalPause)
            }
            first = 4 - first
        }
        if flags.contains("--cover-random") {
            try ConversationStress.coverRandom(library) { name, scenario in
                timeline = scenario
                try measure(name, group: "randomCoverage")
            }
            return
        }
        if flags.contains("--stress") {
            try ConversationStress.run(library) { name, group, scenario in
                timeline = scenario
                try measure(name, group: group)
            }
            return
        }
        if flags.contains("--with-rest") {
            for clip in library.clips where clip.kind == .speech {
                try check(timeline.solo(clip) && timeline.appendRecordedRest(), "same-day rest for \(clip.id)")
                try measure(clip.id, group: clip.day == -1 ? "isolatedRest" : "recordedRest")
            }
            return
        }
        for clip in library.clips {
            let sentence = clip.kind == .speech && clip.day >= 0
            if sentence && flags.contains("--scenes-only") { continue }
            try check(timeline.solo(clip), "select \(clip.id)")
            try measure(clip.id, group: sentence ? "validation" : clip.kind == .speech ? "attempt" : clip.kind.rawValue)
            // Expose the untouched donor too. Keep unedited controls
            // separate from the Studio pack totals and timings.
            if clip.playbackRanges != [0..<clip.bins] {
                try measure("source-\(clip.id)", group: "sourcePause", originalPause: true)
            }
        }
        for preset in ConversationPreset.allCases where timeline.load(preset) {
            try measure(preset.rawValue, group: "preset")
        }
        var seed = ConversationSeed()
        timeline = ConversationTimelineModel(library: library)
        for i in 0..<100 {
            try check(timeline.loadRandomConversation(using: &seed), "random conversation \(i)")
            try measure("random-\(i)", group: "random")
        }

        // Stress the finite context with whole recordings, no inserted
        // rest and no cue-driven resets. Selection uses only timings and
        // word counts. Keep a separate seed from the editor sample.
        let eligible = library.t15Speech.filter {
            $0.words.count >= 6 && $0.words[0].startBin < 150 && $0.bins - $0.words.last!.endBin < 140
        }
        let byDay = Dictionary(grouping: eligible, by: \.day)
        let days = byDay.keys.sorted().filter { byDay[$0]!.count >= 4 }
        for day in days {
            timeline.clear()
            for clip in byDay[day]!.prefix(4) { timeline.insert(clip) }
            try measure("day-\(day)", group: "joinedSameDay")
        }
        seed = ConversationSeed()
        let mixed = eligible.shuffled(using: &seed)
        for i in 0..<min(10, mixed.count / 4) {
            timeline.clear()
            for clip in mixed[(4 * i)..<(4 * i + 4)] { timeline.insert(clip) }
            try measure("mixed-\(i)", group: "joinedMixed")
        }
        if let day = days.max(by: { byDay[$0]!.count < byDay[$1]!.count }) {
            timeline.clear()
            for clip in byDay[day]! { timeline.insert(clip) }
            try measure("continuous-\(day)", group: "endurance")
        }
    }

    static func main() async {
        do {
            let args = Array(CommandLine.arguments.dropFirst())
            let sweep = args.starts(with: ["--val-only", "--audit"])
            let flags = Set(args.dropFirst(2))
            let scenarios: Set<String> = ["--with-rest", "--scenes-only", "--stress", "--cover-random"]
            let allowed = scenarios.union(["--beam-3", "--paired-search", "--calibrated", "--short-hold"])
            guard args == ["--val-only"] || args == ["--val-only", "--ctc-gated"] ||
                (sweep && flags.count == args.count - 2 &&
                 flags.intersection(scenarios).count <= 1 &&
                 !flags.isSuperset(of: ["--beam-3", "--paired-search"]) &&
                 flags.isSubset(of: allowed)) else {
                throw BenchError("Expected --val-only [--ctc-gated | --audit [--beam-3 | --paired-search] [--calibrated] [--short-hold] [--scenes-only | --with-rest | --stress | --cover-random]]")
            }
            let library = try DemoClipLibrary(directory: URL(fileURLWithPath: "Resources/Conversation"))
            let url = URL(fileURLWithPath: ".inputs/CausalV2d")
            if sweep { return try audit(library, url, flags: flags) }
            try backgroundErrors()
            try discovery(url, index: library.valIndexSha256)
            let (baseline, rollover) = try autoreleasepool { try run(library, url) }
            try await playback(library, url, baseline: baseline, rollover: rollover)
            print("Conversation Metal passed \(checks) checks")
        } catch {
            FileHandle.standardError.write(Data("\(error.localizedDescription)\n".utf8))
            exit(1)
        }
    }
}
