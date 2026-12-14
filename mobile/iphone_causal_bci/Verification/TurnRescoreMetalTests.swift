import CryptoKit
import Foundation
import Metal

private extension StudioInference {
    func probes() -> (Bool, Int?) {
        (decoder?.turnRescorer != nil, (decoder?.turnRescorer?.lm as? MockLookupRescorer)?.calls)
    }
    func allocated() throws -> Int {
        guard let session = decoder?.verificationRuntime.kernels as? MetalSession else {
            throw BenchError("No active speech model")
        }
        return session.allocatedBytes
    }
    func failNextLM(background: Bool) throws {
        guard let lm = decoder?.turnRescorer?.lm as? MockLookupRescorer else { throw BenchError("Missing lookup") }
        if background {
            let denied = NSError(domain: MTLCommandBufferErrorDomain, code: Int(MTLCommandBufferError.notPermitted.rawValue))
            lm.failNext = NSError(domain: NSCocoaErrorDomain, code: 1, userInfo: [NSUnderlyingErrorKey: denied])
        } else {
            lm.failNext = BenchError("Injected LM failure")
        }
    }
    func releaseProbe() throws -> () -> Bool {
        guard let scorer = decoder?.turnRescorer,
              let search = scorer.whisper as? MetalTurnSearch,
              let beam = search.beamBufferForVerification else { throw BenchError("Missing scorer") }
        // Check actual buffer lifetimes as well as Swift ownership. The
        // process-wide device counter also includes driver allocations.
        let background = search.backgroundCacheForVerification
        return { [weak lm = scorer.lm, weak search, weak beam, weak background,
                  weak page = background.buffer(0)] in
            lm == nil && search == nil && beam == nil && background == nil && page == nil
        }
    }
}

extension TurnRescoreTests {
    private static let modelURL = URL(fileURLWithPath: ".inputs/CausalV2d")
    private static let liveText = "are you talking about the acid rain situation or the also depletion"
    private static let revisedText = "are you talking about the acid rain situation or the ozone depletion"

    private static func library() throws -> DemoClipLibrary {
        let lib = try DemoClipLibrary(directory: URL(fileURLWithPath: "Resources/Conversation"))
        guard lib.valIndexSha256 == "bc7c6edc8f21d94bc0191062d2f3bcfe5c10c4f7b05fab462b8f3aa3b2dc10f4" else {
            throw BenchError("Require T15 validation library")
        }
        return lib
    }

    private static func solo(_ library: DemoClipLibrary) throws -> ConversationTimelineModel {
        guard let clip = library.clips.first(where: { $0.id == "val-231" }) else {
            throw BenchError("Missing val-231")
        }
        var timeline = ConversationTimelineModel(library: library)
        timeline.clear()
        timeline.insert(clip)
        return timeline
    }

    private static func takes(_ library: DemoClipLibrary) throws -> [(String, ConversationTimelineModel)] {
        var timeline = ConversationTimelineModel(library: library)
        var takes = [(String, ConversationTimelineModel)]()
        for (i, preset) in ConversationPreset.allCases.enumerated() {
            try check(timeline.load(preset), "preset \(preset.rawValue)")
            takes.append(("preset-\(i)", timeline))
        }
        // The interruption test also needs a real arrival after release.
        timeline = try solo(library)
        guard let block = timeline.blocks.first, let donor = library.donor(day: block.clip.day)
        else { throw BenchError("Missing same-day donor") }
        timeline.insert(donor, pause: 500)
        takes.append(("val-231", timeline))
        return takes
    }

    private struct Sample: Codable {
        let id: String
        let beam, steps, treeRows, batches: Int
        let beamMs, bgMs, beamGPUms, bgGPUms: Double
        var retained: Int?
        var retainedBGms: Double?
    }

    private struct Comparison: Codable {
        let id: String
        let beam: Int
        let tokens: [[Int]]
        let texts: [String]
        let raw, bg: [Double]
        let forced: [Double]?
        let cachedRaw, cachedBG: [Double]?
        let archiveTokens: [[Int]]?
        var retainedBG: [Double]?
    }

    private struct Capture: Codable {
        var split = "val"
        var source = ValidationBeamCache.digest
        var allCued = false
        var cases = [Comparison]()
        var samples = [Sample]()
    }

    private static func summary(_ values: [Double]) -> String {
        let p = Percentiles(values)
        return String(format: "%.3f/%.3f", p.p50 ?? 0, p.p95 ?? 0)
    }

    // Optional Python control. Layout [layer, time, 2, heads, 64].
    private static func dump(_ cache: MetalCache, count: Int, to url: URL) throws {
        var data = Data()
        for layer in 0..<cache.layers {
            for t in 0..<count {
                cache.read(layer: layer, time: t).map(Float16.init).withUnsafeBytes { data.append(contentsOf: $0) }
            }
        }
        try data.write(to: url, options: .atomic)
    }

    // Blits and file I/O are restricted to a second, untimed Mac pass.
    private static func trace(_ search: MetalTurnSearch, session: MetalSession,
                              candidates: [TurnRescoreCandidate], bg: [Double], base: URL) throws {
        let width = candidates.count, vocab = session.m.vocabSize
        let device = session.gpu.device
        let bytes = 4 * session.turnTreeCapacity * vocab
        guard let queue = device.makeCommandQueue(),
              let staging = device.makeBuffer(length: bytes, options: .storageModeShared)
        else { throw BenchError("Logit staging allocation failed") }
        func copy(_ logits: MTLBuffer, _ rows: Int, into data: inout Data, truncate: Bool = false) throws {
            guard let cmd = queue.makeCommandBuffer(), let blit = cmd.makeBlitCommandEncoder()
            else { throw BenchError("Logit staging command failed") }
            let stride = 4 * vocab
            blit.copy(from: logits, sourceOffset: 0, to: staging, destinationOffset: 0, size: stride * rows)
            blit.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            guard cmd.status == .completed else { throw BenchError("Logit staging failed") }
            for i in 0..<rows {
                data.append(staging.contents().advanced(by: i * stride).assumingMemoryBound(to: UInt8.self),
                            count: truncate ? 4 * (session.meta.eosId + 1) : stride)
            }
        }
        var data = Data()
        let paths = try search.traceForVerification(beam: width) { try copy($0, $1, into: &data) }
        try check(paths.map(\.tokens) == candidates.map(\.tokens) && paths.map(\.rawLogProb) == candidates.map(\.rawLogProb),
                  "identical single-buffer and traced search")
        try data.write(to: base.appendingPathExtension("beam.f32"), options: .atomic)
        data = Data()
        let traced = try session.gpu.buffer(bytes, "Verify silence logits")
        search.teacherTrace = traced
        defer { search.teacherTrace = nil }
        let replayed = try search.backgroundLogProbs(paths.map(\.tokens))
        try check(replayed == bg && search.teacherBatches == 1, "single-tree silence trace")
        try copy(traced, search.teacherRows, into: &data, truncate: true)
        try data.write(to: base.appendingPathExtension("bg.f32"), options: .atomic)
        try JSONEncoder().encode(search.teacherRowsForVerification())
            .write(to: base.appendingPathExtension("prefixes.json"), options: .atomic)
    }

    private static func stress(_ search: MetalTurnSearch, _ session: MetalSession) throws {
        let meta = session.meta, eos = meta.eosId
        let always = Set(meta.suppressTokens), initial = Set(meta.beginSuppressTokens)
        let ids = (0..<128).filter { !always.contains($0) && !initial.contains($0) }
        guard ids.count >= 32, let suppressed = always.first(where: { $0 >= 0 && $0 < eos }),
              let space = initial.first(where: { $0 >= 0 && $0 < eos && !always.contains($0) })
        else { throw BenchError("Expected soup3 token masks") }
        var logits = Array(repeating: Float(-40), count: session.m.vocabSize)
        // All 16 winners within a single 128-wide tile, including exact ties.
        // WAIT overwhelms the full-vocab normalizer by thousands of nats.
        logits[meta.waitId] = 10_000
        logits[suppressed] = 9000
        logits[eos] = 4
        logits[space] = 6
        for (i, id) in ids.prefix(32).enumerated() { logits[id] = 5 - Float(i / 2) * 0.25 }
        for first in [true, false] {
            let (stop, tokens, scores) = try search.distributionForVerification(logits, first: first)
            let permitted = (0..<eos).filter { !always.contains($0) && (!first || !initial.contains($0)) }
            let normalizer = log((permitted + [eos]).reduce(0.0) { $0 + exp(Double(logits[$1])) })
            let expected = permitted.sorted { logits[$0] == logits[$1] ? $0 < $1 : logits[$0] > logits[$1] }
            try check(tokens.elementsEqual(expected.prefix(16)), "exact lexical top 16, ties and begin mask")
            try check(abs(stop - (Double(logits[eos]) - normalizer)) < 2e-6, "EOS in allowed denominator")
            try check(zip(tokens, scores).allSatisfy { abs(Double(logits[$0]) - normalizer - $1) < 2e-6 },
                      "suppressed mass cannot affect raw scores")
        }
        try rejects("suppressed token") { _ = try search.backgroundLogProbs([[suppressed]]) }
        try rejects("initial space") { _ = try search.backgroundLogProbs([[space]]) }
        try rejects("token budget") { _ = try search.backgroundLogProbs([Array(repeating: ids[0], count: 48)]) }
        let long = ids.prefix(16).map { [$0, space] + Array(repeating: $0, count: 45) }
        let scores = try search.backgroundLogProbs(long)
        try check(search.teacherBatches > 1 && scores.count == long.count && scores.allSatisfy(\.isFinite),
                  "disjoint 47-token paths split within one command buffer")
        let reverse = try search.backgroundLogProbs(long.reversed())
        try check(zip(scores, reverse.reversed()).allSatisfy { abs($0 - $1) < 0.001 },
                  "no causal attention across siblings or batch boundaries")
    }

    // A partial final arrival leaves both unobserved values in its input
    // recording and stale KV in the following Flash tile. Change both without
    // changing a single observed bin. Neither signal can enter N-best scores.
    private static func futureControl(_ search: MetalTurnSearch, _ runtime: CausalStreamingEngine.V2d,
                                      _ lib: DemoClipLibrary) throws {
        let end = 1013, frames = 1152
        guard let clip = lib.clips.first(where: { $0.id == "val-231" && $0.bins > end }) else {
            throw BenchError("Need the validation prefix for the future control")
        }
        var observed = Data()
        for start in stride(from: 0, to: end, by: 16) {
            observed.append(try lib.read(clip, from: start, count: min(16, end - start)))
        }
        func replay(_ value: Float16) throws -> [[MetalTurnSearch.Path]] {
            var data = observed
            Array(repeating: value, count: (frames - end) * 512).withUnsafeBytes { data.append(contentsOf: $0) }
            let recording = try V2dRecording(data, frames: frames, channels: 512, dtype: .fp16)
            // First fill the pages in a separate take. In the second take
            // the decoder receives a reference to an entire recording but
            // may read only the first 1,013 bins, with five in its last packet.
            for limit in [frames, end] {
                try runtime.reset(day: clip.day)
                for start in stride(from: 0, to: limit, by: 16) {
                    try runtime.append(recording, start: start, count: min(16, limit - start))
                }
            }
            return try [8, 16].map { try search.finishedPaths(beam: $0) }
        }
        let a = try replay(-3), b = try replay(3)
        try check(a.map(\.count) == [8, 16] && a == b, "all 24 paths and scores invariant to unseen neural bins")
    }

    static func capture(_ archive: ValidationBeamCache, directory: URL, options: Arguments) throws {
        let lib = try library()
        let decoder = try ConversationDecoder(directory: modelURL, valIndexSha256: lib.valIndexSha256)
        let rt = decoder.verificationRuntime
        guard let session = rt.kernels as? MetalSession, decoder.model.checkpoint == archive.checkpoint_sha256 else {
            throw BenchError("Expected Metal soup3")
        }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let start = clockMs()
        let search = try MetalTurnSearch(runtime: rt, prepareBeam: 8)
        print("Device \(session.gpu.device.name) · warmup \(clockMs() - start) ms · silence KV \(search.backgroundBytes) bytes")
        if options.exportKV {
            try dump(search.backgroundCacheForVerification, count: MetalTurnSearch.silenceBins + session.m.prefixSinkBins,
                     to: directory.appendingPathComponent("silence.f16"))
        }
        let sample = archive.rows[231].b16.map(\.tokens)
        let first = try search.backgroundLogProbs(sample)
        try check(first.count == 16 && first.allSatisfy { $0.isFinite && $0 < 0 }, "teacher before first release")
        let pair = try search.backgroundLogProbs([sample[1], sample[0], sample[0]])
        try check(pair[1] == pair[2] && abs(pair[0] - first[1]) < 0.001 && abs(pair[1] - first[0]) < 0.001,
                  "prefix sharing and candidate ordering")
        try rejects("teacher EOS within path") { _ = try search.backgroundLogProbs([[session.meta.eosId]]) }
        try rejects("teacher overflow") { _ = try search.backgroundLogProbs(Array(repeating: [], count: 17)) }
        try rejects("invalid search width") { _ = try search.finishedPaths(beam: 3) }
        try stress(search, session)
        try futureControl(search, rt, lib)
        var report = Capture(allCued: options.allCued)
        func extract(_ label: String, archiveRow: ValidationBeamCache.Trial? = nil, repeat count: Int) throws {
            let source = try session.turnSource()
            // Also trace the actual autonomous endpoint. Its observed source
            // is deliberately different from the archive's cued trial.
            let verify = archiveRow != nil || label.hasPrefix("live-1-val-231-")
            if options.exportKV, verify {
                try dump(source.cache, count: source.visible, to: directory.appendingPathComponent(label + ".f16"))
            }
            for width in [8, 16] {
                if options.allCued { try search.prepareForVerification(beam: width) }
                let start = clockMs()
                let paths = try search.nBest(beam: width)
                let searched = clockMs()
                let ids = paths.map(\.tokens)
                let bg = try search.backgroundLogProbs(ids)
                var retainedBG: [Double]?
                if options.allCued {
                    var measurement = Sample(id: label, beam: width, steps: search.searchSteps,
                        treeRows: search.teacherRows, batches: search.teacherBatches,
                        beamMs: searched - start, bgMs: clockMs() - searched,
                        beamGPUms: search.searchGPUms, bgGPUms: search.teacherGPUms)
                    // Time the full batch for a width-matched benchmark. The
                    // packed MAP control must score exactly the representatives
                    // that the deployed deduplication would send to the teacher.
                    let kept = try TurnRescorer.deduplicate(paths).map(\.tokens)
                    measurement.retained = kept.count
                    if kept == ids {
                        measurement.retainedBGms = measurement.bgMs
                        retainedBG = bg
                    } else {
                        let started = clockMs()
                        let exact = try search.backgroundLogProbs(kept)
                        measurement.retainedBGms = clockMs() - started
                        let all = Dictionary(uniqueKeysWithValues: zip(ids, bg))
                        try check(zip(kept, exact).allSatisfy { abs(all[$0]! - $1) < 0.001 },
                                  "background invariant to alternate tokenizations")
                        retainedBG = exact
                    }
                    report.samples.append(measurement)
                }
                let texts = paths.map { normalizedWords($0.text).joined(separator: " ") }
                try check(paths.count == width && Set(ids).count == width, "distinct finished token paths \(label)")
                try check(paths.allSatisfy { $0.rawLogProb.isFinite && $0.rawLogProb <= 0 }, "valid raw score")
                try check(bg.count == width && bg.allSatisfy { $0.isFinite && $0 <= 0 }, "valid background score")
                for _ in 0..<count {
                    let t0 = clockMs()
                    let next = try search.nBest(beam: width)
                    let t1 = clockMs()
                    let scores = try search.backgroundLogProbs(next.map(\.tokens))
                    let t2 = clockMs()
                    try check(next == paths && bg == scores, "repeatability \(label)")
                    report.samples.append(.init(id: label, beam: width, steps: search.searchSteps,
                        treeRows: search.teacherRows, batches: search.teacherBatches,
                        beamMs: t1 - t0, bgMs: t2 - t1, beamGPUms: search.searchGPUms, bgGPUms: search.teacherGPUms))
                }
                let original = archiveRow?.beam(width).map(\.tokens)
                if options.exportLogits, verify {
                    try trace(search, session: session, candidates: paths, bg: bg,
                              base: directory.appendingPathComponent("\(label)-b\(width)"))
                }
                let forced = verify ? try search.acousticForVerification(ids) : nil
                let rawOnArchive = try original.map(search.acousticForVerification)
                let bgOnArchive = try original.map(search.backgroundLogProbs)
                report.cases.append(.init(id: label, beam: width, tokens: ids, texts: texts, raw: paths.map(\.rawLogProb),
                    bg: bg, forced: forced, cachedRaw: rawOnArchive, cachedBG: bgOnArchive,
                    archiveTokens: original, retainedBG: retainedBG))
                if count > 0 && label.contains("231") {
                    let measures = report.samples.filter { $0.id == label && $0.beam == width }
                    print("\(label) b\(width) top1 \(texts[0]) · \(count) samples · search \(summary(measures.map(\.beamMs))) ms · BG \(summary(measures.map(\.bgMs))) ms")
                }
            }
            let after = try session.turnSource()
            try check(after.visible == source.visible && after.cache === source.cache, "reuse observed source")
            fflush(stdout)
        }

        // Only the offline control receives the archived +24-bin flush.
        let trials = options.allCued ? Array(archive.rows.indices) : [231, 9, 430, 303, 94, 712]
        for id in trials {
            guard let clip = lib.clips.first(where: { $0.id == "val-\(id)" }) else { throw BenchError("Missing validation trial") }
            let frames = min(clip.bins + 24, rt.manifest.neuralCapacity)
            try rt.reset(day: clip.day)
            for start in stride(from: 0, to: frames, by: 16) {
                let count = min(16, frames - start), available = min(count, max(0, clip.bins - start))
                var data = available == 0 ? Data() : try lib.read(clip, from: start, count: available)
                data.append(Data(count: (count - available) * DemoClipLibrary.frameBytes))
                let input = try V2dRecording(data, frames: count, channels: 512, dtype: .fp16)
                try rt.append(input, start: 0, count: count)
            }
            try autoreleasepool {
                try extract(clip.id, archiveRow: archive.rows[id], repeat: options.iterations)
            }
            if options.allCued && (id + 1).isMultiple(of: 50) { print("Cued validation \(id + 1)/\(trials.count)") }
        }
        for b in [1, 3] where !options.allCued {
            try decoder.selectBeam(b)
            for (name, timeline) in try takes(lib) + [("solo-231", solo(lib))] {
                decoder.rewind()
                var stream = ConversationFrameStream(timeline)
                while let packet = try stream.next() {
                    let y = try autoreleasepool {
                        try decoder.consume(packet.samples, day: packet.arrival.clip.day, dayStart: packet.dayStart)
                    }
                    if y.endpoint == .quiet || y.endpoint == .eos {
                        let repeats = name == "val-231" && b == 1 ? options.iterations : 0
                        try extract("live-\(b)-\(name)-\(packet.endBin)", repeat: repeats)
                    }
                }
            }
        }
        try check(try search.backgroundLogProbs(sample) == first, "silence KV persists unchanged across takes")
        for width in [8, 16] where options.iterations > 0 || options.allCued {
            let samples = report.samples.filter { $0.beam == width && $0.id.hasPrefix("val-") }
            print("\(trials.count) validation trials b\(width) n=\(samples.count) p50/p95 ms · search \(summary(samples.map(\.beamMs))) (GPU \(summary(samples.map(\.beamGPUms)))) · BG \(summary(samples.map(\.bgMs))) (GPU \(summary(samples.map(\.bgGPUms)))) · combined \(summary(samples.map { $0.beamMs + $0.bgMs }))")
            if options.allCued {
                let kept = samples.compactMap(\.retainedBGms)
                try check(kept.count == 713, "all deployed teacher batches")
                print("Deduplicated b\(width) · p50/p95 retained \(summary(samples.compactMap(\.retained).map(Double.init))) · BG \(summary(kept)) ms")
            }
        }
        try JSONEncoder().encode(report).write(to: directory.appendingPathComponent("turn_validation.json"), options: .atomic)
    }

    // Use exactly the W8/Q8 beam and silence scores captured above. This is
    // the flushed, cued control. Only the separate Studio replay tests when
    // to release a turn and whether the original stream stayed unchanged.
    static func scoreCued(_ archive: ValidationBeamCache, directory: URL, pack: Qwen35Pack) throws {
        let data = try Data(contentsOf: directory.appendingPathComponent("turn_validation.json"))
        let capture = try JSONDecoder().decode(Capture.self, from: data)
        let config = pack.model.config, width = config.beam
        let cases = capture.cases.filter { $0.beam == width }
        guard capture.allCued, capture.split == "val", capture.source == ValidationBeamCache.digest,
              cases.count == archive.rows.count, capture.cases.count == cases.count * 2 else {
            throw BenchError("Expected both Metal beams from all 713 cued validation trials")
        }
        let lm = try pack.load()
        var before = 0, after = 0, words = 0, corrected = 0, worsened = 0
        var timings = [Double]()
        for (row, record) in zip(archive.rows, cases) {
            try autoreleasepool {
                guard record.id == "val-\(row.trial)", record.archiveTokens == row.beam(width).map(\.tokens),
                      record.texts.count == width, Set(record.tokens).count == width, record.tokens.count == width,
                      record.raw.count == width, record.bg.count == width else {
                    throw BenchError("Incomplete or reordered cued validation capture")
                }
                let paths = try TurnRescorer.deduplicate(record.tokens.indices.map { i in
                    .init(tokens: record.tokens[i], rawLogProb: record.raw[i], text: record.texts[i])
                })
                guard !paths.isEmpty, let bg = record.retainedBG, bg.count == paths.count else {
                    throw BenchError("Missing deployed cued background scores")
                }
                let start = clockMs()
                let ext = try lm.score(candidates: paths.map(\.text), format: config.format)
                timings.append(clockMs() - start)
                let winner = try TurnRescorer.winner(paths, background: bg, external: ext, config: config)
                let truth = normalizedWords(row.ref)
                let initial = align(truth, normalizedWords(record.texts[0])).edits
                let final = align(truth, normalizedWords(paths[winner].text)).edits
                words += truth.count
                before += initial
                after += final
                if final < initial { corrected += 1 }
                if final > initial { worsened += 1 }
            }
        }
        try check(words == 4675 && timings.count == 713, "complete packed validation control")
        print("Cued W8/Q8 · \(lm.modelName) · b\(width) · \(words) words · top1 \(before) → fixed MAP \(after) edits · \(corrected) trials improved, \(worsened) worsened · LM p50/p95 \(summary(timings)) ms")
    }

    @MainActor
    static func replay(lookup: MockLookupRescorer?, pack: Qwen35Pack?, expectedLive: String?) async throws {
        let lib = try library()
        let takes = try takes(lib)
        let worker: StudioInference, descriptor: Qwen35Pack
        if let lookup {
            let scores = lookup.values, model = lookup.model
            worker = StudioInference { pack in
                if pack.weightBytes == 1 { throw MetalBackgroundError() }
                return MockLookupRescorer(model: model, values: scores, weightBytes: pack.weightBytes)
            }
            descriptor = .init(directory: modelURL, model: lookup.model, weightBytes: 0)
        } else if let pack {
            worker = StudioInference()
            descriptor = pack
        } else { throw BenchError("A lookup or an actual pack is required") }
        let studio = StudioPlayback(index: lib.valIndexSha256, worker: worker)
        try check(studio.selectModel(modelURL) && studio.lookahead == "0 ms", "trained 0 ms model")
        func configure(_ edit: (inout StudioConfiguration) -> Void) {
            var settings = studio.configuration
            edit(&settings)
            studio.configure(settings)
        }
        if lookup == nil {
            studio.selectTurnPack(descriptor.directory, enable: false)
            try check(studio.configuration.turnPack == descriptor && studio.error == nil,
                      "folder picker can change the selected pack without loading it")
        } else {
            configure { $0.turnPack = descriptor }
        }
        await studio.prewarm()
        let present = await worker.probes().0
        try check(!studio.configuration.useTurnRescore && !present, "present but disabled")
        if lookup != nil {
            configure { $0.turnPack = .init(directory: descriptor.directory, model: descriptor.model, weightBytes: 1) }
            studio.setTurnRescore(true)
            await studio.prewarm()
            let denied = await worker.probes().0
            try check(studio.configuration.useTurnRescore && !denied && studio.error == nil,
                      "backgrounded load can retry without losing the toggle")
            // The folder changed between menu discovery and loading.
            configure {
                $0.turnPack = .init(directory: descriptor.directory,
                    model: descriptor.model == .small ? .large : .small, weightBytes: 0)
            }
            await studio.prewarm()
            let loaded = await worker.probes().0
            try check(!studio.configuration.useTurnRescore && !loaded && studio.error != nil &&
                      studio.errorSource == .languageModel && studio.phase == .editing,
                      "pack load failure disables only turn scoring")
            configure { $0.turnPack = descriptor }
            studio.error = nil
        }
        var baseline = [[ConversationPrediction]]()
        var golden = ""
        var lmTimes = [Double](), allTimes = [Double]()
        var beamTimes = [Double](), backgroundTimes = [Double]()
        var before = 0
        for enabled in [false, true] {
            if enabled {
                before = try await worker.allocated()
                studio.setTurnRescore(true)
                await studio.prewarm()
                try check(await worker.probes().0 && studio.error == nil, "lazy LM load")
            }
            var take = 0
            for beam in [1, 3] {
                configure { $0.beam = beam }
                var words = 0, released = 0, edits = 0, liveEdits = 0
                var liveTimes = [Double]()
                for (i, entry) in takes.enumerated() {
                    let (name, timeline) = entry
                    try await worker.prepare(studio.configuration, index: lib.valIndexSha256)
                    var stream = ConversationFrameStream(timeline)
                    var transcript = ConversationTranscript()
                    var observed = [ConversationPrediction]()
                    while let p = try stream.next() {
                        let update = try await worker.consume(p.samples, day: p.arrival.clip.day, dayStart: p.dayStart)
                        let y = update.0, ms = update.1
                        transcript.observe(p, y, computeMs: ms)
                        let release = y.endpoint == .quiet || y.endpoint == .eos
                        if !release && p.count == 16 { liveTimes.append(ms) }
                        try check((y.rescore != nil) == (enabled && release), "release-only LM")
                        if let r = y.rescore {
                            // A partner bubble can start during an endpoint hold.
                            let message = transcript.messages.last(where: { !$0.isPartner })
                            try check(r.liveText == y.words.joined(separator: " ") && !r.winningText.isEmpty,
                                      "live and released texts at \(name) \(p.endBin)")
                            try check(message?.rescore == r && message?.words.joined(separator: " ") == r.winningText,
                                      "finalized speaker bubble at \(name) \(p.endBin)")
                            try check(r.totalMs >= r.whisperMs + r.lmMs && r.totalMs <= ms,
                                      "turn timing at \(name) \(p.endBin) · \(r.whisperMs), \(r.lmMs), \(r.totalMs), \(ms)")
                            lmTimes.append(r.lmMs)
                            allTimes.append(r.totalMs)
                            beamTimes.append(r.nBestMs)
                            backgroundTimes.append(r.ilmeMs)
                        }
                        if enabled {
                            var live = y
                            live.turnOutcome = nil
                            guard observed.count < baseline[take].count else { throw BenchError("Unexpected extra arrival") }
                            let expected = baseline[take][observed.count]
                            try check(live == expected && live.score.bitPattern == expected.score.bitPattern,
                                      "unchanged live prediction \(beam) \(name) at \(p.endBin)")
                        } else {
                            golden += "\(beam) \(i) \(p.endBin) \(y.score.bitPattern) \(y.fired) \(y.awake) \(y.woke) \(y.stable) \(y.hold) \(y.holdGoal) \(y.endpoint?.rawValue ?? "-") \(y.words.joined(separator: " "))\n"
                        }
                        if name == "val-231", release {
                            try check(y.endpoint == .quiet && y.words.joined(separator: " ") == liveText,
                                      "autonomous val-231 release")
                            if enabled {
                                print("val-231 beam \(beam) at \(p.endBin) · \(y.endpoint!.rawValue) · \(y.words.joined(separator: " ")) → \(y.rescore?.winningText ?? "-")")
                                try check(y.rescore?.winningText == revisedText && y.rescore?.changed == true,
                                          "live val-231 correction")
                            }
                        }
                        observed.append(y)
                    }
                    if !enabled { baseline.append(observed) }
                    if name == "val-231" {
                        try check(transcript.referenceCount == 12 && transcript.releases == 1 &&
                            transcript.deliveredEdits == (enabled ? 0 : 1) && transcript.liveEdits == 1,
                            "live versus released edits")
                    } else {
                        words += transcript.referenceCount
                        released += transcript.releases
                        edits += transcript.deliveredEdits
                        liveEdits += transcript.liveEdits
                    }
                    try check(observed.count == baseline[take].count, "all arrivals")
                    take += 1
                }
                try check(words == 25 && released == 5 && liveEdits == 0 && (enabled || edits == 0),
                          "unchanged baseline on the four Studio presets")
                print("Presets beam \(beam) · LM \(enabled ? "on" : "off") · \(released) turns · live \(liveEdits)/\(words), released \(edits)/\(words) edits")
                print("Live beam \(beam) · LM \(enabled ? "on" : "off") · \(liveTimes.count) full non-release arrivals · p50/p95 \(summary(liveTimes)) ms")
            }
        }
        let arrivals = baseline.reduce(0) { $0 + $1.count }
        let expectedArrivals = 2 * takes.reduce(0) { $0 + ($1.1.bins + 15) / 16 }
        try check(arrivals == expectedArrivals && lmTimes.count == 12, "two policies, five takes, twelve endpoints")
        if lookup != nil { try check(await worker.probes().1 == lmTimes.count, "one call for each release") }
        let digest = SHA256.hash(data: Data(golden.utf8)).map { String(format: "%02x", $0) }.joined()
        print("\(arrivals) OFF/ON live predictions identical · OFF SHA256 \(digest)")
        if let expectedLive { try check(digest == expectedLive, "original live stream digest") }
        print("\(descriptor.model.label) · \(lookup == nil ? "Metal" : "lookup") · \(lmTimes.count) endpoints · beam \(summary(beamTimes)) ms · BG \(summary(backgroundTimes)) ms · LM \(summary(lmTimes)) ms · total \(summary(allTimes)) ms")
        // Both passes end at exactly the same arrival with the same speech
        // cache capacity. Keep the speech decoder alive across the toggle.
        let active = try await worker.allocated()
        let released = try await worker.releaseProbe()
        studio.setTurnRescore(false)
        // The liveness probe is weak and the controller must keep the speech
        // model resident even when the same factory is used a second time.
        await studio.prewarm()
        try check(!(await worker.probes().0) && released(), "unload external weights, cached silence and beam scratch")
        let after = try await worker.allocated()
        print("Metal device allocation in bytes · before \(before) · on \(active) · off \(after) · off delta \(after - before)")
        // Reactivate after unloading. Drive the real editor controller on
        // exactly the solo trial, including its last 11 observed bins.
        // No donation, synthetic flush or end-of-file decode is available.
        let isolated = try solo(lib)
        studio.setTurnRescore(true)
        await studio.prewarm()
        try check(isolated.blocks.count == 1 && isolated.bins == 1947, "unmodified solo trial")
        for beam in [1, 3] {
            configure { $0.beam = beam }
            var endpoint: Int?
            for _ in stride(from: 0, to: isolated.bins, by: 16) {
                studio.start(isolated, step: true)
                await studio.job?.value
                if let y = studio.prediction, y.endpoint == .quiet || y.endpoint == .eos {
                    try check(endpoint == nil && y.endpoint == .quiet &&
                              y.words.joined(separator: " ") == liveText && y.rescore?.winningText == revisedText,
                              "solo correction only at quiet release")
                    endpoint = studio.position
                }
            }
            try check(endpoint != nil && studio.phase == .finished && studio.position == isolated.bins &&
                      studio.transcript.releases == 1 && studio.transcript.referenceCount == 12 &&
                      studio.transcript.liveEdits == 1 && studio.transcript.deliveredEdits == 0 &&
                      studio.transcript.messages.last?.words.joined(separator: " ") == revisedText,
                      "val-231 solo without a rest suffix")
            print("Solo val-231 beam \(beam) · Quiet tail at \(endpoint ?? 0)/\(isolated.bins) · 1 → 0 edits in 12 words")
            studio.reset()
        }
        if lookup != nil {
            guard let (_, timeline) = takes.last else { throw BenchError("Missing recovery take") }
            configure { $0.beam = 1 }
            try await worker.failNextLM(background: true)
            func step() async {
                studio.start(timeline, step: true)
                await studio.job?.value
            }
            // Recover across the actual release observed in the independent
            // OFF pass. The decoder alone decides where that boundary falls.
            guard let release = baseline[takes.count - 1].firstIndex(where: { $0.endpoint == .quiet }) else {
                throw BenchError("Missing baseline quiet endpoint")
            }
            let end = (release + 1) * 16
            for _ in 0..<release { await step() }
            let before = studio.transcript.messages
            try check(studio.position == end - 16 && studio.phase == .paused, "paused before endpoint")
            await step()
            try check(studio.needsRecovery && studio.phase == .paused && studio.error == nil &&
                      studio.transcript.messages == before && studio.position == end - 16 && studio.timings.count == release,
                      "denied LM does not publish or advance")
            await step()
            try check(!studio.needsRecovery && studio.position == end && studio.transcript.releases == 1 &&
                      studio.transcript.deliveredEdits == 0 && studio.prediction?.rescore?.winningText == revisedText,
                      "one revision after recovery")
            studio.reset()
            try check(studio.position == 0 && studio.phase == .editing && studio.transcript.messages.isEmpty,
                      "reset clears the released message")
            let previous = try await worker.releaseProbe()
            try await worker.failNextLM(background: false)
            for _ in 0...release { await step() }
            try check(!studio.needsRecovery && studio.position == end && studio.transcript.releases == 1 &&
                      studio.prediction?.turnOutcome == .unavailable && studio.transcript.deliveredEdits == 1 &&
                      studio.transcript.messages.last?.words.joined(separator: " ") == liveText &&
                      !studio.configuration.useTurnRescore && previous(), "failed LM retains speech and releases weights")
            await step()
            try check(studio.position == end + 16 && studio.phase == .paused, "speech decoding survives LM failure")
            studio.reset()
        }
        await studio.close()
    }
}
