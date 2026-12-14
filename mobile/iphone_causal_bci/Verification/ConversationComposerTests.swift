// From mobile/iphone_causal_bci (same headless pattern as Verification/build.sh):
// xcrun --sdk macosx swiftc -O -parse-as-library -target arm64-apple-macosx15.0 \
//   App/{BenchmarkMetrics,RunConditions,CausalStreamingEngine,V2dBundle,V2dRuntime,V2dSearch,V2dBenchmark,DemoClipLibrary,ConversationTimelineModel,StudioModel,ConversationDecoder,ConversationTranscript,TurnRescorer}.swift \
//   Verification/{ConversationSeed,ConversationComposerTests}.swift -o /tmp/ConversationComposerTests
// /tmp/ConversationComposerTests --val-only [Resources [TRAINED_V2D_DIRECTORY]]
import CryptoKit
import Foundation

@main
struct ConversationComposerTests {
    private static var checks = 0

    static func check(_ ok: Bool, _ label: String) throws {
        guard ok else { throw BenchError("Conversation check failed: " + label) }
        checks += 1
    }

    static func fixture(_ url: URL) throws -> DemoClipLibrary {
        var bytes = Data()
        var rows = [[String: Any]]()
        func add(_ id: String, _ kind: String, _ day: Int, _ trial: Int, _ n: Int,
                 _ words: [(String, Int, Int)] = []) {
            let isolated = day == -1
            let block = isolated ? (kind == "speech" ? 19 : 15) : 2
            rows.append([
                "id": id, "kind": kind, "offset_bins": bytes.count / 1024, "bins": n, "day": day,
                "date": isolated ? "2024.04.07" : "2023.09.20",
                "normalization": isolated ? "past_block12" : "released_t15",
                "segments": [["trial": trial, "start_bin": 0, "bins": n, "block": block]],
                "words": words.map { ["text": $0.0, "start_bin": $0.1, "end_bin": $0.2] as [String: Any] },
            ])
            for i in 0..<n {
                let values = Array(repeating: Float16((trial * 100 + i) % 1577 + 1), count: 512)
                bytes.append(values.withUnsafeBytes { Data($0) })
            }
        }
        add("val-303", "speech", 2, 303, 213, [
            ("one", 6, 28), ("two", 34, 50), ("three", 54, 75), ("four", 97, 105),
            ("five", 112, 136), ("six", 150, 200)])
        add("pause-2", "silence", 2, 25, 500)
        add("val-4", "speech", 5, 4, 113, [("green", 10, 25), ("light", 67, 83)])
        add("pause-5", "silence", 5, 10, 85)
        add("val-530", "speech", 7, 530, 830, [("now", 776, 788)])
        add("pause-7", "silence", 7, 530, 750)
        add("heard-1-1", "listening", -1, 1, 57, [("day", 0, 37)])
        add("heard-2-3", "listening", -1, 2, 85, [("a", 0, 26), ("kite", 37, 69)])
        add("attempt-1", "speech", -1, 11, 89, [("day", 20, 45)])
        add("pause-isolated", "silence", -1, 5, 200)
        let digest = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
        var manifest: [String: Any] = [
            "schema_version": 1, "channels": 512, "bin_ms": 20, "chunk_bins": 16, "dtype": "<f2",
            "participant": "T15", "file": "conversation_pack.bin", "split": "val", "sha256": digest,
            "val_index_sha256": String(repeating: "a", count: 64), "clips": rows,
            "isolated": ["stats_behavior": "attempted", "stats_blocks": [12]] as [String: Any],
        ]
        let path = url.appendingPathComponent("conversation_pack.bin")
        func write() throws {
            try JSONSerialization.data(withJSONObject: manifest).write(to: url.appendingPathComponent("conversation_pack.json"))
        }
        try bytes.write(to: path)
        try write()
        let valid = try DemoClipLibrary(directory: url)
        try check(valid.clips.count == 10 && valid.hasPartner, "decode complete fixture")
        for (key, bad) in [("split", "test"), ("participant", "T12"), ("file", "../test.bin"),
                           ("sha256", String(repeating: "b", count: 64))] {
            let original = manifest[key]
            manifest[key] = bad
            try write()
            try check((try? DemoClipLibrary(directory: url)) == nil, "reject " + key)
            manifest[key] = original
        }
        manifest["isolated"] = ["stats_behavior": "attempted", "stats_blocks": [12, 19]] as [String: Any]
        try write()
        try check((try? DemoClipLibrary(directory: url)) == nil, "reject later block statistics")
        return valid
    }

    static func editing(_ lib: DemoClipLibrary) throws {
        var timeline = ConversationTimelineModel(library: lib)
        try check(timeline.preset == .partner, "default program")
        let first = timeline.blocks[0]
        let last = timeline.blocks.last!
        timeline.move(first.id, toGap: timeline.blocks.count)
        try check(timeline.blocks.last == first && timeline.blocks.dropLast().last == last, "move forward")
        timeline.move(first.id, toGap: 0)
        try check(timeline.blocks[0] == first, "move backward")
        timeline.duplicate(first.id)
        let copy = timeline.blocks[1]
        try check(first.id != copy.id && first.clip == copy.clip, "duplicate keeps unique identity")
        timeline.remove(first.id)
        try check(timeline.blocks.first == copy && timeline.blocks.count == 6, "delete just one occurrence")
        try check(timeline.duplicate(first.id) == nil, "a stale duplicate callback is harmless")
        try check(timeline.insert(first.clip, at: 999) == nil && timeline.blocks.count == 6, "ignore stale insertion")
        let inserted = timeline.insert(first.clip, at: 2)
        try check(timeline.blocks[2].clip == first.clip && timeline.blocks[2].id == inserted, "insert into gap")
        let pause = timeline.blocks[3]
        timeline.setPause(pause.id, bins: 250)
        try check(timeline.blocks[3].bins == 250, "pause duration")
        timeline.setPause(pause.id, bins: -1)
        try check(timeline.blocks[3].bins == 250, "reject invalid duration")
        let before = timeline.blocks.count
        try check(timeline.split(copy.id, after: 2, pause: 250, moving: pause.id), "drop pause inside speech")
        try check(timeline.blocks.count == before + 1 && timeline.blocks[1].id == pause.id, "move rather than duplicate pause")
        try check(timeline.blocks[1].clip.day == copy.clip.day, "same-day donor")
        try check(timeline.blocks[0].cue == "one two" && timeline.blocks[2].cue == "three four five six", "cut at word boundary")
        let right = timeline.blocks[2]
        try check(timeline.split(right.id, after: 2, pause: 75), "split an existing fragment")
        try check(timeline.blocks[2].cue == "three four" && timeline.blocks[4].cue == "five six", "absolute alignment after second split")
        let original = timeline.blocks
        timeline.move(copy.id, toGap: 999)
        timeline.remove(UUID())
        try check(!timeline.split(copy.id, after: 20, pause: 75) && original == timeline.blocks, "invalid edits are atomic")
        timeline.clear()
        try check(timeline.bins == 0 && timeline.preset == nil, "clear")
        timeline.insert(lib.donor(day: 5)!, pause: 500)
        try check(timeline.blocks[0].repeatsDonor, "short donor repeat is explicit")
        var stream = ConversationFrameStream(timeline)
        var replayed = Data()
        while let chunk = try stream.next() { replayed.append(chunk.samples) }
        try check(replayed.count == 500 * 1024 && replayed.prefix(85 * 1024) == replayed[85 * 1024..<170 * 1024],
                  "recorded repeat, no synthesized silence")
    }

    static func prefixes(_ lib: DemoClipLibrary) throws {
        var a = ConversationTimelineModel(library: lib)
        try check(a.load(.pause), "load pause")
        if a.blocks.count == 4 { a.remove(a.blocks[3].id) }
        let pause = a.blocks[1]
        let cut = a.blocks[0].bins
        let binned = a.bins
        var b = a
        b.remove(pause.id)
        b.insert(lib.clips.first(where: { $0.kind == .listening })!, at: 1)
        var c = a
        c.remove(c.blocks.last!.id)
        c.insert(lib.clips.first(where: { $0.id == "val-4" })!)
        func bytes(_ timeline: ConversationTimelineModel, until stop: Int) throws -> Data {
            var cursor = ConversationFrameStream(timeline)
            var result = Data()
            while cursor.position < stop, let chunk = try cursor.next(limit: min(16, stop - cursor.position)) {
                try check(chunk.count <= 16 && chunk.samples.count == chunk.count * 1024 && chunk.endBin <= stop,
                          "every decoder input is an arrived prefix")
                result.append(chunk.samples)
            }
            return result
        }
        let original = try bytes(a, until: binned)
        try check(original.count == binned * 1024, "partial final quantum retained")
        for (mutation, boundary) in [(b, cut), (c, cut + pause.bins)] {
            let modified = try bytes(mutation, until: mutation.bins)
            try check(original.prefix(boundary * 1024) == modified.prefix(boundary * 1024), "zero changed pre-edit frames")
            try check(original[boundary * 1024..<(boundary + 1) * 1024] != modified[boundary * 1024..<(boundary + 1) * 1024], "perturbation reaches first edited frame")
            for t in [1, 15, 16, 17, boundary - 1, boundary] {
                try check(try bytes(a, until: t) == bytes(mutation, until: t), "causal read at t=\(t)")
            }
        }
        a.remove(pause.id)
        var full = a
        full.clear()
        full.insert(a.blocks[0].clip)
        try check(try bytes(a, until: a.bins) == bytes(full, until: full.bins), "splitting preserves every sample")
        var cursor = ConversationFrameStream(a)
        try check((try? cursor.next(limit: 17)) == nil, "no oversized reads")
    }

    static func allDays(_ lib: DemoClipLibrary) throws {
        guard lib.t15Speech.count == 713 else { return }
        try exerciseEditor(lib)
        let index = TrialBrowserIndex(lib.t15Speech)
        try check(index.dates.count == 41 && index.ordered.map { $0.segments[0].trial } == Array(0...712),
                  "all validation sessions and sorted trial numbers")
        for query in ["7", " #7 ", "val-7", "Trial 7", "Trial #7"] {
            let found = index.matches(query: query, date: nil, hidden: true)
            try check(found.map(\.id) == ["val-7"], "exact numeric lookup \(query)")
        }
        try check(index.matches(query: "ozone depletion", date: nil, hidden: true).isEmpty &&
                  index.matches(query: "Ozone Depletion", date: nil, hidden: false).contains { $0.id == "val-231" },
                  "blind search never matches cues")
        try check(index.matches(query: "2024-07-28", date: nil, hidden: true).contains { $0.id == "val-231" } &&
                  index.matches(query: "231", date: index.dates[0], hidden: false).isEmpty, "date and ID filters combine")
        var timeline = ConversationTimelineModel(library: lib)
        var seed = ConversationSeed()
        var days = Set<Int>(), cuts = 0
        for _ in 0..<100 {
            let old = Set(timeline.blocks.map(\.clip.id))
            let previousCues = Set(timeline.blocks.filter { $0.clip.kind == .speech }.map(\.clip.cue))
            let previousHeard = Set(timeline.blocks.filter { $0.clip.kind == .listening }
                .flatMap { $0.clip.segments.map(\.trial) })
            try check(timeline.loadRandomConversation(using: &seed), "generate a real conversation")
            let speech = timeline.blocks.filter { $0.clip.kind == .speech }
            let turns = Set(speech.map(\.clip.id))
            let heard = timeline.blocks.filter { $0.clip.kind == .listening }
            let heardTrials = heard.flatMap { $0.clip.segments.map(\.trial) }
            try check(turns.count == 2 && turns.isDisjoint(with: old) && !heard.isEmpty &&
                      Set(heardTrials).count == heardTrials.count, "distinct new sentences and partner recordings")
            let cues = Set(speech.map(\.clip.cue))
            try check(cues.count == 2 && cues.isDisjoint(with: previousCues) && previousHeard.isDisjoint(with: heardTrials),
                      "no repeated prompt or shared partner trial across successive draws")
            try check(Set(timeline.blocks.map(\.id)).count == timeline.blocks.count, "unique block identity")
            for id in turns {
                let parts = speech.filter { $0.clip.id == id }
                let clip = parts[0].clip
                days.insert(clip.day)
                try check(parts.flatMap(\.words) == clip.words && parts.allSatisfy { $0.words.count >= 2 } &&
                          (3...12).contains(clip.words.count), "split keeps all words, without tiny fragments")
                try check((clip.words[0].startBin - parts[0].firstBin) <= 150, "bounded random lead-in")
                if parts.count > 1 {
                    cuts += 1
                    try check(!zip(clip.words, clip.words.dropFirst()).contains { $1.startBin - $0.endBin >= 75 },
                              "no added hesitation on a naturally paused sentence")
                    try check(parts[0].firstBin + parts[0].bins == parts[1].firstBin, "split preserves neural samples")
                }
            }
            var elapsed = 0, speechEnd = 0
            var speaker: String?
            for (i, block) in timeline.blocks.enumerated() {
                switch block.clip.kind {
                case .speech:
                    if let speaker, speaker != block.clip.id {
                        try check(elapsed + block.words.first!.startBin - block.firstBin - speechEnd >= 544,
                                  "long hold fits between attempted turns")
                    }
                    speaker = block.clip.id
                    speechEnd = elapsed + block.words.last!.endBin - block.firstBin
                case .listening:
                    try check((100...174).contains(elapsed - speechEnd), "partner follows speech after 2–3.5 seconds")
                case .silence:
                    let adjacent = timeline.blocks[i == 0 ? 1 : i - 1]
                    try check(block.clip.day == adjacent.clip.day, "same-day rest")
                }
                elapsed += block.bins
            }
            try check(elapsed - speechEnd >= 500,
                      "recorded tail allows a final quiet hold")
        }
        print("Random editor · 100 conversations · \(days.count) days · \(cuts) mid-sentence pauses")
        try check(lib.t15Speech.allSatisfy { clip in
            guard timeline.solo(clip), timeline.appendRecordedRest() else { return false }
            let blocks = timeline.blocks
            return blocks.count == 2 && blocks[0].clip == clip && blocks[0].bins == clip.bins &&
                blocks[1].clip.kind == .silence && blocks[1].clip.day == clip.day && blocks[1].bins == 500 &&
                !timeline.appendRecordedRest() && timeline.blocks == blocks
        }, "replay adds exactly one same-day recording to any validation sentence")
        if let partner = lib.listening.first {
            try check(timeline.solo(partner) && !timeline.appendRecordedRest(),
                      "no speech replay action for listening alone")
            try check(timeline.solo(lib.t15Speech[0]) && timeline.insert(partner) != nil &&
                      timeline.appendRecordedRest() && timeline.blocks.last?.clip.day == partner.day &&
                      !timeline.appendRecordedRest(), "extend a pending take on the last partner's day once")
        }
        let donor = lib.donor(day: 16)!
        try check(timeline.solo(lib.t15Speech[0]) && timeline.insert(donor, pause: 250) != nil &&
                  timeline.appendRecordedRest() && timeline.blocks.suffix(2).map(\.bins) == [250, 500] &&
                  timeline.blocks.last?.clip == donor && !timeline.appendRecordedRest(),
                  "an existing short pause stays intact when adding recorded rest")
        timeline.clear()
        try check(timeline.insert(donor, pause: 250) != nil && !timeline.appendRecordedRest(),
                  "no speech replay action for an isolated short pause")
        try check(timeline.solo(donor), "select the whole day-16 pause")
        var stream = ConversationFrameStream(timeline)
        var bytes = Data()
        while let packet = try stream.next() { bytes.append(packet.samples) }
        let block = timeline.blocks[0]
        try check(block.repeatsDonor && bytes.count == donor.bins * DemoClipLibrary.frameBytes,
                  "joined donor loop preserves duration and is labeled")
        var offset = 0
        for part in donor.segments where part.bins > 55 {
            let n = part.bins - 40
            let run = try block.sourceRun(at: offset)
            let expected = try lib.read(donor, from: run.upperBound - 16, count: 16)
            let end = (offset + n) * DemoClipLibrary.frameBytes
            try check(run.count == n && bytes[(end - expected.count)..<end] == expected, "use exact guarded donor bytes")
            offset += n
        }
        try check(try block.sourceRun(at: offset).lowerBound == 0, "loop restarts at a guarded run boundary")
    }

    /// Mix stale callbacks, moves and edits to existing fragments. Every
    /// 250 actions, reassemble the take using irregular arrival sizes.
    private static func exerciseEditor(_ lib: DemoClipLibrary) throws {
        var t = ConversationTimelineModel(library: lib), seed = ConversationSeed()
        let pauses = ConversationTimelineModel.pauseBins
        func draw(_ count: Int) -> Int { Int.random(in: 0..<count, using: &seed) }
        var bounds = 0, frames = 0, joined = 0
        for iteration in 0..<5000 {
            let n = t.blocks.count
            let operation = n == 0 ? 0 : n > 30 ? 9 : draw(11)
            let i = n == 0 ? 0 : draw(n), gap = draw(n + 1), length = pauses[draw(pauses.count)]
            let failure = BenchError("Invalid editor state at action \(iteration), operation \(operation)")
            switch operation {
            case 0: t.insert(lib.clips[draw(lib.clips.count)], at: gap, pause: length)
            case 1: t.move(t.blocks[i].id, toGap: gap)
            case 2: t.remove(t.blocks[i].id)
            case 3: t.duplicate(t.blocks[i].id)
            case 4:
                if let target = t.blocks.first(where: { $0.canSplit }) {
                    let rest = t.blocks.first(where: { $0.clip.kind == .silence })
                    guard t.split(target.id, after: 1 + draw(target.words.count - 1), pause: length,
                                  moving: rest?.id) else { throw failure }
                }
            case 5: t.setPause(t.blocks[i].id, bins: length)
            case 6: if !lib.listening.isEmpty { t.insert(lib.listening[draw(lib.listening.count)], at: gap) }
            case 7: if let donor = t.pauseSource(at: gap) { t.insert(donor, at: gap, pause: length) }
            case 8:
                let removed = UUID(), before = t.blocks
                t.remove(removed)
                t.move(removed, toGap: gap)
                guard !t.split(removed, after: 2, pause: 75) && before == t.blocks else { throw failure }
            case 9:
                if iteration.isMultiple(of: 3) { t.clear() }
                else if !t.loadRandomConversation(using: &seed) { throw failure }
            default: t.appendRecordedRest()
            }
            guard Set(t.blocks.map(\.id)).count == t.blocks.count else { throw failure }
            for block in t.blocks {
                guard block.bins > 0, block.firstBin >= 0,
                      block.clip.kind == .silence || block.firstBin + block.bins <= block.clip.bins else { throw failure }
                for at in [0, block.bins - 1] {
                    let run = try block.sourceRun(at: at)
                    guard run.lowerBound >= 0, run.upperBound <= block.clip.bins, !run.isEmpty else { throw failure }
                    bounds += 1
                }
            }
            guard iteration.isMultiple(of: 250) else { continue }
            var stream = ConversationFrameStream(t), total = 0
            while let packet = try stream.next(limit: 1 + draw(16)) {
                var bytes = Data(), days = [Int]()
                for part in packet.slices {
                    let run = try part.block.sourceRun(at: part.local.lowerBound)
                    bytes += try lib.read(part.block.clip, from: run.lowerBound, count: part.local.count)
                    days += Array(repeating: part.block.clip.day, count: part.local.count)
                }
                let start = days.lastIndex(where: { $0 != packet.arrival.clip.day }).map { $0 + 1 } ?? 0
                guard packet.dayStart == start, packet.samples == bytes, packet.endBin == total + packet.count
                else { throw failure }
                total = packet.endBin
                frames += packet.count
                if packet.slices.count > 1 { joined += 1 }
            }
            guard total == t.bins else { throw failure }
        }
        try check(joined > 0 && bounds > 0, "exercise edits crossing a quantum")
        print("Editor · 5,000 actions · \(bounds) source bounds · \(frames) bins · \(joined) multi-slice arrivals")
    }

    private static func transcriptParity(_ lib: DemoClipLibrary) throws {
        let repeated = align(["yes", "yes"], ["yes"])
        try check(repeated.edits == 1 && repeated.pairs.elementsEqual([(1, 0)], by: ==),
                  "diagonal wins an equal-hit traceback tie")
        let reversed = align(["left", "right"], ["right", "left"])
        try check(reversed.edits == 2 && reversed.pairs.elementsEqual([(0, 1)], by: ==),
                  "exact hits win, then deletion precedes insertion")
        let partial = align(["one", "two", "three"], ["one", "two"], partial: true)
        try check(partial.edits == 0 && partial.pairs.elementsEqual([(0, 0), (1, 1)], by: ==),
                  "a partial display can stop at an earlier reference prefix")
        var t = ConversationTimelineModel(library: lib)
        t.clear()
        let clip = lib.clips.first { $0.id == "val-303" }!
        var timedWords = [(Int, String)]()
        for _ in 0..<16 {
            let offset = t.bins
            timedWords += clip.words.map { (offset + $0.endBin, $0.text) }
            t.insert(clip)
        }
        let vocab = clip.words.map(\.text) + ["one", "extra"]
        var seed = ConversationSeed(), stream = ConversationFrameStream(t)
        var feed = ConversationTranscript(), delivered = [String](), draft = [String]()
        var updates = 0
        while let packet = try stream.next() {
            updates += 1
            if updates % 5 != 0 {
                draft = (0..<Int.random(in: 0...7, using: &seed)).map { _ in vocab.randomElement(using: &seed)! }
            }
            let release = !draft.isEmpty && updates.isMultiple(of: 7)
            feed.observe(packet, .init(score: 0.5, fired: true, awake: !release,
                                       words: draft, endpoint: release ? .quiet : nil))
            if release { delivered += draft; draft.removeAll() }
            let refs = timedWords.prefix { $0.0 <= packet.endBin }.map(\.1)
            try check(feed.referenceCount == refs.count && feed.liveEdits == align(refs, delivered + draft).edits &&
                      feed.deliveredEdits == align(refs, delivered).edits,
                      "incremental WER matches complete alignment on arrival \(updates)")
        }
        try check(updates == 213 && feed.releases > 20, "repeated cross-boundary transcript revisions")
    }

    static func gateAndTranscript(_ lib: DemoClipLibrary) throws {
        var window = ConversationWindow()
        try check(window.roll(["say", "yes"], replay: ["yes"]) == ["say", "yes"], "suppress replayed suffix")
        let repeated = window.merge(["yes", "yes"], stable: 1)
        try check(repeated.words == ["say", "yes", "yes"] && repeated.stable == 2,
                  "an intentional repetition stays visible after rollover")
        try check(window.merge([], stable: 0).words == ["say", "yes"], "preserve carry across retraction")
        try check(window.merge(["yes"], stable: 0).words == ["say", "yes", "yes"],
                  "do not suppress a new word after the replayed word was erased")
        try check(window.roll(["one", "two", "three"], replay: ["two", "three", "more"]) ==
                  ["one", "two", "three", "more"], "expose novel words from the replayed frames")
        try check(window.merge(["three", "more"], stable: 0).words == ["one", "two", "three", "more"],
                  "revised overlap retains the common suffix only")
        try check(window.roll(["one", "two"], replay: ["fragment", "two", "three"]) ==
                  ["one", "two", "three"], "ignore a fragment before the recovered last word")
        try check(window.merge(["two", "three", "two"], stable: 2).words == ["one", "two", "three", "two"],
                  "later repetition survives a revised leading fragment")
        try check(window.roll(["say", "yes"], replay: ["one", "more", "yes"]) ==
                  ["say", "yes", "one", "more", "yes"], "a distant word match cannot erase novel text")
        let arrivals = survivingWords(["yes"], ["yes", "yes"])
        try check(arrivals.count == 1 && arrivals[0].1 == 0, "first yes retains its original timestamp")
        let score = try ConversationGate.score([0, 0] + Array(repeating: Float16(1), count: 30) + [0.5, 0.25])
        try check(score == 0.5, "second highest non-blank in trailing 32 only")
        try check((try? ConversationGate.score([Float16.nan])) == nil, "reject nonfinite gate value")
        var gate = ConversationGate()
        func step(_ value: Double, _ words: [String], _ stop: ConversationGate.Stop?) -> ConversationPrediction {
            gate.observe(score: value, threshold: 0.35, words: words, stable: 0, stop: stop)
        }
        try check(step(0.2, ["never"], .eos).words.isEmpty, "a quiet gate stays idle")
        for i in 0..<3 {
            let opened = step(0.35, [], .wait)
            try check(opened.awake && opened.woke == (i == 0), "only the first threshold hit wakes")
        }
        try check(!step(0.36, [], .wait).awake, "abort fourth empty observation")
        _ = step(0.75, ["a"], .wait)
        for _ in 0..<7 { try check(step(0, ["a"], .wait).endpoint == nil, "hold through a pause") }
        try check(step(0, ["a"], nil).hold == 0, "no stop token resets quiet hold")
        for _ in 0..<7 { _ = step(0, ["a"], .wait) }
        try check(step(0, ["a"], .wait).endpoint == .quiet && !gate.speaking, "eighth quiet observation releases")
        _ = step(0.8, ["one"], .eos)
        for _ in 0..<4 { _ = step(0.8, ["one"], .eos) }
        try check(step(0.9, ["one", "two"], .eos).endpoint == nil, "display change resets EOS hold")
        for _ in 0..<4 { _ = step(0.8, ["one", "two"], .eos) }
        try check(step(0.9, ["one", "two"], .eos).endpoint == .eos, "fifth stable EOS releases")
        for long in [false, true] {
            gate = ConversationGate(extendedHold: long)
            _ = step(0.8, ["first"], .wait)
            for _ in 1..<gate.eosHold { _ = step(0, ["first"], .eos) }
            let onset = step(0.35, ["first"], .eos)
            try check(onset.awake && !onset.woke && onset.endpoint == nil && onset.hold == 0,
                      "fresh CTC activity invalidates the old EOS count")
            for _ in 1..<gate.eosHold {
                try check(step(0, ["first"], .eos).endpoint == nil, "wait for a complete fresh EOS hold")
            }
            try check(step(0, ["first"], .eos).endpoint == .eos, "a fresh EOS hold still releases")
        }
        gate = ConversationGate(extendedHold: true)
        _ = step(0.8, ["one"], .wait)
        for i in 1..<48 {
            let next = step(0, ["one"], .wait)
            try check(next.hold == i && next.holdGoal == 48 && next.endpoint == nil,
                      "one active arrival and one draft word allow an extra long hold")
        }
        try check(step(0, ["one"], .wait).endpoint == .quiet, "a single hit can still release")
        _ = step(0.35, ["one"], .wait)
        _ = step(0.35, ["one"], .wait)
        for _ in 0..<23 { try check(step(0, ["one"], .wait).endpoint == nil, "extended mid-sentence hold") }
        try check(step(0, ["one"], .wait).endpoint == .quiet, "24 inactive arrivals release stable speech")
        _ = step(0.8, ["one"], .wait)
        for _ in 0..<20 { _ = step(0, ["one"], .wait) }
        _ = step(0, ["one", "two"], .wait)
        for _ in 0..<11 { try check(step(0, ["one", "two"], .wait).endpoint == nil, "late word restarts stability") }
        try check(step(0, ["one", "two"], .wait).endpoint == .quiet, "12 stable observations after a late word")
        _ = step(0.8, ["held"], .wait)
        for _ in 0..<5 { _ = step(0, ["held"], nil) }
        try check(gate.gapCarry == nil, "short quiet intervals retain context")
        _ = step(0, ["held"], nil)
        try check(gate.gapCarry == ["held"] && gate.speaking, "a stable pause alone cannot release")
        for _ in 0..<30 {
            try check(step(0, ["held"], nil).endpoint == nil, "never release from a rejected proposal")
        }
        _ = step(0.9, ["held"], nil)
        try check(gate.gapCarry == nil, "activity clears the gap")
        for i in 1...24 {
            let next = gate.observe(score: 0, threshold: 0.35, words: ["held"], stable: 0, stop: nil,
                                    verifiedQuietStop: .eos)
            try check(next.endpoint == (i == 24 ? .quiet : nil),
                      "a separate visible-prefix check contributes to quiet only")
        }
        _ = step(0.8, ["kept"], .wait)
        gate.rollover(replay: [], display: ["kept"])
        for _ in 0..<6 {
            let next = gate.observe(score: 0.98, threshold: 0.35, words: [], stable: 1, stop: .wait, displayed: ["kept"])
            try check(next.awake && !next.woke && next.endpoint == nil, "empty window cannot abort a speaking turn")
        }
        for _ in 0..<23 {
            let next = gate.observe(score: 0, threshold: 0.35, words: [], stable: 1, stop: .wait, displayed: ["kept"])
            try check(next.endpoint == nil, "empty window observes the normal inactivity hold")
        }
        let quiet = gate.observe(score: 0, threshold: 0.35, words: [], stable: 1, stop: .wait, displayed: ["kept"])
        try check(quiet.endpoint == .quiet && quiet.words == ["kept"], "a carry can still release on genuine quiet")

        var t = ConversationTimelineModel(library: lib)
        t.clear()
        let partner = lib.clips.first { $0.id == "heard-2-3" }!
        t.insert(partner)
        t.insert(lib.donor(day: 2)!, pause: 75)
        t.insert(partner)
        t.insert(lib.clips[0])
        var cursor = ConversationFrameStream(t)
        var transcript = ConversationTranscript()
        func send(_ words: [String], _ release: Bool = false) throws {
            let packet = try cursor.next()!
            transcript.observe(packet, .init(score: 0.5, fired: true, awake: true, words: words,
                                             endpoint: release ? .quiet : nil))
        }
        try send([])
        try check(transcript.messages.map(\.words) == [["a"]] && transcript.heardBlocks == 1, "partner cue starts when heard")
        try send(["oops"])
        try send(["oops"])
        try check(transcript.messages.first?.words == ["a", "kite"], "subsequent heard word timed")
        try send(["oops", "again"])
        try send(["oops"])
        try check(transcript.listeningFalseWords == 2 && transcript.leakedBlocks == 1, "retractions still count, repeats do not")
        try send(["oops"])  // This quantum straddles the 85-bin listening edge.
        try check(transcript.silenceFalseWords == 0, "carried word is not a new silence emission")
        try send(["new", "oops"])
        try send(["new", "oops"], true)
        try check(transcript.silenceFalseWords == 1 && transcript.releases == 1, "insertion during silence")
        try check(transcript.listeningGateHits == 5 && transcript.silenceGateHits == 3,
                  "right-edge gate hits are independent of new transcript words")
        while cursor.position < 240 { try send([]) }
        try check(transcript.heardBlocks == 2 && transcript.leakedBlocks == 1, "duplicate listening blocks scored separately")
        try check(transcript.liveWER == nil, "no WER before attempted words")
        while cursor.position < 320 { try send(["one", "two", "three"]) }
        try check(transcript.referenceCount == 3 && transcript.liveEdits == 2 && transcript.deliveredEdits == 3,
                  "elapsed reference, draft and delivered errors")
        while cursor.position < t.bins { try send(["one", "two", "three", "four", "five", "six"]) }
        try check(transcript.pending && transcript.releases == 1 && transcript.liveEdits == 2 && transcript.deliveredEdits == 6,
                  "end of data never finalizes a pending draft")
        let last = transcript.messages.last!
        let held = ConversationPrediction(score: 0, fired: false, awake: true, hold: 9, holdGoal: 24)
        try check(last.status(finished: false, prediction: held) == "Hold 9/24" &&
                  last.status(finished: true, prediction: held) == "End of recording · No endpoint",
                  "EOF never leaves a live hold in the bubble")
        try check(transcript.headline(finished: true).wer == transcript.liveWER &&
                  transcript.headline(finished: true).label == "Displayed WER" &&
                  transcript.finishSummary == "1 released · 1 unreleased" && last.endpoint == nil,
                  "finished display and autonomous delivery stay distinct")

        t.clear()
        t.insert(lib.clips[0])
        cursor = ConversationFrameStream(t)
        transcript = ConversationTranscript()
        try send([])
        func emit(_ words: [String], _ ms: Double, _ stop: ConversationEndpoint? = nil) throws {
            transcript.observe(try cursor.next()!, .init(score: 0, fired: false, awake: true,
                words: words, endpoint: stop), computeMs: ms)
        }
        try emit(["one"], 7)
        try emit(["one", "too"], 9)
        try emit(["one", "two"], 11)
        try check(transcript.correctWordLagsMs.isEmpty, "draft is not a released word")
        try emit(["one", "two"], 55, .quiet)
        try check(transcript.correctWordLagsMs == [87, 291], "first surviving appearance plus its own compute")
        try check(transcript.headline(finished: true).label == "Released WER" &&
                  transcript.messages.last?.status(finished: true, prediction: held) == "Released · Quiet tail",
                  "an actual endpoint survives EOF")

        cursor = ConversationFrameStream(t)
        transcript = ConversationTranscript()
        try send([])
        try emit(["one"], 7)
        try emit(["one", "too"], 9)
        let bubble = transcript.messages.last?.id
        let revised = TurnRescoreResult(liveText: "one too", whisperTop1: "one too", winningText: "one two",
            candidateCount: 2, nBestMs: 10, ilmeMs: 2, lmMs: 7, totalMs: 20)
        transcript.observe(try cursor.next()!, .init(score: 0, fired: false, awake: false,
            words: ["one", "too"], endpoint: .quiet, turnOutcome: .scored(revised)), computeMs: 25)
        try check(transcript.messages.last?.id == bubble && transcript.messages.last?.words == ["one", "two"] &&
                  transcript.messages.last?.rescore == revised, "update one released bubble in place")
        try check(transcript.correctWordLagsMs == [87, 305], "survivor keeps arrival, LM correction includes endpoint latency")
        try check(transcript.liveEdits == 1 && transcript.deliveredEdits == 0 &&
                  transcript.werAtLastRelease == 0, "separate live and revised edits")
        try emit(["three"], 5, .eos)
        try check(transcript.liveEdits == 1 && transcript.deliveredEdits == 0,
                  "later release preserves the original live transcript")

        cursor = ConversationFrameStream(t)
        transcript = ConversationTranscript()
        try send([])
        try emit(["one", "too"], 8)
        let draftID = transcript.messages.last?.id
        transcript.observe(try cursor.next()!, .init(score: 0, fired: false, awake: false,
            words: ["one", "too"], endpoint: .eos, turnOutcome: .unavailable), computeMs: 50)
        try check(transcript.messages.last?.id == draftID && transcript.messages.last?.words == ["one", "too"] &&
                  transcript.messages.last?.turnOutcome == .unavailable && transcript.messages.last?.rescore == nil &&
                  transcript.releases == 1 && transcript.liveEdits == transcript.deliveredEdits,
                  "LM failure preserves the live release without claiming a score")

        for rolled in [false, true] {
            cursor = ConversationFrameStream(t)
            transcript = ConversationTranscript()
            transcript.observe(try cursor.next()!, .init(score: 0, fired: false, awake: true,
                words: ["one", "too"], rolled: rolled, turnOutcome: .scored(revised)))
            try check(transcript.messages.last?.words == ["one", "too"] && transcript.messages.last?.rescore == nil,
                      "draft and length-limit events cannot publish a revision")
        }

        t.clear()
        t.insert(lib.donor(day: 2)!, pause: 75)
        t.insert(lib.clips[0])
        cursor = ConversationFrameStream(t)
        transcript = ConversationTranscript()
        while cursor.position < 96 { try send([]) }
        try emit(["one"], 7, .quiet)
        try check(transcript.correctWordLagsMs == [187], "word ends include splice offset within a quantum")
        t.clear()
        t.insert(lib.clips.first { $0.id == "attempt-1" }!)
        cursor = ConversationFrameStream(t)
        transcript = ConversationTranscript()
        try send([])
        try send([])
        try send(["day"], true)
        try check(transcript.deliveredWER == 0 && transcript.correctWordLagsMs.isEmpty,
                  "go interval is not a neural word alignment")

        // A continuing turn is not a listening leak, even when words first
        // appear in the partner clip. An empty wake can leak on a later update.
        t.clear()
        t.insert(lib.clips[0])
        t.insert(partner)
        cursor = ConversationFrameStream(t)
        transcript = ConversationTranscript()
        while cursor.position < 208 { try send(["one"]) }
        try send(["one", "late"])
        try check(transcript.listeningCarryoverWords == 1 && transcript.listeningFalseWords == 0 &&
                  transcript.listeningWakes == 0 && transcript.leakedBlocks == 0, "carryover isolated from listening leaks")
        try send(["one", "late"], true)
        try send([])
        try check(transcript.listeningWakes == 1 && transcript.leakedBlocks == 0, "empty partner wake is not a leak")
        try send(["echo"])
        try send([])
        try check(transcript.listeningFalseWords == 1 && transcript.leakedBlocks == 1 &&
                  transcript.listeningCarryoverWords == 1, "an erased partner-woken display still counts once")

        t.clear()
        t.insert(lib.clips[0])
        t.insert(lib.clips[0])
        cursor = ConversationFrameStream(t)
        transcript = ConversationTranscript()
        let sentence = ["one", "two", "three", "four", "five", "six"]
        while cursor.position < 192 { try send(sentence) }
        try check(transcript.werAtLastRelease == nil, "no headline score during a first draft")
        try send(sentence, true)
        try check(transcript.werAtLastRelease == 0, "first release snapshots its elapsed references")
        while cursor.position < 288 { try send(["wrong"]) }
        try check(transcript.werAtLastRelease == 0 && transcript.liveWER! > 0 && transcript.deliveredWER! > 0,
                  "second incomplete sentence changes only detailed WER")
    }

    static func presets(_ lib: DemoClipLibrary, model: URL?) throws {
        let decoder = try model.map { try ConversationDecoder(directory: $0, valIndexSha256: lib.valIndexSha256) }
        var t = ConversationTimelineModel(library: lib)
        for p in ConversationPreset.allCases {
            let loaded = t.load(p)
            if !lib.hasPartner && (p == .partner || p == .contrast) {
                try check(!loaded, "no synthetic partner in fallback")
                continue
            }
            try check(loaded, "preset " + p.rawValue)
            let kinds = t.blocks.map { $0.clip.kind }
            switch p {
            case .partner:
                try check(kinds == [.speech, .listening, .silence, .speech, .listening, .silence], "partner arrangement")
            case .pause:
                try check(kinds.starts(with: [.speech, .silence, .speech]) && t.blocks[1].bins == 75
                          && t.blocks[0].clip.id == t.blocks[2].clip.id, "split with 1.5 s pause")
            case .contrast:
                try check(kinds.starts(with: [.listening, .speech]) && t.blocks[0].cue == t.blocks[1].cue
                          && t.blocks.prefix(2).allSatisfy { $0.clip.date == "2024.04.07" }, "same word and recording")
            case .quiet:
                try check(t.blocks[0].bins == 750 && t.blocks[0].clip.isContinuous &&
                          t.blocks[1].firstBin == 750, "15 seconds contiguous pre-onset")
            }
            decoder?.rewind()
            var stream = ConversationFrameStream(t)
            var transcript = ConversationTranscript(), times = [Double]()
            while let chunk = try stream.next() {
                guard let decoder else { continue }
                let start = clockMs()
                let result = try autoreleasepool {
                    try decoder.consume(chunk.samples, day: chunk.arrival.clip.day, dayStart: chunk.dayStart)
                }
                times.append(clockMs() - start)
                transcript.observe(chunk, result, computeMs: times.last!)
            }
            try check(stream.position == t.bins, "all frames including partial last quantum")
            if let decoder {
                let latency = Percentiles(times), lag = Percentiles(transcript.correctWordLagsMs)
                print(p.rawValue, "gate", decoder.threshold, "chunks", times.count,
                      "p50/p95 ms", String(format: "%.1f/%.1f", latency.p50!, latency.p95!),
                      "over320", times.filter { $0 > 320 }.count, "released", transcript.releases,
                      "pending", transcript.pending, "gate hits (listening, silence)",
                      transcript.listeningGateHits, transcript.silenceGateHits,
                      "leaks", transcript.leakedBlocks, "/", transcript.heardBlocks, "silence words", transcript.silenceFalseWords,
                      "delivered edits", transcript.deliveredEdits, "/", transcript.referenceCount,
                      "median lag ms", lag.p50.map { String(format: "%.1f", $0) } ?? "n/a", "n", lag.count)
                print(transcript.messages.filter { !$0.isPartner }.map { $0.words.joined(separator: " ") })
            }
        }
        if let decoder, let partner = lib.clips.first(where: { $0.kind == .listening }), t.load(.pause) {
            let stop = t.blocks[0].bins
            var changed = t
            changed.remove(changed.blocks[1].id)
            changed.insert(partner, at: 1)
            func decodePrefix(_ timeline: ConversationTimelineModel) throws -> [ConversationPrediction] {
                decoder.rewind()
                var stream = ConversationFrameStream(timeline)
                var observed = [ConversationPrediction]()
                while stream.position < stop, let q = try stream.next(limit: min(16, stop - stream.position)) {
                    observed.append(try autoreleasepool {
                        try decoder.consume(q.samples, day: q.arrival.clip.day, dayStart: q.dayStart)
                    })
                }
                return observed
            }
            let first = try decodePrefix(t), second = try decodePrefix(changed)
            try check(!first.isEmpty && first == second, "identical gate, text and endpoint after changing the future")
            print("Trained model prefix parity:", first.count, "updates through", stop, "frames")
        }
    }

    static func main() throws {
        let args = CommandLine.arguments
        guard (2...4).contains(args.count), args[1] == "--val-only", !args.dropFirst(2).contains(where: { $0.hasPrefix("-") })
        else { throw BenchError("Expected --val-only [Resources [trained export]]") }
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let lib = try fixture(folder)
        try editing(lib)
        try prefixes(lib)
        try gateAndTranscript(lib)
        try transcriptParity(lib)
        try presets(lib, model: nil)
        if args.count >= 3 {
            let resources = URL(fileURLWithPath: args[2])
            let real = try DemoClipLibrary(resources: resources)
            print("Real pack:", real.clips.count, "clips")
            try allDays(real)
            try presets(real, model: args.count == 4 ? URL(fileURLWithPath: args[3]) : nil)
            let legacy = try DemoClipLibrary(historical: resources)
            try check(!legacy.hasPartner && legacy.valIndexSha256 == real.valIndexSha256, "historical bundle and validation index")
            try presets(legacy, model: nil)
            #if !SIRLOIN_METAL
            let staged = resources.deletingLastPathComponent().appendingPathComponent(".inputs/CausalV2d")
            if FileManager.default.fileExists(atPath: staged.appendingPathComponent("metal_weights.bin").path) {
                try check((try? StudioModel.inspect(staged, index: real.valIndexSha256)) == nil,
                          "plain build rejects a Metal pack during discovery")
            }
            #endif
        }
        print("Conversation composer passed \(checks) checks")
    }
}
