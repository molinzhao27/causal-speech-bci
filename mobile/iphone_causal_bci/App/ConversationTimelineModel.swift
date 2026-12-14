import Foundation

enum ConversationPreset: String, CaseIterable, Identifiable {
    case partner = "Partner Conversation"
    case pause = "Mid-Sentence Pause"
    case contrast = "Attempted vs Passive Listening Proof"
    case quiet = "Pure Silence Discipline"
    var id: Self { self }
}

struct ConversationBlock: Identifiable, Equatable {
    let id: UUID
    let clip: DemoClip
    let firstBin: Int
    let bins: Int
    private let ranges: [Range<Int>]
    private let playableBins: Int

    init(_ clip: DemoClip, from: Int = 0, bins: Int? = nil, id: UUID = UUID()) {
        self.id = id
        self.clip = clip
        self.firstBin = from
        self.bins = bins ?? clip.bins - from
        ranges = clip.playbackRanges
        playableBins = ranges.reduce(0) { $0 + $1.count }
    }

    var words: [DemoClip.Word] {
        clip.words.filter { $0.startBin >= firstBin && $0.endBin <= firstBin + bins }
    }
    var cue: String { words.map(\.text).joined(separator: " ") }
    var canSplit: Bool { clip.kind == .speech && words.count > 1 }
    // Keep up to 640 ms of the real inter-word gap with the outgoing word.
    // A delayed display can still arrive during the inserted pause and is counted.
    func boundary(after count: Int) -> Int {
        min(words[count - 1].endBin + 32, words[count].startBin)
    }
    var repeatsDonor: Bool { clip.kind == .silence && bins > playableBins }

    // Source runs are fixed at edit time. A loop can cross a donor splice
    // inside a quantum without skipping time, padding or reading ahead.
    func sourceRun(at local: Int) throws -> Range<Int> {
        guard (0..<bins).contains(local), playableBins > 0 else { throw BenchError("Invalid clip position") }
        var position = (firstBin + local) % playableBins
        for range in ranges {
            if position < range.count { return (range.lowerBound + position)..<range.upperBound }
            position -= range.count
        }
        throw BenchError("Missing recording interval")
    }
    var duration: String { String(format: "%.1f s", Double(bins) / 50) }
}

/// Edits bind a pause to an actual recording immediately. A later edit to a
/// following turn can never silently replace the beginning of an earlier pause.
struct ConversationTimelineModel {
    static let pauseBins = [75, 150, 250, 400, 500]
    let library: DemoClipLibrary
    private(set) var blocks = [ConversationBlock]()
    private(set) var preset: ConversationPreset?
    var bins: Int { blocks.reduce(0) { $0 + $1.bins } }

    init(library: DemoClipLibrary) {
        self.library = library
        if load(.partner) { return }
        if load(.pause) { return }
        if let first = library.clips.first(where: { $0.kind == .speech }) {
            insert(first)
        }
    }

    func arrangement(_ preset: ConversationPreset) -> [ConversationBlock]? {
        let clips = library.clips
        let sentences = library.t15Speech
        guard let first = sentences.first(where: { $0.id == "val-9" }) ?? sentences.first else { return nil }
        switch preset {
        case .partner:
            let incoming = library.listening.sorted { $0.bins > $1.bins }
            guard let second = sentences.first(where: { $0.id == "val-430" }) ?? sentences.first(where: { $0.id != first.id }),
                incoming.count >= 2, let rest = library.donor(day: second.day)
            else { return nil }
            return [.init(first), .init(incoming[0]), .init(rest, bins: 150), .init(second),
                    .init(incoming[1]), .init(library.donor(day: -1) ?? rest, bins: 150)]
        case .pause:
            guard let speech = sentences.first(where: { $0.id == "val-9" && $0.words.count == 5 }) ?? sentences.first(where: { $0.words.count > 1 }),
                let rest = library.donor(day: speech.day)
            else { return nil }
            let split = ConversationBlock(speech).boundary(after: (speech.words.count + 1) / 2)
            return [.init(speech, bins: split), .init(rest, bins: 75), .init(speech, from: split), .init(rest, bins: 400)]
        case .contrast:
            let attempted = clips.filter { $0.kind == .speech && $0.day == -1 }
            guard let trial = attempted.first(where: { $0.cue == "choice" }) ?? attempted.first,
                let heard = clips.first(where: { $0.kind == .listening && $0.cue == trial.cue }),
                let rest = library.donor(day: trial.day)
            else { return nil }
            return [.init(heard), .init(trial), .init(rest, bins: 400)]
        case .quiet:
            // A single continuous take. Do not play its long pre-onset twice.
            guard let rest = clips.first(where: { $0.kind == .silence && $0.isContinuous && $0.bins >= 750 }),
                let trial = sentences.first(where: {
                    $0.day == rest.day && $0.segments.first?.trial == rest.segments.first?.trial &&
                    ($0.words.first?.startBin ?? 0) >= 750
                })
            else { return nil }
            return [.init(rest, bins: 750), .init(trial, from: 750), .init(rest, bins: 400)]
        }
    }

    @discardableResult
    mutating func load(_ choice: ConversationPreset) -> Bool {
        guard let result = arrangement(choice) else { return false }
        preset = choice
        blocks = result
        return true
    }

    @discardableResult
    mutating func solo(_ clip: DemoClip) -> Bool {
        guard library.clips.contains(clip) else { return false }
        blocks = [ConversationBlock(clip)]
        preset = nil
        return true
    }

    var trailingRest: DemoClip? {
        // A composed take can finish on a partner or a short pause while
        // an earlier attempt is still pending. Continue on the most recent
        // recording day. Never stack another full rest on this edit.
        guard let last = blocks.last, last.clip.kind != .silence || last.bins < 500,
              blocks.contains(where: { $0.clip.kind == .speech }) else { return nil }
        return library.donor(day: last.clip.day)
    }

    // An explicit edit for a new take. The preceding EOF can be a partial
    // quantum, so resuming from that decoder state would change the grid.
    @discardableResult
    mutating func appendRecordedRest() -> Bool {
        guard let rest = trailingRest else { return false }
        return insert(rest, pause: 500) != nil
    }

    @discardableResult
    mutating func loadRandomConversation() -> Bool {
        var generator = SystemRandomNumberGenerator()
        return loadRandomConversation(using: &generator)
    }

    /// Sample recordings, never decoder outcomes. A seeded generator gives
    /// the verification runner identical edits for every search and gate.
    @discardableResult
    mutating func loadRandomConversation<R: RandomNumberGenerator>(using rng: inout R) -> Bool {
        let speech = library.t15Speech
        // Seven prompts occur under two different validation IDs. A
        // two-word partner clip can also overlap a single-word clip.
        let previous = Set(blocks.filter { $0.clip.kind == .speech }.map(\.clip.cue))
        let heard = Set(blocks.filter { $0.clip.kind == .listening }.flatMap { $0.clip.segments.map(\.trial) })
        let preferred = speech.filter { (3...12).contains($0.words.count) }
        let fresh = preferred.filter { !previous.contains($0.cue) }
        let pool = fresh.count >= 2 ? fresh : (preferred.count >= 2 ? preferred : speech)
        guard let first = pool.randomElement(using: &rng) else { return false }
        let cue = first.cue
        let second = pool.filter { $0.id != first.id && $0.cue != cue }.randomElement(using: &rng)
            ?? speech.first { $0.id != first.id && $0.cue != cue }
        let partners = library.listening.shuffled(using: &rng)
        let freshPartners = partners.filter { heard.isDisjoint(with: $0.segments.map(\.trial)) }
        let partner = freshPartners.first ?? partners.first
        let used = Set(partner?.segments.map(\.trial) ?? [])
        func distinct(_ clip: DemoClip) -> Bool { used.isDisjoint(with: clip.segments.map(\.trial)) }
        let reply = freshPartners.first(where: distinct) ?? partners.first(where: distinct)
        let style = Int.random(in: 0..<3, using: &rng)
        var result = [ConversationBlock]()

        func turn(_ clip: DemoClip, hesitate: Bool, hearing: DemoClip?, next: DemoClip? = nil) {
            // Keep all words, but avoid starting a random turn with e.g.
            // 30 seconds of pre-onset rest. Solo always keeps the entire trial.
            let start = max(0, (clip.words.first?.startBin ?? 0) - 150)
            // Leave room for the 24-quantum quiet hold, the two-quantum
            // CTC window and eight more quanta for a late final word.
            // At most 96 bins of the next clip's existing lead-in count.
            // Keep its last 32 bins clear of that allowance.
            let lead = min(96, max(0, (next?.words.first?.startBin ?? 0) - 32))
            let rest = max(0, 34 * 16 - (hearing?.bins ?? 0) - lead)
            let last = clip.words.last?.endBin ?? clip.bins
            let end = min(clip.bins, last + (hearing == nil ? rest : min(150, rest)))
            let block = ConversationBlock(clip, from: start, bins: end - start)
            var cut: Int?
            // Two individually short gaps can form one long hesitation
            // around a weak word. Keep an existing 1.5 s pause on its own.
            let hasPause = zip(clip.words, clip.words.dropFirst()).contains { $1.startBin - $0.endBin >= 75 }
            if hesitate, !hasPause, clip.words.count >= 4, let donor = library.donor(day: clip.day) {
                let middle = (clip.words.count + 1) / 2
                // Require two words on either side. Don't compound an
                // already long hesitation or splice at a touching alignment.
                let candidates = (2...(clip.words.count - 2)).filter {
                    (16...64).contains(clip.words[$0].startBin - clip.words[$0 - 1].endBin)
                }
                if let after = candidates.min(by: { abs($0 - middle) < abs($1 - middle) }) {
                    let boundary = block.boundary(after: after)
                    cut = boundary
                    result.append(.init(clip, from: start, bins: boundary - start))
                    result.append(.init(donor, bins: 75))
                }
            }
            if let cut { result.append(.init(clip, from: cut, bins: end - cut)) }
            else { result.append(block) }
            var remaining = rest - (end - last)
            if let hearing {
                // Let the speaker finish, then play the reply after 2–3.5 s.
                // Put any additional rest after the reply, on its own day.
                let tail = end - last
                if tail < 100, let donor = library.donor(day: clip.day),
                   let bins = Self.pauseBins.first(where: { tail + $0 >= 100 }) {
                    result.append(.init(donor, bins: bins))
                    remaining -= bins
                }
                result.append(.init(hearing))
            }
            if remaining > 0, let donor = library.donor(day: hearing?.day ?? clip.day) {
                // A short recording can have almost no original tail.
                // In that case use the longest available pause.
                let bins = Self.pauseBins.first(where: { $0 >= remaining }) ?? Self.pauseBins.last!
                result.append(.init(donor, bins: bins))
            }
        }

        if style == 2, let lead = library.donor(day: first.day),
           lead.segments.first?.trial != first.segments.first?.trial {
            result.append(.init(lead, bins: 75))
        }
        turn(first, hesitate: style == 1, hearing: partner, next: second)
        if let second {
            turn(second, hesitate: false, hearing: style == 0 ? reply : nil)
        }
        preset = nil
        blocks = result
        return true
    }

    func index(_ id: UUID) -> Int? { blocks.firstIndex { $0.id == id } }

    mutating func clear() {
        blocks = []
        preset = nil
    }

    @discardableResult
    mutating func insert(_ clip: DemoClip, at position: Int? = nil, pause: Int = 150) -> UUID? {
        let i = position ?? blocks.count
        guard (0...blocks.count).contains(i), library.clips.contains(clip),
            clip.kind != .silence || Self.pauseBins.contains(pause)
        else { return nil }
        let block = ConversationBlock(clip, bins: clip.kind == .silence ? pause : clip.bins)
        blocks.insert(block, at: i)
        preset = nil
        return block.id
    }

    func pauseSource(at i: Int) -> DemoClip? {
        guard (0...blocks.count).contains(i) else { return nil }
        let day = i > 0 ? blocks[i - 1].clip.day : blocks.first?.clip.day
        return day.flatMap { library.donor(day: $0) } ?? library.clips.first { $0.kind == .silence }
    }

    mutating func remove(_ id: UUID) {
        guard let i = index(id) else { return }
        blocks.remove(at: i)
        preset = nil
    }

    @discardableResult
    mutating func duplicate(_ id: UUID) -> UUID? {
        guard let i = index(id) else { return nil }
        let b = blocks[i]
        blocks.insert(.init(b.clip, from: b.firstBin, bins: b.bins), at: i + 1)
        preset = nil
        return blocks[i + 1].id
    }

    /// Destination is a gap in the *original* timeline, including the gap after its final block.
    mutating func move(_ id: UUID, toGap gap: Int) {
        guard let i = index(id), (0...blocks.count).contains(gap), gap != i, gap != i + 1 else { return }
        var block = blocks.remove(at: i)
        let dest = gap > i ? gap - 1 : gap
        if block.clip.kind == .silence, block.bins < 750, let source = pauseSource(at: dest) {
            block = .init(source, bins: block.bins, id: id)
        }
        blocks.insert(block, at: dest)
        preset = nil
    }

    mutating func setPause(_ id: UUID, bins: Int) {
        guard let i = index(id), blocks[i].clip.kind == .silence, Self.pauseBins.contains(bins) else { return }
        blocks[i] = .init(blocks[i].clip, bins: bins, id: id)
        preset = nil
    }

    /// Cut only between aligned words. The two resulting speech pieces remain independently draggable.
    @discardableResult
    mutating func split(_ id: UUID, after count: Int, pause bins: Int, moving pauseID: UUID? = nil) -> Bool {
        guard var i = index(id), blocks[i].canSplit, (1..<blocks[i].words.count).contains(count),
            Self.pauseBins.contains(bins), let donor = library.donor(day: blocks[i].clip.day)
        else { return false }
        let block = blocks[i]
        if let pauseID {
            guard let old = index(pauseID), blocks[old].clip.kind == .silence else { return false }
            blocks.remove(at: old)
            if old < i { i -= 1 }
        }
        let cut = block.boundary(after: count)
        blocks.replaceSubrange(i...i, with: [
            ConversationBlock(block.clip, from: block.firstBin, bins: cut - block.firstBin, id: id),
            ConversationBlock(donor, bins: bins, id: pauseID ?? UUID()),
            ConversationBlock(block.clip, from: cut, bins: block.firstBin + block.bins - cut),
        ])
        preset = nil
        return true
    }
}

struct ConversationChunk {
    struct Slice {
        let block: ConversationBlock
        let local: Range<Int>
    }
    let samples: Data
    let endBin: Int
    let slices: [Slice]
    var count: Int { samples.count / DemoClipLibrary.frameBytes }
    // Events use right endpoints, e.g. a word at end=16 belongs to frame 15.
    var arrival: ConversationBlock { slices[slices.count - 1].block }
    // A splice can fall inside an arrival. Only the contiguous suffix from
    // the final recording day may enter a new day's preroll.
    var dayStart: Int {
        let day = arrival.clip.day
        var start = count
        for slice in slices.reversed() {
            guard slice.block.clip.day == day else { break }
            start -= slice.local.count
        }
        return start
    }
}

struct ConversationFrameStream {
    let timeline: ConversationTimelineModel
    private(set) var position = 0
    private var index = 0
    private var local = 0

    init(_ timeline: ConversationTimelineModel) { self.timeline = timeline }

    /// The sole read path. A quantum may span an edit, even a one-frame splice.
    /// There is no padded flush, lookahead, or forced decode at a block boundary.
    mutating func next(limit: Int = 16) throws -> ConversationChunk? {
        guard (1...16).contains(limit) else { throw BenchError("Invalid neural quantum") }
        guard index < timeline.blocks.count else { return nil }
        var data = Data(), slices = [ConversationChunk.Slice]()
        var remaining = limit
        while remaining > 0, index < timeline.blocks.count {
            let block = timeline.blocks[index]
            let clip = block.clip
            let run = try block.sourceRun(at: local)
            let n = min(remaining, block.bins - local, run.count)
            data.append(try timeline.library.read(clip, from: run.lowerBound, count: n))
            slices.append(.init(block: block, local: local..<(local + n)))
            position += n
            remaining -= n
            local += n
            if local == block.bins {
                local = 0
                index += 1
            }
        }
        return ConversationChunk(samples: data, endBin: position, slices: slices)
    }
}
