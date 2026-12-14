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

    init(_ clip: DemoClip, from: Int = 0, bins: Int? = nil, id: UUID = UUID()) {
        self.id = id
        self.clip = clip
        self.firstBin = from
        self.bins = bins ?? clip.bins - from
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
    var repeatsDonor: Bool { clip.kind == .silence && bins > clip.bins }
    var duration: String { String(format: "%.1f s", Double(bins) / 50) }
}

/// Edits bind a pause to an actual recording immediately. A later edit to a
/// following turn can never silently replace the beginning of an earlier pause.
struct ConversationTimelineModel {
    static let pauseBins = [75, 150, 250, 500]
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
        let sentences = clips.filter { $0.kind == .speech && $0.day >= 0 }
        guard let first = sentences.first(where: { $0.id == "val-9" }) ?? sentences.first else { return nil }
        switch preset {
        case .partner:
            let incoming = clips.filter { $0.kind == .listening }.sorted { $0.bins > $1.bins }
            guard let second = sentences.first(where: { $0.id == "val-430" }) ?? sentences.first(where: { $0.id != first.id }),
                incoming.count >= 2, let rest = library.donor(day: second.day)
            else { return nil }
            return [.init(first), .init(incoming[0]), .init(rest, bins: 150), .init(second), .init(incoming[1])]
        case .pause:
            guard let speech = sentences.first(where: { $0.id == "val-9" && $0.words.count == 5 }) ?? sentences.first(where: { $0.words.count > 1 }),
                let rest = library.donor(day: speech.day)
            else { return nil }
            let split = ConversationBlock(speech).boundary(after: (speech.words.count + 1) / 2)
            return [.init(speech, bins: split), .init(rest, bins: 75), .init(speech, from: split), .init(rest, bins: 250)]
        case .contrast:
            let attempted = clips.filter { $0.kind == .speech && $0.day == -1 }
            guard let trial = attempted.first(where: { $0.cue == "choice" }) ?? attempted.first,
                let heard = clips.first(where: { $0.kind == .listening && $0.cue == trial.cue }),
                let rest = library.donor(day: trial.day)
            else { return nil }
            return [.init(heard), .init(trial), .init(rest, bins: 250)]
        case .quiet:
            // A single continuous take. Do not play its long pre-onset twice.
            guard let rest = clips.first(where: { $0.kind == .silence && $0.isContinuous && $0.bins >= 750 }),
                let trial = sentences.first(where: {
                    $0.day == rest.day && $0.segments.first?.trial == rest.segments.first?.trial &&
                    ($0.words.first?.startBin ?? 0) >= 750
                })
            else { return nil }
            return [.init(rest, bins: 750), .init(trial, from: 750), .init(rest, bins: 250)]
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
    mutating func loadRandomConversation() -> Bool {
        let allSpeech = library.t15Speech
        guard !allSpeech.isEmpty else { return false }
        let previous = Set(blocks.filter { $0.clip.kind == .speech }.map(\.clip.id))
        let preferred = allSpeech.filter { (3...12).contains($0.words.count) && !previous.contains($0.id) }
        let pool = (preferred.count >= 2 ? preferred : allSpeech).shuffled()
        let first = pool[0]
        let second = pool.count > 1 ? pool[1] : pool[0]
        let listening = library.clips.filter { $0.kind == .listening }.shuffled()
        func rest(for day: Int) -> DemoClip? {
            library.donor(day: day) ?? library.clips.first { $0.kind == .silence }
        }

        var result = [ConversationBlock]()
        let style = Int.random(in: 0..<3)
        switch style {
        case 0:
            // Back-and-forth with partner listening turns and thinking pause.
            result.append(.init(first))
            if let p1 = listening.first { result.append(.init(p1)) }
            if let r = rest(for: second.day) {
                result.append(.init(r, bins: [75, 150].randomElement()!))
            }
            result.append(.init(second))
            if listening.count >= 2 {
                result.append(.init(listening[1]))
            } else if let r = rest(for: second.day) {
                result.append(.init(r, bins: 150))
            }
        case 1:
            // Mid-sentence hesitation split + partner listening + second turn.
            if first.words.count >= 4, let mid = rest(for: first.day) {
                let cut = ConversationBlock(first).boundary(after: (first.words.count + 1) / 2)
                if cut > 0 && cut < first.bins {
                    result.append(.init(first, bins: cut))
                    result.append(.init(mid, bins: 75))
                    result.append(.init(first, from: cut))
                } else {
                    result.append(.init(first))
                }
            } else {
                result.append(.init(first))
            }
            if let p1 = listening.first { result.append(.init(p1)) }
            result.append(.init(second))
            if let tail = rest(for: second.day) { result.append(.init(tail, bins: 150)) }
        default:
            // Quiet lead-in -> user turn -> partner listening -> thinking pause -> user reply.
            if let lead = rest(for: first.day) {
                result.append(.init(lead, bins: [150, 250].randomElement()!))
            }
            result.append(.init(first))
            if let p1 = listening.first { result.append(.init(p1)) }
            if let mid = rest(for: second.day) { result.append(.init(mid, bins: 75)) }
            result.append(.init(second))
        }

        guard !result.isEmpty else { return false }
        preset = nil
        blocks = result
        return true
    }

    func index(_ id: UUID) -> Int? { blocks.firstIndex { $0.id == id } }

    mutating func clear() {
        blocks = []
        preset = nil
    }

    mutating func insert(_ clip: DemoClip, at position: Int? = nil, pause: Int = 150) {
        let i = position ?? blocks.count
        guard (0...blocks.count).contains(i), library.clips.contains(clip),
            clip.kind != .silence || Self.pauseBins.contains(pause)
        else { return }
        let block = ConversationBlock(clip, bins: clip.kind == .silence ? pause : clip.bins)
        blocks.insert(block, at: i)
        preset = nil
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

    mutating func duplicate(_ id: UUID) {
        guard let i = index(id) else { return }
        let b = blocks[i]
        blocks.insert(.init(b.clip, from: b.firstBin, bins: b.bins), at: i + 1)
        preset = nil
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
            let start = (block.firstBin + local) % clip.bins
            let n = min(remaining, block.bins - local, clip.bins - start)
            data.append(try timeline.library.read(clip, from: start, count: n))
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
