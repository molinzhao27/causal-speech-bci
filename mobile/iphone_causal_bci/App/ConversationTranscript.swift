import Foundation

/// Keep a common prefix before aligning a revised tail, exactly as for the
/// Python stream. Otherwise "yes" → "yes yes" can move the first arrival.
func survivingWords(_ source: [String], _ changed: [String]) -> [(Int, Int)] {
    let common = prefixCount(source, changed)
    var matches = (0..<common).map { ($0, $0) }
    if common < min(source.count, changed.count) {
        let a = Array(source.dropFirst(common)), b = Array(changed.dropFirst(common))
        for (i, j) in align(a, b).pairs where a[i] == b[j] {
            matches.append((common + i, common + j))
        }
    }
    return matches
}

struct ConversationMessage: Identifiable, Equatable {
    let id: UUID
    let isPartner: Bool
    var words: [String]
    var stable = 0
    var endpoint: ConversationEndpoint?
    var turnOutcome: TurnRescoreOutcome?
    var rescore: TurnRescoreResult? { turnOutcome?.result }

    func status(finished: Bool, prediction: ConversationPrediction?) -> String {
        if isPartner { return "Partner" }
        if let endpoint { return "Released · \(endpoint.rawValue)" }
        if finished { return "End of recording · No endpoint" }
        if let result = prediction, result.hold > 0 { return "Hold \(result.hold)/\(result.holdGoal)" }
        return "Live"
    }
}

/// Reference words and released words only grow. Retain the last row and
/// column of their edit-distance table so each arrival extends just its
/// two edges. A revisable draft works on a copy of the released column.
/// The diagnostics sheet still uses align() for its exact word pairs.
private struct TranscriptDistance {
    private var row = [0], column = [0]
    var released: Int { column.last! }

    private static func extend(_ scores: inout [Int], with word: String, across other: [String]) {
        var diagonal = scores[0]
        scores[0] += 1
        for (i, token) in other.enumerated() {
            let old = scores[i + 1]
            scores[i + 1] = min(old + 1, scores[i] + 1, diagonal + (word == token ? 0 : 1))
            diagonal = old
        }
    }

    mutating func appendReference(_ word: String, delivered: [String]) {
        Self.extend(&row, with: word, across: delivered)
        column.append(row.last!)
    }

    mutating func release(_ words: [String], references: [String]) {
        for word in words {
            Self.extend(&column, with: word, across: references)
            row.append(released)
        }
    }

    func displayed(_ draft: [String], references: [String]) -> Int {
        var edge = column
        for word in draft { Self.extend(&edge, with: word, across: references) }
        return edge.last!
    }
}

/// Read-only observer of completed neural arrivals. No score or reference is
/// returned to the decoder. Even a later-retracted false display stays counted.
struct ConversationTranscript {
    private(set) var messages = [ConversationMessage]()
    private var activeID = UUID()
    private var draft = [String]()
    private var delivered = [String]()
    // Share the original transcript until the first actual correction.
    private var liveReleases: [String]?
    private var liveDistance: TranscriptDistance?
    private(set) var displayedEdits = 0
    private var references = [String]()
    private var targetEnds = [Int?]()
    private var draftTimes = [Double]()
    private var releasedTimes = [Double]()
    private var heard = Set<UUID>(), leaked = Set<UUID>()
    private var wakeBlock: UUID?
    private(set) var listeningFalseWords = 0, listeningCarryoverWords = 0, silenceFalseWords = 0
    private(set) var listeningWakes = 0, silenceWakes = 0
    private(set) var listeningGateHits = 0, silenceGateHits = 0
    private(set) var silenceBins = 0
    private var distance = TranscriptDistance()
    private(set) var liveEdits = 0
    var deliveredEdits: Int { distance.released }
    private(set) var releases = 0
    private(set) var rollovers = 0
    private(set) var refreshes = 0
    private(set) var werAtLastRelease: Double?
    var pending: Bool { !draft.isEmpty }
    var referenceCount: Int { references.count }
    var heardBlocks: Int { heard.count }
    var leakedBlocks: Int { leaked.count }
    var liveWER: Double? { referenceCount == 0 ? nil : Double(liveEdits) / Double(referenceCount) }
    var deliveredWER: Double? { referenceCount == 0 ? nil : Double(deliveredEdits) / Double(referenceCount) }

    // EOF freezes the last display. It never creates a synthetic endpoint
    // or moves provisional words into the autonomous delivery metrics.
    func headline(finished: Bool) -> (label: String, wer: Double?) {
        if !finished { return ("Last release WER", werAtLastRelease) }
        let shown = referenceCount == 0 ? nil : Double(displayedEdits) / Double(referenceCount)
        return pending ? ("Displayed WER", shown) : ("Released WER", deliveredWER)
    }

    var finishSummary: String {
        if pending {
            return releases == 0 ? "1 turn shown · No release" : "\(releases) released · 1 unreleased"
        }
        return "\(releases) \(releases == 1 ? "turn" : "turns") released"
    }

    // Only validation sentences have aligned neural word ends. An isolated
    // go epoch is a task interval, not a neural word alignment.
    var correctWordLagsMs: [Double] {
        align(references, delivered).pairs.compactMap { r, h in
            guard references[r] == delivered[h], let end = targetEnds[r] else { return nil }
            return releasedTimes[h] - Double(end * 20)
        }
    }

    mutating func observe(_ chunk: ConversationChunk, _ result: ConversationPrediction, computeMs: Double = 0) {
        if result.rolled { rollovers += 1 }
        if result.refreshed { refreshes += 1 }
        let previousCount = references.count
        var offset = chunk.endBin - chunk.count
        for slice in chunk.slices {
            let b = slice.block
            let source = (b.firstBin + slice.local.lowerBound)..<(b.firstBin + slice.local.upperBound)
            switch b.clip.kind {
            case .listening:
                heard.insert(b.id)
                let arrived = b.words.filter { source.contains($0.startBin) }.map(\.text)
                if !arrived.isEmpty {
                    if let i = messages.firstIndex(where: { $0.id == b.id }) {
                        messages[i].words.append(contentsOf: arrived)
                    } else {
                        messages.append(.init(id: b.id, isPartner: true, words: arrived))
                    }
                }
            case .speech:
                // WER uses only words whose aligned ends have already passed.
                for word in b.words where source.contains(word.endBin - 1) {
                    let token = word.text.lowercased()
                    distance.appendReference(token, delivered: delivered)
                    if let liveReleases { liveDistance?.appendReference(token, delivered: liveReleases) }
                    references.append(token)
                    targetEnds.append(b.clip.day == -1 ? nil : offset + word.endBin - source.lowerBound)
                }
            case .silence:
                silenceBins += slice.local.count
            }
            offset += slice.local.count
        }
        // A threshold hit inside an open turn is not another wake. Preserve
        // the origin across empty drafts, revisions and endpoint holds.
        if result.woke || (wakeBlock == nil && result.awake) {
            wakeBlock = chunk.arrival.id
            if chunk.arrival.clip.kind == .listening { listeningWakes += 1 }
            if chunk.arrival.clip.kind == .silence { silenceWakes += 1 }
        }
        if result.fired {
            if chunk.arrival.clip.kind == .listening { listeningGateHits += 1 }
            if chunk.arrival.clip.kind == .silence { silenceGateHits += 1 }
        }
        let outcome = result.endpoint == .eos || result.endpoint == .quiet ? result.turnOutcome : nil
        let rescore = outcome?.result
        let changed = draft != result.words
        // The actor publishes the release atomically. A word first shown on
        // that arrival includes all of its compute, even when the LM agrees.
        let appeared = Double(chunk.endBin * 20) + computeMs
        let before = rescore == nil ? nil : (draft, draftTimes)
        if changed {
            let preserved = survivingWords(draft, result.words)
            var arrivals = Array(repeating: appeared, count: result.words.count)
            for (i, j) in preserved { arrivals[j] = draftTimes[i] }
            draftTimes = arrivals
            let added = result.words.count - preserved.count
            if added > 0 {
                switch chunk.arrival.clip.kind {
                case .listening:
                    if wakeBlock == chunk.arrival.id {
                        listeningFalseWords += added
                        leaked.insert(chunk.arrival.id)
                    } else {
                        listeningCarryoverWords += added
                    }
                case .silence:
                    silenceFalseWords += added
                case .speech:
                    break
                }
            }
        }
        draft = result.words
        let finalWords = rescore.map { normalizedWords($0.winningText) } ?? draft
        let index = messages.lastIndex { $0.id == activeID }
        if !draft.isEmpty {
            let message = ConversationMessage(id: activeID, isPartner: false, words: finalWords,
                stable: result.endpoint == nil ? result.stable : finalWords.count, endpoint: result.endpoint,
                turnOutcome: outcome)
            if let index { messages[index] = message } else { messages.append(message) }
        } else if let index {
            messages.remove(at: index)
        }
        let released = result.endpoint != nil && !draft.isEmpty
        if released {
            releases += 1
            if let (previousWords, previousTimes) = before, finalWords != draft {
                if liveReleases == nil {
                    liveReleases = delivered
                    liveDistance = distance
                }
                var finalTimes = Array(repeating: appeared, count: finalWords.count)
                for (i, j) in survivingWords(previousWords, finalWords) { finalTimes[j] = previousTimes[i] }
                releasedTimes += finalTimes
            } else {
                releasedTimes += draftTimes
            }
            liveReleases?.append(contentsOf: draft)
            liveDistance?.release(draft, references: references)
            distance.release(finalWords, references: references)
            delivered += finalWords
            draftTimes = []
            draft = []
            activeID = UUID()
        }
        if !result.awake || result.endpoint != nil { wakeBlock = nil }
        if previousCount != referenceCount || result.endpoint != nil || changed {
            displayedEdits = distance.displayed(draft, references: references)
            liveEdits = liveDistance?.displayed(draft, references: references) ?? displayedEdits
        }
        // A later unfinished sentence must not change the headline WER.
        if released { werAtLastRelease = deliveredWER }
    }
}
