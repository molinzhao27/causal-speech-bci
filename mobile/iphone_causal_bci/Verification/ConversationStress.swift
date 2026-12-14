import Foundation

/// Validation fixtures built with the same operations as the composer.
/// No decoder outputs are used to choose recordings or edits.
enum ConversationStress {
    /// Keep the first draw containing each eligible trial. This covers the
    /// entire generator pool without cycling the GPU through repeated pairs.
    /// Use a separate seed from the 100 unfiltered draws in the main audit.
    static func coverRandom(_ library: DemoClipLibrary,
                            visit: (String, ConversationTimelineModel) throws -> Void) throws {
        var unseen = Set(library.t15Speech.filter { (3...12).contains($0.words.count) }.map(\.id))
        guard unseen.count == 703 else { throw BenchError("Expected the full generator pool") }
        var timeline = ConversationTimelineModel(library: library)
        var seed = ConversationSeed(state: 20261214)
        for draw in 0..<10_000 {
            guard timeline.loadRandomConversation(using: &seed) else { throw BenchError("Empty random conversation") }
            let ids = Set(timeline.blocks.filter { $0.clip.kind == .speech }.map(\.clip.id))
            guard ids.count == 2 else { throw BenchError("Expected two distinct speech clips") }
            if ids.isDisjoint(with: unseen) { continue }
            unseen.subtract(ids)
            try visit("draw-\(draw)", timeline)
            if unseen.isEmpty { return }
        }
        throw BenchError("Incomplete random conversation coverage")
    }

    static func run(_ library: DemoClipLibrary,
                    visit: (String, String, ConversationTimelineModel) throws -> Void) throws {
        let ordered = TrialBrowserIndex(library.t15Speech).ordered
        let heard = library.listening
        guard ordered.count == 713, heard.count == 9, let interTrial = library.donor(day: -1),
              let anchor = ordered.first(where: { $0.id == "val-231" }), anchor.words.count == 12
        else { throw BenchError("Expected the full T15 validation pack and April 7 controls") }
        var timeline = ConversationTimelineModel(library: library)

        // Each sentence appears once, untrimmed. Shuffle across recording days
        // and put the odd sentence in the final group rather than repeat it.
        var seed = ConversationSeed()
        let shuffled = ordered.shuffled(using: &seed)
        for i in 0..<(shuffled.count / 2) {
            timeline.clear()
            let end = i == shuffled.count / 2 - 1 ? shuffled.count : i * 2 + 2
            for j in i * 2..<end {
                let clip = shuffled[j]
                timeline.insert(clip)
                if j + 1 == end {
                    guard timeline.appendRecordedRest() else { throw BenchError("Missing same-day rest") }
                } else {
                    let partner = heard[j % heard.count]
                    timeline.insert(partner)
                    let remaining = 448 - partner.bins - (clip.bins - clip.words.last!.endBin)
                    if remaining > 0, let length = ConversationTimelineModel.pauseBins.first(where: { $0 >= remaining }) {
                        timeline.insert(interTrial, pause: length)
                    }
                }
            }
            try visit("chain-\(i)", "fullSentences", timeline)
        }

        // Hold the recording and aligned cut fixed while varying the
        // duration of a hesitation. A long pause may legitimately release.
        let byDay = Dictionary(grouping: ordered, by: \.day)
        for day in byDay.keys.sorted() {
            guard let clip = byDay[day]?.first(where: { $0.words.count >= 4 })
            else { throw BenchError("Missing multi-word sentence for day \(day)") }
            for length in ConversationTimelineModel.pauseBins {
                guard timeline.solo(clip),
                      timeline.split(timeline.blocks[0].id, after: clip.words.count / 2, pause: length),
                      timeline.appendRecordedRest() else { throw BenchError("Missing hesitation fixture") }
                try visit("hold-\(day)-\(length)", "pause\(length)", timeline)
            }
        }

        // Deliberately tight word-boundary edits with a common tail. Insert
        // the interior of each long trial between two pieces of val-231.
        // This is a continuity stress, not a natural conversation WER sample.
        for middle in ordered where middle.bins > 1488 {
            timeline.clear()
            func add(_ clip: DemoClip, dropping: Int = 0, through: Int? = nil) throws {
                guard let id = timeline.insert(clip) else { throw BenchError("Failed to append a sentence") }
                if let through {
                    guard timeline.split(id, after: through, pause: 75) else { throw BenchError("Invalid final cut") }
                    timeline.remove(timeline.blocks.last!.id)
                    timeline.remove(timeline.blocks.last!.id)
                }
                if dropping > 0 {
                    guard timeline.split(id, after: dropping, pause: 75), let i = timeline.index(id)
                    else { throw BenchError("Invalid initial cut") }
                    timeline.remove(timeline.blocks[i + 1].id)
                    timeline.remove(id)
                }
            }
            try add(anchor, through: 11)
            try add(middle, dropping: 1, through: middle.words.count - 1)
            try add(anchor, dropping: 2)
            guard timeline.blocks.count == 3, timeline.bins > 2544, timeline.appendRecordedRest()
            else { throw BenchError("Expected an over-capacity stream with recorded rest") }
            try visit("splice-\(middle.id)", "splice", timeline)
        }
    }
}
