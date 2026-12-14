import SwiftUI

/// The editor shows block tones. During playback only the observed portion of
/// each block can be colored. Future segments stay neutral with zero lookahead.
struct TimelineStrip: View {
    let blocks: [ConversationBlock]
    let position: Double?

    var body: some View {
        GeometryReader { geometry in
            let total = max(1, blocks.reduce(0) { $0 + $1.bins })
            let scale = geometry.size.width / CGFloat(total)
            Canvas { context, size in
                var start = 0
                for block in blocks {
                    let x = CGFloat(start) * scale
                    let width = max(0, CGFloat(block.bins) * scale - 2)
                    let rect = CGRect(x: x, y: 0, width: width, height: size.height)
                    let path = Path(roundedRect: rect, cornerRadius: min(3, size.height / 2))
                    if let position {
                        let seen = min(Double(block.bins), max(0, position - Double(start)))
                        context.fill(path, with: .color(.white.opacity(0.08)))
                        if seen > 0 {
                            var reveal = context
                            reveal.clip(to: Path(CGRect(x: x, y: 0, width: CGFloat(seen) * scale, height: size.height)))
                            reveal.fill(path, with: .color(block.clip.kind.tint.opacity(0.85)))
                        }
                    } else {
                        context.fill(path, with: .color(block.clip.kind.tint.opacity(0.82)))
                    }
                    start += block.bins
                }
                if let position {
                    let x = min(size.width - 1.5, max(0, CGFloat(position) * scale - 0.75))
                    context.fill(Path(CGRect(x: x, y: 0, width: 1.5, height: size.height)), with: .color(.white))
                }
            }
        }
        .accessibilityHidden(true)
    }
}

struct CausalProofOverlay: View {
    @ObservedObject var playback: StudioPlayback
    let blocks: [ConversationBlock]
    let total: Int
    let hidden: Bool
    let replayWithRest: (() -> Void)?
    @Binding var showResults: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.verticalSizeClass) private var verticalSize

    var body: some View {
        GeometryReader { geo in
            let compact = geo.size.height < 520
            if verticalSize == .compact && !typeSize.isAccessibilitySize {
                // A stacked raster and controls can consume the entire
                // transcript when the phone turns sideways during a take.
                HStack(alignment: .top, spacing: 18) {
                    conversation(compact: true)
                    signals(compact: true).frame(width: geo.size.width * 0.46)
                }
            } else {
                VStack(spacing: 0) {
                    conversation(compact: compact)
                    signals(compact: compact)
                }
            }
        }
    }

    private func conversation(compact: Bool) -> some View {
        VStack(spacing: 0) {
            scrubber
                .padding(.bottom, compact ? 8 : 12)
                .dynamicTypeSize(...DynamicTypeSize.xxLarge)
            transcript.frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private func signals(compact: Bool) -> some View {
        VStack(spacing: 0) {
            if !hidden { targets.padding(.top, 8) }
            neuralDock(compact: compact)
                .padding(.top, compact ? 8 : 12)
                .dynamicTypeSize(...DynamicTypeSize.xxLarge)
        }
    }

    private var running: Bool { playback.phase == .playing && !reduceMotion }

    private var statusColor: Color {
        if playback.phase == .finished { return StudioInk.speech }
        if let current = playback.current { return current.clip.kind.tint }
        return StudioInk.tertiary
    }

    private var statusTitle: String {
        if playback.phase == .loading { return "Loading decoder…" }
        if playback.needsRecovery { return "Paused · tap Resume" }
        if playback.phase == .finished { return "Replay complete" }
        if let current = playback.current { return current.clip.kind.label }
        return "Waiting for frames"
    }

    private var scrubber: some View {
        VStack(spacing: 8) {
            HStack(spacing: 7) {
                if playback.phase == .loading {
                    ProgressView().controlSize(.mini).tint(StudioInk.subtle)
                } else {
                    Circle().fill(statusColor).frame(width: 6, height: 6)
                }
                Text(statusTitle)
                    .font(.footnote.weight(.medium))
                    .foregroundStyle(StudioInk.primary)
                if let source = playback.current?.clip.source, playback.phase != .finished, playback.phase != .loading {
                    Text("· \(source)")
                        .font(.footnote)
                        .foregroundStyle(StudioInk.tertiary)
                }
                Spacer(minLength: 6)
                Text(StudioInk.time(playback.position) + " / " + StudioInk.time(total))
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(StudioInk.subtle)
                Text("\(playback.lookahead) lookahead")
                    .font(.caption2.weight(.medium).monospacedDigit())
                    .foregroundStyle(StudioInk.tertiary)
            }
            .lineLimit(1)
            .minimumScaleFactor(0.78)

            TimelineView(.animation(minimumInterval: 1.0 / 50, paused: !running)) { _ in
                TimelineStrip(blocks: blocks, position: reduceMotion ? Double(playback.position) : playback.playhead())
            }
            .frame(height: 6)

            if playback.phase == .finished {
                HStack(spacing: 8) {
                    Text(playback.transcript.finishSummary)
                        .font(.caption)
                        .foregroundStyle(StudioInk.subtle)
                        .lineLimit(2)
                    Spacer(minLength: 4)
                    Button {
                        if let replayWithRest { replayWithRest() }
                        else { showResults = true }
                    } label: {
                        HStack(spacing: 4) {
                            if replayWithRest != nil {
                                Image(systemName: "arrow.counterclockwise")
                                Text("Replay + 10 s recorded rest")
                            } else {
                                Text("View results")
                                Image(systemName: "chevron.right").font(.system(size: 10, weight: .semibold))
                            }
                        }
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(StudioInk.speech)
                        .lineLimit(2)
                        .frame(minHeight: 44)
                        .contentShape(Rectangle())
                    }
                    .accessibilityLabel(replayWithRest == nil ? "View results" : "Replay with 10 seconds of recorded rest")
                    .accessibilityHint(replayWithRest == nil ? "Opens replay diagnostics" :
                        "Adds a same-day pause to the timeline and starts a new take.")
                }
                .padding(.top, 2)
            }
        }
    }

    @ViewBuilder
    private var targets: some View {
        let completed = playback.phase == .finished
        let text = completed
            ? blocks.filter { $0.clip.kind == .speech }.map(\.cue).joined(separator: "  /  ")
            : playback.current.map { block in
                guard block.clip.kind == .speech else { return "" }
                return block.words.filter { $0.endBin <= block.firstBin + playback.consumedInBlock }
                    .map(\.text).joined(separator: " ")
            } ?? ""
        if !text.isEmpty {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text("Reference")
                    .font(.caption2.weight(.medium))
                    .foregroundStyle(StudioInk.tertiary)
                Text(text)
                    .font(.footnote)
                    .foregroundStyle(StudioInk.primary.opacity(0.85))
                    .lineLimit(completed ? 3 : 2)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 12)
            .padding(.vertical, 9)
            .background(StudioInk.panel, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(StudioInk.line, lineWidth: 0.5)
            }
        }
    }

    private var transcript: some View {
        let feed = playback.transcript
        return ScrollViewReader { reader in
            ScrollView {
                VStack(spacing: 14) {
                    ForEach(feed.messages) { message in
                        bubble(message)
                    }
                    Color.clear.frame(height: 2).id("last")
                }
                .padding(.vertical, 8)
            }
            .defaultScrollAnchor(.bottom)
            .scrollIndicators(.hidden)
            .onChange(of: feed.messages) { _, _ in
                withAnimation(reduceMotion ? nil : .easeOut(duration: 0.16)) {
                    reader.scrollTo("last", anchor: .bottom)
                }
            }
            .onChange(of: playback.phase) { _, phase in
                if phase == .finished { reader.scrollTo("last", anchor: .bottom) }
            }
            .onChange(of: hidden) { _, _ in
                reader.scrollTo("last", anchor: .bottom)
            }
            .overlay {
                if feed.messages.isEmpty {
                    VStack(spacing: 5) {
                        Text(playback.phase == .finished ? "No decoded words" : emptyStateTitle)
                            .font(.subheadline.weight(.medium))
                            .foregroundStyle(StudioInk.subtle)
                        if playback.phase != .finished {
                            Text("Words appear here as causal chunks arrive.")
                                .font(.caption)
                                .foregroundStyle(StudioInk.tertiary)
                        }
                    }
                    .multilineTextAlignment(.center)
                }
            }
        }
    }

    private var emptyStateTitle: String {
        if playback.phase == .loading { return "Preparing decoder…" }
        if playback.current?.clip.kind == .silence { return "Quiet" }
        if playback.current?.clip.kind == .listening { return "Partner speaking" }
        return "Listening"
    }

    private func bubble(_ message: ConversationMessage) -> some View {
        let incoming = message.isPartner
        let finished = playback.phase == .finished
        let live = !finished && message.endpoint == nil && !incoming
        let stable = live ? min(message.stable, message.words.count) : message.words.count
        let base = message.words.prefix(stable).joined(separator: " ")
        let tail = message.words.dropFirst(stable).joined(separator: " ")
        var text = AttributedString(base)
        text.foregroundColor = incoming ? StudioInk.primary.opacity(0.9) : .white
        if !tail.isEmpty {
            var draft = AttributedString((base.isEmpty ? "" : " ") + tail)
            draft.foregroundColor = StudioInk.draftTail
            text.append(draft)
        }

        let fill: Color = incoming
            ? Color(red: 0.094, green: 0.084, blue: 0.068)
            : live
                ? Color(red: 0.068, green: 0.098, blue: 0.145)
                : StudioInk.panel

        let stroke: Color = incoming
            ? StudioInk.listening.opacity(0.22)
            : live
                ? StudioInk.speech.opacity(0.45)
                : StudioInk.line

        let shape = UnevenRoundedRectangle(
            topLeadingRadius: 18,
            bottomLeadingRadius: incoming ? 5 : 18,
            bottomTrailingRadius: incoming ? 18 : 5,
            topTrailingRadius: 18,
            style: .continuous
        )

        return VStack(alignment: incoming ? .leading : .trailing, spacing: 5) {
            if incoming {
                Text("Partner")
                    .font(.caption2.weight(.medium))
                    .foregroundStyle(StudioInk.listening)
                    .padding(.horizontal, 4)
            }

            Text(text)
                .font(.system(size: 20, weight: .regular))
                .lineSpacing(3)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.horizontal, 15)
                .padding(.vertical, 11)
                .background(fill, in: shape)
                .overlay { shape.strokeBorder(stroke, lineWidth: live ? 0.75 : 0.5) }

            if !incoming {
                HStack(spacing: 5) {
                    if live { Circle().fill(StudioInk.speech).frame(width: 5, height: 5) }
                    let released = Text(message.status(finished: finished, prediction: playback.prediction))
                        .monospacedDigit()
                    if let score = message.rescore {
                        let badge = rescoreBadge(score)
                        ViewThatFits(in: .horizontal) {
                            HStack(spacing: 5) { released; badge }.fixedSize()
                            VStack(alignment: .trailing, spacing: 4) { released; badge }
                        }
                    } else if message.turnOutcome == .unavailable {
                        VStack(alignment: .trailing, spacing: 4) {
                            released
                            Text("LM unavailable · Kept live words")
                        }
                    } else { released }
                }
                .font(.caption2)
                .foregroundStyle(StudioInk.subtle)
                .padding(.horizontal, 4)
            }
        }
        .padding(incoming ? .trailing : .leading, 32)
        .frame(maxWidth: .infinity, alignment: incoming ? .leading : .trailing)
        .accessibilityElement(children: .combine)
    }

    private func rescoreBadge(_ score: TurnRescoreResult) -> some View {
        let ms = Int(score.totalMs.rounded())
        let detail = score.changed ? "Language model revised the message" : "Language model kept the message"
        return Text((score.changed ? "LM revised" : "LM") + " · +\(ms) ms")
            .monospacedDigit()
            .foregroundStyle(StudioInk.subtle)
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .background(StudioInk.panel, in: Capsule())
            .accessibilityLabel("\(detail). Turn-end scoring added \(ms) milliseconds.")
    }

    private func neuralDock(compact: Bool) -> some View {
        let result = playback.prediction
        let on = playback.phase != .finished && result?.fired == true
        let score = playback.configuration.meterPosition(result?.score ?? 0)
        let marker = playback.configuration.meterPosition(playback.threshold)

        return VStack(spacing: compact ? 6 : 8) {
            Rectangle().fill(StudioInk.line).frame(height: 0.5)

            HStack(spacing: 8) {
                Text("Neural activity")
                    .font(.caption.weight(.medium))
                    .foregroundStyle(StudioInk.subtle)
                Text("256 TX · 3 s")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(StudioInk.tertiary)
                Spacer(minLength: 4)
                HStack(spacing: 6) {
                    Circle()
                        .fill(on ? StudioInk.speech : Color.white.opacity(0.22))
                        .frame(width: 5, height: 5)
                    Text(gateStatus(result))
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(on ? StudioInk.primary : StudioInk.subtle)
                    GeometryReader { geo in
                        ZStack(alignment: .leading) {
                            Capsule().fill(Color.white.opacity(0.10)).frame(height: 3.5)
                            Capsule().fill(on ? StudioInk.speech : StudioInk.subtle)
                                .frame(width: geo.size.width * score, height: 3.5)
                            Rectangle().fill(Color.white.opacity(0.75)).frame(width: 1, height: 9)
                                .offset(x: (geo.size.width - 1) * marker)
                        }
                        .frame(maxHeight: .infinity)
                    }
                    .frame(width: 52, height: 10)
                    .accessibilityLabel(playback.threshold < 0.01 ? "CTC gate, log scale" : "CTC gate")
                    .accessibilityValue(String(format: "%.4g, threshold %.4g", result?.score ?? 0, playback.threshold))
                }
            }
            .lineLimit(1)

            TimelineView(.animation(minimumInterval: 1.0 / 50, paused: !running)) { tick in
                LiveNeuralRaster(
                    raster: playback.raster,
                    withheld: running ? playback.raster.withheld(at: tick.date) : 0
                )
            }
            .frame(height: compact ? 66 : 86)

            telemetryBar
        }
    }

    private func gateStatus(_ result: ConversationPrediction?) -> String {
        if playback.phase == .finished { return "Final sample" }
        guard let result else { return "Idle" }
        if result.endpoint != nil { return "Released" }
        if result.hold > 0 { return "Hold \(result.hold)/\(result.holdGoal)" }
        if result.fired { return "Active" }
        if result.awake { return "Decoding" }
        return "Quiet"
    }

    private var telemetryBar: some View {
        let feed = playback.transcript
        let headline = feed.headline(finished: playback.phase == .finished)
        let chunkWarn = (playback.latency ?? 0) > playback.lastBudgetMs
        let leakWarn = feed.leakedBlocks > 0
        let falseWarn = feed.silenceFalseWords > 0

        return Button {
            showResults = true
        } label: {
            VStack(spacing: 5) {
                HStack(spacing: 6) {
                    Text(playback.configuration.modeLabel)
                        .font(.caption2.weight(.medium).monospacedDigit())
                        .foregroundStyle(StudioInk.primary)
                    Spacer(minLength: 0)
                    if let wer = headline.wer {
                        metric(headline.label, String(format: "%.1f%%", wer * 100))
                    }
                }
                HStack(spacing: 10) {
                    metric("Chunk", playback.latency.map { String(format: "%.1f ms", $0) } ?? "—", warn: chunkWarn)
                    if feed.heardBlocks > 0 {
                        metric("Leaks", "\(feed.leakedBlocks)/\(feed.heardBlocks)", warn: leakWarn)
                    }
                    if feed.silenceBins > 0 {
                        metric("Pause words", "\(feed.silenceFalseWords)", warn: falseWarn)
                    }
                    Spacer(minLength: 4)
                    HStack(spacing: 3) {
                        Text("Details")
                        Image(systemName: "chevron.right").font(.system(size: 9, weight: .semibold))
                    }
                    .font(.caption2.weight(.medium))
                    .foregroundStyle(StudioInk.subtle)
                }
            }
            .lineLimit(1)
            .minimumScaleFactor(0.8)
            .frame(minHeight: 44)
            .contentShape(Rectangle())
        }
        .accessibilityHint("Opens replay diagnostics")
    }

    private func metric(_ label: String, _ value: String, warn: Bool = false) -> some View {
        HStack(spacing: 4) {
            Text(label).foregroundStyle(StudioInk.subtle)
            Text(value)
                .foregroundStyle(warn ? StudioInk.warning : StudioInk.primary)
                .monospacedDigit()
        }
        .font(.caption2)
    }
}

struct ReplayResults: View {
    @ObservedObject var playback: StudioPlayback
    @Environment(\.dismiss) private var dismiss

    private func milliseconds(_ value: Double?) -> String {
        value.map { String(format: "%.1f ms", $0) } ?? "—"
    }

    private func errors(_ edits: Int, _ words: Int) -> String {
        guard words > 0 else { return "—" }
        return String(format: "%d / %d · %.1f%%", edits, words, 100 * Double(edits) / Double(words))
    }

    var body: some View {
        let feed = playback.transcript
        let chunks = Percentiles(playback.timings)
        let lag = Percentiles(feed.correctWordLagsMs)
        return NavigationStack {
            List {
                Section {
                    LabeledContent("Causal lookahead", value: playback.lookahead)
                    LabeledContent("Recorded chunk", value: "320 ms (16 bins)")
                    LabeledContent("Model", value: playback.modelName)
                    LabeledContent("Operating mode", value: playback.configuration.modeLabel)
                    LabeledContent("CTC wake threshold", value: String(playback.threshold))
                    LabeledContent("EOS / inactive chunks", value: playback.configuration.extendedHold
                        ? "12 / 24" : "5 / 8")
                    LabeledContent("Stable quiet chunks", value: playback.configuration.extendedHold ? "12" : "8")
                    if playback.configuration.extendedHold {
                        LabeledContent("One word with one CTC hit", value: "48 quiet chunks")
                    }
                    LabeledContent("Window rollovers", value: "\(feed.rollovers)")
                    LabeledContent("Context resets after pauses", value: "\(feed.refreshes)")
                } header: { Text("Causal guarantee & decoder") }

                Section {
                    LabeledContent("Released turns", value: "\(feed.releases)")
                    LabeledContent(playback.phase == .finished ? "Unreleased at end" : "Pending draft",
                                   value: feed.pending ? "Yes" : "No")
                    LabeledContent("Displayed WER", value: errors(feed.displayedEdits, feed.referenceCount))
                    LabeledContent("Released WER", value: errors(feed.deliveredEdits, feed.referenceCount))
                } header: { Text("Attempted speech · demo sample") } footer: {
                    Text("Displayed WER includes the last visible words. Released WER only counts autonomous endpoints. Any words still unreleased at the end count as missed. To allow more time for an endpoint, append a recorded pause in Studio.")
                }

                if let pack = playback.configuration.turnPack,
                   playback.configuration.useTurnRescore || feed.messages.contains(where: { $0.turnOutcome != nil }) {
                    let scores = feed.messages.compactMap(\.rescore)
                    Section {
                        LabeledContent("Model", value: pack.subtitle)
                        LabeledContent("Live WER before LM", value: errors(feed.liveEdits, feed.referenceCount))
                        if feed.messages.contains(where: { $0.turnOutcome == .unavailable }) {
                            Text("Scoring stopped. The app kept the live words and turned off the language model.")
                        }
                        LabeledContent("Turns revised", value: "\(scores.filter(\.changed).count) / \(scores.count)")
                        if let last = scores.last {
                            LabeledContent("Last beam search", value: milliseconds(last.nBestMs))
                            LabeledContent("Silence scoring", value: milliseconds(last.ilmeMs))
                            LabeledContent("Language model", value: milliseconds(last.lmMs))
                            LabeledContent("Total added time", value: milliseconds(last.totalMs))
                            DisclosureGroup("Last scored turn") {
                                LabeledContent("Candidates", value: "\(last.candidateCount)")
                                LabeledContent("Live", value: last.liveText)
                                if last.liveText != last.whisperTop1 {
                                    LabeledContent("Beam top choice", value: last.whisperTop1)
                                }
                                LabeledContent("Released", value: last.winningText)
                            }
                        }
                    } header: { Text("Turn-End LM Rescore") } footer: {
                        Text("Live WER uses the original stream, including any draft. Released WER includes revisions. The added time covers beam search, silence scoring and the language model.")
                    }
                }

                Section {
                    LabeledContent("Heard clips with leaks", value: feed.heardBlocks > 0
                        ? "\(feed.leakedBlocks) / \(feed.heardBlocks)" : "—")
                    LabeledContent("New wakes while listening", value: feed.heardBlocks > 0
                        ? "\(feed.listeningWakes)" : "—")
                    LabeledContent("Words from those wakes", value: feed.heardBlocks > 0
                        ? "\(feed.listeningFalseWords)" : "—")
                    LabeledContent("Carryover words while listening", value: feed.heardBlocks > 0
                        ? "\(feed.listeningCarryoverWords)" : "—")
                    LabeledContent("New wakes in pauses", value: feed.silenceBins > 0
                        ? "\(feed.silenceWakes)" : "—")
                    LabeledContent("New words in pauses", value: feed.silenceBins > 0
                        ? "\(feed.silenceFalseWords)" : "—")
                    LabeledContent("Gate open while listening", value: feed.heardBlocks > 0
                        ? "\(feed.listeningGateHits) chunks" : "—")
                    LabeledContent("Gate open in pauses", value: feed.silenceBins > 0
                        ? "\(feed.silenceGateHits) chunks" : "—")
                } header: { Text("Listening & quiet discipline") } footer: {
                    Text("A leak requires a wake and a new display within the same partner clip. Late additions to a previous turn are carryover. Retractions remain counted. Each update belongs to the clip at its last recorded frame.")
                }

                Section {
                    LabeledContent("Median chunk", value: milliseconds(chunks.p50))
                    LabeledContent("95th percentile", value: milliseconds(chunks.p95))
                    LabeledContent("Over playback budget", value: "\(playback.overBudget) / \(chunks.count)")
                    LabeledContent("Last chunk budget", value: milliseconds(playback.lastBudgetMs))
                    LabeledContent("Median word lag", value: milliseconds(lag.p50))
                    LabeledContent("Aligned correct words", value: "\(lag.count)")
                } header: {
                    #if targetEnvironment(simulator)
                    Text("Simulator timing")
                    #else
                    Text("On-device timing")
                    #endif
                } footer: {
                    Text("Chunk time measures inference. The budget is 20 ms per recorded frame divided by playback speed, up to 320 ms at 1×. Word lag uses the first surviving display of each correct, released sentence word at 1× recording time, plus chunk compute, minus its aligned end. It excludes scheduling delays, pauses in playback and isolated word trials.")
                }

                Section {
                    // Read system counters only while diagnostics are open.
                    TimelineView(.periodic(from: .now, by: 2)) { _ in
                        let memory = footprint()
                        VStack(spacing: 10) {
                            LabeledContent("Thermal state", value: thermalName(ProcessInfo.processInfo.thermalState).capitalized)
                            if memory.current > 0 {
                                LabeledContent("App footprint", value: String(format: "%.1f MB", memory.current))
                            }
                            if memory.peak > 0 {
                                LabeledContent("Peak since launch", value: String(format: "%.1f MB", memory.peak))
                            }
                        }
                    }
                } header: { Text("Current conditions") }
            }
            .monospacedDigit()
            .navigationTitle("Replay Diagnostics")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Done") { dismiss() } }
        }
        .tint(StudioInk.speech)
    }
}
