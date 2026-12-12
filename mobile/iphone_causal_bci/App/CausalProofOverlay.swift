import SwiftUI

/// The editor shows block colors. During playback only the observed portion of
/// each block can be colored. Locked blocks carry no cue, even for VoiceOver.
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
                    let path = Path(roundedRect: rect, cornerRadius: min(6, size.height / 2))
                    if let position {
                        let seen = min(Double(block.bins), max(0, position - Double(start)))
                        context.fill(path, with: .color(.white.opacity(0.09)))
                        if seen == 0 && width > 22 {
                            let lock = Image(systemName: "lock.fill")
                            var locked = context.resolve(lock)
                            locked.shading = .color(StudioInk.subtle.opacity(0.72))
                            context.draw(locked, at: CGPoint(x: rect.midX, y: rect.midY))
                        }
                        var reveal = context
                        reveal.clip(to: Path(CGRect(x: x, y: 0, width: CGFloat(seen) * scale, height: size.height)))
                        reveal.fill(path, with: .color(block.clip.kind.tint.opacity(0.78)))
                    } else {
                        context.fill(path, with: .color(block.clip.kind.tint))
                    }
                    start += block.bins
                }
                if let position {
                    let x = min(size.width - 2, max(0, CGFloat(position) * scale - 1))
                    context.fill(Path(CGRect(x: x, y: 0, width: 2, height: size.height)), with: .color(.white))
                }
            }
            .font(.caption2)
        }
        .accessibilityHidden(true)
    }
}

struct CausalProofOverlay: View {
    @ObservedObject var playback: StudioPlayback
    let blocks: [ConversationBlock]
    let total: Int
    let hidden: Bool
    @State private var showResults = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        GeometryReader { geo in
            let compact = geo.size.height < 540
            VStack(spacing: compact ? 10 : 16) {
                playhead.dynamicTypeSize(...DynamicTypeSize.xxLarge)
                transcript
                if !hidden { targets }
                instruments(compact: compact).dynamicTypeSize(...DynamicTypeSize.xxLarge)
                badges
            }
        }
        .sheet(isPresented: $showResults) {
            ReplayResults(playback: playback).presentationDragIndicator(.visible)
        }
    }

    private var running: Bool { playback.phase == .playing && !reduceMotion }

    private var playhead: some View {
        VStack(spacing: 9) {
            HStack {
                Label("CAUSAL LOCK · 0 ms LOOKAHEAD", systemImage: "lock.fill")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundStyle(StudioInk.speech)
                Spacer(minLength: 5)
                Text(StudioInk.time(playback.position) + " / " + StudioInk.time(total))
                    .font(.caption.monospacedDigit()).foregroundStyle(StudioInk.subtle)
            }.lineLimit(1).minimumScaleFactor(0.7)
            TimelineView(.animation(minimumInterval: 1.0 / 50, paused: !running)) { _ in
                TimelineStrip(blocks: blocks, position: reduceMotion ? Double(playback.position) : playback.playhead())
            }.frame(height: 25)
            HStack(spacing: 6) {
                if playback.phase == .loading {
                    ProgressView().controlSize(.small)
                    Text("Loading on-device decoder…")
                } else if playback.phase == .finished {
                    Label("Replay complete", systemImage: "checkmark.circle")
                        .foregroundStyle(StudioInk.speech)
                    Spacer()
                    Text("\(playback.transcript.releases) released").font(.caption).foregroundStyle(StudioInk.subtle)
                    Button { showResults = true } label: {
                        Label("Results", systemImage: "chart.bar")
                            .font(.caption.bold()).foregroundStyle(StudioInk.speech)
                            .padding(.horizontal, 9).padding(.vertical, 6)
                            .background(StudioInk.speech.opacity(0.13), in: Capsule())
                    }
                } else if let current = playback.current {
                    Label(current.clip.kind.label, systemImage: current.clip.kind.symbol)
                        .foregroundStyle(current.clip.kind.tint)
                    Spacer()
                    Text(current.clip.source).foregroundStyle(StudioInk.subtle)
                } else {
                    Text("Waiting for the first 16 frames")
                }
            }
            .font(.subheadline.weight(.medium)).frame(maxWidth: .infinity, alignment: .leading)
            .lineLimit(1).minimumScaleFactor(0.8)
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
                Text("CUE").font(.caption2.bold()).foregroundStyle(StudioInk.subtle)
                Text(text).font(.subheadline).lineLimit(completed ? 3 : 2)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(10).background(StudioInk.panel, in: RoundedRectangle(cornerRadius: 12))
        }
    }

    private var transcript: some View {
        let feed = playback.transcript
        return ScrollViewReader { reader in
            ScrollView {
                VStack(spacing: 13) {
                    ForEach(feed.messages) { message in
                        bubble(message)
                    }
                    if playback.phase == .finished && feed.pending {
                        Label("Draft still open. Add a recorded pause to allow time for an endpoint.",
                              systemImage: "hourglass")
                            .font(.footnote).foregroundStyle(StudioInk.listening)
                    }
                    Color.clear.frame(height: 1).id("last")
                }
                .padding(.top, 5)
            }
            .defaultScrollAnchor(.bottom)
            .scrollIndicators(.hidden)
            .onChange(of: feed.messages) { _, _ in
                withAnimation(reduceMotion ? nil : .easeOut(duration: 0.15)) {
                    reader.scrollTo("last", anchor: .bottom)
                }
            }
            .overlay {
                if feed.messages.isEmpty {
                    VStack(spacing: 9) {
                        Image(systemName: "waveform").font(.system(size: 23))
                        Text(playback.phase == .finished ? "No words displayed" : "No decoded words yet")
                            .font(.subheadline)
                    }
                    .foregroundStyle(StudioInk.subtle)
                }
            }
        }
    }

    private func bubble(_ message: ConversationMessage) -> some View {
        let incoming = message.isPartner
        let color = incoming ? StudioInk.listening : StudioInk.speech
        let live = message.endpoint == nil && !incoming
        let stable = live ? min(message.stable, message.words.count) : message.words.count
        let base = message.words.prefix(stable).joined(separator: " ")
        let tail = message.words.dropFirst(stable).joined(separator: " ")
        return VStack(alignment: incoming ? .leading : .trailing, spacing: 5) {
            HStack(spacing: 4) {
                Image(systemName: incoming ? "ear" : live ? "waveform" : "checkmark.circle.fill")
                Text(incoming ? "Partner · heard" : live ? "SIRLOIN · live draft" :
                    "SIRLOIN · released · " + (message.endpoint?.rawValue ?? ""))
            }
            .font(.caption.weight(.medium)).foregroundStyle(color)
            .padding(.horizontal, 3)
            (Text(verbatim: base).foregroundColor(.white) +
                Text(verbatim: (base.isEmpty || tail.isEmpty ? "" : " ") + tail)
                    .foregroundColor(color.opacity(0.86)))
                .font(.system(.title3, design: .rounded, weight: .medium))
                .fixedSize(horizontal: false, vertical: true)
                .padding(.horizontal, 15).padding(.vertical, 11)
                .background(color.opacity(0.15), in: UnevenRoundedRectangle(
                    topLeadingRadius: 19, bottomLeadingRadius: incoming ? 4 : 19,
                    bottomTrailingRadius: incoming ? 19 : 4, topTrailingRadius: 19))
        }
        .padding(incoming ? .trailing : .leading, 38)
        .frame(maxWidth: .infinity, alignment: incoming ? .leading : .trailing)
        .accessibilityElement(children: .combine)
    }

    private func instruments(compact: Bool) -> some View {
        let result = playback.prediction
        let on = result?.fired == true
        let score = result?.score ?? 0
        let tint = on ? StudioInk.speech : StudioInk.subtle
        return VStack(spacing: compact ? 8 : 12) {
            HStack {
                Text("Neural activity").font(.subheadline.weight(.semibold))
                Spacer()
                Text("256 TX  ·  50 Hz  ·  3 s").font(.caption.monospacedDigit()).foregroundStyle(StudioInk.subtle)
            }
            TimelineView(.animation(minimumInterval: 1.0 / 50, paused: !running)) { tick in
                LiveNeuralRaster(raster: playback.raster,
                    withheld: running ? playback.raster.withheld(at: tick.date) : 0)
            }
            .frame(height: compact ? 84 : 126)
            HStack(spacing: 8) {
                Circle().fill(on ? StudioInk.speech : Color.white.opacity(0.25))
                    .frame(width: 7, height: 7)
                    .shadow(color: on ? StudioInk.speech : .clear, radius: 5)
                Text("CTC wake gate").font(.caption.bold())
                Spacer()
                if let result, result.hold > 0 {
                    Text("Hold \(result.hold)/\(result.holdGoal)").font(.caption.monospacedDigit())
                } else if result?.awake == true {
                    Text("Decoding").font(.caption.bold())
                }
                Text(result == nil ? "—" : on ? "OPEN" : "QUIET")
                    .font(.caption2.bold()).foregroundStyle(tint)
            }
            HStack(spacing: 8) {
                GeometryReader { geo in
                    ZStack(alignment: .leading) {
                        Capsule().fill(.white.opacity(0.12)).frame(height: 6)
                        Capsule().fill(tint).frame(width: geo.size.width * score, height: 6)
                        Rectangle().fill(.white).frame(width: 1.5, height: 13)
                            .offset(x: geo.size.width * playback.threshold)
                    }.frame(maxHeight: .infinity)
                }
                Text(result == nil ? "—" : String(format: playback.threshold < 0.01 ? "%.4f" : "%.2f", score))
                    .font(.caption.monospacedDigit()).foregroundStyle(tint)
            }.frame(height: 14)
        }
        .padding(13)
        .background(StudioInk.panel, in: RoundedRectangle(cornerRadius: 19))
    }

    private var badges: some View {
        let feed = playback.transcript
        let done = playback.phase == .finished
        let wer = done ? feed.deliveredWER : feed.liveWER
        let columns = Array(repeating: GridItem(.flexible(), spacing: 3), count: typeSize >= .xxLarge ? 2 : 4)
        return LazyVGrid(columns: columns, spacing: 10) {
            reading("Chunk", playback.latency.map { String(format: "%.0f ms", $0) } ?? "—",
                    warn: (playback.latency ?? 0) > 320)
            reading("Heard leaks", feed.heardBlocks > 0 ? "\(feed.leakedBlocks)/\(feed.heardBlocks)" : "—",
                    warn: feed.leakedBlocks > 0)
            reading("False words", feed.silenceBins > 0 ? String(feed.silenceFalseWords) : "—",
                    warn: feed.silenceFalseWords > 0)
            reading(done ? "Final WER" : "Live WER", wer.map { String(format: "%.1f%%", $0 * 100) } ?? "—")
        }
    }

    private func reading(_ name: String, _ value: String, warn: Bool = false) -> some View {
        VStack(spacing: 3) {
            Text(value).font(.system(.headline, design: .rounded)).monospacedDigit()
                .foregroundStyle(warn ? StudioInk.listening : .white)
            Text(name).font(.caption2).foregroundStyle(StudioInk.subtle)
        }
        .lineLimit(1).minimumScaleFactor(0.7)
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .combine)
    }
}

private struct ReplayResults: View {
    @ObservedObject var playback: StudioPlayback
    @Environment(\.dismiss) private var dismiss

    private func milliseconds(_ value: Double?) -> String {
        value.map { String(format: "%.1f ms", $0) } ?? "—"
    }

    private func errors(_ edits: Int, _ words: Int) -> String {
        guard words > 0 else { return "—" }
        return String(format: "%d / %d  ·  %.1f%%", edits, words, 100 * Double(edits) / Double(words))
    }

    var body: some View {
        let feed = playback.transcript
        let chunks = Percentiles(playback.timings)
        let lag = Percentiles(feed.correctWordLagsMs)
        return NavigationStack {
            List {
                Section {
                    LabeledContent("Released turns", value: "\(feed.releases)")
                    LabeledContent("Pending draft", value: feed.pending ? "Yes" : "No")
                    LabeledContent("Displayed WER", value: errors(feed.liveEdits, feed.referenceCount))
                    LabeledContent("Released WER", value: errors(feed.deliveredEdits, feed.referenceCount))
                } header: { Text("Attempted speech") } footer: {
                    Text("Edit counts include insertions. A draft still on screen at the end does not count as released.")
                }
                Section {
                    LabeledContent("Heard clips with leaks", value: feed.heardBlocks > 0
                        ? "\(feed.leakedBlocks) / \(feed.heardBlocks)" : "—")
                    LabeledContent("New words while listening", value: feed.heardBlocks > 0
                        ? "\(feed.listeningFalseWords)" : "—")
                    LabeledContent("New words in pauses", value: feed.silenceBins > 0
                        ? "\(feed.silenceFalseWords)" : "—")
                    LabeledContent("Gate open while listening", value: feed.heardBlocks > 0
                        ? "\(feed.listeningGateHits) chunks" : "—")
                    LabeledContent("Gate open in pauses", value: feed.silenceBins > 0
                        ? "\(feed.silenceGateHits) chunks" : "—")
                } header: { Text("Listening and pauses") } footer: {
                    Text("Gate activity alone adds no words. New displays count even if retracted. Each update belongs to the clip at its last recorded frame.")
                }
                Section {
                    LabeledContent("Median chunk", value: milliseconds(chunks.p50))
                    LabeledContent("95th percentile", value: milliseconds(chunks.p95))
                    LabeledContent("Over 320 ms", value: "\(playback.overBudget) / \(chunks.count)")
                    LabeledContent("Median word lag", value: milliseconds(lag.p50))
                    LabeledContent("Aligned correct words", value: "\(lag.count)")
                } header: { Text("Timing") } footer: {
                    Text("Chunk time measures inference. Word lag uses the first surviving display of each correct, released sentence word at 1× recording time, plus chunk compute, minus its aligned end. It excludes scheduling delays, pauses in playback and isolated word trials.")
                }
                Section("Decoder") {
                    LabeledContent("Model", value: playback.modelName)
                    LabeledContent("CTC threshold", value: String(format: "%.6g", playback.threshold))
                    LabeledContent("EOS / quiet hold", value: playback.configuration.extendedHold
                        ? "12 / 12 chunks" : "5 / 8 chunks")
                }
            }
            .monospacedDigit()
            .navigationTitle("Replay results").navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Done") { dismiss() } }
        }
        .tint(StudioInk.speech)
    }
}
