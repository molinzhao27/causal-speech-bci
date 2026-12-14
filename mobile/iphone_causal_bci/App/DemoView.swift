import SwiftUI

private extension Policy {
    var shortTitle: String {
        switch self {
        case .la3: "LA-3"
        case .unconstrained: "Live"
        case .offline: "Offline"
        }
    }
}

struct DemoView: View {
    @StateObject private var demo = DemoPlayback()
    @StateObject private var benchmark = BenchmarkSession()
    @State private var compute = Compute.gpu
    @AppStorage(EncoderMode.benchmarkKey) private var benchmarkEncoder = EncoderMode.prefixReencode
    @State private var showBenchmark = false
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var scene
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.verticalSizeClass) private var verticalSize

    var body: some View {
        VStack(spacing: 0) {
            header
            Rectangle().fill(StudioInk.line).frame(height: 0.5)
            trialPicker
            conversation
            Rectangle().fill(StudioInk.line).frame(height: 0.5)
            dock
        }
        .background(StudioInk.canvas.ignoresSafeArea())
        .foregroundStyle(StudioInk.primary)
        .task(id: demo.selected) { await demo.loadPreview() }
        .onChange(of: scene) { _, phase in
            guard phase != .active else { return }
            // A paced replay can't catch up in the background. Stop before
            // the next Core ML request and leave completed messages intact.
            demo.stop()
            benchmark.run?.cancel()
        }
        .onDisappear { Task { await demo.prepareBenchmark() } }
        .sheet(isPresented: $showBenchmark) {
            BenchmarkSheet(
                session: benchmark,
                compute: $compute,
                benchmarkEncoder: $benchmarkEncoder,
                trialCount: demo.trials.count,
                prepare: demo.prepareBenchmark
            )
            .preferredColorScheme(.dark)
            .presentationDragIndicator(.visible)
        }
        .alert("Playback unavailable", isPresented: Binding(
            get: { demo.error != nil }, set: { if !$0 { demo.error = nil } }
        )) { Button("OK") { demo.error = nil } } message: { Text(demo.error ?? "") }
    }

    private var header: some View {
        HStack(spacing: 8) {
            Button {
                demo.stop()
                dismiss()
            } label: {
                Text("Done")
                    .frame(minWidth: 44, minHeight: 44)
                    .contentShape(Rectangle())
            }
            .font(.subheadline.weight(.medium))
            .foregroundStyle(StudioInk.speech)

            Spacer(minLength: 4)

            VStack(spacing: 1) {
                Text("Legacy Core ML baseline")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(StudioInk.primary)
                Text("Whisper-Base · T15 validation")
                    .font(.caption2)
                    .foregroundStyle(StudioInk.tertiary)
            }

            Spacer(minLength: 4)

            HStack(spacing: 4) {
                if !demo.history.isEmpty || demo.current != nil {
                    Button { demo.clear() } label: {
                        Image(systemName: "trash")
                            .font(.system(size: 15, weight: .regular))
                            .foregroundStyle(StudioInk.subtle)
                            .frame(width: 44, height: 44)
                            .contentShape(Rectangle())
                    }
                    .accessibilityLabel("Clear transcript")
                }
                Button {
                    demo.stop()
                    showBenchmark = true
                } label: {
                    Image(systemName: "gauge.with.dots.needle.67percent")
                        .font(.system(size: 16, weight: .regular))
                        .foregroundStyle(StudioInk.subtle)
                        .frame(width: 44, height: 44)
                        .contentShape(Rectangle())
                }
                .accessibilityLabel("Benchmark")
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 6)
    }

    private var trialPicker: some View {
        HStack(spacing: 8) {
            ScrollView(.horizontal) {
                HStack(spacing: 6) {
                    ForEach(demo.trials, id: \.trialId) { trial in
                        let selected = trial.trialId == demo.selected
                        Button { demo.play(trial.trialId, compute: compute) } label: {
                            Text(verbatim: "Trial \(trial.trialId)")
                                .font(.caption.weight(selected ? .semibold : .regular)).monospacedDigit()
                                .foregroundStyle(selected ? StudioInk.primary : StudioInk.subtle)
                                .padding(.horizontal, 12).padding(.vertical, 7)
                                .background(selected ? Color.white.opacity(0.14) : StudioInk.panel, in: Capsule())
                                .overlay {
                                    Capsule().strokeBorder(selected ? StudioInk.lineStrong : StudioInk.line, lineWidth: 0.5)
                                }
                                .frame(minHeight: 44)
                                .contentShape(Rectangle())
                        }
                        .accessibilityAddTraits(selected ? .isSelected : [])
                    }
                }
                .padding(.leading, 16)
            }
            .scrollIndicators(.hidden)

            Menu {
                Picker("Encoder", selection: $demo.encoderMode) {
                    Text("Prefix replay").tag(EncoderMode.prefixReencode)
                    Text("Incremental").tag(EncoderMode.incrementalO1)
                }
                Toggle("Auto-reset after stable speech", isOn: $demo.autoReset)
                Picker("Decoder", selection: Binding(
                    get: { demo.policy },
                    set: { policy in
                        demo.policy = policy
                        demo.play(demo.selected, compute: compute)
                    }
                )) {
                    ForEach(Policy.allCases) { Text($0.shortTitle).tag($0) }
                }
            } label: {
                HStack(spacing: 4) {
                    Text(demo.policy.shortTitle)
                    Image(systemName: "chevron.up.chevron.down").font(.system(size: 9, weight: .semibold))
                }
                .font(.caption.weight(.medium))
                .foregroundStyle(StudioInk.primary)
                .padding(.horizontal, 10).padding(.vertical, 7)
                .background(StudioInk.panel, in: Capsule())
                .overlay { Capsule().strokeBorder(StudioInk.line, lineWidth: 0.5) }
                .frame(minWidth: 44, minHeight: 44)
                .contentShape(Rectangle())
            }
            .accessibilityLabel("Decoder, " + demo.policy.shortTitle)
            .padding(.trailing, 16)
        }
        .buttonStyle(.plain)
        .padding(.vertical, 4)
    }

    private var conversation: some View {
        GeometryReader { geometry in
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .trailing, spacing: 14) {
                        if demo.history.isEmpty && demo.current == nil && demo.phase == .ready {
                            Text("Select a trial above to begin replay.")
                                .font(.subheadline)
                                .foregroundStyle(StudioInk.subtle)
                                .frame(maxWidth: .infinity)
                        }
                        ForEach(demo.history) { message in
                            bubble(message, live: false, width: geometry.size.width)
                        }
                        if let current = demo.current {
                            bubble(current, live: true, width: geometry.size.width)
                                .transition(.opacity.combined(with: .move(edge: .bottom)))
                        }
                        Color.clear.frame(height: 2).id("bottom")
                    }
                    .animation(reduceMotion ? nil : .easeOut(duration: 0.16), value: demo.current?.id)
                    .padding(.horizontal, 16)
                    .padding(.vertical, 12)
                    .frame(maxWidth: .infinity, minHeight: geometry.size.height, alignment: .bottomTrailing)
                }
                .defaultScrollAnchor(.bottom)
                .scrollIndicators(.hidden)
                .onChange(of: demo.current?.text) { _, _ in
                    withAnimation(reduceMotion ? nil : .easeOut(duration: 0.16)) {
                        proxy.scrollTo("bottom", anchor: .bottom)
                    }
                }
                .onChange(of: demo.history.count) { _, _ in proxy.scrollTo("bottom", anchor: .bottom) }
            }
        }
    }

    private func transcript(_ message: DemoMessage) -> Text {
        var result = AttributedString()
        var prefix = ""
        for (i, ch) in message.text.enumerated() {
            prefix.append(ch)
            let word = normalizedWords(prefix).count - 1
            let low = ch.isLetter && message.confidence.indices.contains(word) && message.confidence[word] < 0.75
            let committed = i < message.committed.count
            let color: Color = low ? StudioInk.listening : committed ? .white : StudioInk.draftTail
            var character = AttributedString(String(ch))
            character.foregroundColor = color
            result.append(character)
        }
        return Text(result)
    }

    private func bubble(_ message: DemoMessage, live: Bool, width: CGFloat) -> some View {
        let shape = UnevenRoundedRectangle(
            topLeadingRadius: 18,
            bottomLeadingRadius: 18,
            bottomTrailingRadius: 5,
            topTrailingRadius: 18,
            style: .continuous
        )
        let fill: Color = live ? Color(red: 0.068, green: 0.098, blue: 0.145) : StudioInk.panel
        let stroke: Color = live ? StudioInk.speech.opacity(0.45) : StudioInk.line
        var caption = AttributedString(message.caption)
        var measurement = AttributedString(message.measurement)
        measurement.foregroundColor = StudioInk.primary.opacity(0.85)
        caption.append(measurement)
        caption.append(AttributedString(message.detail))

        return VStack(alignment: .trailing, spacing: 5) {
            transcript(message)
                .font(.system(size: 19, weight: .regular))
                .lineSpacing(3)
                .padding(.horizontal, 14).padding(.vertical, 10)
                .background(fill, in: shape)
                .overlay { shape.strokeBorder(stroke, lineWidth: live ? 0.75 : 0.5) }
                .frame(maxWidth: width * 0.82, alignment: .trailing)

            Text(caption)
                .font(.caption2).monospacedDigit().foregroundStyle(StudioInk.tertiary)
                .multilineTextAlignment(.trailing)
                .padding(.trailing, 4)
        }
        .accessibilityElement(children: .combine)
        .animation(reduceMotion ? nil : .easeOut(duration: 0.16), value: message.text)
    }

    private var dock: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 60, paused: demo.phase != .listening)) { context in
            let duration = Double(demo.clock?.durationMs ?? 0) / 1_000
            let elapsed = demo.phase == .listening
                ? min(duration, max(0, context.date.timeIntervalSince(demo.clock?.start ?? context.date)))
                : demo.frozenSeconds
            let progress = duration > 0 ? elapsed / duration : (demo.phase == .ready ? 1.0 : 0.0)
            let pulse = demo.phase == .listening && !reduceMotion ? 0.65 + 0.35 * cos(elapsed * 3.5) : 1
            VStack(spacing: 6) {
                HStack(spacing: 8) {
                    Circle()
                        .fill(demo.isPlaying ? StudioInk.speech : StudioInk.tertiary)
                        .frame(width: 6, height: 6)
                        .opacity(pulse)
                    Text(demo.phase.label)
                        .font(.footnote.weight(.medium))
                        .foregroundStyle(StudioInk.primary)
                    Spacer()
                    Text(verbatim: String(format: "%.1f s", elapsed))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(StudioInk.subtle)
                    Button {
                        if demo.isPlaying { demo.stop() } else { demo.play(demo.selected, compute: compute) }
                    } label: {
                        Image(systemName: demo.isPlaying ? "stop.fill" : "play.fill")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(StudioInk.primary)
                            .frame(width: 32, height: 32)
                            .background(StudioInk.panel, in: Circle())
                            .overlay { Circle().strokeBorder(StudioInk.line, lineWidth: 0.5) }
                            .frame(width: 44, height: 44)
                            .contentShape(Rectangle())
                    }
                    .accessibilityLabel(demo.isPlaying ? "Stop playback" : "Play selected trial")
                }
                NeuralRasterView(bands: demo.bands, progress: progress, showCursor: demo.phase == .listening)
                    .frame(height: verticalSize == .compact ? 72 : 168)
            }
        }
        .padding(.horizontal, 16)
        .padding(.top, 4)
        .padding(.bottom, 8)
    }
}
