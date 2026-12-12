import SwiftUI

private let messageBlue = Color(red: 10/255, green: 132/255, blue: 1)
private let secondaryGray = Color(red: 142/255, green: 142/255, blue: 147/255)
private let pillBackground = Color(white: 0.11)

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
    @Environment(\.displayScale) private var scale
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.verticalSizeClass) private var verticalSize

    var body: some View {
        VStack(spacing: 0) {
            header
            Color(red: 28/255, green: 28/255, blue: 30/255).frame(height: 1 / scale)
            trialPicker
            conversation
            Color(red: 44/255, green: 44/255, blue: 46/255).frame(height: 1 / scale)
            dock
        }
        .background(Color.black.ignoresSafeArea())
        .foregroundStyle(.white)
        .task(id: demo.selected) { await demo.loadPreview() }
        .onDisappear { Task { await demo.prepareBenchmark() } }
        .sheet(isPresented: $showBenchmark) {
            VStack {
                Picker("Benchmark encoder", selection: $benchmarkEncoder) {
                    Text("Prefix replay").tag(EncoderMode.prefixReencode)
                    Text("Incremental").tag(EncoderMode.incrementalO1)
                }.pickerStyle(.segmented).padding(.horizontal).disabled(benchmark.run != nil)
                BenchmarkSheet(session: benchmark, compute: $compute, trialCount: demo.trials.count,
                               prepare: demo.prepareBenchmark)
            }.preferredColorScheme(.dark)
        }
        .alert("Playback unavailable", isPresented: Binding(
            get: { demo.error != nil }, set: { if !$0 { demo.error = nil } }
        )) { Button("OK") { demo.error = nil } } message: { Text(demo.error ?? "") }
    }

    private var header: some View {
        ZStack {
            VStack(spacing: 2) {
                Text("Causal BCI").font(.headline.bold())
                Text("On device · Live").font(.caption).foregroundStyle(secondaryGray)
            }
            HStack {
                if !demo.history.isEmpty || demo.current != nil {
                    Button { demo.clear() } label: {
                        Image(systemName: "trash").frame(width: 44, height: 44)
                    }
                    .accessibilityLabel("Clear transcript")
                }
                Spacer()
                Button {
                    demo.stop()
                    showBenchmark = true
                } label: {
                    Image(systemName: "gauge.with.dots.needle.67percent")
                        .frame(width: 44, height: 44)
                }
                .accessibilityLabel("Benchmark")
            }
            .font(.system(size: 18, weight: .medium))
            .foregroundStyle(secondaryGray)
        }
        .padding(.horizontal, 8)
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
                                .font(.caption.weight(.semibold)).monospacedDigit()
                                .foregroundStyle(selected ? .white : secondaryGray)
                                .padding(.horizontal, 12).padding(.vertical, 7)
                                .background(selected ? messageBlue.opacity(0.23) : pillBackground, in: Capsule())
                                .overlay { if selected { Capsule().strokeBorder(messageBlue.opacity(0.65)) } }
                                .frame(minHeight: 44)
                        }
                        .accessibilityAddTraits(selected ? .isSelected : [])
                    }
                }.padding(.leading, 16)
            }.scrollIndicators(.hidden)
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
                HStack(spacing: 5) {
                    Text(demo.policy.shortTitle)
                    Image(systemName: "chevron.down").font(.system(size: 9, weight: .bold))
                }
                .font(.caption.weight(.semibold))
                .padding(.horizontal, 10).padding(.vertical, 7)
                .background(pillBackground, in: Capsule()).frame(minHeight: 44)
            }
            .accessibilityLabel("Decoder, " + demo.policy.shortTitle)
            .padding(.trailing, 16)
        }
        .buttonStyle(.plain)
        .padding(.vertical, 2)
    }

    private var conversation: some View {
        GeometryReader { geometry in
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .trailing, spacing: 12) {
                        if demo.history.isEmpty && demo.current == nil && demo.phase == .ready {
                            Text("Tap a trial to start.")
                                .font(.subheadline).foregroundStyle(secondaryGray)
                                .frame(maxWidth: .infinity)
                        }
                        ForEach(demo.history) { message in
                            bubble(message, width: geometry.size.width)
                        }
                        if let current = demo.current {
                            bubble(current, width: geometry.size.width)
                                .transition(.opacity.combined(with: .move(edge: .bottom)))
                        }
                        Color.clear.frame(height: 1).id("bottom")
                    }
                    .animation(reduceMotion ? nil : .easeOut(duration: 0.16), value: demo.current?.id)
                    .padding(.horizontal, 16).padding(.top, 12)
                    .frame(maxWidth: .infinity, minHeight: geometry.size.height, alignment: .bottomTrailing)
                }
                .defaultScrollAnchor(.bottom)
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
        var result = Text("")
        var prefix = ""
        for (i, ch) in message.text.enumerated() {
            prefix.append(ch)
            let word = normalizedWords(prefix).count - 1
            let low = ch.isLetter && message.confidence.indices.contains(word) && message.confidence[word] < 0.75
            let color = low ? Color(red: 1, green: 0.83, blue: 0.52) : .white
            result = result + Text(verbatim: String(ch)).foregroundColor(color.opacity(i < message.committed.count ? 1 : 0.75))
        }
        return result
    }

    private func bubble(_ message: DemoMessage, width: CGFloat) -> some View {
        VStack(alignment: .trailing, spacing: 4) {
            transcript(message)
                .font(.system(size: 17))
                .padding(.horizontal, 12).padding(.vertical, 10)
                .background { BubbleShape().fill(messageBlue) }
                .padding(.trailing, 6)
                .frame(maxWidth: width * 0.78, alignment: .trailing)
            (Text(verbatim: message.caption)
                + Text(verbatim: message.measurement).bold().foregroundColor(.white)
                + Text(verbatim: message.detail))
                .font(.system(size: 12)).monospacedDigit().foregroundStyle(secondaryGray)
                .multilineTextAlignment(.trailing).padding(.trailing, 7)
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
            let pulse = demo.phase == .listening && !reduceMotion ? 0.75 + 0.25 * cos(elapsed * 3.5) : 1
            VStack(spacing: 0) {
                HStack(spacing: 7) {
                    Circle().fill(messageBlue)
                        .frame(width: 7, height: 7)
                        .shadow(color: messageBlue.opacity(demo.isPlaying ? 0.75 : 0), radius: 4)
                        .opacity(pulse)
                    Text(demo.phase.label).font(.footnote.weight(.medium))
                    Spacer()
                    Text(verbatim: String(format: "%.1f s", elapsed))
                        .font(.footnote.monospacedDigit()).foregroundStyle(secondaryGray)
                    Button {
                        if demo.isPlaying { demo.stop() } else { demo.play(demo.selected, compute: compute) }
                    } label: {
                        Image(systemName: demo.isPlaying ? "stop.fill" : "play.fill")
                            .font(.system(size: 11, weight: .semibold))
                            .frame(width: 28, height: 28).background(pillBackground, in: Circle())
                            .frame(width: 44, height: 44)
                    }
                    .accessibilityLabel(demo.isPlaying ? "Stop playback" : "Play selected trial")
                }
                NeuralRasterView(bands: demo.bands, progress: progress, showCursor: demo.phase == .listening)
                    .frame(height: verticalSize == .compact ? 76 : 204)
            }
        }
        .padding(.horizontal, 16).padding(.bottom, 5)
    }
}

/// The tip extends into the message's trailing inset, leaving its text fully padded.
private struct BubbleShape: Shape {
    func path(in rect: CGRect) -> Path {
        let x = rect.maxX, y = rect.maxY
        let r = min(18, min(rect.width, rect.height) / 2)
        var path = Path()
        path.move(to: CGPoint(x: rect.minX + r, y: rect.minY))
        path.addLine(to: CGPoint(x: x - r, y: rect.minY))
        path.addArc(tangent1End: CGPoint(x: x, y: rect.minY),
                    tangent2End: CGPoint(x: x, y: rect.minY + r), radius: r)
        path.addLine(to: CGPoint(x: x, y: y - 13))
        path.addCurve(to: CGPoint(x: x + 6, y: y),
                      control1: CGPoint(x: x, y: y - 6), control2: CGPoint(x: x + 2, y: y - 2))
        path.addQuadCurve(to: CGPoint(x: x - 7, y: y - 3), control: CGPoint(x: x - 2, y: y + 1))
        path.addQuadCurve(to: CGPoint(x: x - r, y: y), control: CGPoint(x: x - 12, y: y))
        path.addLine(to: CGPoint(x: rect.minX + r, y: y))
        path.addArc(tangent1End: CGPoint(x: rect.minX, y: y),
                    tangent2End: CGPoint(x: rect.minX, y: y - r), radius: r)
        path.addLine(to: CGPoint(x: rect.minX, y: rect.minY + r))
        path.addArc(tangent1End: CGPoint(x: rect.minX, y: rect.minY),
                    tangent2End: CGPoint(x: rect.minX + r, y: rect.minY), radius: r)
        path.closeSubpath()
        return path
    }
}
