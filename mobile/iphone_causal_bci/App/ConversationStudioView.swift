import SwiftUI
import UniformTypeIdentifiers

struct ConversationStudioView: View {
    @State private var library: DemoClipLibrary?
    @State private var failure: String?
    @State private var showLegacy = false

    var body: some View {
        Group {
            if let library {
                StudioSession(timeline: ConversationTimelineModel(library: library))
            } else if let failure {
                ContentUnavailableView {
                    Label("Recordings unavailable", systemImage: "waveform.slash")
                } description: {
                    Text(failure)
                } actions: {
                    Button("Open single-trial demo") { showLegacy = true }
                }
            } else {
                ProgressView("Opening T15 validation clips…")
            }
        }
        .task {
            guard library == nil, let url = Bundle.main.resourceURL else { return }
            do {
                library = try await Task.detached(priority: .userInitiated) {
                    try DemoClipLibrary(resources: url)
                }.value
            } catch {
                failure = error.localizedDescription
            }
        }
        .sheet(isPresented: $showLegacy) { DemoView() }
    }
}

private struct StudioSession: View {
    @State var timeline: ConversationTimelineModel
    @StateObject private var playback: StudioPlayback
    @State private var hidden = true
    @State private var showInfo = false
    @State private var showLegacy = false
    @State private var picking = false
    @State private var pendingPlay = false
    @State private var pendingStep = false
    @Environment(\.scenePhase) private var scene
    @Environment(\.dynamicTypeSize) private var typeSize

    init(timeline: ConversationTimelineModel) {
        _timeline = State(initialValue: timeline)
        _playback = StateObject(wrappedValue: StudioPlayback(index: timeline.library.valIndexSha256))
    }

    private var editing: Bool { playback.phase == .editing }
    private var playing: Bool { playback.phase == .playing }

    private var executionHost: String {
        #if targetEnvironment(simulator)
        "Simulator"
        #else
        "On device"
        #endif
    }

    var body: some View {
        VStack(spacing: 14) {
            GeometryReader { geo in
                let minimum: CGFloat = typeSize.isAccessibilitySize ? 1100 : typeSize >= .xxLarge ? 760 : 514
                let compact = geo.size.height < 625 && typeSize < .xxLarge
                ScrollView {
                    VStack(spacing: compact ? 8 : 14) {
                        header
                        if editing {
                            ConversationComposerView(timeline: $timeline, hideTargets: hidden, compact: compact)
                        } else {
                            CausalProofOverlay(playback: playback, blocks: timeline.blocks, total: timeline.bins, hidden: hidden)
                        }
                    }
                    .frame(height: max(geo.size.height, minimum), alignment: .top)
                }
                .scrollBounceBehavior(.basedOnSize)
                .scrollIndicators(.hidden)
            }
            transport.dynamicTypeSize(...DynamicTypeSize.xxxLarge)
        }
        .padding(.horizontal, 17).padding(.top, 4).padding(.bottom, 6)
        .foregroundStyle(.white)
        .buttonStyle(.plain)
        .background(StudioInk.canvas.ignoresSafeArea())
        .onChange(of: scene) { _, phase in if phase != .active { playback.pause() } }
        .onDisappear { Task { await playback.close() } }
        .sheet(isPresented: $showLegacy) { DemoView().presentationDragIndicator(.visible) }
        .sheet(isPresented: $showInfo) {
            StudioGuide(playback: playback, library: timeline.library).presentationDragIndicator(.visible)
        }
        .fileImporter(isPresented: $picking, allowedContentTypes: [.folder]) { result in
            if case .success(let url) = result {
                playback.configuration.directory = url
                if pendingPlay { playback.start(timeline, step: pendingStep) }
            } else if case .failure(let error) = result {
                playback.error = error.localizedDescription
            }
            pendingPlay = false
        }
        .alert("Playback unavailable", isPresented: Binding(
            get: { playback.error != nil }, set: { if !$0 { playback.error = nil } }
        )) {
            Button("Choose model folder") { chooseModel() }
            Button("OK", role: .cancel) { playback.error = nil }
        } message: { Text(playback.error ?? "") }
    }

    private var header: some View {
        HStack(spacing: 8) {
            if !editing {
                Button { playback.reset() } label: {
                    Image(systemName: "chevron.backward").font(.headline)
                        .frame(width: 30, height: 44).contentShape(Rectangle())
                }.accessibilityLabel("Back to composer")
            }
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 5) {
                    Image(systemName: "waveform")
                    Text("SIRLOIN").tracking(1.6)
                    Text("·  T15").foregroundStyle(StudioInk.subtle)
                }
                .font(.system(size: 11, weight: .bold, design: .monospaced))
                .foregroundStyle(StudioInk.speech)
                Text(editing ? "Conversation studio" : "Live replay")
                    .font(.system(size: editing ? 26 : 24, weight: .bold, design: .rounded))
                    .lineLimit(1).minimumScaleFactor(0.75)
            }
            Spacer(minLength: 0)
            Button { hidden.toggle() } label: {
                Image(systemName: hidden ? "eye.slash" : "eye")
                    .foregroundStyle(hidden ? .white : StudioInk.speech)
                    .frame(width: 40, height: 44).contentShape(Rectangle())
            }
            .accessibilityLabel(hidden ? "Reveal attempted cues" : "Hide attempted cues")
            Menu {
                Button("How to read the demo", systemImage: "info.circle") {
                    playback.pause()
                    showInfo = true
                }
                if editing {
                    Section("Decoder") {
                        Button("Choose trained V2d folder", systemImage: "folder") { chooseModel() }
                        Toggle("Fixed 0.35 wake threshold", isOn: $playback.configuration.useFixedGate)
                        Toggle("Long pause hold (3.84 s)", isOn: $playback.configuration.extendedHold)
                    }
                    Button("Single trials & benchmarks", systemImage: "gauge.with.dots.needle.67percent") {
                        Task {
                            await playback.close()
                            showLegacy = true
                        }
                    }
                }
            } label: {
                Image(systemName: "ellipsis").font(.headline)
                    .frame(width: 36, height: 36)
                    .background(StudioInk.panel, in: Circle()).frame(height: 44)
            }.accessibilityLabel("Studio settings and benchmarks")
        }
        .font(.system(size: 18, weight: .medium))
    }

    private var transport: some View {
        VStack(spacing: 8) {
            HStack(spacing: 12) {
                Button {
                    playback.speed = playback.speed == 1 ? 1.5 : 1
                } label: {
                    Text(playback.speed == 1 ? "1×" : "1.5×")
                        .font(.subheadline.bold().monospacedDigit())
                        .lineLimit(1).minimumScaleFactor(0.6)
                        .frame(width: 48, height: 48)
                        .background(StudioInk.panel, in: Circle())
                }
                .accessibilityLabel("Speed \(playback.speed == 1 ? "1" : "1.5") times")
                Button {
                    if playing { playback.pause() } else { play(step: false) }
                } label: {
                    HStack(spacing: 9) {
                        if playback.phase == .loading {
                            ProgressView().tint(StudioInk.canvas)
                        } else {
                            Image(systemName: playing ? "pause.fill" : playback.phase == .finished ? "arrow.counterclockwise" : "play.fill")
                        }
                        Text(typeSize.isAccessibilitySize && actionTitle == "Play conversation" ? "Play" : actionTitle)
                            .font(.headline).lineLimit(1).minimumScaleFactor(0.65)
                    }
                    .frame(maxWidth: .infinity, minHeight: 52)
                    .foregroundStyle(StudioInk.canvas)
                    .background(StudioInk.speech, in: Capsule())
                }
                .disabled(timeline.blocks.isEmpty || playback.phase == .loading)
                .opacity(timeline.blocks.isEmpty ? 0.4 : 1)
                .accessibilityLabel(actionTitle)
                .accessibilityIdentifier("studio.play")
                Button { play(step: true) } label: {
                    Image(systemName: "forward.frame.fill")
                        .font(.headline)
                        .frame(width: 48, height: 48)
                        .background(StudioInk.panel, in: Circle())
                }
                .disabled(playing || playback.phase == .loading || timeline.blocks.isEmpty)
                .opacity(playing || playback.phase == .loading || timeline.blocks.isEmpty ? 0.45 : 1)
                .accessibilityLabel("Step one neural chunk")
            }
            Text(editing ? "Simulated conversation  ·  T15 validation" :
                    (playback.modelName.isEmpty ? "Preparing Core ML…" : "\(playback.modelName)  ·  \(executionHost)  ·  320 ms chunks"))
                .font(.caption2).foregroundStyle(StudioInk.subtle).lineLimit(1).minimumScaleFactor(0.75)
        }
    }

    private var actionTitle: String {
        switch playback.phase {
        case .editing: playback.configuration.directory == nil ? "Choose model" : "Play conversation"
        case .loading: "Loading decoder"
        case .playing: "Pause"
        case .paused: "Resume"
        case .finished: "Play again"
        }
    }

    private func chooseModel(play: Bool = false, step: Bool = false) {
        pendingPlay = play
        pendingStep = step
        picking = true
    }

    private func play(step: Bool) {
        if playback.configuration.directory == nil {
            chooseModel(play: true, step: step)
        } else {
            playback.start(timeline, step: step)
        }
    }
}

private struct StudioGuide: View {
    @ObservedObject var playback: StudioPlayback
    let library: DemoClipLibrary
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                Section("Build a simulated conversation") {
                    Text("Pick a preset or tap a clip to append it. Drag a clip to the top or bottom edge of a row to insert it. Drop a pause in the center of an attempted sentence to split it, or choose a word in that row’s menu.")
                    Text("The eye reveals attempted cues. During replay only words whose annotated ends have passed can be revealed. Pause and step to inspect one arrival at a time.")
                }
                Section("What is recorded") {
                    Text("The four bands show standardized threshold crossings on 256 electrodes. Attempted sentences use the released T15 validation inputs. The causality guarantee starts at those prepared inputs.")
                    if library.hasPartner {
                        Text("Partner bubbles show actual heard cues from April 7, 2024, block 15. Isolated attempts are from block 19. Both use earlier attempted block 12 for scaling. Partner text is never sent to the decoder.")
                    } else {
                        Text("This build has historical spikes only. Run scripts/export_demo_conversation_pack.py --val-only with the two April 7 MAT files, then rebuild to add partner trials.")
                    }
                    Text("Pauses use guarded pre-onset recordings from the same day or April 7 inter-trial rest. Longer pauses may join donors. Short donor loops are marked. Presets illustrate selected examples. They do not estimate overall accuracy.")
                }
                Section("Live decoding") {
                    Text("The app sends up to 16 observed frames per update. Only a CTC wake opens a turn. The meter uses the second-highest nonblank probability in the last 32 frames. The encoder keeps up to 144 idle frames and the wake day’s calibration while speaking.")
                    Text(playback.configuration.useFixedGate ? "The fixed gate opens at 0.35." :
                        "Small Conv-FT uses its training-calibrated threshold of 0.000695. Other exports use 0.35.")
                    Text(playback.configuration.extendedHold ?
                        "Long hold requires 12 stable EOS or 12 quiet WAIT/EOS updates (3.84 s). The editable trailing pauses give the model time to release." :
                        "Standard hold requires 5 stable EOS or 8 quiet WAIT/EOS updates. No clip ending forces a release.")
                    Text("The live path uses greedy decoding and confidence-gated agreement across three hypotheses. No second pass or external language model runs.")
                }
                Section("Reading the numbers") {
                    Text("Chunk measures inference time. A listening leak is a partner block with a new displayed word. False words count new words displayed during pauses. Both include revisions and delayed words from the previous clip, attributed to the last frame of the update.")
                    Text("Live WER compares displayed words with elapsed speech references. Final WER uses only released words. A pending draft can count as missed speech. A dash means there has been no exposure yet.")
                }
                Section("Model folder") {
                    Text(playback.configuration.directory?.lastPathComponent ?? "No trained model selected")
                    Text("Choose a trained T15 V2d export in settings, or place it in Documents/CausalV2d. The app checks the validation index and rejects architecture stubs.")
                }
            }
            .navigationTitle("Studio guide").navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Done") { dismiss() } }
        }
        .tint(StudioInk.speech)
    }
}
