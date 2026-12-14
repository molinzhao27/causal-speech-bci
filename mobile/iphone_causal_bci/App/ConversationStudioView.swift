import SwiftUI
import UIKit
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
                    Button("Legacy Core ML baseline (Whisper-Base)") { showLegacy = true }
                }
            } else {
                ProgressView("Opening T15 validation clips…")
                    .tint(StudioInk.subtle)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(StudioInk.canvas.ignoresSafeArea())
        .onAppear { UIApplication.shared.isIdleTimerDisabled = true }
        .onDisappear { UIApplication.shared.isIdleTimerDisabled = false }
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
    @State private var showResults = false
    @State private var showLegacy = false
    @State private var showV2dBench = false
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
    private var warmupDirectory: URL? {
        scene == .active && !showLegacy && !showV2dBench ? playback.configuration.directory : nil
    }

    private var executionHost: String {
        #if targetEnvironment(simulator)
        "Simulator"
        #else
        "On device"
        #endif
    }

    var body: some View {
        VStack(spacing: 0) {
            header
                .padding(.horizontal, 16)
                .padding(.top, 4)
                .padding(.bottom, 8)

            GeometryReader { geo in
                let compact = geo.size.height < 560 && typeSize < .xxLarge
                if typeSize.isAccessibilitySize {
                    ScrollView {
                        stage(compact: compact)
                            .frame(minHeight: max(geo.size.height, 960), alignment: .top)
                            .padding(.horizontal, 16)
                            .padding(.top, 6)
                    }
                    .scrollIndicators(.hidden)
                } else {
                    stage(compact: compact)
                        .padding(.horizontal, 16)
                        .padding(.top, 4)
                        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                }
            }

            transport
                .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
        }
        .foregroundStyle(StudioInk.primary)
        .buttonStyle(.plain)
        .background(StudioInk.canvas.ignoresSafeArea())
        .task(id: warmupDirectory) {
            if warmupDirectory != nil { await playback.prewarm() }
        }
        .onChange(of: scene) { _, phase in if phase != .active { playback.pause() } }
        .onDisappear { Task { await playback.close() } }
        .sheet(isPresented: $showLegacy) { DemoView().presentationDragIndicator(.visible) }
        .sheet(isPresented: $showV2dBench) {
            NavigationStack {
                V2dBenchmarkView()
                    .toolbar {
                        ToolbarItem(placement: .confirmationAction) {
                            Button("Done") { showV2dBench = false }
                        }
                    }
            }
            .tint(StudioInk.speech)
            .presentationDragIndicator(.visible)
        }
        .sheet(isPresented: $showResults) {
            ReplayResults(playback: playback).presentationDragIndicator(.visible)
        }
        .sheet(isPresented: $showInfo) {
            StudioGuide(playback: playback, library: timeline.library).presentationDragIndicator(.visible)
        }
        .fileImporter(isPresented: $picking, allowedContentTypes: [.folder]) { result in
            if case .success(let url) = result {
                if playback.selectModel(url) && pendingPlay { playback.start(timeline, step: pendingStep) }
            } else if case .failure(let error) = result {
                playback.report(error, model: true)
            }
            pendingPlay = false
        }
        .alert("Playback unavailable", isPresented: Binding(
            get: { playback.error != nil }, set: { if !$0 { playback.error = nil } }
        )) {
            if playback.modelError { Button("Choose model folder") { chooseModel() } }
            Button("OK", role: .cancel) { playback.error = nil }
        } message: { Text(playback.error ?? "") }
    }

    @ViewBuilder
    private func stage(compact: Bool) -> some View {
        if editing {
            ConversationComposerView(timeline: $timeline, hideTargets: hidden, compact: compact)
        } else {
            CausalProofOverlay(
                playback: playback,
                blocks: timeline.blocks,
                total: timeline.bins,
                hidden: hidden,
                showResults: $showResults
            )
        }
    }

    private var header: some View {
        HStack(spacing: 4) {
            if editing {
                VStack(alignment: .leading, spacing: 2) {
                    HStack(alignment: .firstTextBaseline, spacing: 7) {
                        Text("Speech BCI")
                            .font(.title3.weight(.semibold))
                            .foregroundStyle(StudioInk.primary)
                        Text(playback.configuration.model == nil ? "T15 validation" : "T15 validation · \(playback.lookahead) lookahead")
                            .font(.caption)
                            .foregroundStyle(StudioInk.subtle)
                    }
                    Text(playback.modelName)
                        .font(.caption)
                        .foregroundStyle(StudioInk.subtle)
                }
                .lineLimit(1)
                .minimumScaleFactor(0.75)
            } else {
                Button { playback.reset() } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "chevron.backward")
                            .font(.system(size: 15, weight: .semibold))
                        Text("Studio")
                            .font(.subheadline.weight(.medium))
                    }
                    .foregroundStyle(StudioInk.speech)
                    .frame(minHeight: 44)
                    .contentShape(Rectangle())
                }
                .accessibilityLabel("Back to composer")

                Spacer(minLength: 4)

                Text("T15 validation")
                    .font(.footnote.weight(.medium))
                    .foregroundStyle(StudioInk.primary)
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
            }

            Spacer(minLength: 4)

            Button { hidden.toggle() } label: {
                Image(systemName: hidden ? "eye.slash" : "eye")
                    .font(.system(size: 16, weight: .regular))
                    .foregroundStyle(hidden ? StudioInk.subtle : StudioInk.speech)
                    .frame(width: 44, height: 44)
                    .contentShape(Rectangle())
            }
            .accessibilityLabel(hidden ? "Reveal attempted cues" : "Hide attempted cues")

            if !editing {
                Button { showResults = true } label: {
                    Image(systemName: "chart.bar")
                        .font(.system(size: 15, weight: .regular))
                        .foregroundStyle(StudioInk.subtle)
                        .frame(width: 44, height: 44)
                        .contentShape(Rectangle())
                }
                .accessibilityLabel("Replay diagnostics")
            }

            Menu {
                Button("Studio guide", systemImage: "info.circle") {
                    playback.pause()
                    showInfo = true
                }
                if !editing {
                    Button("Replay diagnostics", systemImage: "chart.bar") {
                        showResults = true
                    }
                }
                if editing {
                    Menu {
                        Button("Choose model folder", systemImage: "folder") { chooseModel() }
                        if let embedded = playback.embedded, playback.configuration.model != embedded {
                            Button("Use embedded model", systemImage: "iphone") {
                                playback.selectModel(embedded.directory)
                            }
                        }
                        if playback.configuration.model?.usesMetal == true {
                            Picker("Search", selection: $playback.configuration.beam) {
                                Text("Greedy").tag(1)
                                Text("Beam-3").tag(3)
                            }
                        }
                        if let value = playback.configuration.model?.calibratedLabel {
                            Toggle("Calibrated gate · \(value)", isOn: Binding(
                                get: { !playback.configuration.useFixedGate },
                                set: { playback.configuration.useFixedGate = !$0 }
                            ))
                        } else {
                            Label("Fixed 0.35 · No audited calibration", systemImage: "lock")
                                .foregroundStyle(.secondary)
                        }
                        Toggle("Long pause hold (3.84 s)", isOn: $playback.configuration.extendedHold)
                    } label: {
                        Label("Decoder", systemImage: "slider.horizontal.3")
                        Text(playback.configuration.modeLabel)
                    }
                    Section("Tools") {
                        Button("Causal-v2d validation", systemImage: "gauge.with.dots.needle.67percent") {
                            Task {
                                await playback.close()
                                showV2dBench = true
                            }
                        }
                        Button("Legacy Core ML baseline (Whisper-Base)", systemImage: "waveform") {
                            Task {
                                await playback.close()
                                showLegacy = true
                            }
                        }
                    }
                }
            } label: {
                Image(systemName: "ellipsis")
                    .font(.system(size: 15, weight: .medium))
                    .foregroundStyle(StudioInk.subtle)
                    .frame(width: 34, height: 34)
                    .background(StudioInk.panel, in: Circle())
                    .overlay { Circle().strokeBorder(StudioInk.line, lineWidth: 0.5) }
                    .frame(width: 44, height: 44)
                    .contentShape(Rectangle())
            }
            .accessibilityLabel("Studio settings and benchmarks")
        }
    }

    private var transport: some View {
        VStack(spacing: 8) {
            Rectangle().fill(StudioInk.line).frame(height: 0.5)

            HStack(spacing: 12) {
                Button {
                    playback.speed = playback.speed == 1 ? 1.5 : 1
                } label: {
                    Text(playback.speed == 1 ? "1×" : "1.5×")
                        .font(.footnote.weight(.semibold).monospacedDigit())
                        .foregroundStyle(StudioInk.primary)
                        .lineLimit(1).minimumScaleFactor(0.7)
                        .frame(width: 44, height: 44)
                        .background(StudioInk.panel, in: Circle())
                        .overlay { Circle().strokeBorder(StudioInk.line, lineWidth: 0.5) }
                }
                .accessibilityLabel("Speed \(playback.speed == 1 ? "1" : "1.5") times")

                Button {
                    if playing { playback.pause() } else { play(step: false) }
                } label: {
                    HStack(spacing: 8) {
                        if playback.phase == .loading {
                            ProgressView().tint(.white).controlSize(.small)
                        } else {
                            Image(systemName: playing ? "pause.fill" : playback.phase == .finished ? "arrow.counterclockwise" : "play.fill")
                                .font(.system(size: 14, weight: .semibold))
                        }
                        Text(actionTitle)
                            .font(.subheadline.weight(.semibold))
                            .lineLimit(1)
                            .minimumScaleFactor(0.7)
                    }
                    .frame(maxWidth: .infinity, minHeight: 46)
                    .foregroundStyle(.white)
                    .background(playing ? StudioInk.elevated : StudioInk.speech, in: Capsule())
                    .overlay {
                        if playing {
                            Capsule().strokeBorder(StudioInk.lineStrong, lineWidth: 0.5)
                        }
                    }
                }
                .disabled(timeline.blocks.isEmpty || playback.phase == .loading)
                .opacity(timeline.blocks.isEmpty ? 0.35 : 1)
                .accessibilityLabel(actionTitle)
                .accessibilityIdentifier("studio.play")

                Button { play(step: true) } label: {
                    Image(systemName: "forward.frame.fill")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(StudioInk.primary)
                        .frame(width: 44, height: 44)
                        .background(StudioInk.panel, in: Circle())
                        .overlay { Circle().strokeBorder(StudioInk.line, lineWidth: 0.5) }
                }
                .disabled(playing || playback.phase == .loading || timeline.blocks.isEmpty)
                .opacity(playing || playback.phase == .loading || timeline.blocks.isEmpty ? 0.35 : 1)
                .accessibilityLabel("Step one neural chunk")
            }
            .padding(.horizontal, 16)
            .padding(.top, 4)

            if !editing {
                Text(playback.phase == .loading
                     ? playback.warmingLabel
                     : "\(playback.modelName) · \(executionHost) · 320 ms chunks")
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(StudioInk.tertiary)
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
            }
        }
        .padding(.bottom, 6)
        .background(StudioInk.canvas)
    }

    private var actionTitle: String {
        switch playback.phase {
        case .editing: playback.configuration.directory == nil ? "Choose model" : "Play"
        case .loading: "Loading…"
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
                    LabeledContent("Model", value: playback.modelName)
                    LabeledContent("Lookahead", value: playback.lookahead)
                    LabeledContent("Operating mode", value: playback.configuration.modeLabel)
                    Text("The app sends up to 16 observed frames per update. Only a CTC wake opens a turn. The meter uses the second-highest nonblank probability in the last 32 frames. The encoder keeps up to 144 idle frames and the wake day’s calibration while speaking.")
                    if let model = playback.configuration.model, let value = model.calibratedLabel {
                        Text(playback.configuration.useFixedGate
                             ? "The fixed gate opens at 0.35. This checkpoint also has a training-calibrated threshold of \(value)."
                             : "The training-calibrated gate opens at \(value). The meter uses a log scale from 0.000001 to 1.")
                    } else {
                        Text("The gate stays fixed at 0.35 unless a checkpoint with an audited calibration is selected.")
                    }
                    Text(playback.configuration.extendedHold ?
                        "Long hold requires 12 stable EOS or 12 quiet WAIT/EOS updates (3.84 s). The editable trailing pauses give the model time to release." :
                        "Standard hold requires 5 stable EOS or 8 quiet WAIT/EOS updates. No clip ending forces a release.")
                    Text("A word can become stable once another word follows it, three updates agree and confidence reaches 75%. No second pass or external language model runs.")
                }
                Section("Reading the numbers") {
                    Text("A listening leak requires a new turn to wake and display words in the same partner clip. Details count late words from an earlier turn separately. Pause words include all new displays. A retraction does not erase an event. The last frame of each update determines its clip.")
                    Text("Stream WER updates when a turn releases. Details also compare the current draft with speech references whose word ends have passed. The final released score counts undelivered words as missed speech. These numbers describe this demo sample.")
                }
                Section("Model folder") {
                    Text(playback.configuration.model?.source ?? "No trained model selected")
                    Text("The app prefers its embedded model. You can choose a trained T15 folder in settings. The app checks the validation index and rejects architecture stubs.")
                }
            }
            .navigationTitle("Studio Guide").navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Done") { dismiss() } }
        }
        .tint(StudioInk.speech)
    }
}
