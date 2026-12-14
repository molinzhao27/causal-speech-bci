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
    private enum FolderChoice {
        case speech(play: Bool, step: Bool)
        case languageModel(enable: Bool)
    }
    private struct Warmup: Equatable {
        let speech: URL
        let languageModel: Qwen35Pack?
    }

    @State var timeline: ConversationTimelineModel
    @StateObject private var playback: StudioPlayback
    @State private var hidden = true
    private enum Tool { case guide, results, folder, languageModel, benchmark, legacy }
    @State private var showSettings = false
    @State private var nextTool: Tool?
    @State private var showInfo = false
    @State private var showResults = false
    @State private var showLegacy = false
    @State private var showV2dBench = false
    @State private var picking = false
    @State private var folderChoice: FolderChoice = .speech(play: false, step: false)
    @Environment(\.scenePhase) private var scene
    @Environment(\.dynamicTypeSize) private var typeSize

    init(timeline: ConversationTimelineModel) {
        _timeline = State(initialValue: timeline)
        _playback = StateObject(wrappedValue: StudioPlayback(index: timeline.library.valIndexSha256))
    }

    private var editing: Bool { playback.phase == .editing }
    private var playing: Bool { playback.phase == .playing }
    private var settings: Binding<StudioConfiguration> {
        Binding(get: { playback.configuration }, set: { playback.configure($0) })
    }
    private var warmupSettings: Warmup? {
        guard scene == .active, !showLegacy, !showV2dBench,
              let speech = playback.configuration.directory else { return nil }
        return Warmup(speech: speech, languageModel: playback.configuration.activeTurnPack)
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
        .task(id: warmupSettings) {
            if warmupSettings != nil { await playback.prewarm() }
        }
        .onChange(of: scene) { _, phase in if phase != .active { playback.pause() } }
        .onChange(of: showResults) { _, showing in if showing { playback.pause() } }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in
            Task { await playback.releaseIdleModel() }
        }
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
        .sheet(isPresented: $showSettings, onDismiss: openTool) {
            decoderSettings.presentationDragIndicator(.visible)
        }
        .sheet(isPresented: $showResults) {
            ReplayResults(playback: playback).presentationDragIndicator(.visible)
        }
        .sheet(isPresented: $showInfo) {
            StudioGuide(playback: playback, library: timeline.library).presentationDragIndicator(.visible)
        }
        .fileImporter(isPresented: $picking, allowedContentTypes: [.folder]) { result in
            switch (folderChoice, result) {
            case (.languageModel(let enable), .success(let url)):
                playback.selectTurnPack(url, enable: enable)
            case (.speech(let play, let step), .success(let url)):
                if playback.selectModel(url) && play { playback.start(timeline, step: step) }
            case (.speech, .failure(let error)):
                playback.report(error, source: .speechModel)
            case (.languageModel, .failure(let error)):
                playback.report(error, source: .languageModel)
            }
        }
        .alert(playback.errorSource == .languageModel ? "Language model unavailable" : "Playback unavailable",
               isPresented: Binding(
            get: { playback.error != nil }, set: { if !$0 { playback.error = nil } }
        )) {
            if playback.errorSource == .speechModel { Button("Choose model folder") { chooseModel() } }
            if playback.errorSource == .languageModel && editing {
                Button("Choose Qwen3.5 pack") { chooseTurnPack(enable: true) }
            }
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
                replayWithRest: replayWithRest,
                showResults: $showResults
            )
        }
    }

    private var replayWithRest: (() -> Void)? {
        guard playback.phase == .finished, playback.transcript.pending, timeline.trailingRest != nil else { return nil }
        return {
            guard playback.phase == .finished, playback.transcript.pending,
                  timeline.appendRecordedRest() else { return }
            playback.start(timeline)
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

            Button {
                playback.pause()
                showSettings = true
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

    private var decoderSettings: some View {
        NavigationStack {
            List {
                Section {
                    LabeledContent("Model", value: playback.configuration.model?.source ?? "Choose model")
                    if editing {
                        Button("Choose model folder", systemImage: "folder") { selectTool(.folder) }
                        if let embedded = playback.embedded, playback.configuration.model != embedded {
                            Button("Use embedded model", systemImage: "iphone") {
                                playback.selectModel(embedded.directory)
                            }
                        }
                    }
                } header: { Text("Speech BCI") } footer: {
                    Text(playback.modelName)
                }

                Section {
                    if playback.configuration.model?.usesMetal == true {
                        Picker("Search", selection: settings.beam) {
                            Text("Greedy").tag(1)
                            Text("Beam-3").tag(3)
                        }
                        .pickerStyle(.segmented)
                    }
                    if let value = playback.configuration.model?.calibratedLabel {
                        Toggle("Calibrated gate · \(value)", isOn: Binding(
                            get: { !playback.configuration.useFixedGate },
                            set: { settings.useFixedGate.wrappedValue = !$0 }
                        ))
                    }
                    Toggle("Long pause hold", isOn: settings.extendedHold)
                } header: { Text("Decoder") } footer: {
                    VStack(alignment: .leading, spacing: 6) {
                        Text(playback.configuration.modeLabel)
                        Text(playback.configuration.extendedHold ?
                             "12 stable EOS updates (3.84 s) or 24 inactive updates (7.68 s) with the last 12 stable. A single word with only one active update gets twice the quiet time." :
                             "5 stable EOS updates (1.60 s) or 8 stable quiet updates (2.56 s). A hesitation may split a turn.")
                        if !playback.configuration.useFixedGate {
                            Text("A more sensitive gate can wake during rest or delay a quiet release.")
                        }
                        if !editing { Text("Return to Studio to change settings between takes.") }
                    }
                }
                .disabled(!editing)

                #if SIRLOIN_METAL
                if playback.configuration.model?.pureMetal == true {
                    Section {
                        Toggle(isOn: Binding(
                            get: { playback.configuration.useTurnRescore },
                            set: { enabled in
                                if enabled && playback.configuration.turnPack == nil { chooseTurnPack(enable: true) }
                                else { playback.setTurnRescore(enabled) }
                            }
                        )) {
                            VStack(alignment: .leading, spacing: 3) {
                                Text("Turn-End LM Rescore")
                                Text(playback.configuration.turnPack?.subtitle ?? "Add Qwen3.5 pack")
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                        }
                        .accessibilityIdentifier("studio.turnRescore")
                        if playback.availableTurnPacks.count > 1 {
                            Picker("Language model", selection: Binding(
                                get: { playback.configuration.turnPack?.model ?? playback.availableTurnPacks[0].model },
                                set: { chosen in
                                    if let pack = playback.availableTurnPacks.first(where: { $0.model == chosen }) {
                                        playback.selectTurnPack(pack)
                                    }
                                }
                            )) {
                                ForEach(playback.availableTurnPacks, id: \.model) { pack in
                                    Text(pack.model == .small ? "0.8B · Beam-8" : "2B · Beam-16").tag(pack.model)
                                }
                            }
                            .pickerStyle(.segmented)
                            .accessibilityIdentifier("studio.turnModelPicker")
                        }
                        if playback.configuration.turnPack != nil {
                            Button("Choose Qwen3.5 pack", systemImage: "folder") {
                                chooseTurnPack(enable: playback.configuration.useTurnRescore)
                            }
                        }
                    } footer: {
                        Text("Live words use only the speech model. At a release, the language model can revise the turn on this device.")
                    }
                    .disabled(!editing)
                }
                #endif

                Section("Tools") {
                    Button("Studio guide", systemImage: "info.circle") { selectTool(.guide) }
                    if editing {
                        Button("Causal-v2d validation", systemImage: "gauge.with.dots.needle.67percent") {
                            selectTool(.benchmark)
                        }
                        Button("Legacy Core ML baseline (Whisper-Base)", systemImage: "waveform") {
                            selectTool(.legacy)
                        }
                    } else {
                        Button("Replay diagnostics", systemImage: "chart.bar") { selectTool(.results) }
                    }
                }
            }
            .navigationTitle("Studio Settings").navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Done") { showSettings = false } }
        }
        .tint(StudioInk.speech)
    }

    // Dismiss the current presentation before opening another. In
    // particular, a folder picker must not race a closing settings sheet.
    private func selectTool(_ tool: Tool) {
        nextTool = tool
        showSettings = false
    }

    private func openTool() {
        defer { nextTool = nil }
        switch nextTool {
        case .guide: showInfo = true
        case .results: showResults = true
        case .folder: chooseModel()
        case .languageModel: picking = true
        case .benchmark, .legacy:
            let benchmark = nextTool == .benchmark
            Task {
                await playback.close()
                guard editing else { return }
                if benchmark { showV2dBench = true } else { showLegacy = true }
            }
        case nil: break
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

    private func chooseTurnPack(enable: Bool) {
        folderChoice = .languageModel(enable: enable)
        if showSettings { selectTool(.languageModel) } else { picking = true }
    }

    private func chooseModel(play: Bool = false, step: Bool = false) {
        folderChoice = .speech(play: play, step: step)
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
                    Text("Pauses use same-day pre-onset recordings or April 7 inter-trial rest. Joined pre-onset clips leave an extra 800 ms before each splice. Short loops are marked.")
                    Text("The dice pairs two sentences with partner recordings from a separate task. The order is illustrative. Solo plays the complete original trial. In the browser, tap a selected date again to show all sessions.")
                    Text("Presets illustrate selected examples. They do not estimate overall accuracy. Return to Studio between takes to change search, gate or hold settings.")
                }
                Section("Live decoding") {
                    LabeledContent("Model", value: playback.modelName)
                    LabeledContent("Lookahead", value: playback.lookahead)
                    LabeledContent("Operating mode", value: playback.configuration.modeLabel)
                    Text("Each update uses up to 16 observed frames. Only a CTC wake opens a turn. The meter uses the second-highest nonblank probability in the last 32 frames. The encoder keeps up to 144 idle frames.")
                    Text("During a turn, the first full update from a new recording day uses that day’s calibration. When the context fills, the app keeps the visible words and replays up to 192 recent frames.")
                    if let model = playback.configuration.model, let value = model.calibratedLabel {
                        Text(playback.configuration.useFixedGate
                             ? "The fixed gate opens at 0.35. This checkpoint also has a training-calibrated threshold of \(value)."
                             : "The training-calibrated gate opens at \(value). The meter uses a log scale from 0.000001 to 1.")
                    } else {
                        Text("The gate stays fixed at 0.35 unless a checkpoint with an audited calibration is selected.")
                    }
                    Text(playback.configuration.extendedHold ?
                        "Long hold requires 12 stable EOS updates (3.84 s), or 24 inactive updates (7.68 s) with stable text and WAIT or EOS for the last 12. A single word with just one active update gets 48 inactive updates (15.36 s) in case speech resumes." :
                        "Standard hold requires 5 stable EOS or 8 quiet WAIT/EOS updates. No clip ending forces a release.")
                    Text("A word can become stable once another word follows it, three updates agree and confidence reaches 75%. Live words use only the speech model.")
                    if let pack = playback.configuration.activeTurnPack {
                        LabeledContent("Turn-End LM Rescore", value: pack.subtitle)
                        Text("At EOS or a quiet tail, the app scores up to \(pack.model.config.beam) possible transcripts on this device using only the frames already received. A revision can change earlier words and may introduce errors. The time on the bubble includes all turn-end scoring.")
                    } else if playback.configuration.model?.pureMetal == true {
                        Text("Turn-End LM Rescore is off. To try it, choose a Qwen3.5 pack in Studio settings. Switching it off frees the language model.")
                    }
                }
                Section("Reading the numbers") {
                    Text("A listening leak requires a new turn to wake and display words in the same partner clip. Details count late words from an earlier turn separately. Pause words count new live displays. A revision does not erase an event. The last frame of each update determines its clip.")
                    Text("During playback, WER updates at each release. At the end, Displayed WER includes any unreleased words still on screen. Released WER counts only autonomous endpoints. The recording ending never forces a release. These numbers describe this demo sample.")
                    Text("If a take ends with unreleased speech, you can add 10 seconds of recorded rest from the last session and replay from the start. The added pause stays in the timeline until you remove it. To separate turns that ran together, return to Studio and lengthen the pause between them.")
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
