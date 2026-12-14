import SwiftUI

enum StudioInk {
    static let canvas = Color.black
    static let panel = Color(red: 0.067, green: 0.071, blue: 0.086)
    static let elevated = Color(red: 0.110, green: 0.118, blue: 0.137)
    static let line = Color.white.opacity(0.09)
    static let lineStrong = Color.white.opacity(0.16)
    static let primary = Color(white: 0.96)
    static let subtle = Color(white: 0.56)
    static let tertiary = Color(white: 0.48)

    // Single disciplined primary accent + restrained semantic tones.
    static let speech = Color(red: 0.14, green: 0.52, blue: 1.0)
    static let draftTail = Color(red: 0.55, green: 0.77, blue: 1.0)
    static let listening = Color(red: 0.85, green: 0.65, blue: 0.34)
    static let silence = Color(white: 0.44)
    static let warning = Color(red: 0.92, green: 0.60, blue: 0.24)

    static func time(_ bins: Int) -> String {
        let tenths = (bins + 2) / 5
        return String(format: "%d:%02d.%d", tenths / 600, tenths / 10 % 60, tenths % 10)
    }
}

extension ClipKind {
    var tint: Color {
        switch self {
        case .speech: StudioInk.speech
        case .listening: StudioInk.listening
        case .silence: StudioInk.silence
        }
    }

    var symbol: String {
        switch self {
        case .speech: "waveform"
        case .listening: "ear"
        case .silence: "pause.fill"
        }
    }

    var label: String {
        switch self {
        case .speech: "Attempted speech"
        case .listening: "Partner listening"
        case .silence: "Thinking pause"
        }
    }
}

private extension ConversationPreset {
    var short: String {
        switch self {
        case .partner: "Partner"
        case .pause: "Mid-pause"
        case .contrast: "Heard vs. tried"
        case .quiet: "15 s quiet"
        }
    }
}

private extension ConversationBlock {
    func title(hidden: Bool) -> String {
        switch clip.kind {
        case .speech:
            if !hidden { return cue }
            let prefix = clip.day == -1 ? "Attempt" : "Trial"
            return "\(prefix) \(clip.segments[0].trial)" + (bins == clip.bins ? "" : " · excerpt")
        case .listening:
            return "“" + words.map(\.text).joined(separator: " · ") + "”"
        case .silence:
            return "Thinking pause"
        }
    }

    var detail: String {
        switch clip.kind {
        case .speech: return "\(clip.source) · \(words.count) \(words.count == 1 ? "word" : "words")"
        case .listening: return "Partner · \(clip.source)"
        case .silence:
            let note = repeatsDonor ? "looped" : clip.day == -1 ? "rest" :
                clip.isContinuous ? "pre-onset" : "joined pre-onset"
            return "\(clip.source) · \(note)"
        }
    }
}

/// The editing rail accepts opaque local IDs only. Dragging a clip out of the
/// app never transfers a cue, participant data or a file URL.
struct ConversationComposerView: View {
    @Binding var timeline: ConversationTimelineModel
    let hideTargets: Bool
    let compact: Bool
    @State private var tray = ClipKind.speech
    @State private var targeted: UUID?
    @State private var insertBefore: UUID?
    @State private var splitBlock: ConversationBlock?
    @State private var lastAdded: UUID?
    @State private var confirmClear = false
    @State private var browsingAll = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.verticalSizeClass) private var verticalSize
    private var enlarged: Bool { typeSize >= .xxLarge }

    var body: some View {
        VStack(spacing: compact ? 4 : 8) {
            if verticalSize == .compact && !typeSize.isAccessibilitySize {
                HStack(alignment: .top, spacing: 18) {
                    VStack(spacing: 4) {
                        presetStrip
                        rail
                    }
                    .frame(maxWidth: .infinity)
                    clipTray.frame(maxWidth: .infinity)
                }
            } else {
                presetStrip
                rail
                clipTray
            }
        }
        .sheet(item: $splitBlock) { block in
            SplitEditor(block: block, hidden: hideTargets) { count, duration in
                timeline.split(block.id, after: count, pause: duration)
            }
            .presentationDetents([.medium, .large])
            .presentationDragIndicator(.visible)
        }
        .sheet(isPresented: $browsingAll) {
            TrialBrowserSheet(
                index: TrialBrowserIndex(timeline.library.t15Speech),
                hidden: hideTargets,
                onAdd: { clip in
                    _ = drop(["studio.add.\(clip.id)"], gap: insertBefore.flatMap(timeline.index) ?? timeline.blocks.count)
                },
                onSolo: { clip in
                    guard timeline.solo(clip) else { return }
                    insertBefore = nil
                    lastAdded = timeline.blocks.first?.id
                    browsingAll = false
                }
            )
            .presentationDetents([.large])
            .presentationDragIndicator(.visible)
        }
        .confirmationDialog("Clear all clips?", isPresented: $confirmClear) {
            Button("Clear timeline", role: .destructive) {
                timeline.clear()
                insertBefore = nil
            }
        }
    }

    private var presetStrip: some View {
        ScrollView(.horizontal) {
            HStack(spacing: 6) {
                ForEach(ConversationPreset.allCases) { preset in
                    let active = timeline.preset == preset
                    let available = timeline.arrangement(preset) != nil
                    Button {
                        timeline.load(preset)
                        insertBefore = nil
                        lastAdded = timeline.blocks.first?.id
                    } label: {
                        Text(preset.short)
                            .font(.subheadline.weight(active ? .semibold : .regular))
                            .lineLimit(1)
                            .padding(.horizontal, 10)
                            .padding(.vertical, compact ? 6 : 7)
                            .background(active ? Color.white.opacity(0.14) : StudioInk.panel, in: Capsule())
                            .overlay {
                                Capsule().strokeBorder(active ? StudioInk.lineStrong : StudioInk.line, lineWidth: 0.5)
                            }
                            .foregroundStyle(active ? StudioInk.primary : StudioInk.subtle)
                            .frame(minWidth: 44, minHeight: 44)
                            .contentShape(Rectangle())
                    }
                    .disabled(!available)
                    .opacity(available ? 1 : 0.35)
                    .accessibilityLabel(preset.rawValue)
                    .accessibilityAddTraits(active ? .isSelected : [])
                }
            }
        }
        .scrollIndicators(.hidden)
    }

    private var rail: some View {
        VStack(spacing: compact ? 6 : 8) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text("Timeline")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(StudioInk.primary)
                Text("\(timeline.blocks.count) \(timeline.blocks.count == 1 ? "clip" : "clips") · \(StudioInk.time(timeline.bins))")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(StudioInk.subtle)
                Spacer()
                if !timeline.blocks.isEmpty {
                    Button { confirmClear = true } label: {
                        Text("Clear")
                            .font(.caption.weight(.medium))
                            .foregroundStyle(StudioInk.subtle)
                            .frame(minWidth: 44, minHeight: 44, alignment: .trailing)
                            .contentShape(Rectangle())
                    }
                    .accessibilityLabel("Clear timeline")
                }
            }
            .dynamicTypeSize(...DynamicTypeSize.xxxLarge)

            if !timeline.blocks.isEmpty {
                TimelineStrip(blocks: timeline.blocks, position: nil)
                    .frame(height: 4)
            }

            ScrollViewReader { proxy in
                ScrollView {
                    if timeline.blocks.isEmpty {
                        VStack(spacing: 6) {
                            Text("No clips in timeline")
                                .font(.subheadline.weight(.medium))
                                .foregroundStyle(StudioInk.primary)
                            Text("Tap a preset above or add a recording below.")
                                .font(.caption)
                                .foregroundStyle(StudioInk.subtle)
                        }
                        .frame(maxWidth: .infinity, minHeight: 168)
                        .background(StudioInk.panel, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                        .overlay {
                            RoundedRectangle(cornerRadius: 14, style: .continuous)
                                .strokeBorder(StudioInk.line, lineWidth: 0.5)
                        }
                        .contentShape(Rectangle())
                        .dropDestination(for: String.self) { items, _ in drop(items, gap: 0) }
                    } else {
                        VStack(spacing: 0) {
                            ForEach(Array(timeline.blocks.enumerated()), id: \.element.id) { i, block in
                                row(block, at: i).id(block.id)
                                if i + 1 < timeline.blocks.count {
                                    Rectangle()
                                        .fill(StudioInk.line)
                                        .frame(height: 0.5)
                                        .padding(.leading, 26)
                                }
                            }
                        }
                        .background(StudioInk.panel, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                        .overlay {
                            RoundedRectangle(cornerRadius: 14, style: .continuous)
                                .strokeBorder(StudioInk.line, lineWidth: 0.5)
                        }
                        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                        .animation(reduceMotion ? nil : .snappy(duration: 0.22), value: timeline.blocks.map(\.id))
                    }
                }
                .scrollIndicators(.hidden)
                .onChange(of: lastAdded) { _, id in
                    if let id {
                        withAnimation(reduceMotion ? nil : .easeOut(duration: 0.2)) { proxy.scrollTo(id) }
                    }
                }
            }
            .frame(maxHeight: .infinity)
        }
    }

    private func row(_ block: ConversationBlock, at i: Int) -> some View {
        let kind = block.clip.kind
        let highlight = targeted == block.id || insertBefore == block.id
        return HStack(spacing: 11) {
            Capsule()
                .fill(kind.tint)
                .frame(width: 3, height: compact ? 22 : 26)

            let layout = enlarged ? AnyLayout(VStackLayout(alignment: .leading, spacing: 3)) :
                AnyLayout(HStackLayout(spacing: 8))
            layout {
                VStack(alignment: .leading, spacing: 2) {
                    Text(block.title(hidden: hideTargets))
                        .font(.subheadline.weight(.medium))
                        .foregroundStyle(StudioInk.primary)
                        .lineLimit(enlarged ? nil : hideTargets ? 1 : 2)
                    Text(block.detail)
                        .font(.caption)
                        .foregroundStyle(StudioInk.subtle)
                        .lineLimit(enlarged ? nil : 1)
                        .minimumScaleFactor(0.8)
                }
                .frame(maxWidth: .infinity, alignment: .leading)

                if kind == .silence {
                    Menu {
                        pauseChoices(block)
                    } label: {
                        HStack(spacing: 3) {
                            Text(block.duration)
                            Image(systemName: "chevron.up.chevron.down")
                                .font(.system(size: 9, weight: .semibold))
                        }
                        .font(.caption.weight(.medium).monospacedDigit())
                        .foregroundStyle(StudioInk.primary.opacity(0.82))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 5)
                        .background(StudioInk.elevated, in: Capsule())
                        .frame(minWidth: 44, minHeight: 44)
                        .contentShape(Rectangle())
                    }
                    .accessibilityLabel("Pause duration, " + block.duration)
                } else {
                    Text(block.duration)
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(StudioInk.subtle)
                }
            }

            Menu {
                Button("Insert before", systemImage: "plus.circle") { insertBefore = block.id }
                if block.canSplit {
                    Button("Pause inside speech", systemImage: "scissors") { splitBlock = block }
                }
                if kind == .silence {
                    Menu("Duration", systemImage: "timer") { pauseChoices(block) }
                }
                Button("Move up", systemImage: "arrow.up") { timeline.move(block.id, toGap: i - 1) }
                    .disabled(i == 0)
                Button("Move down", systemImage: "arrow.down") { timeline.move(block.id, toGap: i + 2) }
                    .disabled(i + 1 == timeline.blocks.count)
                Button("Duplicate", systemImage: "plus.square.on.square") {
                    lastAdded = timeline.duplicate(block.id)
                }
                Button("Delete", systemImage: "trash", role: .destructive) {
                    if insertBefore == block.id { insertBefore = nil }
                    timeline.remove(block.id)
                }
            } label: {
                Image(systemName: "ellipsis")
                    .font(.system(size: 14, weight: .medium))
                    .foregroundStyle(StudioInk.tertiary)
                    .frame(width: 44, height: 44)
                    .contentShape(Rectangle())
            }
            .accessibilityLabel("Edit clip \(i + 1)")
        }
        .padding(.leading, 12)
        .padding(.trailing, 6)
        .padding(.vertical, compact ? 3 : 6)
        .background(highlight ? StudioInk.speech.opacity(0.12) : Color.clear)
        .overlay {
            if highlight {
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(StudioInk.speech, lineWidth: 1.5)
                    .padding(1)
            }
        }
        .contentShape(Rectangle())
        .draggable("studio.move.\(block.id)") { dragPreview(kind, block.duration) }
        .modifier(TimelineDropZone(id: block.id, target: $targeted) { items, fraction in
            let gap = fraction < 0.5 ? i : i + 1
            return drop(items, gap: gap, middle: (0.25...0.75).contains(fraction) ? block : nil)
        })
        .accessibilityHint("Drag to reorder, or use the edit menu.")
    }

    private func pauseChoices(_ block: ConversationBlock) -> some View {
        ForEach(ConversationTimelineModel.pauseBins, id: \.self) { bins in
            Button { timeline.setPause(block.id, bins: bins) } label: {
                let title = String(format: "%.1f s", Double(bins) / 50)
                if block.bins == bins { Label(title, systemImage: "checkmark") } else { Text(title) }
            }
        }
    }

    private var browseButton: some View {
        Button {
            browsingAll = true
        } label: {
            HStack(spacing: 4) {
                Image(systemName: "magnifyingglass")
                if insertBefore == nil {
                    Text("\(timeline.library.t15Speech.count)").monospacedDigit()
                }
            }
            .font(.caption.weight(.medium))
            .lineLimit(1)
            .fixedSize(horizontal: true, vertical: false)
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(StudioInk.panel, in: Capsule())
            .overlay { Capsule().strokeBorder(StudioInk.line, lineWidth: 0.5) }
            .foregroundStyle(StudioInk.primary)
            .frame(minWidth: 44, minHeight: 44)
            .contentShape(Rectangle())
        }
        .accessibilityLabel("Browse all \(timeline.library.t15Speech.count) validation trials")
    }

    private var clipTray: some View {
        VStack(spacing: compact ? 7 : 9) {
            HStack(spacing: 6) {
                if let insertBefore, let i = timeline.index(insertBefore) {
                    Button {
                        self.insertBefore = nil
                    } label: {
                        HStack(spacing: 5) {
                            Text("Before #\(i + 1)").lineLimit(1).minimumScaleFactor(0.75)
                            Image(systemName: "xmark").font(.system(size: 10, weight: .bold))
                        }
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(StudioInk.speech)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 5)
                        .background(StudioInk.speech.opacity(0.14), in: Capsule())
                        .frame(minWidth: 44, minHeight: 44)
                        .contentShape(Rectangle())
                    }
                    .accessibilityLabel("Cancel insert before clip \(i + 1)")
                    if tray == .speech && timeline.library.t15Speech.count > 10 { browseButton }
                } else {
                    HStack(spacing: 6) {
                        Text(tray == .speech && timeline.library.t15Speech.count > 10 ? "Clips" : "Add clip")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(StudioInk.primary)
                            .fixedSize(horizontal: true, vertical: false)
                        if tray == .speech && timeline.library.t15Speech.count > 10 {
                            browseButton
                            Button {
                                if timeline.loadRandomConversation() {
                                    insertBefore = nil
                                    lastAdded = timeline.blocks.first?.id
                                }
                            } label: {
                                Image(systemName: "dice")
                                    .font(.caption.weight(.medium))
                                    .padding(.horizontal, 9)
                                    .padding(.vertical, 6)
                                    .background(StudioInk.panel, in: Capsule())
                                    .overlay { Capsule().strokeBorder(StudioInk.line, lineWidth: 0.5) }
                                    .foregroundStyle(StudioInk.speech)
                                    .frame(minWidth: 44, minHeight: 44)
                                    .contentShape(Rectangle())
                            }
                            .accessibilityLabel("Generate random conversation")
                        }
                    }
                }

                Spacer(minLength: 0)

                HStack(spacing: 2) {
                    ForEach(ClipKind.allCases, id: \.self) { kind in
                        let selected = tray == kind
                        Button {
                            tray = kind
                        } label: {
                            Text(kind == .speech ? "Speak" : kind == .listening ? "Hear" : "Pause")
                                .font(.caption.weight(selected ? .semibold : .medium))
                                .lineLimit(1)
                                .minimumScaleFactor(0.8)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 6)
                                .background(selected ? StudioInk.elevated : .clear, in: Capsule())
                                .foregroundStyle(selected ? StudioInk.primary : StudioInk.subtle)
                                .frame(minWidth: 44, minHeight: 44)
                                .contentShape(Rectangle())
                        }
                        .accessibilityLabel(kind.label + " clips")
                        .accessibilityAddTraits(selected ? .isSelected : [])
                    }
                }
                .layoutPriority(1)
                .padding(.horizontal, 2)
                .background {
                    Capsule().fill(StudioInk.panel)
                        .overlay { Capsule().strokeBorder(StudioInk.line, lineWidth: 0.5) }
                        .padding(.vertical, 5)
                }
            }
            .dynamicTypeSize(...DynamicTypeSize.xxLarge)

            if tray == .listening && !timeline.library.hasPartner {
                Text("Partner clips require the April 7 validation pack. See Studio guide for setup.")
                    .font(.caption)
                    .foregroundStyle(StudioInk.subtle)
                    .frame(maxWidth: .infinity, minHeight: 54, alignment: .leading)
            } else {
                ScrollView(.horizontal) {
                    LazyHStack(spacing: 8) {
                        if tray == .silence {
                            ForEach(ConversationTimelineModel.pauseBins, id: \.self) { bins in
                                let seconds = String(format: "%.1f s", Double(bins) / 50)
                                clipButton(label: seconds, caption: "Recorded pause", token: "studio.pause.\(bins)", width: 108)
                            }
                        } else {
                            ForEach(timeline.library.clips.filter { $0.kind == tray }) { clip in
                                let block = ConversationBlock(clip)
                                clipButton(
                                    label: block.title(hidden: hideTargets),
                                    caption: "\(clip.source) · " + block.duration,
                                    token: "studio.add.\(clip.id)",
                                    width: 152
                                )
                            }
                        }
                    }
                }
                .scrollIndicators(.hidden)
                .fixedSize(horizontal: false, vertical: true)
                .id(tray)
            }
        }
    }

    private func clipButton(label: String, caption: String, token: String, width: CGFloat) -> some View {
        Button {
            _ = drop([token], gap: insertBefore.flatMap(timeline.index) ?? timeline.blocks.count)
        } label: {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Circle().fill(tray.tint).frame(width: 6, height: 6)
                    Text(label)
                        .font(.subheadline.weight(.medium))
                        .foregroundStyle(StudioInk.primary)
                        .lineLimit(1)
                }
                Text(caption)
                    .font(.caption2.monospacedDigit())
                    .foregroundStyle(StudioInk.subtle)
                    .lineLimit(1)
            }
            .padding(.horizontal, 11)
            .padding(.vertical, compact ? 8 : 10)
            .frame(width: enlarged ? width * 1.7 : width, alignment: .leading)
            .background(StudioInk.panel, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(StudioInk.line, lineWidth: 0.5)
            }
        }
        .draggable(token) { dragPreview(tray, label) }
        .accessibilityLabel("Add " + label + ", " + caption)
    }

    private func dragPreview(_ kind: ClipKind, _ text: String) -> some View {
        HStack(spacing: 7) {
            Circle().fill(kind.tint).frame(width: 7, height: 7)
            Text(text).font(.subheadline.weight(.semibold)).foregroundStyle(StudioInk.primary)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(StudioInk.elevated, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(StudioInk.lineStrong, lineWidth: 0.5)
        }
    }

    private func drop(_ items: [String], gap: Int, middle: ConversationBlock? = nil) -> Bool {
        guard items.count == 1, (0...timeline.blocks.count).contains(gap) else { return false }
        let fields = items[0].components(separatedBy: ".")
        guard fields.count == 3, fields[0] == "studio" else { return false }
        let value = fields[2]
        func split(_ duration: Int, moving id: UUID? = nil) -> Bool {
            guard let middle, middle.canSplit else { return false }
            return timeline.split(middle.id, after: (middle.words.count + 1) / 2, pause: duration, moving: id)
        }
        switch fields[1] {
        case "add":
            guard let clip = timeline.library.clips.first(where: { $0.id == value && $0.kind != .silence })
            else { return false }
            guard let id = timeline.insert(clip, at: gap) else { return false }
            lastAdded = id
        case "pause":
            guard let bins = Int(value), ConversationTimelineModel.pauseBins.contains(bins),
                let clip = timeline.pauseSource(at: gap)
            else { return false }
            if !split(bins) {
                guard let id = timeline.insert(clip, at: gap, pause: bins) else { return false }
                lastAdded = id
            }
        case "move":
            guard let id = UUID(uuidString: value), let i = timeline.index(id) else { return false }
            let b = timeline.blocks[i]
            if b.clip.kind != .silence || !split(b.bins, moving: id) {
                timeline.move(id, toGap: gap)
            }
        default:
            return false
        }
        insertBefore = nil
        return true
    }
}

private struct TimelineDropZone: ViewModifier {
    let id: UUID
    @Binding var target: UUID?
    let onDrop: ([String], CGFloat) -> Bool
    @State private var height: CGFloat = 56

    func body(content: Content) -> some View {
        content
            .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { height = $0 }
            .dropDestination(for: String.self) { items, point in
                onDrop(items, point.y / max(height, 1))
            } isTargeted: { over in
                if over { target = id } else if target == id { target = nil }
            }
    }
}

private struct SplitEditor: View {
    let block: ConversationBlock
    let hidden: Bool
    let insert: (Int, Int) -> Void
    @State private var after = 1
    @State private var duration = 75
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Picker("Pause after", selection: $after) {
                    ForEach(1..<block.words.count, id: \.self) { count in
                        Text(hidden ? "Word \(count)" : "\(count) · \(block.words[count - 1].text)").tag(count)
                    }
                }
                Section {
                    Picker("Duration", selection: $duration) {
                        ForEach(ConversationTimelineModel.pauseBins, id: \.self) { bins in
                            Text(String(format: "%.1f s", Double(bins) / 50)).tag(bins)
                        }
                    }.pickerStyle(.segmented)
                } header: {
                    Text("Duration")
                } footer: {
                    Text("A long pause can end the turn. Start with 1.5 s for a hesitation.")
                }
                Button("Insert thinking pause") { insert(after, duration); dismiss() }
            }
            .navigationTitle("Pause inside speech").navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Cancel") { dismiss() } }
            .onAppear { after = (block.words.count + 1) / 2 }
        }
        .tint(StudioInk.speech)
    }
}

private struct TrialBrowserSheet: View {
    let index: TrialBrowserIndex
    let hidden: Bool
    let onAdd: (DemoClip) -> Void
    let onSolo: (DemoClip) -> Void
    @State private var query = ""
    @State private var selectedDate: String?
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        let filtered = index.matches(query: query, date: selectedDate, hidden: hidden)
        return NavigationStack {
            VStack(spacing: 0) {
                if index.dates.count > 1 {
                    ScrollView(.horizontal) {
                        LazyHStack(spacing: 6) {
                            dateChip(label: "All (\(index.ordered.count))", value: nil)
                            ForEach(index.dates, id: \.self) { d in
                                dateChip(label: d, value: d)
                            }
                        }
                        .padding(.horizontal, 16)
                    }
                    .scrollIndicators(.hidden)
                    .fixedSize(horizontal: false, vertical: true)
                }

                List(filtered) { clip in
                    let trialNum = clip.segments.first?.trial ?? 0
                    let seconds = String(format: "%.1f s", Double(clip.bins) / 50)
                    HStack(spacing: 6) {
                        VStack(alignment: .leading, spacing: 3) {
                            VStack(alignment: .leading, spacing: 3) {
                                Text("Trial \(trialNum)")
                                    .font(.subheadline.weight(.semibold).monospacedDigit())
                                    .foregroundStyle(StudioInk.primary)
                                Text("\(clip.source) · \(seconds) · \(clip.words.count) \(clip.words.count == 1 ? "word" : "words")")
                                    .font(.caption.monospacedDigit())
                                    .foregroundStyle(StudioInk.subtle)
                                    .lineLimit(2)
                            }
                            if !hidden {
                                Text(clip.cue)
                                    .font(.caption)
                                    .foregroundStyle(StudioInk.subtle)
                                    .lineLimit(2)
                            }
                        }
                        Spacer(minLength: 8)
                        Button {
                            onSolo(clip)
                        } label: {
                            Text("Solo").frame(minWidth: 44, minHeight: 44).contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .foregroundStyle(StudioInk.speech)
                        .accessibilityLabel("Solo Trial \(trialNum)")
                        .accessibilityHint("Replaces the timeline with this recording")

                        Button {
                            onAdd(clip)
                            dismiss()
                        } label: {
                            Image(systemName: "plus.circle.fill")
                                .font(.title3)
                                .foregroundStyle(StudioInk.speech)
                                .frame(width: 44, height: 44)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Add Trial \(trialNum)")
                    }
                    .listRowBackground(StudioInk.panel)
                }
                .listStyle(.plain)
                .scrollContentBackground(.hidden)
                .scrollDismissesKeyboard(.immediately)
                .overlay {
                    if filtered.isEmpty {
                        ContentUnavailableView("No matching trials", systemImage: "magnifyingglass",
                            description: Text(hidden ? "Search by number or date. Reveal cues in Studio to search words." : "Try another number, date or phrase."))
                    }
                }
            }
            .background(StudioInk.canvas.ignoresSafeArea())
            .navigationTitle("Validation Trials (\(filtered.count))")
            .navigationBarTitleDisplayMode(.inline)
            .searchable(
                text: $query,
                placement: .navigationBarDrawer(displayMode: .always),
                prompt: hidden ? "Trial # or session date" : "Trial #, date, or words"
            )
            .textInputAutocapitalization(.never)
            .autocorrectionDisabled()
            .toolbar {
                ToolbarItem(placement: .topBarLeading) {
                    Button {
                        if let pick = filtered.randomElement() {
                            onSolo(pick)
                        }
                    } label: {
                        Label("Random", systemImage: "dice")
                    }
                    .disabled(filtered.isEmpty)
                    .accessibilityLabel("Random solo trial")
                }
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                }
            }
        }
        .tint(StudioInk.speech)
        .preferredColorScheme(.dark)
    }

    private func dateChip(label: String, value: String?) -> some View {
        let active = selectedDate == value
        return Button {
            // The All chip can be 40 sessions offscreen. Tap a selected
            // date again to clear just that filter and keep the search.
            selectedDate = active ? nil : value
        } label: {
            Text(label)
                .font(.caption.weight(active ? .semibold : .medium).monospacedDigit())
                .padding(.horizontal, 11)
                .padding(.vertical, 7)
                .background(active ? StudioInk.elevated : StudioInk.panel, in: Capsule())
                .overlay {
                    Capsule().strokeBorder(active ? StudioInk.lineStrong : StudioInk.line, lineWidth: 0.5)
                }
                .foregroundStyle(active ? StudioInk.primary : StudioInk.subtle)
                .frame(minHeight: 44)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(active ? .isSelected : [])
        .accessibilityHint(active && value != nil ? "Shows all sessions" : "")
    }
}
