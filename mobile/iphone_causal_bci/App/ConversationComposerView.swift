import SwiftUI

enum StudioInk {
    static let canvas = Color(red: 0.026, green: 0.036, blue: 0.048)
    static let panel = Color(red: 0.073, green: 0.088, blue: 0.107)
    static let line = Color.white.opacity(0.09)
    static let subtle = Color(red: 0.63, green: 0.67, blue: 0.73)
    static let speech = Color(red: 0.34, green: 0.93, blue: 0.75)
    static let listening = Color(red: 1, green: 0.73, blue: 0.35)
    static let silence = Color(red: 0.65, green: 0.72, blue: 0.87)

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
        case .contrast: "Heard vs tried"
        case .quiet: "15 s quiet"
        }
    }
    var symbol: String {
        switch self {
        case .partner: "bubble.left.and.bubble.right"
        case .pause: "pause.rectangle"
        case .contrast: "ear"
        case .quiet: "moon.stars"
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
        case .speech: return "\(clip.source)  ·  \(words.count) \(words.count == 1 ? "word" : "words")"
        case .listening: return "Partner  ·  \(clip.source)"
        case .silence:
            let note = repeatsDonor ? "looped" : clip.day == -1 ? "rest" : "pre-onset"
            return "\(clip.source)  ·  \(note)"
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
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.dynamicTypeSize) private var typeSize
    private var enlarged: Bool { typeSize >= .xxLarge }

    var body: some View {
        VStack(spacing: compact ? 7 : 12) {
            if enlarged {
                ScrollView(.horizontal) { presets }.scrollIndicators(.hidden)
            } else {
                presets
            }
            rail
            clipTray
        }
        .sheet(item: $splitBlock) { block in
            SplitEditor(block: block, hidden: hideTargets) { count, duration in
                timeline.split(block.id, after: count, pause: duration)
            }
            .presentationDetents([.medium, .large])
            .presentationDragIndicator(.visible)
        }
        .confirmationDialog("Clear all clips?", isPresented: $confirmClear) {
            Button("Clear timeline", role: .destructive) {
                timeline.clear()
                insertBefore = nil
            }
        }
    }

    private var presets: some View {
        HStack(spacing: 6) {
            ForEach(ConversationPreset.allCases) { preset in
                let active = timeline.preset == preset
                let available = timeline.arrangement(preset) != nil
                Button {
                    timeline.load(preset)
                    insertBefore = nil
                    lastAdded = timeline.blocks.first?.id
                } label: {
                    VStack(spacing: compact ? 4 : 7) {
                        Image(systemName: preset.symbol).font(.system(size: compact ? 16 : 18, weight: .medium))
                        Text(preset.short).font(.caption.weight(.semibold)).lineLimit(1)
                            .minimumScaleFactor(0.74)
                    }
                    .padding(.horizontal, enlarged ? 15 : 3)
                    .padding(.vertical, enlarged ? 8 : 0)
                    .frame(maxWidth: .infinity, minHeight: compact ? 50 : 62)
                    .fixedSize(horizontal: enlarged, vertical: false)
                    .background(active ? StudioInk.speech.opacity(0.12) : StudioInk.panel,
                                in: RoundedRectangle(cornerRadius: 15))
                    .overlay {
                        if active {
                            RoundedRectangle(cornerRadius: 15).strokeBorder(StudioInk.speech.opacity(0.56))
                        }
                    }
                    .foregroundStyle(active ? StudioInk.speech : .white.opacity(0.84))
                }
                .disabled(!available).opacity(available ? 1 : 0.4)
                .accessibilityLabel(preset.rawValue)
                .accessibilityAddTraits(active ? .isSelected : [])
            }
        }
    }

    private var rail: some View {
        VStack(spacing: compact ? 4 : 6) {
            HStack(spacing: 8) {
                Text("Timeline").font(.headline)
                Text("\(timeline.blocks.count)").font(.caption.bold())
                    .foregroundStyle(StudioInk.subtle)
                    .padding(.horizontal, 7).padding(.vertical, 3)
                    .background(StudioInk.panel, in: Capsule())
                Spacer()
                Text(StudioInk.time(timeline.bins)).font(.subheadline.monospacedDigit())
                    .foregroundStyle(StudioInk.subtle)
                Menu {
                    Button("Clear timeline", systemImage: "trash", role: .destructive) { confirmClear = true }
                } label: {
                    Image(systemName: "ellipsis").font(.headline)
                        .frame(width: 38, height: compact ? 32 : 36).contentShape(Rectangle())
                }.disabled(timeline.blocks.isEmpty).accessibilityLabel("Timeline options")
            }.dynamicTypeSize(...DynamicTypeSize.xxxLarge)
            if !timeline.blocks.isEmpty {
                TimelineStrip(blocks: timeline.blocks, position: nil).frame(height: 7)
                    .padding(.bottom, compact ? 0 : 6)
            }
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(spacing: compact ? 4 : 6) {
                        ForEach(Array(timeline.blocks.enumerated()), id: \.element.id) { i, block in
                            row(block, at: i).id(block.id)
                        }
                        if timeline.blocks.isEmpty {
                            VStack(spacing: 8) {
                                Image(systemName: "square.stack.3d.up").font(.title2)
                                Text("Start with a clip").font(.headline)
                                Text("Tap or drag a recording from the tray.").font(.subheadline)
                            }
                            .foregroundStyle(StudioInk.subtle)
                            .frame(maxWidth: .infinity, minHeight: 166)
                            .contentShape(Rectangle())
                            .dropDestination(for: String.self) { items, _ in drop(items, gap: 0) }
                        }
                    }
                    .padding(.bottom, 2)
                    .animation(reduceMotion ? nil : .snappy(duration: 0.23), value: timeline.blocks.map(\.id))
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
        return HStack(spacing: 9) {
            VStack(spacing: 2) {
                Text(String(format: "%02d", i + 1))
                    .font(.system(size: 11, weight: .medium, design: .monospaced))
                Image(systemName: "line.3.horizontal").font(.system(size: 10, weight: .bold))
            }
            .foregroundStyle(StudioInk.subtle)
            .frame(width: 20)
            Image(systemName: kind.symbol)
                .font(.system(size: 17, weight: .semibold))
                .foregroundStyle(kind.tint)
                .frame(width: 36, height: 36)
                .background(kind.tint.opacity(0.12), in: RoundedRectangle(cornerRadius: 11))
            let layout = enlarged ? AnyLayout(VStackLayout(alignment: .leading, spacing: 3)) :
                AnyLayout(HStackLayout(spacing: 9))
            layout {
                VStack(alignment: .leading, spacing: 3) {
                    Text(block.title(hidden: hideTargets)).font(.subheadline.weight(.semibold))
                        .lineLimit(enlarged ? nil : hideTargets ? 1 : 2)
                    Text(block.detail).font(.caption).foregroundStyle(StudioInk.subtle)
                        .lineLimit(enlarged ? nil : 1).minimumScaleFactor(0.76)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                if kind == .silence {
                    Menu {
                        pauseChoices(block)
                    } label: {
                        HStack(spacing: 3) {
                            Text(block.duration)
                            Image(systemName: "chevron.down").font(.system(size: 9, weight: .bold))
                        }
                        .foregroundStyle(kind.tint).frame(minHeight: 44)
                    }
                    .accessibilityLabel("Pause duration, " + block.duration)
                } else {
                    Text(block.duration).foregroundStyle(kind.tint)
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
                    timeline.duplicate(block.id)
                    lastAdded = timeline.blocks[i + 1].id
                }
                Button("Delete", systemImage: "trash", role: .destructive) {
                    if insertBefore == block.id { insertBefore = nil }
                    timeline.remove(block.id)
                }
            } label: {
                Image(systemName: "ellipsis.circle").font(.system(size: 18))
                    .foregroundStyle(StudioInk.subtle).frame(width: 36, height: 44)
                    .contentShape(Rectangle())
            }
            .accessibilityLabel("Edit clip \(i + 1)")
        }
        .font(.caption.weight(.medium).monospacedDigit())
        .padding(.horizontal, 7).padding(.vertical, compact ? 2 : 6)
        .background(StudioInk.panel, in: RoundedRectangle(cornerRadius: 15))
        .overlay {
            RoundedRectangle(cornerRadius: 15)
                .strokeBorder(highlight ? StudioInk.speech : StudioInk.line, lineWidth: highlight ? 2 : 0.5)
        }
        .contentShape(RoundedRectangle(cornerRadius: 15))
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

    private var clipTray: some View {
        VStack(spacing: compact ? 5 : 8) {
            HStack(spacing: 10) {
                if let insertBefore, let i = timeline.index(insertBefore) {
                    Button("Before \(i + 1)", systemImage: "xmark.circle") { self.insertBefore = nil }
                        .font(.caption.bold()).foregroundStyle(StudioInk.speech)
                } else {
                    Text("Clips").font(.headline)
                }
                Spacer()
                ForEach(ClipKind.allCases, id: \.self) { kind in
                    Button {
                        tray = kind
                    } label: {
                        Text(kind == .speech ? "Speak" : kind == .listening ? "Hear" : "Pause")
                            .font(.subheadline.weight(.semibold))
                            .padding(.horizontal, 10).padding(.vertical, 7)
                            .background(tray == kind ? kind.tint.opacity(0.16) : .clear, in: Capsule())
                            .foregroundStyle(tray == kind ? kind.tint : StudioInk.subtle)
                    }
                    .accessibilityLabel(kind.label + " clips")
                    .accessibilityAddTraits(tray == kind ? .isSelected : [])
                }
            }.dynamicTypeSize(...DynamicTypeSize.xxLarge)
            if tray == .listening && !timeline.library.hasPartner {
                Text("Add the April 7 pack for partner clips. The studio guide has setup details.")
                    .font(.footnote).foregroundStyle(StudioInk.subtle)
                    .frame(maxWidth: .infinity, minHeight: 70, alignment: .leading)
            } else {
                ScrollView(.horizontal) {
                    HStack(spacing: 8) {
                        if tray == .silence {
                            ForEach(ConversationTimelineModel.pauseBins, id: \.self) { bins in
                                let seconds = String(format: "%.1f s", Double(bins) / 50)
                                clipButton(label: seconds, caption: "Pause", token: "studio.pause.\(bins)", width: 94)
                            }
                        } else {
                            ForEach(timeline.library.clips.filter { $0.kind == tray }) { clip in
                                let block = ConversationBlock(clip)
                                clipButton(label: block.title(hidden: hideTargets),
                                    caption: "\(clip.source)  ·  " + block.duration,
                                    token: "studio.add.\(clip.id)", width: 158)
                            }
                        }
                    }
                }
                .scrollIndicators(.hidden)
                .id(tray)
            }
            Text(tray == .silence ? "Drop on a sentence’s center to pause between words." :
                    "Tap to add  ·  Drag to insert or reorder")
                .font(.caption).foregroundStyle(StudioInk.subtle).lineLimit(enlarged ? nil : 1).minimumScaleFactor(0.8)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func clipButton(label: String, caption: String, token: String, width: CGFloat) -> some View {
        Button {
            _ = drop([token], gap: insertBefore.flatMap(timeline.index) ?? timeline.blocks.count)
        } label: {
            VStack(alignment: .leading, spacing: 5) {
                if !compact {
                    HStack {
                        Image(systemName: tray.symbol)
                        Spacer()
                        Image(systemName: "plus")
                    }.foregroundStyle(tray.tint).font(.system(size: 12, weight: .bold))
                }
                HStack {
                    Text(label).font(.subheadline.weight(.semibold)).lineLimit(1)
                    if compact {
                        Spacer(minLength: 1)
                        Image(systemName: "plus").foregroundStyle(tray.tint).font(.caption.bold())
                    }
                }
                Text(caption).font(.caption2.monospacedDigit()).foregroundStyle(StudioInk.subtle).lineLimit(1)
            }
            .padding(compact ? 8 : 10).frame(width: enlarged ? width * 1.8 : width, alignment: .leading)
            .background(tray.tint.opacity(0.075), in: RoundedRectangle(cornerRadius: 15))
            .overlay { RoundedRectangle(cornerRadius: 15).strokeBorder(tray.tint.opacity(0.23)) }
        }
        .draggable(token) { dragPreview(tray, label) }
        .accessibilityLabel("Add " + label + ", " + caption)
    }

    private func dragPreview(_ kind: ClipKind, _ text: String) -> some View {
        Label(text, systemImage: kind.symbol)
            .font(.subheadline.bold()).foregroundStyle(kind.tint)
            .padding().background(StudioInk.panel, in: RoundedRectangle(cornerRadius: 16))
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
            timeline.insert(clip, at: gap)
            lastAdded = timeline.blocks[gap].id
        case "pause":
            guard let bins = Int(value), ConversationTimelineModel.pauseBins.contains(bins),
                let clip = timeline.pauseSource(at: gap)
            else { return false }
            if !split(bins) {
                timeline.insert(clip, at: gap, pause: bins)
                lastAdded = timeline.blocks[gap].id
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
                Section("Duration") {
                    Picker("Duration", selection: $duration) {
                        ForEach(ConversationTimelineModel.pauseBins, id: \.self) { bins in
                            Text(String(format: "%.1f s", Double(bins) / 50)).tag(bins)
                        }
                    }.pickerStyle(.segmented)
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
