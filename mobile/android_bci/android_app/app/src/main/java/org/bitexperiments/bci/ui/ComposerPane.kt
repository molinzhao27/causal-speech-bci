package org.bitexperiments.bci.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import org.bitexperiments.bci.*
import org.bitexperiments.bci.data.*

private enum class LibraryTab(val title: String) {
    SPEECH("Speech"), PARTNER("Partner"), REST("Rest"), ISOLATED("Isolated"),
}

@Composable
internal fun ComposerPane(vm: StudioViewModel, s: StudioState, settings: () -> Unit, modifier: Modifier) {
    val library = s.library
    if (library == null) {
        PanelBox(modifier) {
            SectionTitle("Take composer")
            Spacer(Modifier.weight(1f))
            Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Badge("T15 · Offline replay")
                Text("Load a recording library", style = MaterialTheme.typography.headlineSmall)
                Caption("Choose the folder containing conversation_pack.json and conversation_pack.bin.")
                Caption("Link a matching SIRLOIN model to play your take.")
                Button(onClick = settings, enabled = !s.busy) { Text("Choose folders") }
            }
            Spacer(Modifier.weight(1f))
            Caption("Playback uses recorded validation data. No recording leaves the tablet.")
        }
        return
    }
    var selection by remember(library) { mutableIntStateOf(-1) }
    var reveal by rememberSaveable { mutableStateOf(false) }
    val visible = reveal && s.editing
    val blocks = s.blocks
    fun replace(updated: List<Block>, index: Int = -1) {
        selection = index
        vm.setBlocks(updated)
    }
    fun add(block: Block) {
        val at = if (selection in blocks.indices) selection + 1 else blocks.size
        replace(blocks.toMutableList().apply { add(at, block) }, at)
    }
    Column(modifier, verticalArrangement = Arrangement.spacedBy(12.dp)) {
        PanelBox(Modifier.weight(if (s.phase == Phase.EDITING) .47f else 1f).fillMaxWidth()) {
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                SectionTitle("Take composer", Modifier.weight(1f))
                Badge((if (blocks.size == 1) "1 clip" else blocks.size.toString() + " clips") + " · " + s.totalBins.seconds())
                if (s.phase == Phase.EDITING) TextButton(onClick = { replace(library.dice(blocks)) }, enabled = s.editing) { Text("Dice") }
            }
            val model = s.speech
            if (model == null || model.channels != CHANNELS || model.index != library.index) {
                TextButton(onClick = settings) { Text("Choose a matching T15 SIRLOIN model", color = Amber) }
            } else Caption(listOf(model.model, s.settings.backend.title, s.settings.search, s.settings.policy.title,
                s.activeLm?.model ?: "LM off").joinToString(" · "))
            if (s.phase == Phase.EDITING) {
                Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    for (preset in Preset.entries) {
                        val timeline = remember(library, preset) { library.preset(preset) }
                        if (timeline != null) SuggestionChip(onClick = { replace(timeline) },
                            label = { Text(preset.title) }, enabled = s.editing)
                    }
                    TextButton(onClick = { replace(emptyList()) }, enabled = s.editing && blocks.isNotEmpty()) { Text("Clear") }
                }
            }
            val starts = remember(blocks) { blocks.runningFold(0) { acc, b -> acc + b.bins } }
            val current = if (s.phase != Phase.EDITING)
                blocks.indices.find { s.take.position in starts[it] until starts[it + 1] } else null
            if (blocks.isEmpty()) {
                Box(Modifier.fillMaxWidth().weight(1f), contentAlignment = Alignment.Center) {
                    Caption("Choose Solo or add clips with + to build a take.")
                }
            } else {
                val scroll = androidx.compose.foundation.lazy.rememberLazyListState()
                LaunchedEffect(current, selection, blocks.size) {
                    val i = current ?: selection
                    if (i in blocks.indices) scroll.animateScrollToItem(i)
                }
                LazyColumn(Modifier.fillMaxWidth().weight(1f), state = scroll,
                    verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    itemsIndexed(blocks) { index, block ->
                        val selected = index == selection && s.editing
                        val playing = index == current
                        val color = when (block.clip.kind) {
                            ClipKind.SPEECH -> Accent
                            ClipKind.LISTENING -> Amber
                            ClipKind.SILENCE -> Muted
                        }
                        Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp))
                            .background(if (selected || playing) color.copy(alpha = .15f) else Raised)
                            .clickable(enabled = s.editing) { selection = if (selected) -1 else index }
                            .padding(12.dp, 10.dp), verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                            Text((index + 1).toString(), fontFamily = Mono, color = color)
                            Column(Modifier.weight(1f)) {
                                Text(block.title(visible), maxLines = 1, overflow = TextOverflow.Ellipsis)
                                Caption(block.clip.session + if (block.looped) " · Repeated recorded samples" else "")
                            }
                            if (playing) Badge("Now", color)
                            Caption(block.bins.seconds(), color)
                        }
                    }
                }
                if (s.editing && selection in blocks.indices) {
                    BlockTools(blocks, selection, library, ::replace)
                } else if (s.editing) {
                    Caption("Select a clip to move it, split it or insert after it.")
                }
            }
            if (s.phase != Phase.EDITING) {
                Spacer(Modifier.height(8.dp))
                if (s.phase == Phase.FINISHED && s.take.transcript.draft.isNotBlank()) {
                    Caption("The recording ended before the decoder released the draft. Replay with recorded rest to allow another endpoint.", Amber)
                }
                Caption("Recording cues stay hidden during a take. Use Show cue to see words observed so far.")
                if (s.take.recoveries > 0) Caption("Restored sessions · " + s.take.recoveries, Amber)
            }
        }
        if (s.phase == Phase.EDITING) {
            LibraryBrowser(library, s.editing, reveal, { reveal = it }, ::add,
                { replace(listOf(it), 0) }, Modifier.weight(.53f).fillMaxWidth())
        }
    }
}

private fun Block.title(reveal: Boolean): String = when (clip.kind) {
    ClipKind.SILENCE -> "Recorded rest"
    ClipKind.LISTENING -> "Partner · " + words.joinToString(" ") { it.text }
    ClipKind.SPEECH -> if (reveal) words.joinToString(" ") { it.text }
        else "Attempt · " + clip.id + if (bins != clip.bins) " · excerpt" else ""
}

@Composable
private fun BlockTools(
    blocks: List<Block>, index: Int, library: ConversationLibrary, edit: (List<Block>, Int) -> Unit,
) {
    val b = blocks[index]
    var splitting by remember(b, index) { mutableStateOf(false) }
    val donor = library.donor(b.clip.day)
    fun move(delta: Int) = edit(blocks.toMutableList().apply { add(index + delta, removeAt(index)) }, index + delta)
    Row(Modifier.horizontalScroll(rememberScrollState())) {
        TextButton(onClick = { move(-1) }, enabled = index > 0) { Text("Earlier") }
        TextButton(onClick = { move(1) }, enabled = index < blocks.lastIndex) { Text("Later") }
        TextButton(onClick = { edit(blocks.toMutableList().apply { add(index + 1, b) }, index + 1) }) { Text("Duplicate") }
        if (b.clip.kind == ClipKind.SPEECH && b.words.size > 1 && donor != null) {
            TextButton(onClick = { splitting = true }) { Text("Insert pause") }
        }
        TextButton(onClick = { edit(blocks.toMutableList().apply { removeAt(index) }, -1) }) { Text("Remove", color = Warning) }
    }
    if (splitting && donor != null) {
        var after by remember { mutableIntStateOf(b.words.size / 2) }
        var duration by remember { mutableIntStateOf(75) }
        AlertDialog(onDismissRequest = { splitting = false }, title = { Text("Insert recorded pause") },
            text = {
                Column {
                    Picker("Split placement", (1 until b.words.size).toList(), after, { "After word $it" }) { after = it }
                    Choices(pauseBins, duration, label = { it.seconds() }) { duration = it }
                    Caption("Rest uses recorded neural samples from the same day. Word timing only determines the edit.")
                }
            },
            confirmButton = {
                Button(onClick = {
                    splitting = false
                    edit(blocks.take(index) + b.split(after, donor, duration) + blocks.drop(index + 1), index + 1)
                }) { Text("Insert") }
            },
            dismissButton = { TextButton(onClick = { splitting = false }) { Text("Cancel") } })
    }
}

@Composable
private fun LibraryBrowser(
    library: ConversationLibrary, enabled: Boolean, reveal: Boolean, revealChanged: (Boolean) -> Unit,
    add: (Block) -> Unit, solo: (Block) -> Unit, modifier: Modifier,
) {
    var tab by rememberSaveable { mutableStateOf(LibraryTab.SPEECH) }
    var query by rememberSaveable { mutableStateOf("") }
    var duration by rememberSaveable { mutableIntStateOf(150) }
    val choices = remember(library, tab, query, reveal) {
        val source = when (tab) {
            LibraryTab.SPEECH -> library.speech
            LibraryTab.PARTNER -> library.partners
            LibraryTab.REST -> library.clips.filter { it.kind == ClipKind.SILENCE }
            LibraryTab.ISOLATED -> library.clips.filter { it.day == -1 && it.kind == ClipKind.SPEECH }
        }
        source.filter { it.matches(query, null, reveal) }
    }
    PanelBox(modifier) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            SectionTitle("Clip library", Modifier.weight(1f))
            Caption(if (reveal) "Cues visible" else "Blind search")
            Spacer(Modifier.width(10.dp))
            Switch(checked = reveal, onCheckedChange = { query = ""; revealChanged(it) }, enabled = enabled,
                modifier = Modifier.semantics { contentDescription = "Reveal attempted words in the clip library" })
        }
        Choices(LibraryTab.entries, tab, enabled, LibraryTab::title) { tab = it; query = "" }
        OutlinedTextField(query, onValueChange = { query = it }, modifier = Modifier.fillMaxWidth(),
            label = { Text(if (reveal) "Trial, date or words" else "Trial ID or recording date") },
            trailingIcon = { Caption(choices.size.toString()) }, singleLine = true)
        if (tab == LibraryTab.REST) Choices(pauseBins, duration, enabled, { it.seconds() }) { duration = it }
        if (choices.isEmpty()) Caption("No matching clips")
        LazyColumn(Modifier.weight(1f).fillMaxWidth()) {
            items(choices, key = Clip::id) { clip ->
                val b = remember(clip, duration) {
                    if (clip.kind == ClipKind.SILENCE) Block(clip, bins = duration) else Block(clip)
                }
                Row(Modifier.fillMaxWidth().padding(vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
                    Column(Modifier.weight(1f)) {
                        Text(b.title(reveal), maxLines = 1, overflow = TextOverflow.Ellipsis)
                        Caption(clip.session + " · " + b.bins.seconds() + if (reveal) " · " + clip.id else "")
                    }
                    TextButton(onClick = { solo(b) }, enabled = enabled) { Text("Solo") }
                    FilledTonalButton(onClick = { add(b) }, enabled = enabled) { Text("+") }
                }
                HorizontalDivider(color = DividerColor)
            }
        }
    }
}
