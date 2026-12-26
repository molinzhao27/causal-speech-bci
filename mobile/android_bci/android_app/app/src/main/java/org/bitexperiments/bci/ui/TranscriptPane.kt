package org.bitexperiments.bci.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.bitexperiments.bci.Phase
import org.bitexperiments.bci.StudioState
import org.bitexperiments.bci.data.Message
import org.bitexperiments.bci.data.Transcript

@Composable
internal fun TranscriptPane(state: StudioState, modifier: Modifier = Modifier) {
    val record = state.take.transcript
    val list = rememberLazyListState()
    val finished = state.phase == Phase.FINISHED
    val hasDraft = record.draft.isNotBlank()
    var reveal by remember(state.phase == Phase.EDITING) { mutableStateOf(false) }
    LaunchedEffect(record.messages, record.draft) {
        val target = record.messages.size + if (hasDraft) 1 else 0
        if (target > 0) list.animateScrollToItem(target - 1)
    }
    PanelBox(modifier) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            SectionTitle("Conversation")
            Spacer(Modifier.width(10.dp))
            Badge(record.releaseCount.toString() + " released", Mint)
            Spacer(Modifier.weight(1f))
            if (record.references.isNotEmpty()) {
                TextButton(onClick = { reveal = !reveal }) { Text(if (reveal) "Hide cue" else "Show cue") }
            }
        }
        if (reveal && record.references.isNotEmpty()) {
            Caption("Observed cue · " + record.references.joinToString(" "), Amber)
        }
        if (record.messages.isEmpty() && !hasDraft) {
            Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Text(when (state.phase) {
                        Phase.EDITING -> "Ready for a take"
                        Phase.FINISHED -> "No words released"
                        else -> if (state.take.result.awake) "Decoding…" else "Listening for speech…"
                    }, color = Primary, fontSize = 18.sp)
                    Caption("Stable words appear in white. Draft words appear in blue.")
                }
            }
        } else {
            LazyColumn(Modifier.weight(1f).fillMaxWidth(), state = list,
                contentPadding = PaddingValues(vertical = 10.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                items(record.messages.size + if (hasDraft) 1 else 0) { index ->
                    if (hasDraft && index == record.draftIndex) DraftBubble(record, finished)
                    else Bubble(record.messages[if (hasDraft && index > record.draftIndex) index - 1 else index])
                }
            }
        }
        HorizontalDivider(color = DividerColor)
        Row(Modifier.padding(top = 8.dp).horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(20.dp)) {
            Metric("Live WER", record.liveWer.label)
            Metric("Released WER", record.releasedWer.label)
            Metric("Displayed WER", record.displayedWer.label)
            Metric("Reference words", record.references.size.toString())
            record.lastReleaseWer?.let { Metric("At last release", it.label) }
        }
    }
}

@Composable
private fun Bubble(message: Message) {
    val partner = message.partnerBlock != null
    val revision = message.revision
    Row(Modifier.fillMaxWidth(), horizontalArrangement = if (partner) Arrangement.Start else Arrangement.End) {
        Column(Modifier.widthIn(max = 520.dp).clip(RoundedCornerShape(16.dp))
            .background(if (partner) Amber.copy(alpha = .10f) else Raised)
            .padding(horizontal = 16.dp, vertical = 10.dp)) {
            val title = if (partner) "Partner" else "Released · " + message.endpoint.orEmpty()
            Caption(title + "   " + message.bin.seconds(), if (partner) Amber else Mint)
            Text(message.text, fontSize = 21.sp, lineHeight = 28.sp)
            if (revision != null) {
                Spacer(Modifier.height(6.dp))
                val changed = message.text != message.original
                Badge("Qwen3.5 · " + (if (changed) "Revised" else "Kept live") + " · " + revision.totalMs.ms())
                if (changed) Caption("Live · " + message.original)
            }
        }
    }
}

@Composable
private fun DraftBubble(record: Transcript, finished: Boolean) {
    val words = remember(record.draft) { record.draft.split(' ') }
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.End) {
        Column(Modifier.widthIn(max = 520.dp).clip(RoundedCornerShape(16.dp))
            .background(Blue.copy(alpha = .19f)).padding(horizontal = 16.dp, vertical = 10.dp)) {
            Caption(if (finished) "Unreleased draft · recording ended" else "Live draft", Accent)
            Text(buildAnnotatedString {
                words.forEachIndexed { i, word ->
                    if (i > 0) append(' ')
                    withStyle(SpanStyle(color = if (i < record.stable) Primary else Accent)) { append(word) }
                }
            }, fontSize = 21.sp, lineHeight = 28.sp)
        }
    }
}
