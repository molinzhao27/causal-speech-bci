package org.bitexperiments.bci.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.bitexperiments.bci.*
import org.bitexperiments.bci.R
import org.bitexperiments.bci.data.*
import java.io.File

internal val Background = Color(0xff06080c)
internal val Panel = Color(0xff10141b)
internal val Raised = Color(0xff1b222d)
internal val DividerColor = Color(0xff28303c)
internal val Primary = Color(0xfff0f4fa)
internal val Muted = Color(0xffa4afc0)
internal val Accent = Color(0xff83baff)
internal val Blue = Color(0xff236bdb)
internal val Amber = Color(0xffffc475)
internal val Mint = Color(0xff69daba)
internal val Warning = Color(0xffffae9d)
internal val Mono = FontFamily.Monospace

@Composable
internal fun PanelBox(
    modifier: Modifier = Modifier,
    content: @Composable ColumnScope.() -> Unit,
) {
    Surface(modifier, RoundedCornerShape(18.dp), Panel, Primary, border = BorderStroke(1.dp, DividerColor)) {
        Column(Modifier.padding(horizontal = 18.dp, vertical = 14.dp), content = content)
    }
}

@Composable
internal fun Caption(text: String, color: Color = Muted, modifier: Modifier = Modifier) {
    Text(text, modifier, color, style = MaterialTheme.typography.bodySmall, lineHeight = 18.sp)
}

@Composable
internal fun SectionTitle(text: String, modifier: Modifier = Modifier) {
    Text(text, modifier, Primary, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
}

@Composable
internal fun Badge(text: String, color: Color = Accent) {
    Text(text, Modifier.clip(CircleShape).background(color.copy(alpha = .11f)).padding(10.dp, 5.dp),
        color, style = MaterialTheme.typography.labelMedium, maxLines = 1)
}

@Composable
internal fun <T> Choices(
    choices: List<T>, current: T, enabled: Boolean = true, label: (T) -> String, scrollable: Boolean = true,
    available: (T) -> Boolean = { true }, select: (T) -> Unit,
) {
    Row(if (scrollable) Modifier.horizontalScroll(rememberScrollState()) else Modifier,
        horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        choices.forEach { option ->
            FilterChip(selected = option == current, onClick = { select(option) },
                label = { Text(label(option)) }, enabled = enabled && available(option))
        }
    }
}

@Composable
internal fun <T> Picker(
    title: String, choices: List<T>, selected: T?, label: (T) -> String, enabled: Boolean = true,
    select: (T) -> Unit,
) {
    var expanded by remember { mutableStateOf(false) }
    Caption(title)
    Box {
        OutlinedButton(
            onClick = { expanded = true }, enabled = enabled && choices.isNotEmpty(),
            shape = RoundedCornerShape(12.dp), modifier = Modifier.fillMaxWidth(),
        ) {
            val index = choices.indexOfFirst { it == selected }
            val value = when {
                index >= 0 -> label(choices[index])
                choices.isNotEmpty() -> "Select " + title.lowercase()
                else -> "No compatible folder"
            }
            Text(value, Modifier.weight(1f), maxLines = 1,
                overflow = TextOverflow.Ellipsis)
            Text("▾")
        }
        DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            choices.forEach { item ->
                DropdownMenuItem(text = { Text(label(item)) }, onClick = { expanded = false; select(item) })
            }
        }
    }
}

@Composable
internal fun TwoPanes(
    left: @Composable (Modifier) -> Unit,
    right: @Composable (Modifier) -> Unit,
    fraction: Float = .56f,
) {
    BoxWithConstraints(Modifier.fillMaxSize()) {
        if (maxWidth >= 900.dp && maxHeight >= 540.dp) {
            Row(Modifier.fillMaxSize(), horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                left(Modifier.weight(fraction).fillMaxHeight())
                right(Modifier.weight(1f - fraction).fillMaxHeight())
            }
        } else {
            Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(12.dp)) {
                left(Modifier.fillMaxWidth().height(660.dp))
                right(Modifier.fillMaxWidth().height(700.dp))
            }
        }
    }
}

@Composable
fun StudioApp(
    vm: StudioViewModel,
    state: StudioState,
    power: PowerSnapshot?,
    pickFolder: (Boolean) -> Unit,
    unlink: (String) -> Unit,
    notify: () -> Unit,
    share: (File) -> Unit,
) {
    var page by rememberSaveable { mutableStateOf(Page.STUDIO) }
    var settings by rememberSaveable { mutableStateOf(false) }
    val showSettings = {
        if (state.phase == Phase.PLAYING) vm.pause()
        settings = true
    }
    MaterialTheme(colorScheme = darkColorScheme(
        background = Background, surface = Panel, surfaceContainer = Raised,
        primary = Accent, onPrimary = Color(0xff002f63), primaryContainer = Blue, onPrimaryContainer = Color.White,
        secondaryContainer = Color(0xff1a395e), onSecondaryContainer = Color(0xffcbdeff),
        onSurface = Primary, onSurfaceVariant = Muted, outline = Color(0xff445264),
    )) {
        Surface(Modifier.fillMaxSize(), color = Background) {
            Column(Modifier.fillMaxSize().windowInsetsPadding(WindowInsets.safeDrawing)
                .padding(horizontal = 20.dp).padding(bottom = 16.dp)) {
                BoxWithConstraints(Modifier.fillMaxWidth()) {
                    val wide = maxWidth >= 1200.dp
                    val scroll = if (wide) Modifier else Modifier.horizontalScroll(rememberScrollState())
                    Row(Modifier.fillMaxWidth().heightIn(min = 70.dp).then(scroll),
                        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                        Icon(painterResource(R.drawable.ic_studio), null, Modifier.size(38.dp), tint = Color.Unspecified)
                        Text("Speech BCI Studio", fontWeight = FontWeight.SemiBold, fontSize = 21.sp)
                        Spacer(Modifier.width(12.dp))
                        Choices(Page.entries, page, enabled = !state.busy, label = Page::title, scrollable = false) {
                            if (page != it) { vm.leavePage(); page = it }
                        }
                        if (wide) Spacer(Modifier.weight(1f))
                        if (state.busy && state.work != Work.PLAY) {
                            CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp)
                            Caption(state.work?.label.orEmpty())
                        }
                        Badge("Validation only", Mint)
                        TextButton(onClick = showSettings, enabled = !state.busy || state.work == Work.PLAY) {
                            Text("Settings & packs")
                        }
                    }
                }
                val message = state.error ?: state.notice
                if (message != null) {
                    Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(Raised)
                        .padding(start = 14.dp), verticalAlignment = Alignment.CenterVertically) {
                        Text(message, Modifier.weight(1f), if (state.error != null) Warning else Accent,
                            style = MaterialTheme.typography.bodyMedium, maxLines = 3, overflow = TextOverflow.Ellipsis)
                        TextButton(onClick = vm::dismissNotice) { Text("Dismiss") }
                    }
                    Spacer(Modifier.height(10.dp))
                }
                Box(Modifier.weight(1f)) {
                    when (page) {
                        Page.STUDIO -> StudioScreen(vm, state, power, showSettings)
                        Page.OFFLINE -> FettuccineScreen(vm, state, showSettings)
                        Page.BENCHMARK -> BenchmarkScreen(vm, state, power, showSettings, share)
                    }
                }
            }
        }
        if (settings) SettingsSheet(vm, state, { settings = false },
            { copy -> settings = false; pickFolder(copy) }, unlink, notify)
    }
}

@Composable
internal fun CorpusPicker(vm: StudioViewModel, s: StudioState) {
    val entries = buildList<File?> {
        if (s.library != null) add(null)
        addAll(s.catalog.corpora)
    }
    Picker("Validation corpus", entries, s.corpusFile,
        label = { file -> file?.let { it.parentFile?.name + " / " + it.name } ?: "Conversation · T15 validation" },
        enabled = !s.busy, select = vm::selectCorpus)
    if (s.corpusFile == null && s.library != null) Caption("Using full speech clips from the conversation pack.")
}
