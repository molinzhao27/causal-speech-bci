package org.bitexperiments.bci.ui

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.selection.toggleable
import androidx.compose.ui.semantics.Role
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import org.bitexperiments.bci.*
import org.bitexperiments.bci.data.*
import java.io.File

private enum class ClockMode(val label: String) {
    PACED("320 ms paced"), UNPACED("Unpaced"), SOAK("Battery soak"),
}

@Composable
internal fun BenchmarkScreen(
    vm: StudioViewModel, s: StudioState, power: PowerSnapshot?, settings: () -> Unit, share: (File) -> Unit,
) {
    var clock by rememberSaveable { mutableStateOf(ClockMode.PACED) }
    var selected by rememberSaveable { mutableIntStateOf(1 shl BenchMode.GREEDY.ordinal) }
    var soakMinutes by rememberSaveable { mutableIntStateOf(5) }
    fun available(mode: BenchMode) = when (mode) {
        BenchMode.LM -> s.lmEnabled
        BenchMode.PASS2 -> s.speech?.pass2Available == true
        else -> true
    }
    val modes = BenchMode.entries.filterTo(linkedSetOf()) {
        (selected and (1 shl it.ordinal)) != 0 && available(it)
    }
    val soak = clock == ClockMode.SOAK
    val running = s.work == Work.BENCHMARK
    val progress = s.benchmark
    val battery = power?.reading
    val batteryReady = battery?.plugged == 0 && battery.charging == false && battery.milliwatts != null
    val hasStream = modes.any { it == BenchMode.GREEDY || it == BenchMode.BEAM3 || it == BenchMode.BEAM8 }
    val model = s.speech
    val corpus = s.corpus
    val incompatibility = remember(model, corpus) {
        if (model == null || corpus == null) "Select matching model and validation folders before starting."
        else runCatching { corpus.match(model) }.exceptionOrNull()?.message
    }
    val compatible = incompatibility == null
    var stopping by remember(running) { mutableStateOf(false) }
    TwoPanes(
        left = { modifier ->
            PanelBox(modifier) {
                Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    SectionTitle("Validation benchmark")
                    Caption("SIRLOIN · " + s.settings.backend.title + " · Closed gate on " + s.settings.closedGate.title)
                    Picker("Speech model", s.catalog.models(PackKind.SIRLOIN), model, { it.title }, s.editing) {
                        vm.changeSettings(s.settings, it)
                    }
                    CorpusPicker(vm, s)
                    if (incompatibility != null) Caption(incompatibility, Amber)
                    if (model == null || corpus == null) {
                        Button(onClick = settings, enabled = !s.busy) { Text("Manage folders") }
                    } else {
                        Caption(corpus.trials.size.toString() + " trials · " + corpus.flushBins + " flush bins · " +
                            corpus.maxTokens + " token limit")
                    }
                    HorizontalDivider(color = DividerColor)
                    SectionTitle("Acquisition clock")
                    Choices(ClockMode.entries, clock, !s.busy, ClockMode::label) { clock = it }
                    if (soak) {
                        Text("Unplugged Wireless-ADB Battery Soak")
                        Choices(listOf(5, 30), soakMinutes, !s.busy, { "$it minutes" }) { soakMinutes = it }
                        Caption("Unplug USB. Replay stops after the first trial that reaches the chosen duration. Charging interrupts the measurement.")
                        SoakStatus(power)
                    } else {
                        Caption(if (clock == ClockMode.PACED) "Replay 16 bins every 320 ms." else "Run the cohort as fast as the backend allows.")
                    }
                    SectionTitle("Search and revision")
                    for (mode in BenchMode.entries) {
                        val bit = 1 shl mode.ordinal
                        val enabled = !s.busy && available(mode)
                        Row(Modifier.fillMaxWidth().heightIn(min = 48.dp).toggleable(
                            value = mode in modes, enabled = enabled, role = Role.Checkbox,
                            onValueChange = { selected = selected xor bit },
                        ), verticalAlignment = Alignment.CenterVertically) {
                            Checkbox(checked = mode in modes, onCheckedChange = null,
                                enabled = enabled, modifier = Modifier.padding(horizontal = 12.dp))
                            Text(mode.label)
                            if (!available(mode)) Caption(if (mode == BenchMode.PASS2)
                                " · Unavailable for this pack" else " · Enable in settings")
                        }
                    }
                    if (modes.size > 1) Caption("Chunk times include the selected searches together. Select one search to measure it alone.")
                    if (!hasStream) Caption("Choose at least one streaming search.", Amber)
                    if (running) {
                        OutlinedButton(onClick = { vm.pause(); stopping = true }, enabled = !stopping) {
                            Text(if (stopping) "Stopping after this trial…" else "Stop after trial")
                        }
                    } else Button(
                        onClick = { vm.benchmark(BenchmarkOptions(clock != ClockMode.UNPACED, soak, modes, soakMinutes * 60_000L)) },
                        enabled = !s.busy && compatible && hasStream && (!soak || batteryReady),
                    ) { Text("Run validation") }
                }
            }
        },
        right = { modifier ->
            PanelBox(modifier) {
                Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(16.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        SectionTitle("Diagnostics", Modifier.weight(1f))
                        Badge(when {
                            running -> "Running"
                            progress.completed -> "Complete"
                            progress.total > 0 -> "Partial"
                            else -> "Idle"
                        }, if (progress.completed) Mint else Accent)
                    }
                    if (progress.total > 0) {
                        LinearProgressIndicator(progress = { progress.done.toFloat() / progress.total }, modifier = Modifier.fillMaxWidth())
                        Caption("Pass " + progress.pass + " · " + progress.done + " / " + progress.total + " trials · " +
                            progress.current + " · " + progress.elapsedMs.duration())
                    }
                    DiagnosticsHUD(progress.timing, power)
                    Caption("Chunk latency excludes paced waits. GPU time is cumulative where driver timestamps are available. A dash means no measurement.")
                    HorizontalDivider(color = DividerColor)
                    if (progress.scores.isNotEmpty()) {
                        SectionTitle("Word error rate by search")
                        for ((mode, row) in progress.scores) {
                            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                                Text(mode.label, Modifier.weight(1f))
                                Caption(row.error.edits.toString() + " edits / " + row.error.words + " words  ·  ")
                                Text(row.error.label, fontFamily = Mono, color = Mint)
                            }
                        }
                        Caption("Each trial contributes its reference word count. Repeated soak passes are included.")
                        HorizontalDivider(color = DividerColor)
                    }
                    SectionTitle("Battery and thermal state")
                    SoakStatus(power)
                    Caption("Battery power is the magnitude of measured current × voltage for the entire tablet. External power invalidates an unplugged sample.")
                    if (progress.soak && !running && progress.total > 0) {
                        Caption(if (progress.soakValid) "Timed soak complete. Both averages are in the report." else "Soak incomplete or interrupted.",
                            if (progress.soakValid) Mint else Warning)
                    }
                    HorizontalDivider(color = DividerColor)
                    SectionTitle("JSON report")
                    val report = progress.file
                    if (report == null) Caption("Reports are saved privately during a run and when it stops.")
                    else {
                        Caption(report.name)
                        Caption("Reports can include reference text, decoded words, trial IDs and battery measurements. Share only with an authorized recipient.", Amber)
                        OutlinedButton(onClick = { share(report) }, enabled = !s.busy) { Text("Share JSON") }
                    }
                }
            }
        },
        fraction = .39f,
    )
}
