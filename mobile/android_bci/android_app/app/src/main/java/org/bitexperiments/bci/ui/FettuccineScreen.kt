package org.bitexperiments.bci.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.bitexperiments.bci.StudioState
import org.bitexperiments.bci.StudioViewModel
import org.bitexperiments.bci.data.*

@Composable
internal fun FettuccineScreen(vm: StudioViewModel, s: StudioState, settings: () -> Unit) {
    val packs = remember(s.catalog) { s.catalog.models(PackKind.FETTUCCINE) }
    val base = s.offlinePack
    val trial = s.trial
    val byDay = remember(s.corpus) { s.corpus?.trials.orEmpty().groupBy(Trial::day).toSortedMap() }
    var arm by rememberSaveable(base?.id) { mutableStateOf(Arm.ZERO) }
    val fits = remember(packs, base, trial?.day, arm) {
        if (base == null || trial == null) emptyList() else packs.filter { arm.accepts(base, it, trial.day) }
    }
    var fitted by remember(fits, trial?.day) {
        mutableStateOf(fits.firstOrNull { it.manifest.has("adapter_day") })
    }
    val compatible = base != null && trial != null && base.channels == trial.channels && base.index == trial.index
    TwoPanes(
        left = { modifier ->
            PanelBox(modifier) {
                Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    SectionTitle("FETTUCCINE · Offline")
                    Caption("Decode a full validation trial with Whisper Base or Small. Select a zero_shot base pack and compare daily adapters.")
                    Picker("Checkpoint", packs.filter { it.zeroShotBase }, base, { it.title + " · " + it.sizeLabel }, !s.busy, vm::chooseOffline)
                    CorpusPicker(vm, s)
                    if (base == null || trial == null) {
                        Button(onClick = settings, enabled = !s.busy) { Text("Load model and recordings") }
                    } else {
                        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                            Column(Modifier.weight(.44f)) {
                                Picker("Recording day", byDay.keys.toList(), trial.day, { "Day $it" }, !s.busy) {
                                    vm.chooseTrial(byDay.getValue(it).first())
                                }
                            }
                            Column(Modifier.weight(.56f)) {
                                Picker("Validation trial", byDay[trial.day].orEmpty(), trial,
                                    { it.id + " · " + it.bins.seconds() }, !s.busy, vm::chooseTrial)
                            }
                        }
                        if (!compatible) Caption("Choose a corpus with the same validation index and channel count.", Warning)
                        HorizontalDivider(color = DividerColor)
                        SectionTitle("Daily recalibration")
                        for (item in Arm.entries) {
                            val available = item == Arm.ZERO || packs.any { item.accepts(base, it, trial.day) }
                            FilterChip(arm == item, onClick = { arm = item },
                                label = { Text(item.label(base.channels) + if (available) "" else " · Missing pack") },
                                enabled = !s.busy)
                        }
                        if (arm != Arm.ZERO) {
                            Picker("Daily adapter", fits, fitted, { candidate ->
                                candidate.files.label + if (candidate.manifest.has("adapter_day"))
                                    " · Day " + candidate.manifest.getInt("adapter_day") else " · Day unlabelled"
                            }, !s.busy) { fitted = it }
                            if (fits.isEmpty()) {
                                Caption("Link the fitted pack from this checkpoint and recording day.", Amber)
                                TextButton(onClick = settings, enabled = !s.busy) { Text("Manage packs") }
                            } else if (fitted?.manifest?.has("adapter_day") != true) {
                                Caption("Older packs omit the day. Explicitly select the correct file for this recording.", Amber)
                            }
                        }
                        Button(onClick = { vm.decode(arm, fitted) },
                            enabled = !s.busy && compatible && (arm == Arm.ZERO || fitted != null)) {
                            Text("Decode on " + s.settings.backend.title)
                        }
                    }
                }
            }
        },
        right = { modifier ->
            PanelBox(modifier) {
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    SectionTitle("Compare decodes", Modifier.weight(1f))
                    Badge("Whole trial")
                }
                Spacer(Modifier.height(12.dp))
                if (trial != null) {
                    Caption("Reference · " + trial.id, Mint)
                    Text(trial.reference.ifBlank { "Reference unavailable" }, fontSize = 20.sp, lineHeight = 28.sp)
                }
                if (s.results.isEmpty()) {
                    Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                        Caption("Run zero_shot and a fitted adapter to compare their output.")
                    }
                } else {
                    Spacer(Modifier.height(20.dp))
                    Row(Modifier.fillMaxWidth().weight(1f).horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                        for (item in s.results.sortedBy { it.arm.ordinal }) ResultCard(item, base?.channels ?: CHANNELS)
                    }
                }
                Caption("WER uses the validation reference. Each new trial clears the comparison.")
            }
        },
        fraction = .36f,
    )
}

@Composable
private fun ResultCard(result: OfflineResult, channels: Int) {
    Column(Modifier.width(330.dp).fillMaxHeight().clip(RoundedCornerShape(16.dp)).background(Raised)
        .verticalScroll(rememberScrollState()).padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Badge(result.arm.label(channels))
        result.source?.let { Caption(it) }
        Text(result.text.ifBlank { "No words" }, fontSize = 20.sp, lineHeight = 28.sp)
        HorizontalDivider(color = DividerColor)
        Metric("Word error rate", result.error?.label ?: "—", Mint)
        result.error?.let { Caption(it.edits.toString() + " edits in " + it.words + " words") }
        Row(horizontalArrangement = Arrangement.spacedBy(20.dp)) {
            Metric("Encoder", result.encodeMs.ms())
            Metric("Decoder", result.decodeMs.ms())
        }
    }
}
