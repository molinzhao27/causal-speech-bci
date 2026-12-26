package org.bitexperiments.bci.ui

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import org.bitexperiments.bci.*
import org.bitexperiments.bci.data.*

@OptIn(ExperimentalMaterial3Api::class)
@Composable
internal fun SettingsSheet(
    vm: StudioViewModel,
    s: StudioState,
    dismiss: () -> Unit,
    pick: (Boolean) -> Unit,
    unlink: (String) -> Unit,
    notify: () -> Unit,
) {
    val options = s.settings
    val enabled = s.editing
    ModalBottomSheet(
        onDismissRequest = dismiss, containerColor = Panel, sheetMaxWidth = 860.dp,
        sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true),
    ) {
        Row(Modifier.fillMaxWidth().padding(horizontal = 24.dp), verticalAlignment = Alignment.CenterVertically) {
            Text("Studio settings", Modifier.weight(1f), style = MaterialTheme.typography.headlineSmall)
            TextButton(onClick = dismiss) { Text("Done") }
        }
        Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState())
            .padding(horizontal = 24.dp).padding(bottom = 32.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            if (!enabled) Caption("Return to the editor to change models or decoding settings between takes.", Amber)
            if (s.error != null) Caption(s.error, Warning)
            if (s.notice != null) Caption(s.notice, Accent)
            SectionTitle("Model folders")
            Caption("Link a model on microSD without copying its weights. Recordings and trial files are always imported into app storage.")
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(onClick = { pick(false) }, enabled = enabled) { Text("Link folder") }
                OutlinedButton(onClick = { pick(true) }, enabled = enabled) { Text("Import copy") }
                TextButton(onClick = { vm.refresh() }, enabled = enabled) { Text("Rescan") }
            }
            Caption("Auto-discovery includes internal files/packs and app-specific external storage. Select each folder that contains a manifest.")
            if (s.catalog.issues.isNotEmpty()) s.catalog.issues.forEach { Caption(it, Warning) }
            Picker("Speech model", s.catalog.models(PackKind.SIRLOIN), s.speech, { it.title }, enabled) {
                vm.changeSettings(options, it)
            }
            s.speech?.let {
                Caption(it.sizeLabel + " · " + it.channels + " channels · 0 ms lookahead · " + it.checkpoint.take(12))
            }
            if (s.catalog.recordings.isNotEmpty()) Picker(
                "Conversation library", s.catalog.recordings, s.library?.binary?.parentFile, { it.name }, enabled,
                vm::selectRecordings,
            )
            HorizontalDivider(Modifier.padding(vertical = 8.dp), color = DividerColor)
            SectionTitle("Decoder")
            if (!s.canUseVulkan) Caption("Vulkan is unavailable on this device or build. CPU decoding is selected.", Amber)
            val available: (Backend) -> Boolean = { it == Backend.CPU || s.canUseVulkan }
            Caption("Backend")
            Choices(Backend.entries, options.backend, enabled, Backend::title, available = available) {
                vm.changeSettings(options.copy(backend = it, enableCoopmat = options.enableCoopmat && it == Backend.VULKAN))
            }
            Caption("Closed-gate backend")
            Choices(Backend.entries, options.closedGate, enabled, Backend::title, available = available) {
                vm.changeSettings(options.copy(closedGate = it))
            }
            Caption("Search · 48 tokens per update")
            Choices(listOf(1, 3, 8), options.beam, enabled, { if (it == 1) "Greedy" else "Beam-$it" }) {
                vm.changeSettings(options.copy(beam = it))
            }
            Caption("Display policy")
            Choices(Policy.entries, options.policy, enabled, Policy::title) { vm.changeSettings(options.copy(policy = it)) }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("Vulkan cooperative matrices", Modifier.weight(1f))
                Switch(checked = options.enableCoopmat, onCheckedChange = {
                    vm.changeSettings(options.copy(enableCoopmat = it))
                }, enabled = enabled && options.backend == Backend.VULKAN,
                    modifier = Modifier.semantics { contentDescription = "Enable cooperative matrices" })
            }
            Caption("Off by default. When enabled, the Vulkan backend checks device support before use.")
            Caption("Wake gate · Current threshold " + options.wakeThreshold)
            val calibrated = s.speech?.calibratedThreshold
            var custom by remember(s.speech?.id, options.wakeThreshold) { mutableStateOf(options.wakeThreshold.toString()) }
            val number = custom.toFloatOrNull()?.takeIf { it > 0f && it <= 1f }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                FilterChip(options.wakeThreshold == Settings.FIXED_GATE,
                    onClick = { vm.changeSettings(options.copy(wakeThreshold = Settings.FIXED_GATE)) },
                    enabled = enabled, label = { Text("Fixed 0.35") })
                if (calibrated != null) FilterChip(options.wakeThreshold == calibrated,
                    onClick = { vm.changeSettings(options.copy(wakeThreshold = calibrated)) },
                    enabled = enabled, label = { Text("Calibrated %.3g".format(calibrated)) })
                OutlinedTextField(custom, onValueChange = { custom = it }, enabled = enabled,
                    label = { Text("Custom threshold") }, isError = number == null, singleLine = true,
                    modifier = Modifier.weight(1f))
                TextButton(enabled = enabled && number != null && number != options.wakeThreshold,
                    onClick = { number?.let { vm.changeSettings(options.copy(wakeThreshold = it)) } }) {
                    Text("Apply")
                }
            }
            if (number == null) Caption("Enter a threshold greater than zero and at most one.", Warning)
            Caption("Pause hold")
            Choices(listOf(true, false), options.longHold, enabled,
                { if (it) "Long pause hold" else "Short" }) { vm.changeSettings(options.copy(longHold = it)) }
            Caption(if (options.longHold)
                "12 stable EOS updates or 24 inactive updates. A single word supported by one active arrival gets up to 48 quiet updates."
                else "5 stable EOS or 8 quiet updates. A hesitation may split a sentence.")
            HorizontalDivider(Modifier.padding(vertical = 8.dp), color = DividerColor)
            Row(verticalAlignment = Alignment.CenterVertically) {
                SectionTitle("Turn-End LM Rescore", Modifier.weight(1f))
                Switch(checked = s.lmEnabled, onCheckedChange = { vm.setLm(it) }, enabled = enabled && s.lm != null,
                    modifier = Modifier.semantics { contentDescription = "Enable turn-end language model rescoring" })
            }
            if (s.lmPacks.isEmpty()) {
                Caption("Link a compatible Qwen3.5 Base pack in linear layout (0.8B, 2B, 4B or 9B) to score turns.")
            } else Picker("Language model", s.lmPacks, s.lm,
                { it.title + " · " + it.sizeLabel + if (it.model.contains("0.8B")) " · Beam-8" else " · Beam-16" },
                enabled) { vm.setLm(s.lmEnabled, it) }
            Caption("Qwen can revise a released turn. Revisions can introduce errors. Turning this off frees the extra buffers.")
            if (s.lm != null) {
                FilledTonalButton(onClick = vm::applyLowFlickerPreset, enabled = enabled) {
                    Text("Low-Flicker Qwen Preset")
                }
                Caption("Enables live Beam-3 with λ 0.30, hysteresis 2.00 and acoustic margin 1.5.")
            }
            if (s.lmEnabled) {
                QwenControls(s.qwen, options.beam, enabled, vm::setQwen, vm::setLiveQwenMargin)
                TurnOptions(s.qwen, s.lm?.id, s.speech?.pass2Available == true, enabled, vm::setQwen)
            }
            if (s.catalog.linkedFolders.isNotEmpty()) {
                SectionTitle("Linked folders")
                s.catalog.linkedFolders.forEach { (id, label) ->
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(label, Modifier.weight(1f))
                        TextButton(onClick = { unlink(id) }, enabled = enabled) { Text("Unlink") }
                    }
                }
            }
            HorizontalDivider(Modifier.padding(vertical = 8.dp), color = DividerColor)
            TextButton(onClick = notify) { Text("Allow playback notifications") }
            Caption("Imports, playback and benchmarks keep running in the foreground service when the screen turns off. Stop them from the notification.")
            var details by remember { mutableStateOf(false) }
            TextButton(onClick = { details = !details }) { Text(if (details) "Hide device capabilities" else "Device capabilities") }
            if (details) Text(s.capabilities.ifBlank { "Unavailable" }, fontFamily = Mono,
                style = MaterialTheme.typography.bodySmall)
        }
    }
}

@Composable
private fun QwenControls(
    qwen: QwenSettings, beam: Int, enabled: Boolean,
    change: (QwenSettings) -> Unit, setMargin: (Double) -> Unit,
) {
    QwenSwitch("Incremental Qwen Prefix Cache", qwen.incremental, enabled) {
        change(qwen.copy(incremental = it))
    }
    Caption("Reuse committed words for turn-end scoring. With live scoring off, the cache warms just before release.")
    SectionTitle("Live drafts")
    val adaptive = qwen.escalationBeam > 0
    val liveTitle = if (adaptive) "Live Incremental Qwen (adaptive)" else "Live Incremental Qwen (Beam-3)"
    QwenSwitch(liveTitle, qwen.live, enabled && (beam == 3 || adaptive)) {
        change(qwen.copy(live = it, escalationBeam = if (it) qwen.escalationBeam else 0))
    }
    Caption("Adaptive Beam Escalation")
    Choices(listOf(0, 3, 5, 8), qwen.escalationBeam, enabled, { if (it == 0) "Off" else "Beam-$it" }) {
        change(qwen.copy(escalationBeam = it, live = it > 0 || (qwen.live && beam == 3)))
    }
    if (adaptive) {
        Caption("Run Greedy first. Use the selected beam if a draft token exceeds this log loss.")
        Choices(listOf(.25, .5, 1.0, 1.5), qwen.escalationMargin, enabled, { "$it nats" }) {
            change(qwen.copy(escalationMargin = it))
        }
    } else if (beam != 3) {
        Caption("Select Beam-3 or enable adaptive search for live rescoring.")
    } else {
        Caption("Qwen can revise the draft during replay. Live and turn-end scoring can share the same cache.")
    }
    if (qwen.live) {
        QwenSwitch("Delay terminal collection", qwen.delayTerminalCollection, enabled) {
            change(qwen.copy(delayTerminalCollection = it))
        }
        Caption("Wait for the first nonempty acoustic draft before collecting alternatives.")
        Caption("Language model weight · λ")
        Choices(listOf(.30, .45, .60), qwen.lambda, enabled, { "%.2f".format(it) }) {
            change(qwen.copy(lambda = it))
        }
        Caption("Rewrite threshold · Higher values reduce flicker but may delay corrections.")
        Choices(listOf(.15, .5, 1.0, 1.5, 2.0), qwen.hysteresis, enabled,
            { if (it == .15) "0.15 · Default" else it.toString() }) {
            change(qwen.copy(hysteresis = it))
        }
        QwenSwitch("Score at word boundaries only", qwen.wordBoundaryOnly, enabled) {
            change(qwen.copy(wordBoundaryOnly = it))
        }
        Caption("Skip repeated Qwen calls while the last word is still forming.")
        Caption("Acoustic margin")
        Choices(listOf(0.0, .5, 1.5, 3.0), qwen.marginThreshold, enabled,
            { if (it == 0.0) "Margin off" else "$it nats" }, select = setMargin)
        Caption("Skip live scoring when all texts agree or Whisper leads by at least this many log-probability units. Higher values skip fewer calls.")
    }
}

@Composable
private fun TurnOptions(
    qwen: QwenSettings, modelId: String?, pass2: Boolean, enabled: Boolean, change: (QwenSettings) -> Unit,
) {
    SectionTitle("Language and turn endings")
    QwenSwitch("Truecasing and question punctuation", qwen.truecaseAndQuestion, enabled) {
        change(qwen.copy(truecaseAndQuestion = it))
    }
    Caption("Score names with their usual capitalization and try both a period and a question mark at release.")
    if (qwen.truecaseAndQuestion) {
        var draft by remember(modelId, qwen.userLexicon) { mutableStateOf(qwen.userLexicon.joinToString("\n")) }
        val names = remember(draft) { draft.lineSequence().map(String::trim).filter(String::isNotEmpty).toList() }
        val valid = remember(names) { QwenSettings.validLexicon(names) }
        OutlinedTextField(draft, onValueChange = { draft = it }, label = { Text("User Proper-Noun Lexicon") },
            placeholder = { Text("Dr. Patel\nSan Jose\nTylenol") }, modifier = Modifier.fillMaxWidth(),
            minLines = 2, maxLines = 5, enabled = enabled, isError = !valid)
        if (valid) Caption("One name or phrase per line. The longest matching phrase takes precedence.")
        else Caption("Use up to 4,096 names with no control characters and at most 256 UTF-8 bytes each.", Warning)
        TextButton(enabled = enabled && valid && names != qwen.userLexicon,
            onClick = { change(qwen.copy(userLexicon = names)) }) { Text("Apply names") }
    }
    QwenSwitch("Keep digits in displayed text", qwen.preserveDigits, enabled) {
        change(qwen.copy(preserveDigits = it))
    }
    Caption("Cross-Turn Context")
    Choices(listOf(0, 1, 2), qwen.crossTurnContextTurns, enabled,
        { when (it) { 0 -> "Off"; 1 -> "1 turn"; else -> "2 turns" } }) {
        change(qwen.copy(crossTurnContextTurns = it))
    }
    Caption("Only finalized speech from this take is available to Qwen. Starting over clears the history.")
    Caption("Pass-2 Union Turn Rescore")
    Choices(listOf(0, 8, 16), qwen.pass2UnionBeam, enabled && pass2,
        { if (it == 0) "Off" else "Beam-$it" }) { change(qwen.copy(pass2UnionBeam = it)) }
    if (!pass2) Caption("Choose a dual-mode speech pack to add a bidirectional pass at release.")
    if (qwen.pass2UnionBeam > 0) {
        Caption("Pass-2 weight · The remaining weight goes to the causal decoder.")
        Choices(listOf(.25, .50, .75), qwen.pass2Weight, enabled, { "%.0f%%".format(it * 100) }) {
            change(qwen.copy(pass2Weight = it))
        }
    }
}

@Composable
private fun QwenSwitch(title: String, checked: Boolean, enabled: Boolean, change: (Boolean) -> Unit) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(title, Modifier.weight(1f))
        Switch(checked = checked, onCheckedChange = change, enabled = enabled,
            modifier = Modifier.semantics { contentDescription = title })
    }
}
