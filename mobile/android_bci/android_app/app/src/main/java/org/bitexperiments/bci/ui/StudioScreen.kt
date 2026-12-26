package org.bitexperiments.bci.ui

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import org.bitexperiments.bci.*
import org.bitexperiments.bci.data.CHANNELS
import org.bitexperiments.bci.data.PowerSnapshot

@Composable
internal fun StudioScreen(vm: StudioViewModel, s: StudioState, power: PowerSnapshot?, settings: () -> Unit) {
    TwoPanes(
        left = { modifier ->
            Column(modifier, verticalArrangement = Arrangement.spacedBy(12.dp)) {
                PanelBox(Modifier.fillMaxWidth().weight(.39f)) {
                    Row(Modifier.horizontalScroll(rememberScrollState()), verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                        SectionTitle("Neural activity")
                        Badge("TX · 4 × 64")
                        val prediction = s.take.result
                        Badge(if (prediction.awake) "Gate open" else "Gate closed",
                            if (prediction.awake) Mint else Muted)
                        Caption("CTC %.3g / %s".format(prediction.score, s.settings.wakeThreshold))
                        if (prediction.holdGoal > 0) Caption("Hold " + prediction.hold + " / " + prediction.holdGoal)
                    }
                    Spacer(Modifier.height(8.dp))
                    NeuralRasterCanvas(vm.raster, s, Modifier.fillMaxWidth().weight(1f))
                    Row(Modifier.fillMaxWidth().padding(top = 4.dp, start = 36.dp),
                        horizontalArrangement = Arrangement.SpaceBetween) {
                        Caption("−3 s")
                        Caption("−2 s")
                        Caption("−1 s")
                        Caption("Now")
                    }
                }
                TranscriptPane(s, Modifier.weight(.61f).fillMaxWidth())
                Transport(vm, s, power)
            }
        },
        right = { modifier -> ComposerPane(vm, s, settings, modifier) },
    )
}

@Composable
private fun Transport(vm: StudioViewModel, s: StudioState, power: PowerSnapshot?) {
    val playing = s.phase == Phase.PLAYING
    val canPlay = !s.busy && s.blocks.isNotEmpty() && s.library != null &&
        s.speech?.channels == CHANNELS && s.speech.index == s.library.index
    val total = s.totalBins
    PanelBox(Modifier.fillMaxWidth()) {
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            Text(s.take.position.seconds(), fontFamily = Mono)
            LinearProgressIndicator(
                progress = { s.take.position.toFloat() / maxOf(total, 1) },
                modifier = Modifier.weight(1f).padding(horizontal = 12.dp),
            )
            Caption(total.seconds())
        }
        Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
            verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = { if (playing) vm.pause() else vm.play() },
                enabled = canPlay || playing) { Text(s.title) }
            OutlinedButton(onClick = { vm.play(step = true) }, enabled = canPlay && s.phase != Phase.FINISHED) {
                Text("Step 320 ms")
            }
            if (s.phase != Phase.EDITING) {
                TextButton(onClick = vm::edit, enabled = !s.busy) { Text("Edit take") }
            }
            Choices(listOf(1f, 1.5f), s.speed, label = { if (it == 1f) "1×" else "1.5×" }, scrollable = false, select = vm::setSpeed)
            if (s.phase == Phase.FINISHED && s.library?.trailingRest(s.blocks) != null) {
                OutlinedButton(onClick = { vm.play(appendRest = true) }, enabled = canPlay) { Text("+10 s rest & replay") }
            }
        }
        DiagnosticsHUD(s.take.timing, power, compact = true,
            liveQwen = s.take.lastLiveQwen.takeIf { s.qwen.live },
            turnQwen = s.take.lastTurnQwen, greedyFastPaths = s.take.greedyFastPaths, escalations = s.take.escalations)
    }
}
