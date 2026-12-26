package org.bitexperiments.bci.ui

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.bitexperiments.bci.data.PowerMonitor
import org.bitexperiments.bci.data.PowerSnapshot
import org.bitexperiments.bci.data.QwenTelemetry
import org.bitexperiments.bci.data.Timing

internal fun Double?.ms() = this?.let { "%.1f ms".format(it) } ?: "—"
internal fun Int.seconds() = "%.1f s".format(this * .02)
internal fun Long.duration() = "%d:%02d".format(this / 60000, (this / 1000) % 60)

@Composable
internal fun Metric(label: String, value: String, color: Color = Primary) {
    Column {
        Caption(label)
        Text(value, color = color, fontFamily = Mono, fontSize = 15.sp, fontWeight = FontWeight.Medium, maxLines = 1)
    }
}

@Composable
internal fun DiagnosticsHUD(
    timing: Timing, power: PowerSnapshot?, compact: Boolean = false, liveQwen: QwenTelemetry? = null,
    turnQwen: QwenTelemetry? = null, greedyFastPaths: Int = 0, escalations: Int = 0,
) {
    val reading = power?.reading
    val hwm = reading?.vmHwmKiB?.let { "%.0f MiB".format(it / 1024.0) } ?: "—"
    val watts = reading?.milliwatts?.let { "%.0f mW".format(it) } ?: "—"
    val color = if ((reading?.thermalStatus ?: 0) >= 3) Warning else Mint
    Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(20.dp), verticalAlignment = Alignment.CenterVertically) {
        Metric("p50", timing.p50.ms())
        Metric("p95", timing.p95.ms())
        Metric("p99", timing.p99.ms())
        Metric("Missed deadlines", timing.deadlineMisses.toString(), if (timing.deadlineMisses > 0) Amber else Primary)
        Metric("GPU active", timing.gpuMs.ms())
        if (liveQwen != null) {
            Metric("Live calls · last update", liveQwen.liveCalls.toString())
            Metric("Margin skips", liveQwen.marginSkips.toString())
            if (liveQwen.liveQwenMs != null) {
                Metric("Last live Qwen", liveQwen.liveQwenMs.ms())
                Metric("Cached tokens", liveQwen.cacheHitTokens.toString())
                Metric("Memo", if (liveQwen.memoHit) "Hit" else "Miss", if (liveQwen.memoHit) Mint else Primary)
            }
        }
        if (escalations > 0 || greedyFastPaths > 0) {
            Metric("Greedy fast paths · take", greedyFastPaths.toString())
            Metric("Beam escalations · take", escalations.toString())
        }
        (liveQwen?.contextTurns ?: turnQwen?.contextTurns)?.let { Metric("Prior turns", it.toString()) }
        if (turnQwen != null) {
            if (turnQwen.pass2Skipped) Metric("Pass-2", "Skipped", Amber)
            if (turnQwen.unionCandidates > 0) {
                Metric("Union candidates", turnQwen.unionCandidates.toString())
                Metric("Last Pass-2", turnQwen.pass2Ms.ms())
            }
            if (turnQwen.questionScoring) Metric("End punctuation", ". or ?")
        }
        if (compact) {
            Metric("VmHWM", hwm)
            Metric("Thermal", reading?.thermalLabel ?: "—", color)
            Metric(if (reading?.externalPower == true) "Plugged in" else "Battery", watts)
        }
    }
    if (!compact) {
        Spacer(Modifier.height(12.dp))
        Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(20.dp)) {
            Metric("Peak RAM · VmHWM", hwm)
            Metric("Thermal", reading?.thermalLabel ?: "—", color)
            Metric("Headroom", reading?.thermalHeadroom?.let { "%.2f".format(it) } ?: "—")
            Metric("Battery", watts, if (reading?.externalPower == true) Amber else Primary)
            Metric("Current", reading?.currentUa?.let { "%.0f mA".format(it / 1000.0) } ?: "—")
            Metric("Voltage", reading?.voltageMv?.let { "$it mV" } ?: "—")
        }
    }
}

@Composable
internal fun SoakStatus(power: PowerSnapshot?) {
    val reading = power?.reading
    val average = power?.averageMw
    val warning = when {
        reading?.usb == true -> "USB power detected. Disconnect the cable and use wireless ADB."
        reading?.externalPower == true -> "Charging or plugged in. Disconnect external power before measuring."
        reading?.plugged == null || reading.charging == null || reading.milliwatts == null ->
            "Battery current, voltage or charging state unavailable. Soak measurement disabled."
        else -> null
    }
    if (warning != null) {
        Caption(warning, Warning)
    } else if (power != null) {
        if (average != null) {
            Caption("5 min rolling average · %.0f mW".format(average), Mint)
        } else {
            val remaining = (PowerMonitor.WINDOW_MS - power.validMs).coerceAtLeast(0)
            Caption(remaining.duration() + " until a full five-minute unplugged window", Accent)
        }
    }
}
