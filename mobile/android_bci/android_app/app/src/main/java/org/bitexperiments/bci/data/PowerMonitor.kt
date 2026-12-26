package org.bitexperiments.bci.data

import org.json.JSONObject
import kotlin.math.abs

data class PowerReading(
    val elapsedMs: Long,
    val currentRaw: Int?,
    val voltageMv: Int?,
    val plugged: Int?,
    val charging: Boolean?,
    val thermalStatus: Int?,
    val thermalHeadroom: Double?,
    val vmHwmKiB: Long?,
    val chargeCounterUah: Int? = null,
    val screenOn: Boolean = true,
    private val unitOverride: String? = null,
) {
    val usb get() = plugged != null && plugged and 2 != 0
    val externalPower get() = (plugged != null && plugged != 0) || charging == true
    // Some Samsung firmware supplies mA for CURRENT_NOW. A screen-on
    // tablet drawing under 20 mA is implausible. Keep its signed raw value.
    val currentUnit: String get() = when {
        currentRaw == null || currentRaw == 0 || currentRaw == Int.MIN_VALUE -> "invalid"
        unitOverride != null -> unitOverride
        plugged == 0 && charging == false && screenOn && abs(currentRaw) < 20_000 -> "mA"
        else -> "uA"
    }
    val currentUa: Int? get() = when (currentUnit) {
        "mA" -> currentRaw?.times(1000)
        "uA" -> currentRaw
        else -> null
    }
    val milliwatts: Double? get() {
        val current = currentUa?.takeUnless { it == Int.MIN_VALUE } ?: return null
        val volts = voltageMv?.takeIf { it > 0 } ?: return null
        // uA × mV = nW. Avoid signed 32-bit overflow. Keep the raw sign in reports.
        return abs(current.toDouble() * volts / 1_000_000.0)
    }
    val thermalLabel get() = listOf("Nominal", "Light", "Moderate", "Severe", "Critical", "Emergency", "Shutdown")
        .getOrNull(thermalStatus ?: -1) ?: "Unavailable"
}

data class PowerSnapshot(
    val reading: PowerReading,
    val validMs: Long,
    val averageMw: Double?,
    val interrupted: Boolean,
    val runAverageMw: Double? = null,
    val counterAverageUa: Double? = null,
    val counterConsistent: Boolean? = null,
) {
    fun json() = JSONObject().apply {
        put("elapsed_ms", reading.elapsedMs)
        put("current_raw", reading.currentRaw ?: JSONObject.NULL)
        put("current_unit", reading.currentUnit)
        put("current_ua", reading.currentUa ?: JSONObject.NULL)
        put("screen_on", reading.screenOn)
        put("charge_counter_uah", reading.chargeCounterUah ?: JSONObject.NULL)
        put("counter_average_ua", counterAverageUa ?: JSONObject.NULL)
        put("counter_consistent", counterConsistent ?: JSONObject.NULL)
        put("voltage_mv", reading.voltageMv ?: JSONObject.NULL)
        put("power_mw", reading.milliwatts ?: JSONObject.NULL)
        put("plugged", reading.plugged ?: JSONObject.NULL)
        put("charging", reading.charging ?: JSONObject.NULL)
        put("thermal_status", reading.thermalStatus ?: JSONObject.NULL)
        put("thermal_headroom", reading.thermalHeadroom ?: JSONObject.NULL)
        put("vm_hwm_kib", reading.vmHwmKiB ?: JSONObject.NULL)
        put("continuous_unplugged_ms", validMs)
        put("unplugged_5min_average_mw", averageMw ?: JSONObject.NULL)
        put("unplugged_run_average_mw", runAverageMw ?: JSONObject.NULL)
        put("soak_interrupted", interrupted)
    }
}

/** Time-weighted, rolling five-minute average. One charging observation or a
 * sensor outage invalidates the window, including after a wall-clock jump. */
class PowerMonitor {
    private data class Point(val ms: Long, val mw: Double, val ua: Double)
    private data class Counter(val ms: Long, val uah: Int, val integral: Double)
    private var baseline: Counter? = null
    private var areaMw = 0.0
    private var areaUa = 0.0
    private var screenOnUnit: String? = null
    private val points = ArrayDeque<Point>()
    private var interrupted = false
    private var start = -1L

    @Synchronized fun reset() {
        invalidate()
        interrupted = false
    }

    @Synchronized fun invalidate() {
        points.clear()
        interrupted = true
        start = -1
        areaMw = 0.0
        areaUa = 0.0
        baseline = null
        screenOnUnit = null
    }

    @Synchronized fun observe(raw: PowerReading): PowerSnapshot {
        val now = raw.elapsedMs
        if (points.isNotEmpty() && now - points.last().ms !in 0..MAX_GAP_MS) invalidate()
        // Carry a screen-on inference across screen-off periods. Without
        // one, a small off-screen reading cannot establish the firmware unit.
        val value = if (!raw.screenOn && raw.plugged == 0 &&
            abs(raw.currentRaw?.toLong() ?: 0L) < 20_000) {
            raw.copy(unitOverride = screenOnUnit ?: "invalid")
        } else raw
        val mw = value.milliwatts
        if (value.plugged != 0 || value.charging != false || mw == null) {
            invalidate()
            return PowerSnapshot(value, 0, null, interrupted)
        }
        if (value.screenOn) screenOnUnit = value.currentUnit
        if (start < 0) start = now
        val point = Point(now, mw, abs(requireNotNull(value.currentUa).toDouble()))
        if (points.lastOrNull()?.ms == now) {
            val replaced = points.removeLast()
            points.lastOrNull()?.let { previous ->
                areaMw -= (now - previous.ms) * (previous.mw + replaced.mw) / 2
                areaUa -= (now - previous.ms) * (previous.ua + replaced.ua) / 2
            }
        }
        points.lastOrNull()?.let { previous ->
            areaMw += (now - previous.ms) * (previous.mw + point.mw) / 2
            areaUa += (now - previous.ms) * (previous.ua + point.ua) / 2
        }
        points.addLast(point)

        // The charge counter is in uAh and often advances in coarse steps.
        // Compare integrated magnitudes only after a meaningful change. A
        // tenfold margin tolerates quantization but detects a 1000x unit error.
        var counterUa: Double? = null
        value.chargeCounterUah?.let { charge ->
            val first = baseline
            if (first == null) baseline = Counter(now, charge, areaUa)
            else if (now - first.ms >= 60_000 && abs(first.uah.toLong() - charge) >= 500) {
                val dt = now - first.ms
                val measured = (first.uah.toLong() - charge) * 3_600_000.0 / dt
                counterUa = measured
                val inferred = (areaUa - first.integral) / dt
                if (measured <= 0 || inferred / measured !in 0.1..10.0) {
                    invalidate()
                    return PowerSnapshot(value.copy(unitOverride = "invalid"), 0, null, true,
                        counterAverageUa = measured, counterConsistent = false)
                }
            }
        }
        val cutoff = now - WINDOW_MS
        while (points.size > 1 && points[1].ms <= cutoff) points.removeFirst()
        var average: Double? = null
        if (now - start >= WINDOW_MS && points.size > 1) {
            var area = 0.0
            for (i in 1 until points.size) {
                val a = points[i - 1]
                val b = points[i]
                val left = maxOf(cutoff, a.ms)
                val interpolated = a.mw + (b.mw - a.mw) * (left - a.ms) / (b.ms - a.ms)
                area += (b.ms - left) * (interpolated + b.mw) / 2
            }
            average = area / WINDOW_MS
        }
        return PowerSnapshot(value, now - start, average, interrupted,
            if (now > start && !interrupted) areaMw / (now - start) else null, counterUa, counterUa?.let { true })
    }

    companion object {
        const val WINDOW_MS = 300_000L
        const val MAX_GAP_MS = 30_000L
        fun parseVmHwm(lines: Sequence<String>): Long? =
            lines.firstOrNull { it.startsWith("VmHWM:") }?.substringAfter(':')?.trim()
                ?.substringBefore(' ')?.toLongOrNull()?.takeIf { it > 0 }
    }
}
