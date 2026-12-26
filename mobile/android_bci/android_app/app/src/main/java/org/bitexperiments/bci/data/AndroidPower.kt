package org.bitexperiments.bci.data

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.PowerManager
import android.os.SystemClock
import java.io.File

class AndroidPower(private val context: Context) {
    private val battery = context.getSystemService(BatteryManager::class.java)
    private val power = context.getSystemService(PowerManager::class.java)
    private var headroom: Double? = null
    private var lastThermal = -10_000L

    // Called off the UI thread. A slow native benchmark cannot stall this sample clock.
    @Synchronized fun read(): PowerReading {
        val now = SystemClock.elapsedRealtime()
        val status = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val voltage = status?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, -1)?.takeIf { it > 0 }
        val plugged = status?.getIntExtra(BatteryManager.EXTRA_PLUGGED, -1)?.takeIf { it >= 0 }
        val charging = when (status?.getIntExtra(BatteryManager.EXTRA_STATUS, -1)) {
            BatteryManager.BATTERY_STATUS_CHARGING -> true
            BatteryManager.BATTERY_STATUS_FULL -> plugged?.let { it != 0 }
            BatteryManager.BATTERY_STATUS_DISCHARGING, BatteryManager.BATTERY_STATUS_NOT_CHARGING -> false
            else -> null
        }
        val current = battery?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
            ?.takeUnless { it == Int.MIN_VALUE }
        val charge = battery?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER)
            ?.takeIf { it > 0 }
        if (now - lastThermal >= 10_000L) {
            headroom = runCatching { power?.getThermalHeadroom(0)?.toDouble()?.takeIf(Double::isFinite) }.getOrNull()
            lastThermal = now
        }
        val highWater = runCatching { File("/proc/self/status").useLines { PowerMonitor.parseVmHwm(it) } }.getOrNull()
        return PowerReading(now, current, voltage, plugged, charging, power?.currentThermalStatus, headroom,
            highWater, charge, power?.isInteractive == true)
    }
}
