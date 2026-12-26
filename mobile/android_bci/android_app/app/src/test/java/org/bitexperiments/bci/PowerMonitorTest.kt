package org.bitexperiments.bci

import org.bitexperiments.bci.data.*
import org.junit.Assert.*
import org.junit.Test

internal fun sample(
    now: Long, ua: Int? = -500_000, mv: Int? = 4000, plugged: Int? = 0, charging: Boolean? = false,
) = PowerReading(now, ua, mv, plugged, charging, 1, .45, 145_300)

class PowerMonitorTest {
    @Test fun computesMilliwattsWithoutSignedIntegerOverflow() {
        assertEquals(2_000.0, sample(0).milliwatts!!, 1e-8)
        assertEquals(10_500.0, sample(0, 2_500_000, 4_200).milliwatts!!, 1e-8)
        assertNull(sample(0, Int.MIN_VALUE).milliwatts)
        assertNull(sample(0, mv = 0).milliwatts)
        assertNull(sample(0, ua = null).milliwatts)
        assertFalse(sample(0).usb)
        assertTrue(sample(0, plugged = 2).usb)
        assertTrue(sample(0, plugged = 4).externalPower)
        assertTrue(sample(0, charging = true).externalPower)
        assertEquals("Light", sample(0).thermalLabel)
    }

    @Test fun exactRollingWindowInterpolatesTheLeftBoundaryWithIrregularPolling() {
        val monitor = PowerMonitor()
        val times = ((0L..299_000L step 11_000L) + listOf(299_999, 300_000, 306_000))
        for (t in times) {
            val result = monitor.observe(sample(t, ua = -100_000 - t.toInt()))
            if (t < 300_000) assertNull(result.averageMw)
            else assertEquals((t - 50_000) * .004, result.averageMw!!, .001)
        }
    }

    @Test fun samsungMicroampAndMilliampReadingsAgreeWithChargeLoss() {
        for ((raw, unit) in listOf(-1_800_000 to "uA", -1_800 to "mA")) {
            val monitor = PowerMonitor()
            val result = (0L..300_000L step 10_000L).map { t ->
                monitor.observe(sample(t, raw, 3900).copy(chargeCounterUah = 5_000_000 - (t / 2).toInt(),
                    screenOn = t < 200_000))
            }.last()
            assertFalse(result.interrupted)
            assertEquals(true, result.counterConsistent)
            assertEquals(1_800_000.0, result.counterAverageUa!!, .01)
            assertEquals(7020.0, result.averageMw!!, .01)
            assertEquals(7020.0, result.runAverageMw!!, .01)
            assertEquals(unit, result.json().getString("current_unit"))
            assertEquals(raw, result.json().getInt("current_raw"))
            assertEquals(-1_800_000, result.json().getInt("current_ua"))
        }
        assertEquals("uA", sample(0, ua = -20_000).currentUnit)
        assertEquals("mA", sample(0, ua = -19_999).currentUnit)
        assertEquals("uA", sample(0, ua = -1500, plugged = 2).currentUnit)
    }

    @Test fun inconsistentCounterOrZeroCurrentInvalidatesTheSoak() {
        val monitor = PowerMonitor()
        for (t in 0L..50_000L step 10_000L) {
            monitor.observe(sample(t, -35).copy(chargeCounterUah = 5_000_000))
        }
        val bad = monitor.observe(sample(60_000, -35).copy(chargeCounterUah = 4_970_000))
        assertTrue(bad.interrupted)
        assertEquals(false, bad.counterConsistent)
        assertEquals("invalid", bad.reading.currentUnit)
        assertNull(bad.reading.milliwatts)
        monitor.reset()
        val zero = monitor.observe(sample(0, ua = 0))
        assertTrue(zero.interrupted)
        assertNull(zero.reading.milliwatts)
        assertEquals(0, zero.json().getInt("current_raw"))
        assertEquals("invalid", zero.json().getString("current_unit"))
    }

    @Test fun unknownOrExternalPowerAndLostSamplesInvalidateTheWindow() {
        for (invalid in listOf(sample(300_001, plugged = 2), sample(300_001, charging = true),
            sample(300_001, plugged = null), sample(300_001, charging = null),
            sample(300_001, ua = null), sample(340_000), sample(10))) {
            val monitor = PowerMonitor()
            for (t in 0L..300_000L step 10_000) monitor.observe(sample(t))
            val interrupted = monitor.observe(invalid)
            assertNull(interrupted.averageMw)
            assertTrue(interrupted.interrupted)
            assertEquals(0L, interrupted.validMs)
            monitor.reset()
            assertFalse(monitor.observe(sample(1)).interrupted)
        }
    }

    @Test fun thrownSensorReadBreaksContinuityEvenWhenTheNextReadingIsValid() {
        val monitor = PowerMonitor()
        for (t in 0L..299_000L step 10_000) monitor.observe(sample(t))
        monitor.invalidate()
        val recovered = monitor.observe(sample(300_000))
        assertTrue(recovered.interrupted)
        assertNull(recovered.averageMw)
        assertEquals(0L, recovered.validMs)
    }

    @Test fun handlesRepeatedTimestampsAndMissingProcValues() {
        val monitor = PowerMonitor()
        monitor.observe(sample(0, ua = 0))
        monitor.observe(sample(0))
        for (t in 10_000L..290_000L step 10_000) monitor.observe(sample(t))
        val result = monitor.observe(sample(300_000))
        assertEquals(2_000.0, result.averageMw!!, .01)
        assertEquals(-500_000, result.json().getInt("current_ua"))
        assertEquals(123456L, PowerMonitor.parseVmHwm(sequenceOf("Name:\tx", "VmHWM:\t123456 kB")))
        assertNull(PowerMonitor.parseVmHwm(sequenceOf("VmRSS: 5 kB")))
    }
}
