package org.bitexperiments.bci

import org.bitexperiments.bci.data.*
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class FettuccineTest {
    @get:Rule val temp = TemporaryFolder()
    private val manager = PackManager(emptyList())
    private fun pack(arm: Arm, day: Int = DAY, channels: Int = CHANNELS): ModelPack {
        val dir = modelFolder(temp.newFolder(), PackKind.FETTUCCINE, arm, day = day, channels = channels)
        return manager.inspect(LocalFiles(dir), PackKind.FETTUCCINE)
    }

    @Test fun dayConditionedOfflinePacksDoNotDecodeMissingDays() {
        val base = pack(Arm.ZERO)
        val corpus = ValidationCorpus.from(ConversationLibrary.load(recordings(temp.root)))
        val trial = corpus.trials.first()
        corpus.match(base)
        val unknown = trial.day + 100
        base.manifest.put("has_day_input", true)
        base.manifest.put("day_affines", org.json.JSONObject().put("day_ids", org.json.JSONArray(listOf(unknown))))
        assertThrows(IllegalArgumentException::class.java) { corpus.match(base) }
        assertFalse(Arm.ORTHO.accepts(base, pack(Arm.ORTHO), trial.day))
        val engine = FakeEngine()
        OfflineSession(engine).use { session ->
            assertThrows(IllegalArgumentException::class.java) {
                session.decode(base, Backend.CPU, trial, Arm.ZERO, null)
            }
        }
        assertTrue(engine.calls.isEmpty())
    }

    @Test fun allInputArmsSwitchOnOneHandleAndKeepTrialTimingAndWer() {
        val engine = FakeEngine()
        val base = pack(Arm.ZERO)
        val trial = ValidationCorpus.from(ConversationLibrary.load(recordings(temp.root))).trials.first()
        OfflineSession(engine).use { session ->
            for (arm in Arm.entries.filterNot { it.latent } + Arm.ZERO) {
                val source = if (arm == Arm.ZERO) null else pack(arm)
                val result = session.decode(base, Backend.CPU, trial, arm, source)
                assertEquals(arm, result.arm)
                assertEquals(7.1, result.encodeMs!!, .001)
                assertEquals(3.2, result.decodeMs!!, .001)
                assertEquals(WordError(if (arm == Arm.ZERO) 1 else 0, 2), result.error)
                val adapter = engine.adapters.last()
                assertEquals(arm.kind, adapter.kind)
                val expected = when (arm.kind) {
                    0 -> null
                    2 -> CHANNELS * CHANNELS
                    else -> CHANNELS * 128
                }
                assertEquals(expected, adapter.weights?.size)
                if (arm.gain) {
                    assertEquals(2f, adapter.gain!!.first(), 0f)
                    assertEquals(1f, adapter.bias!!.last(), 0f)
                } else assertNull(adapter.gain)
            }
        }
        assertEquals(1, engine.calls.count { it == "offline-CPU" })
        assertEquals(1, engine.calls.count { it == "close-offline" })
        assertEquals(Arm.entries.filterNot { it.latent }.map { it.kind } + 0, engine.adapters.map { it.kind })
    }

    @Test fun latentArmsLoadFittedModelWithoutClearingItsCombinedInputAdapter() {
        val engine = FakeEngine()
        val base = pack(Arm.ZERO)
        val trial = ValidationCorpus.from(ConversationLibrary.load(recordings(temp.root))).trials.first()
        OfflineSession(engine).use { session ->
            for (arm in Arm.entries.filter { it.latent }) {
                val source = pack(arm)
                val result = session.decode(base, Backend.CPU, trial, arm, source)
                assertSame(source, engine.offlinePacks.last())
                assertEquals(WordError(0, 2), result.error)
                assertTrue(engine.adapters.isEmpty())
                assertThrows(IllegalArgumentException::class.java) { Adapter.read(arm, source, base, DAY) }
            }
            session.decode(base, Backend.CPU, trial, Arm.ZERO, null)
            assertSame(base, engine.offlinePacks.last())
            assertSame(Adapter.none, engine.adapters.single())
        }
        assertEquals(engine.offlinePacks.size, engine.calls.count { it == "close-offline" })
    }

    @Test fun rejectIncompatibleDayChannelCheckpointAndConditionBeforeOpeningModel() {
        val base = pack(Arm.ZERO)
        val fitted = pack(Arm.ORTHO)
        assertTrue(Arm.ORTHO.accepts(base, fitted, DAY))
        assertFalse(Arm.ORTHO.accepts(base, fitted, DAY - 1))
        assertFalse(Arm.ORTHO.accepts(base, fitted.copy(index = "d".repeat(64)), DAY))
        assertFalse(Arm.ORTHO.accepts(base, pack(Arm.ORTHO, channels = 256), DAY))
        assertFalse(Arm.SHIFT_ORTHO.accepts(base, fitted, DAY))
        fitted.manifest.put("checkpoint_sha256", "e".repeat(64))
        assertFalse(Arm.ORTHO.accepts(base, fitted.copy(), DAY))
        val engine = FakeEngine()
        val trial = ValidationCorpus.from(ConversationLibrary.load(recordings(temp.root))).trials.last()
        assertThrows(IllegalArgumentException::class.java) {
            OfflineSession(engine).decode(base, Backend.CPU, trial, Arm.ORTHO, fitted)
        }
        assertTrue(engine.calls.isEmpty())
    }

    @Test fun rejectsTruncatedMisalignedAndNonFiniteWeights() {
        val base = pack(Arm.ZERO)
        for ((name, value) in listOf("offset" to 2, "cols" to 4, "bits" to 16, "bytes" to 9)) {
            val fitted = pack(Arm.ORTHO)
            fitted.manifest.getJSONObject("tensors").getJSONObject("pre_adapter.weight").put(name, value)
            assertThrows(IllegalArgumentException::class.java) { Adapter.read(Arm.ORTHO, fitted, base, DAY) }
        }
        val bad = pack(Arm.AFFINE)
        val binary = File(bad.files.directory, bad.kind.weights)
        java.io.RandomAccessFile(binary, "rw").use { it.writeInt(0x0000c07f) }
        assertThrows(IllegalArgumentException::class.java) { Adapter.read(Arm.AFFINE, bad, base, DAY) }
        assertThrows(IllegalArgumentException::class.java) { bad.verify() }
    }

    @Test fun t12PhysicalBlockLabelAndShapeUseTwoArrays() {
        val base = pack(Arm.ZERO, channels = 256)
        val fit = pack(Arm.ORTHO, channels = 256)
        assertEquals("ortho2x128", Arm.ORTHO.label(256))
        assertEquals(256 * 128, Adapter.read(Arm.ORTHO, fit, base, DAY).weights!!.size)
    }
}
