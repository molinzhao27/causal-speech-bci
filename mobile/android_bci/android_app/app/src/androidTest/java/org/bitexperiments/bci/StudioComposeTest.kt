package org.bitexperiments.bci

import android.content.Context
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.test.*
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.test.core.app.ApplicationProvider
import androidx.test.ext.junit.runners.AndroidJUnit4
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.bitexperiments.bci.data.*
import org.bitexperiments.bci.ui.StudioApp
import org.junit.*
import org.junit.Assert.*
import org.junit.runner.RunWith
import java.io.File
import java.nio.file.Files

@RunWith(AndroidJUnit4::class)
class StudioComposeTest {
    @get:Rule val compose = createComposeRule()
    private val engine = FakeEngine()
    private lateinit var root: File
    private lateinit var vm: StudioViewModel
    private var shared: File? = null
    private fun node(text: String) = compose.onNodeWithText(text)
    private fun idle() {
        compose.waitUntil(5_000) { !vm.state.value.busy }
        compose.waitForIdle()
    }

    @Before fun start() {
        val app = ApplicationProvider.getApplicationContext<Context>()
        root = Files.createTempDirectory(app.cacheDir.toPath(), "studio-test").toFile()
        createSessionData(root)
        vm = StudioViewModel(PackManager(listOf(root)), engine, FakeLease(), File(root, "reports"), File(root, "work"))
        runBlocking { withTimeout(5_000) { vm.state.first { !it.busy } } }
        val lib = requireNotNull(vm.state.value.library)
        vm.setBlocks(listOf(Block(lib.speech.first())))
        val power = PowerMonitor().observe(PowerReading(0, -500_000, 4000, 2, true, 0, .45, 234_567))
        compose.setContent {
            val state by vm.state.collectAsState()
            StudioApp(vm, state, power, {}, {}, {}, { shared = it })
        }
    }

    @After fun finish() {
        vm.close()
        runBlocking { withTimeout(5_000) { vm.awaitDrained() } }
        root.deleteRecursively()
    }

    @Test fun blindTrialSearchAndComposerEdit() {
        node("Blind search").assertIsDisplayed()
        node("hello there").assertDoesNotExist()
        val search = compose.onNode(hasSetTextAction())
        search.performTextInput("different")
        node("No matching clips").assertIsDisplayed()
        search.performTextReplacement("2024.05.03")
        node("Solo").performClick()
        assertEquals("val-8", vm.state.value.blocks.single().clip.id)
        node("+").performClick()
        assertEquals(2, vm.state.value.blocks.size)
        node("Remove").performClick()
        assertEquals(1, vm.state.value.blocks.size)
        node("Dice").performClick()
        assertTrue(vm.state.value.blocks.map { it.clip.id }.contains("val-7"))
    }

    @Test fun partialDisplayAndRevisedReleaseRemainSeparate() {
        engine.onStep = { i ->
            if (i == 1) Prediction("hallo", awake = true)
            else Prediction("hallo there", endpoint = "quiet", revision = Revision("hello there", 20.5))
        }
        node("Step 320 ms").performClick()
        idle()
        node("Live draft").assertIsDisplayed()
        node("hallo").assertIsDisplayed()
        node("Step 320 ms").performClick()
        idle()
        node("1 released").assertIsDisplayed()
        node("hello there").assertIsDisplayed()
        compose.onNodeWithText("Qwen3.5 · Revised", substring = true).assertIsDisplayed()
        node("Live · hallo there").assertIsDisplayed()
        node("Edit take").performClick()
        idle()
        node("Clip library").assertIsDisplayed()
    }

    @Test fun twoInjectedDeviceLossesRetryOnceAndContinueOnCpu() {
        engine.onStep = { attempt ->
            if (attempt < 3) throw NativeFailure("studioStepJson: [BCI_ERROR_DEVICE_LOST] injected")
            Prediction("hello")
        }
        node("Step 320 ms").performClick()
        idle()
        val state = vm.state.value
        assertEquals(listOf(Backend.VULKAN, Backend.VULKAN, Backend.CPU), engine.opened.map { it.backend })
        assertEquals(Backend.CPU, state.settings.closedGate)
        assertEquals(2, state.take.recoveries)
        assertEquals("hello", state.take.transcript.draft)
        assertEquals(0, state.take.transcript.releaseCount)
    }

    @Test fun settingsPreserveDefaultsAndSwitchBeamAndHold() {
        node("Settings & packs").performClick()
        node("Greedy").performScrollTo().assertIsSelected()
        node("Beam-3").performScrollTo().performClick()
        idle()
        node("Short").performScrollTo().performClick()
        idle()
        node("Turn-End LM Rescore").performScrollTo().assertIsDisplayed()
        assertFalse(vm.state.value.lmEnabled)
        val toggle = compose.onNodeWithContentDescription("Enable turn-end language model rescoring")
        toggle.performScrollTo().performClick()
        idle()
        assertTrue(vm.state.value.lmEnabled)
        toggle.performClick()
        idle()
        assertEquals("lm-off", engine.calls.last())
        node("library").performScrollTo().assertIsDisplayed()
        node("Done").performClick()
        assertEquals(3, vm.state.value.settings.beam)
        assertFalse(vm.state.value.settings.longHold)
    }

    @Test fun wakeThresholdAndCooperativeMatricesCanBeSelectedIndependently() {
        node("Settings & packs").performClick()
        node("Fixed 0.35").performScrollTo().assertIsSelected()
        val coop = compose.onNodeWithContentDescription("Enable cooperative matrices")
        coop.performScrollTo().assertIsOff().performClick()
        idle()
        assertTrue(vm.state.value.settings.enableCoopmat)
        val custom = compose.onNode(hasSetTextAction() and hasText("Custom threshold"))
        custom.performScrollTo().performTextReplacement("0")
        node("Apply").assertIsNotEnabled()
        custom.performTextReplacement("0.21")
        node("Apply").performScrollTo().performClick()
        idle()
        assertEquals(.21f, vm.state.value.settings.wakeThreshold, 0f)
        node("Fixed 0.35").performScrollTo().performClick()
        idle()
        assertEquals(Settings.FIXED_GATE, vm.state.value.settings.wakeThreshold, 0f)
        assertTrue(vm.state.value.settings.enableCoopmat)
    }

    @Test fun liveQwenControlsRequireBeam3AndTheLanguageModel() {
        node("Settings & packs").performClick()
        val lm = compose.onNodeWithContentDescription("Enable turn-end language model rescoring")
        val cache = compose.onNodeWithContentDescription("Incremental Qwen Prefix Cache")
        val live = compose.onNodeWithContentDescription("Live Incremental Qwen (Beam-3)")
        val throttle = compose.onNodeWithContentDescription("Score at word boundaries only")
        cache.assertDoesNotExist()
        lm.performScrollTo().performClick()
        idle()
        live.performScrollTo().assertIsOff().assertIsNotEnabled()
        cache.performScrollTo().assertIsOff().performClick()
        idle()
        node("Beam-3").performScrollTo().performClick()
        idle()
        live.performScrollTo().assertIsEnabled().performClick()
        idle()
        live.assertIsOn()
        // Scroll the sheet past the horizontal row of threshold chips.
        throttle.performScrollTo().assertIsOff()
        node("1.5").assertIsDisplayed().performClick()
        idle()
        assertEquals(1.5, vm.state.value.qwen.hysteresis, 0.0)
        throttle.performScrollTo().assertIsOff().performClick()
        idle()
        assertEquals(QwenSettings(incremental = true, live = true, hysteresis = 1.5, wordBoundaryOnly = true),
            engine.liveOptions.last())
        node("1.5 nats").performScrollTo().performClick()
        idle()
        assertEquals(1.5, engine.liveOptions.last().marginThreshold, 0.0)
        node("Margin off").performScrollTo().performClick()
        idle()
        assertEquals(0.0, engine.liveOptions.last().marginThreshold, 0.0)
        node("Greedy").performScrollTo().performClick()
        idle()
        live.performScrollTo().assertIsOff().assertIsNotEnabled()
        throttle.assertDoesNotExist()
        cache.assertIsOn()
        lm.performScrollTo().performClick()
        idle()
        live.assertDoesNotExist()
        cache.assertDoesNotExist()
    }

    @Test fun diagnosticsShowTheLatestLiveScoreAcrossAnUnscoredArrival() {
        vm.changeSettings(Settings(beam = 3))
        idle()
        vm.setLm(true)
        idle()
        vm.setQwen(QwenSettings(live = true, wordBoundaryOnly = true))
        idle()
        engine.onStep = { i ->
            Prediction("hello", awake = true, liveQwen = if (i == 1) QwenTelemetry(7, 1, false, true, .9) else null)
        }
        node("Last live Qwen").assertDoesNotExist()
        repeat(2) {
            node("Step 320 ms").performClick()
            idle()
            node("Last live Qwen").performScrollTo().assertIsDisplayed()
            node("Cached tokens").assertExists()
            node("Hit").assertExists()
        }
    }

    @Test fun switchDailyAdapterAndShowBothComparisons() {
        node("FETTUCCINE").performClick()
        node("Decode on Vulkan").performScrollTo().performClick()
        idle()
        node("ortho4x128").performScrollTo().performClick()
        node("Decode on Vulkan").performScrollTo().performClick()
        idle()
        node("50.0%").assertExists()
        node("0.0%").assertExists()
        assertEquals(listOf(0, 1), engine.adapters.map { it.kind })
        assertEquals(1, engine.calls.count { it == "offline-VULKAN" })
    }

    @Test fun benchmarkLabelsToggleSearchAndUnsupportedPassTwoIsDisabled() {
        requireNotNull(vm.state.value.speech).manifest.put("pass2_max_bins", 0)
        node("Benchmark").performClick()
        node("Pass-2").performScrollTo().assertIsNotEnabled()
        node("Greedy").performScrollTo().performClick()
        node("Run validation").performScrollTo().assertIsNotEnabled()
        node("Beam-3").performScrollTo().performClick()
        node("Run validation").performScrollTo().assertIsEnabled()
    }

    @Test fun chargingBlocksSoakAndJsonIsSharedOnlyOnRequest() {
        node("Benchmark").performClick()
        node("Battery soak").performClick()
        compose.onAllNodesWithText("USB power detected", substring = true).onFirst().assertExists()
        node("Run validation").assertIsNotEnabled()
        node("Unpaced").performClick()
        node("Run validation").performScrollTo().performClick()
        idle()
        assertNull(shared)
        node("Share JSON").performScrollTo().performClick()
        assertTrue(requireNotNull(shared).readObject().getBoolean("completed"))
    }
}
