package org.bitexperiments.bci

import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.bitexperiments.bci.data.*
import org.junit.*
import org.junit.Assert.*
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

class StudioViewModelTest {
    @get:Rule val temp = TemporaryFolder()
    private val engine = FakeEngine()
    private val lease = FakeLease()
    private lateinit var vm: StudioViewModel

    private fun idle() = runBlocking {
        withTimeout(5_000) { vm.state.first { !it.busy } }
    }

    private fun step(): StudioState {
        vm.play(step = true)
        return idle().also { assertNull(it.error) }
    }

    @Before fun setup() {
        createSessionData(temp.root, bins = 53)
        vm = StudioViewModel(PackManager(listOf(temp.root)), engine, lease,
            File(temp.root, "out"), File(temp.root, "work"))
        val initial = idle()
        assertNull(initial.error)
        assertNotNull(initial.library)
        vm.setBlocks(listOf(Block(initial.library!!.speech.first())))
    }

    @After fun drain() {
        vm.close()
        runBlocking { withTimeout(5_000) { vm.awaitDrained() } }
        assertEquals(1, engine.threads.distinct().size)
        assertNotEquals(Thread.currentThread().id, engine.threads.first())
        assertEquals(lease.starts.get(), lease.ends.get())
        assertEquals(engine.opened.size, engine.calls.count { it == "close" })
    }

    @Test fun defaultPoliciesPreserveDraftAtPartialEofAndEditResetsState() {
        val initial = idle()
        assertEquals(Settings(), initial.settings)
        assertEquals(1, initial.settings.beam)
        assertTrue(initial.settings.longHold)
        assertEquals(Policy.CONF_LA3, initial.settings.policy)
        assertFalse(initial.lmEnabled)
        engine.onStep = { i ->
            when (i) {
                1 -> Prediction("hello", awake = true)
                2 -> Prediction("hello there", stable = 1, awake = true)
                3 -> Prediction("hello there", endpoint = "quiet")
                else -> Prediction("next", awake = true)
            }
        }
        val first = step()
        assertEquals(Phase.PAUSED, first.phase)
        assertEquals("hello", first.take.transcript.draft)
        assertEquals(listOf("hello"), first.take.transcript.references)
        assertEquals(0, first.take.transcript.releaseCount)
        assertEquals(1, step().take.transcript.stable)
        val release = step().take.transcript
        assertEquals("", release.draft)
        assertEquals("hello there", release.messages.single().text)
        assertEquals(WordError(0, 2), release.releasedWer)
        val end = step()
        assertEquals(Phase.FINISHED, end.phase)
        assertEquals(listOf(16, 16, 16, 5), engine.arrivals)
        assertEquals(listOf(false, false, false, true), engine.eof)
        assertEquals(53, end.take.position)
        assertEquals("next", end.take.transcript.draft)
        assertEquals(1, end.take.transcript.releaseCount)
        assertEquals(WordError(1, 2), end.take.transcript.displayedWer)
        assertEquals(WordError(0, 2), end.take.transcript.releasedWer)
        vm.edit()
        assertEquals(Take(), idle().take)
        assertEquals(Phase.EDITING, idle().phase)
    }

    @Test fun userCanReplayWithRealTenSecondRestAfterDraft() {
        engine.onStep = { Prediction("hello", awake = true) }
        repeat(4) { step() }
        vm.play(step = true, appendRest = true)
        val replay = idle()
        assertEquals(16, replay.take.position)
        assertEquals(553, replay.totalBins)
        assertEquals(ClipKind.SILENCE, replay.blocks.last().clip.kind)
        assertEquals(2, engine.calls.count { it == "reset" })
    }

    @Test fun toggleReleasesBuffersImmediatelyAndRevisionKeepsLiveWer() {
        vm.setLm(true)
        assertTrue(idle().lmEnabled)
        vm.setLm(false)
        assertFalse(idle().lmEnabled)
        assertEquals("lm-off", engine.calls.last())
        vm.setLm(true)
        assertTrue(idle().lmEnabled)
        engine.onStep = { Prediction("yellow", endpoint = "eos", revision = Revision("hello", 42.0)) }
        val transcript = step().take.transcript
        assertEquals("yellow", transcript.messages.single().original)
        assertEquals("hello", transcript.messages.single().text)
        assertEquals(WordError(1, 1), transcript.liveWer)
        assertEquals(WordError(0, 1), transcript.releasedWer)
        assertEquals(1, engine.opened.size)
    }

    @Test fun lmEnableErrorFreesBuffersAndAllowsLiveReplay() {
        engine.onRescore = { enabled -> if (enabled) throw NativeFailure("rescore: unreadable weights") }
        vm.setLm(true)
        val failed = idle()
        assertFalse(failed.lmEnabled)
        assertTrue(failed.notice.orEmpty().contains("unavailable"))
        assertEquals("lm-off", engine.calls.last())
        assertEquals(16, step().take.position)
    }

    @Test fun failedRescorePublishesOriginalOnceAndDisablesLm() {
        vm.setLm(true)
        idle()
        engine.onStep = { Prediction("hello", endpoint = "eos", rescoreError = "too little memory") }
        val result = step()
        assertFalse(result.lmEnabled)
        assertEquals("hello", result.take.transcript.messages.single().text)
        assertEquals("lm-off", engine.calls.last())
        assertTrue(result.notice.orEmpty().contains("retained"))
    }

    @Test fun errorClassificationUsesOperationOrTagAndNeverAnIncidentalFilename() {
        assertEquals("NATIVE", NativeFailure("studioOpen: Cannot open /qwen/rescore/weights").code)
        assertEquals("RESCORE", NativeFailure("studioSetTurnRescore: Failed").code)
        assertEquals("RESCORE", NativeFailure("engine: [LM_ERROR] Failed").code)
        assertTrue(NativeFailure("studioReset: [BCI_ERROR_DEVICE_LOST] Failed").deviceLost)
    }

    @Test fun hardRescoreFailureRewindsAndReplaysWithoutLm() {
        vm.setLm(true)
        idle()
        engine.onStep = { n -> if (n == 1) throw NativeFailure("studioStepJson: [RESCORE] Failed") else Prediction("hello") }
        val result = step()
        assertFalse(result.lmEnabled)
        assertEquals(1, result.take.recoveries)
        assertEquals("hello", result.take.transcript.draft)
        assertEquals(2, engine.opened.size)
    }

    @Test fun lostGpuRebuildsHiddenStateThroughReleaseAndReplaysOnlyTheDraft() {
        engine.onStep = { n ->
            when (n) {
                1, 4 -> Prediction("hello", endpoint = "quiet")
                2, 5 -> Prediction("draft", awake = true)
                3 -> throw NativeFailure("studioStepJson: VK_ERROR_DEVICE_LOST")
                else -> Prediction("there", endpoint = "eos")
            }
        }
        step()
        step()
        val result = step()
        assertEquals(48, result.take.position)
        assertEquals(listOf("hello", "there"), result.take.transcript.messages.map { it.text })
        assertEquals(WordError(0, 2), result.take.transcript.releasedWer)
        assertEquals(1, result.take.recoveries)
        assertEquals(2, engine.opened.size)
        assertEquals(2, result.take.timing.count)
        assertEquals(6, engine.arrivals.size)
        assertTrue(result.notice.orEmpty().contains("Restoring"))
    }

    @Test fun recoveryReplaysOriginalReleaseWithoutRescoringThenReenablesLm() {
        vm.setLm(true)
        idle()
        var enabled = true
        engine.onRescore = { enabled = it }
        engine.onOpen = { enabled = false }
        engine.onStep = { n ->
            when (n) {
                1 -> Prediction("hallo", endpoint = "quiet", revision = Revision("hello", 1.0))
                2 -> throw NativeFailure("studioStepJson: VK_ERROR_DEVICE_LOST")
                3 -> {
                    check(!enabled)
                    Prediction("hallo", endpoint = "quiet")
                }
                else -> { check(enabled); Prediction("there") }
            }
        }
        step()
        val result = step()
        assertTrue(result.lmEnabled)
        assertEquals("hello", result.take.transcript.messages.single().text)
        assertEquals("there", result.take.transcript.draft)
    }

    @Test fun restoredRescoreErrorDisablesLmAndPreservesOriginalRelease() {
        vm.setLm(true)
        idle()
        engine.onStep = { n ->
            when (n) {
                1 -> Prediction("hello", endpoint = "quiet")
                2 -> throw NativeFailure("DEVICE_LOST")
                3 -> Prediction("hello", endpoint = "quiet", rescoreError = "replay error")
                else -> Prediction("there")
            }
        }
        step()
        val result = step()
        assertFalse(result.lmEnabled)
        assertTrue(result.notice.orEmpty().contains("replay error"))
        assertEquals(1, engine.calls.count { it == "lm-on" })
    }

    @Test fun recoveryFailsClosedWhenCheckpointEndpointDisappears() {
        engine.onStep = { n ->
            when (n) {
                1 -> Prediction("hello", endpoint = "quiet")
                2 -> throw NativeFailure("DEVICE_LOST")
                else -> Prediction("hello", awake = true)
            }
        }
        step()
        vm.play(step = true)
        val result = idle()
        assertTrue(result.error.orEmpty().contains("changed a released turn"))
        assertEquals(1, result.take.transcript.releaseCount)
        assertEquals(3, engine.arrivals.size)
    }

    @Test fun repeatedLossMovesBothBackendsToCpuWithBoundedRetries() {
        engine.onStep = { n -> if (n < 3) throw NativeFailure("DEVICE_LOST") else Prediction("hello") }
        val result = step()
        assertEquals(listOf(Backend.VULKAN, Backend.VULKAN, Backend.CPU), engine.opened.map { it.backend })
        assertEquals(Backend.CPU, result.settings.closedGate)
        assertEquals("hello", result.take.transcript.draft)
        assertEquals(2, result.take.recoveries)
    }

    @Test fun mixedDayExtensionSendsTheOriginalRecordingIncludingDuringRestore() {
        val library = requireNotNull(idle().library)
        val close = CountDownLatch(1)
        engine.onClose = close::countDown
        engine.mixedDays = true
        vm.setBlocks(listOf(Block(library.speech.first(), bins = 5), Block(library.speech.last())))
        step()
        vm.setVisible(false)
        assertTrue(close.await(2, TimeUnit.SECONDS))
        vm.setVisible(true)
        step()
        val boundary = engine.boundaries.first()
        assertEquals(3, boundary.first)
        assertEquals(5, boundary.second)
        assertTrue(boundary.third > 0f)
        assertEquals(boundary, engine.boundaries[1])
        assertEquals(0, engine.boundaries.last().second)
    }

    @Test fun onStopDrainsIdleSessionAndResumeRestoresObservedPrefix() {
        val close = CountDownLatch(1)
        engine.onClose = close::countDown
        engine.onStep = { Prediction("hello", awake = true) }
        step()
        vm.setVisible(false)
        assertTrue(close.await(2, TimeUnit.SECONDS))
        assertEquals("close", engine.calls.last())
        vm.setVisible(true)
        val result = step()
        assertEquals(32, result.take.position)
        assertEquals(3, engine.arrivals.size)
        assertEquals(2, engine.opened.size)
    }

    @Test fun activeTakeRetainsForegroundUntilInFlightJniDrains() {
        val entered = CountDownLatch(1)
        val release = CountDownLatch(1)
        engine.onStep = {
            entered.countDown()
            check(release.await(2, TimeUnit.SECONDS))
            Prediction("hello")
        }
        vm.play()
        assertTrue(entered.await(2, TimeUnit.SECONDS))
        vm.setVisible(false)
        assertEquals(0, lease.ends.get())
        requireNotNull(lease.stop).invoke()
        vm.close()
        assertFalse("close" in engine.calls)
        release.countDown()
        runBlocking { withTimeout(5_000) { vm.awaitDrained() } }
        assertEquals("close", engine.calls.last())
        assertEquals(1, lease.ends.get())
        assertEquals(1, engine.arrivals.size)
    }

    @Test fun singleStepNeverRequestsAForegroundLease() {
        lease.denied = true
        repeat(3) { step() }
        assertEquals(0, lease.starts.get())
        assertEquals(0, lease.ends.get())
    }

    @Test fun importHasWakeProtectionAndBusyFolderSelectionIsVisible() {
        val started = CountDownLatch(1)
        val release = CountDownLatch(1)
        vm.refresh { stopped ->
            started.countDown()
            check(release.await(2, TimeUnit.SECONDS))
            check(stopped())
        }
        assertTrue(started.await(2, TimeUnit.SECONDS))
        assertEquals(1, lease.starts.get())
        vm.refresh { fail("Busy selection should not be started") }
        assertTrue(vm.state.value.notice.orEmpty().contains("Choose the folder again"))
        requireNotNull(lease.stop).invoke()
        release.countDown()
        assertTrue(idle().notice.orEmpty().contains("Choose the folder again"))
        assertEquals(1, lease.ends.get())
    }

    @Test fun lostForegroundServiceDuringDrainDoesNotLeaveReplayBusy() {
        lease.failEnd = true
        engine.onStep = { vm.pause(); Prediction() }
        vm.play()
        val result = idle()
        assertEquals("Service already stopped", result.error)
        assertEquals(16, result.take.position)
        lease.failEnd = false
        assertEquals(32, step().take.position)
    }

    @Test fun deniedForegroundAndGenericNativeErrorAreVisibleAndRecoverable() {
        lease.denied = true
        vm.play()
        assertEquals("Foreground denied", idle().error)
        assertTrue(engine.opened.isEmpty())
        lease.denied = false
        engine.onStep = { throw NativeFailure("step: invalid frame") }
        vm.play(true)
        assertEquals("step: invalid frame", idle().error)
        assertEquals(Phase.PAUSED, idle().phase)
        engine.onStep = { Prediction("hello") }
        assertEquals(16, step().take.position)
    }

    @Test fun unavailableVulkanForcesBothPathsToCpu() {
        engine.allowGpu = false
        vm.refresh()
        val state = idle()
        assertFalse(state.canUseVulkan)
        assertEquals(Settings().cpu, state.settings)
        step()
        assertEquals(Settings().cpu, engine.opened.single())
    }

    @Test fun settingsChangesAreSerialAndFrozenInsideAPausedTake() {
        vm.changeSettings(Settings(beam = 8, longHold = false))
        assertEquals(8, idle().settings.beam)
        step()
        vm.changeSettings(Settings(beam = 3))
        vm.setLm(true)
        vm.setBlocks(emptyList())
        assertEquals(8, idle().settings.beam)
        assertFalse(idle().lmEnabled)
        assertTrue(idle().blocks.isNotEmpty())
    }

    @Test fun offlineTrialsShareOneHandleAndRetryOnCpuAfterLoss() {
        engine.onDecode = {
            if (engine.adapters.size == 1) throw NativeFailure("decode: VK_ERROR_DEVICE_LOST")
        }
        vm.decode(Arm.ZERO, null)
        val first = idle()
        assertEquals(Backend.CPU, first.settings.backend)
        assertEquals("hello", first.results.single().text)
        val fitted = first.catalog.packs.single { it.condition == Arm.ORTHO.key }
        vm.decode(Arm.ORTHO, fitted)
        val second = idle()
        assertEquals(2, second.results.size)
        assertEquals(1, engine.calls.count { it == "offline-CPU" })
        vm.chooseTrial(first.corpus!!.trials.last())
        assertTrue(idle().results.isEmpty())
    }
}
