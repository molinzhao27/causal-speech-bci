package org.bitexperiments.bci

import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.bitexperiments.bci.data.*
import org.json.JSONObject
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

    private fun beam3WithLm() {
        vm.changeSettings(Settings(beam = 3))
        assertEquals(3, idle().settings.beam)
        vm.setLm(true)
        assertTrue(idle().lmEnabled)
    }

    @Test fun qwenDefaultsOffAndRequiresAnEnabledLanguageModel() {
        val defaults = QwenSettings()
        assertFalse(defaults.live || defaults.incremental || defaults.wordBoundaryOnly)
        assertEquals(.60, defaults.lambda, 0.0)
        assertEquals(.15, defaults.hysteresis, 0.0)
        assertEquals(0.0, defaults.marginThreshold, 0.0)
        assertEquals(defaults, idle().qwen)
        vm.setQwen(QwenSettings(incremental = true, live = true))
        assertEquals(defaults, idle().qwen)
        assertTrue(engine.opened.isEmpty())
        beam3WithLm()
        assertEquals(defaults, step().qwen)
        assertTrue(engine.calls.none { it.startsWith("incremental-") || it.startsWith("live-") })
    }

    @Test fun lowFlickerPresetIsOneTapFromGreedyAndDoesNotReloadBeam3() {
        assertEquals(1, idle().settings.beam)
        assertFalse(idle().lmEnabled || idle().qwen.advanced || idle().qwen.needsHistoryReplay)
        vm.applyLowFlickerPreset()
        val s = idle()
        assertEquals(3, s.settings.beam)
        assertTrue(s.lmEnabled)
        val expected = QwenSettings(live = true, lambda = .30, hysteresis = 2.0, marginThreshold = 1.5)
        assertEquals(expected, s.qwen)
        vm.applyLowFlickerPreset()
        assertEquals(expected, idle().qwen)
        assertEquals(listOf(expected), engine.liveOptions)
        assertEquals(1, engine.opened.size)
        assertEquals(1, engine.calls.count { it == "lm-on" })
        assertTrue(engine.qwenOptions.isEmpty())
    }

    @Test fun combinedOptionsAreAtomicAndGreedyMayEscalateWithoutReopeningTheModel() {
        vm.setLm(true)
        assertTrue(idle().lmEnabled)
        val names = mutableListOf("Dr. Patel", "San Jose", "Tylenol", "Molin", "José")
        val requested = QwenSettings(live = true, escalationBeam = 8, escalationMargin = .25,
            delayTerminalCollection = true, incremental = true, crossTurnContextTurns = 2,
            truecaseAndQuestion = true, userLexicon = names, preserveDigits = true, pass2UnionBeam = 16)
        vm.setQwen(requested)
        val accepted = idle().qwen
        assertEquals(requested, accepted)
        assertEquals(listOf(requested), engine.qwenOptions)
        names.clear()
        assertEquals(5, accepted.userLexicon.size)
        val encoded = accepted.nativeRequest()
        assertTrue(encoded.startsWith("bci+qwen:v1:"))
        val fields = JSONObject(encoded.removePrefix("bci+qwen:v1:"))
        assertEquals(8, fields.getInt("escalation_beam"))
        assertEquals(.25, fields.getDouble("escalation_margin"), 0.0)
        assertTrue(fields.getBoolean("delay_terminal_collection"))
        assertTrue(fields.getBoolean("preserve_digits"))
        val turn = fields.getJSONObject("turn")
        assertEquals(16, turn.getInt("pass2_union_beam"))
        assertEquals(.5, turn.getDouble("pass2_weight"), 0.0)
        assertEquals(2, turn.getInt("cross_turn_context_turns"))
        assertEquals("José", turn.getJSONArray("user_lexicon").getString(4))
        assertFalse(accepted.copy(truecaseAndQuestion = false).nativeRequest().contains("Patel"))
        engine.onQwenOptions = { throw NativeFailure("studioSetTurnRescore: rejected tuning") }
        vm.setQwen(accepted.copy(pass2Weight = .75))
        assertEquals(accepted, idle().qwen)
        assertTrue(idle().notice.orEmpty().contains("rejected tuning"))
        assertTrue(idle().lmEnabled)
        engine.onQwenOptions = {}
        vm.setQwen(QwenSettings())
        assertEquals(QwenSettings(), idle().qwen)
        assertEquals(listOf(accepted, QwenSettings()), engine.qwenOptions)
        assertEquals(1, engine.opened.size)
        assertEquals(1, engine.calls.count { it == "lm-on" })
    }

    @Test fun invalidQwenOptionsAndIncompatibleUnionAreRejectedBeforeNativeCalls() {
        for (bad in listOf(-.01, 1.01, Double.NaN, Double.POSITIVE_INFINITY)) {
            assertThrows(IllegalArgumentException::class.java) { QwenSettings(pass2Weight = bad) }
        }
        assertThrows(IllegalArgumentException::class.java) { QwenSettings(crossTurnContextTurns = 3) }
        assertThrows(IllegalArgumentException::class.java) { QwenSettings(pass2UnionBeam = 5) }
        assertThrows(IllegalArgumentException::class.java) { QwenSettings(escalationBeam = 16) }
        assertThrows(IllegalArgumentException::class.java) { QwenSettings(escalationMargin = -.1) }
        for (bad in listOf(" ", "one\ntwo", "é".repeat(129))) {
            assertThrows(IllegalArgumentException::class.java) { QwenSettings(userLexicon = listOf(bad)) }
        }
        assertFalse(QwenSettings.validLexicon(List(4097) { "Name" }))
        vm.setLm(true)
        idle().speech!!.manifest.put("pass2_max_bins", 0)
        vm.setQwen(QwenSettings(pass2UnionBeam = 8))
        assertEquals(0, idle().qwen.pass2UnionBeam)
        assertTrue(idle().notice.orEmpty().contains("dual-mode"))
        assertTrue(engine.qwenOptions.isEmpty())
    }

    @Test fun newTelemetryIncludesGreedyOnlyUpdatesAndPreservesNumericTextWithoutChangingWer() {
        val json = JSONObject("""{
            "live_greedy_fast_paths": 1, "live_escalations": 0, "endpoint": "quiet",
            "rescore": {"live_text": "23", "winning_text": "24", "preserve_digits": true,
                "pass2_union_candidates": 12, "pass2_ms": 19.5, "question_scoring": true,
                "cross_turn_context_turns": 2}
        }""")
        val result = Prediction.parse(json)
        assertEquals(1, result.liveQwen?.greedyFastPaths)
        assertEquals(0, result.liveQwen?.escalations)
        val turn = result.revision!!.qwen!!
        assertEquals(12, turn.unionCandidates)
        assertEquals(19.5, turn.pass2Ms!!, 0.0)
        assertEquals(2, turn.contextTurns)
        assertTrue(turn.questionScoring)
        val transcript = Transcript().observe(result, emptyList(), 16)
        assertEquals("24", transcript.messages.single().text)
        assertEquals(WordError(0, 0), transcript.releasedWer)
        json.getJSONObject("rescore").remove("preserve_digits")
        assertNull(Prediction.parse(json).revision)
        assertEquals(1, Prediction.parse(JSONObject().put("live_escalations", 1)).liveQwen?.escalations)
    }

    @Test fun contextWithoutLiveQwenIsRebuiltBeforeReplayingReleasesAfterDeviceLoss() {
        vm.setLm(true)
        idle()
        val options = QwenSettings(crossTurnContextTurns = 2)
        vm.setQwen(options)
        assertEquals(options, idle().qwen)
        engine.onStep = { n ->
            when (n) {
                1 -> Prediction("hallo", endpoint = "eos", revision = Revision("hello", 2.0))
                2 -> throw NativeFailure("studioStepJson: [BCI_ERROR_DEVICE_LOST] lost")
                3 -> {
                    check(engine.qwenOptions == listOf(options, options))
                    check("lm-off" !in engine.calls)
                    Prediction("hallo", endpoint = "eos", revision = Revision("hello", 4.0))
                }
                else -> Prediction("next")
            }
        }
        step()
        val result = step()
        assertEquals(1, result.take.recoveries)
        assertEquals("hello", result.take.transcript.messages.single().text)
        assertEquals(options, result.qwen)
    }

    @Test fun qwenTuningAndIndependentTogglesReuseOneLoadedModel() {
        beam3WithLm()
        val prefix = QwenSettings(incremental = true)
        vm.setQwen(prefix)
        assertEquals(prefix, idle().qwen)
        val live = prefix.copy(live = true)
        vm.setQwen(live)
        assertEquals(live, idle().qwen)
        val quiet = live.copy(lambda = .45, hysteresis = 1.5, wordBoundaryOnly = true)
        vm.setQwen(quiet)
        assertEquals(quiet, idle().qwen)
        vm.setQwen(quiet.copy(incremental = false))
        assertTrue(idle().qwen.live)
        assertEquals("incremental-off", engine.calls.last())
        vm.setQwen(QwenSettings())
        assertEquals(QwenSettings(), idle().qwen)
        assertEquals(listOf(live, quiet, QwenSettings()), engine.liveOptions)
        assertEquals(1, engine.opened.size)
        assertEquals(1, engine.calls.count { it == "lm-on" })
        assertEquals(1, engine.calls.count { it == "incremental-on" })
        assertTrue(idle().lmEnabled)
    }

    @Test fun marginOnlyChangesActiveLiveScoringAndDoesNotReloadModels() {
        beam3WithLm()
        vm.setLiveQwenMargin(1.5)
        assertEquals(0.0, idle().qwen.marginThreshold, 0.0)
        val live = QwenSettings(live = true, wordBoundaryOnly = true)
        vm.setQwen(live)
        assertEquals(live, idle().qwen)
        vm.setLiveQwenMargin(1.5)
        assertEquals(live.copy(marginThreshold = 1.5), idle().qwen)
        assertEquals(1.5, engine.activeMargin, 0.0)
        vm.setLiveQwenMargin(Double.NaN)
        assertEquals(1.5, idle().qwen.marginThreshold, 0.0)
        vm.setLiveQwenMargin(0.0)
        assertEquals(live, idle().qwen)
        assertEquals(0.0, engine.activeMargin, 0.0)
        assertEquals(1, engine.opened.size)
        assertEquals(1, engine.calls.count { it == "lm-on" })
    }

    @Test fun greedyAndBeam8DisarmLiveButKeepTheEndpointPrefixCache() {
        beam3WithLm()
        val both = QwenSettings(incremental = true, live = true)
        for (width in listOf(1, 8)) {
            vm.setQwen(both)
            assertEquals(both, idle().qwen)
            vm.changeSettings(Settings(beam = width))
            assertEquals(both.copy(live = false), idle().qwen)
            assertTrue(idle().lmEnabled)
            vm.setQwen(both)
            assertFalse(idle().qwen.live)
            vm.changeSettings(Settings(beam = 3))
            assertFalse(idle().qwen.live)
        }
        assertTrue(step().qwen.incremental)
        assertEquals(2, engine.calls.count { it == "live-on" })
    }

    @Test fun switchingOffQwenClearsBothOptionsAndNoSettingChangesDuringAnOpenTake() {
        beam3WithLm()
        val both = QwenSettings(incremental = true, live = true, wordBoundaryOnly = true)
        vm.setQwen(both)
        assertEquals(both, idle().qwen)
        step()
        vm.setLm(false)
        vm.setQwen(QwenSettings())
        vm.changeSettings(Settings(beam = 1))
        assertEquals(both, idle().qwen)
        assertTrue(idle().lmEnabled)
        vm.edit()
        idle()
        vm.setLm(false)
        assertEquals(QwenSettings(), idle().qwen)
        assertEquals("lm-off", engine.calls.last())
        vm.setLm(true)
        assertEquals(QwenSettings(), idle().qwen)
        assertEquals(1, engine.liveOptions.size)
    }

    @Test fun unavailableOptionsKeepTheAcceptedConfigurationAndTurnEndModel() {
        beam3WithLm()
        engine.onIncrementalQwen = { throw NativeFailure("studioSetIncrementalQwen: unavailable") }
        vm.setQwen(QwenSettings(incremental = true))
        assertEquals(QwenSettings(), idle().qwen)
        assertTrue(idle().notice.orEmpty().contains("unavailable"))
        engine.onIncrementalQwen = {}
        engine.onLiveQwen = { throw NativeFailure("studioSetLiveQwenRescore: unsupported") }
        vm.setQwen(QwenSettings(incremental = true, live = true))
        assertEquals(QwenSettings(incremental = true), idle().qwen)
        assertTrue(idle().notice.orEmpty().contains("unsupported"))
        assertTrue(step().lmEnabled)
        assertFalse("lm-off" in engine.calls)
        assertEquals(1, engine.calls.count { it == "live-on" })
    }

    @Test fun liveErrorFallsBackOnceAndKeepsEndpointScoring() {
        beam3WithLm()
        vm.setQwen(QwenSettings(incremental = true, live = true))
        idle()
        engine.onStep = { n ->
            if (n == 1) Prediction("hallo", awake = true, liveQwenError = "cache failed")
            else Prediction("hallo", endpoint = "quiet", revision = Revision("hello", 5.0))
        }
        val fault = step()
        assertTrue(fault.lmEnabled)
        assertEquals(QwenSettings(incremental = true), fault.qwen)
        assertTrue(fault.notice.orEmpty().contains("cache failed"))
        val result = step()
        assertEquals("hello", result.take.transcript.messages.single().text)
        assertEquals(1, engine.calls.count { it == "live-on" })
        assertFalse("lm-off" in engine.calls)
    }

    @Test fun liveConfigurationIsRestoredBeforeReplayingOriginalDecisionsAfterDeviceLoss() {
        beam3WithLm()
        val both = QwenSettings(incremental = true, live = true, wordBoundaryOnly = true)
        vm.setQwen(both)
        idle()
        engine.onStep = { n ->
            when (n) {
                1 -> Prediction("hallo", endpoint = "eos", revision = Revision("hello", 2.0))
                2 -> throw NativeFailure("studioStepJson: [BCI_ERROR_DEVICE_LOST] lost")
                3 -> {
                    check(engine.liveOptions == listOf(both, both))
                    Prediction("hallo", endpoint = "eos", revision = Revision("ignored", 4.0))
                }
                else -> Prediction("next")
            }
        }
        step()
        val result = step()
        assertEquals(1, result.take.recoveries)
        assertEquals("hello", result.take.transcript.messages.single().text)
        assertEquals(both, result.qwen)
        assertEquals(2, engine.calls.count { it == "incremental-on" })
    }

    @Test fun deviceLossWhileEnablingLiveIsNotTreatedAsAnUnsupportedOption() {
        beam3WithLm()
        engine.onLiveQwen = { throw NativeFailure("studioSetLiveQwenRescore: [BCI_ERROR_DEVICE_LOST] lost") }
        vm.setQwen(QwenSettings(live = true))
        val failed = idle()
        assertTrue(failed.error.orEmpty().contains("DEVICE_LOST"))
        assertFalse(failed.qwen.live)
        assertEquals("close", engine.calls.last())
        assertTrue(step().lmEnabled)
    }

    @Test fun adaptiveCountersCountNewProposalsOnceAndResetBetweenTakes() {
        vm.setLm(true)
        idle()
        vm.setQwen(QwenSettings(live = true, escalationBeam = 8))
        assertTrue(idle().qwen.live)
        val metric = QwenTelemetry(0, 0, false, false, null)
        val union = metric.copy(unionCandidates = 14, pass2Ms = 85.0)
        engine.onStep = { n ->
            when (n) {
                1 -> Prediction("he", awake = true, liveQwen = metric.copy(greedyFastPaths = 1))
                2 -> Prediction("he", awake = true)
                3 -> Prediction("hello", endpoint = "quiet", liveQwen = metric.copy(escalations = 2),
                    revision = Revision("hello", 110.0, union))
                else -> Prediction()
            }
        }
        assertEquals(1, step().take.greedyFastPaths)
        assertEquals(1, step().take.greedyFastPaths)
        assertEquals(2, step().take.escalations)
        val quiet = step().take
        assertNull(quiet.lastLiveQwen)
        assertEquals(union, quiet.lastTurnQwen)
        assertEquals(1, quiet.greedyFastPaths)
        assertEquals(2, quiet.escalations)
        vm.edit()
        assertEquals(Take(), idle().take)
    }

    @Test fun lastLiveMeasurementSurvivesSkippedPacketsAndClearsAtNextTurn() {
        beam3WithLm()
        vm.setQwen(QwenSettings(live = true, wordBoundaryOnly = true))
        idle()
        val metric = QwenTelemetry(8, 3, false, true, 1.25)
        engine.onStep = { n ->
            when (n) {
                1 -> Prediction("hello", awake = true, liveQwen = metric)
                3 -> Prediction("hello", endpoint = "quiet")
                else -> Prediction("hello", awake = true)
            }
        }
        repeat(3) { assertEquals(metric, step().take.lastLiveQwen) }
        assertNull(step().take.lastLiveQwen)
    }

    @Test fun telemetryIsOptionalAndKeepsLiveAndTurnEndScoresSeparate() {
        assertNull(Prediction.parse(JSONObject()).liveQwen)
        val skipped = Prediction.parse(JSONObject().put("live_qwen_skipped_margin", 1))
        assertEquals(QwenTelemetry(0, 0, false, false, null, 0, 1), skipped.liveQwen)
        val json = JSONObject("""{
            "cache_hit_tokens": 14, "advanced_tokens": 2, "rolled_back": true,
            "memo_hit": false, "live_qwen_ms": 8.75, "endpoint": "eos",
            "rescore": {"live_text":"hi", "winning_text":"hello", "cache_hit_tokens": 6,
                "advanced_tokens": 0, "memo_hit": true, "total_ms": 20}
        }""")
        val prediction = Prediction.parse(json)
        assertEquals(QwenTelemetry(14, 2, true, false, 8.75), prediction.liveQwen)
        assertEquals(QwenTelemetry(6, 0, false, true, null), prediction.revision?.qwen)
        val failed = Prediction.parse(JSONObject().put("live_qwen_error", "out of memory"))
        assertEquals("out of memory", failed.liveQwenError)
        assertNull(failed.rescoreError)
        for (bad in listOf(-.1, Double.NaN, Double.POSITIVE_INFINITY)) {
            assertThrows(IllegalArgumentException::class.java) { QwenSettings(lambda = bad) }
            assertThrows(IllegalArgumentException::class.java) { QwenSettings(hysteresis = bad) }
            assertThrows(IllegalArgumentException::class.java) { QwenSettings(marginThreshold = bad) }
        }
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

    @Test fun cpuFallbackKeepsOriginalReleaseWhenANearTieChangesTheReplayedWord() {
        engine.onStep = { n ->
            when (n) {
                1 -> Prediction("hello", endpoint = "quiet")
                2, 3 -> throw NativeFailure("studioStepJson: VK_ERROR_DEVICE_LOST")
                4, 6 -> Prediction("hallo", endpoint = "quiet")
                5, 7 -> Prediction("draft", awake = true)
                else -> Prediction("there", endpoint = "eos")
            }
        }
        step()
        val result = step()
        assertEquals(Backend.CPU, result.settings.backend)
        assertEquals(2, result.take.recoveries)
        assertEquals("hello", result.take.transcript.messages.single().original)
        assertEquals("draft", result.take.transcript.draft)
        val closed = CountDownLatch(1)
        engine.onClose = closed::countDown
        vm.setVisible(false)
        assertTrue(closed.await(2, TimeUnit.SECONDS))
        vm.setVisible(true)
        val resumed = step().take.transcript
        assertEquals(listOf("hello", "there"), resumed.messages.map { it.text })
        assertEquals(WordError(0, 2), resumed.releasedWer)
    }

    @Test fun sameBackendStillRejectsChangedReleaseText() {
        engine.onStep = { n ->
            when (n) {
                1 -> Prediction("hello", endpoint = "quiet")
                2 -> throw NativeFailure("DEVICE_LOST")
                else -> Prediction("hallo", endpoint = "quiet")
            }
        }
        step()
        vm.play(step = true)
        val result = idle()
        assertTrue(result.error.orEmpty().contains("changed a released turn"))
        assertEquals("hello", result.take.transcript.messages.single().text)
    }

    @Test fun cpuFallbackStillRejectsChangedEndpoint() {
        engine.onStep = { n ->
            when (n) {
                1 -> Prediction("hello", endpoint = "quiet")
                2, 3 -> throw NativeFailure("DEVICE_LOST")
                else -> Prediction("hallo", endpoint = "eos")
            }
        }
        step()
        vm.play(step = true)
        val result = idle()
        assertEquals(Backend.CPU, result.settings.backend)
        assertTrue(result.error.orEmpty().contains("changed a released turn"))
        assertEquals("quiet", result.take.transcript.messages.single().endpoint)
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
