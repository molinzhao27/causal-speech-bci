package org.bitexperiments.bci

import org.bitexperiments.bci.data.*
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.random.Random

class ConversationTest {
    @get:Rule val temp = TemporaryFolder()
    private fun library() = ConversationLibrary.load(recordings(temp.root))

    @Test fun testIdsCannotMasqueradeAsValidationClips() {
        val directory = recordings(temp.root)
        val file = File(directory, "conversation_pack.json")
        val json = file.readObject()
        for (bad in listOf("test-0", "BIT-test-8", " test-9")) {
            json.getJSONArray("clips").getJSONObject(0).put("id", bad)
            file.writeText(json.toString())
            assertThrows(IllegalArgumentException::class.java) { ConversationLibrary.load(directory) }
        }
    }

    @Test fun blindSearchMatchesTrialAndDateButNeverAttemptedWords() {
        val clip = library().speech.first()
        for (query in listOf("val-7", "7", "#7", "Trial 7", "2024.05", "2024-05-08"))
            assertTrue(query, clip.matches(query, null, false))
        assertFalse(clip.matches("hello", null, false))
        assertFalse(clip.matches("val-7", "2024.05.01", true))
        assertTrue(clip.matches("theRe", null, true))
    }

    @Test fun wordSplitInsertsOnlyRecordedSamplesAndPreservesCueTimes() {
        val lib = library()
        val original = Block(lib.speech.first())
        val rest = requireNotNull(lib.donor(DAY))
        val pieces = original.split(1, rest, 75)
        assertEquals(listOf(24, 75, 40), pieces.map { it.bins })
        assertEquals(original.words, pieces.flatMap { it.words })
        assertTrue(pieces[1].looped)
        assertEquals(500, lib.trailingRest(pieces)!!.bins)
        assertNull(lib.trailingRest(pieces + lib.trailingRest(pieces)!!))
        FrameReader(lib, pieces).use { frames ->
            assertEquals(listOf(16, 107), frames.events.map { it.bin })
            var total = 0
            while (total < frames.total) {
                frames.read(total)
                repeat(frames.count * CHANNELS) { assertTrue(frames.samples.getFloat(it * 4) > 0f) }
                total += frames.count
            }
            assertEquals(139, total)
            assertEquals(11, frames.count)
        }
    }

    @Test fun sameDayJoinedRestTrimsEveryDonorAndDropsShortFragments() {
        val clip = Clip("silence", ClipKind.SILENCE, DAY, "2024.05.08", 0, 273,
            listOf(Segment(0, 104), Segment(1, 49), Segment(2, 120)), emptyList())
        assertEquals(listOf(0..63, 153..232), clip.ranges)
        assertEquals(144, clip.playable)
        assertEquals(273, clip.copy(day = -1).playable)
        assertEquals(273, clip.copy(segments = listOf(Segment(0, 273))).playable)
    }

    @Test fun mixedDayMasksOnlyIdlePrerollWhilePreservingDisplaySamples() {
        val lib = library()
        val blocks = listOf(Block(lib.speech.first(), bins = 5), Block(lib.speech.last()))
        FrameReader(lib, blocks).use { reader ->
            val ring = RasterRing()
            reader.read(0)
            ring.stage(reader.samples, reader.count)
            assertEquals(3, reader.decoderDay(false, DAY))
            assertEquals(-100f, reader.samples.getFloat(0), 0f)
            assertTrue(reader.samples.getFloat(5 * CHANNELS * 4) > 0)
            ring.commit(reader.count)
            val pixels = IntArray(RasterRing.WIDTH * RasterRing.ROWS)
            ring.copyTo(pixels)
            assertNotEquals(RasterRing.BLACK, pixels[RasterRing.WIDTH - CHUNK])
            reader.read(0)
            assertEquals(DAY, reader.decoderDay(true, DAY))
            assertTrue(reader.samples.getFloat(0) > 0)
            reader.read(16)
            assertEquals(3, reader.decoderDay(true, DAY))
        }
    }

    @Test fun rasterWrapsAndReadsOnlyTxOfTheArrivedPacket() {
        val ring = RasterRing()
        val buf = ByteBuffer.allocateDirect(CHUNK * CHANNELS * 4).order(ByteOrder.nativeOrder())
        repeat(CHUNK * CHANNELS) { buf.putFloat(it * 4, if (it % CHANNELS >= 256) 99f else -1f) }
        repeat(11) { ring.stage(buf, CHUNK); ring.commit(CHUNK) }
        val pixels = IntArray(RasterRing.ROWS * RasterRing.WIDTH)
        ring.copyTo(pixels)
        assertTrue(pixels.all { it == RasterRing.BLACK })
        buf.putFloat(255 * 4, 4f)
        ring.stage(buf, 1)
        ring.commit(1)
        ring.copyTo(pixels)
        assertNotEquals(RasterRing.BLACK, pixels.last())
        assertEquals(1, pixels.count { it != RasterRing.BLACK })
        ring.clear()
        ring.copyTo(pixels)
        assertTrue(pixels.all { it == RasterRing.BLACK })
    }

    @Test fun finiteHalfValuesIncludeSubnormalAndSignedZeroAndRejectInfinity() {
        assertEquals(.5f, halfToFloat(0x3800), 0f)
        assertEquals(1f / 16777216, halfToFloat(1), 0f)
        assertEquals((-0f).toRawBits(), halfToFloat(0x8000.toShort()).toRawBits())
        assertThrows(IllegalArgumentException::class.java) { halfToFloat(0x7c00) }
        assertThrows(IllegalArgumentException::class.java) { halfToFloat(0x7e01) }
    }

    @Test fun malformedTimelinesAndChecksumFailureNeverReachPlayback() {
        for (mutation in listOf("offset_bins" to 1, "split" to "test", "day" to 46, "kind" to "listening")) {
            val dir = recordings(temp.newFolder())
            File(dir, "conversation_pack.json").mutate {
                it.getJSONArray("clips").getJSONObject(0).put(mutation.first, mutation.second)
            }
            assertThrows(IllegalArgumentException::class.java) { ConversationLibrary.load(dir) }
        }
        val dir = recordings(temp.newFolder())
        File(dir, "conversation_pack.json").mutate { it.put("sha256", "f".repeat(64)) }
        assertThrows(IllegalArgumentException::class.java) { ConversationLibrary.load(dir) }
    }

    @Test fun diceUsesDistinctPromptsAndNeverAddsFutureReferences() {
        val library = library()
        for (seed in 0..30) {
            val blocks = library.dice(emptyList(), Random(seed))
            val speech = blocks.filter { it.clip.kind == ClipKind.SPEECH }
            assertEquals(2, speech.map { it.clip.cue }.distinct().size)
            FrameReader(library, blocks).use {
                assertTrue(it.events.zipWithNext().all { (a, b) -> a.bin <= b.bin })
                assertTrue(it.events.all { event -> event.bin in 1..it.total })
            }
        }
    }

    @Test fun partnerMessagesAreTimedSeparatelyAndNeverAffectWer() {
        val events = listOf(CueEvent(1, 0, true, "partner"), CueEvent(16, 0, true, "reply"),
            CueEvent(32, 1, false, "hello"))
        val first = Transcript().observe(Prediction(), events, 16)
        assertEquals("partner · reply", first.messages.single().text)
        assertNull(first.releasedWer.rate)
        val draft = first.observe(Prediction("hello"), events, 32)
        assertEquals(WordError(0, 1), draft.liveWer)
        assertEquals(WordError(1, 1), draft.releasedWer)
        val revised = draft.observe(Prediction("hello", endpoint = "quiet", revision = Revision("there", 50.0)), events, 48)
        assertEquals(WordError(0, 1), revised.liveWer)
        assertEquals(WordError(1, 1), revised.releasedWer)
        assertEquals(2, revised.messages.size)
    }

    @Test fun incrementalWerMatchesAnIndependentRecomputationAcrossCorrectionsAndRewind() {
        val random = Random(317)
        val vocabulary = listOf("yes", "no", "later", "go", "home")
        fun words() = List(random.nextInt(4)) { vocabulary.random(random) }
        var refs = emptyList<String>()
        var released = emptyList<String>()
        var score = TranscriptDistance.empty
        repeat(150) {
            val snapshot = score
            val before = snapshot.delivered
            refs = refs + words()
            val next = words()
            released = released + next
            val draft = words()
            score = score.advance(refs, next)
            assertEquals(before, snapshot.delivered)
            assertEquals(wordError(refs, released), score.delivered)
            assertEquals(wordError(refs, released + draft), score.displayed(refs, draft))
        }
    }

    @Test fun partnerArrivalsDoNotMoveAnExistingDraftBehindTheReply() {
        val events = listOf(CueEvent(1, 0, false, "yes"), CueEvent(23, 1, true, "reply"))
        val first = Transcript().observe(Prediction("yes"), events, 16)
        val second = first.observe(Prediction("yes"), events, 32)
        assertEquals(0, second.draftIndex)
        val final = second.observe(Prediction("yes", endpoint = "quiet"), events, 48)
        assertEquals(listOf("yes", "reply"), final.messages.map { it.text })
        assertEquals(-1, final.draftIndex)
        assertEquals(WordError(0, 1), final.releasedWer)
    }

    @Test fun predictionOnlyHonorsRevisionOnASuccessfulEndpoint() {
        val json = JSONObject().put("words", JSONArray().put("first")).put("stable", 1)
            .put("endpoint", false).put("endpoint_reason", "quiet")
            .put("rescore", JSONObject().put("live_text", "first").put("winning_text", "second").put("total_ms", 4.6))
        assertNull(Prediction.parse(json).revision)
        json.put("endpoint", true)
        assertEquals(Revision("second", 4.6), Prediction.parse(json).revision)
        json.put("rescore_error", "retry")
        val fallback = Prediction.parse(json)
        assertNull(fallback.revision)
        assertEquals("first", fallback.text)
        assertEquals("quiet", fallback.endpoint)
    }
}
