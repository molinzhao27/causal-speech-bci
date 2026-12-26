package org.bitexperiments.bci.data

import org.json.JSONArray
import org.json.JSONObject
import java.io.Closeable
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.random.Random

const val CHUNK = 16
const val CHANNELS = 512
const val BIN_MS = 20
private const val FRAME_BYTES = CHANNELS * 2
val pauseBins = listOf(75, 150, 250, 400, 500)

enum class ClipKind { SPEECH, LISTENING, SILENCE }
data class Word(val text: String, val start: Int, val end: Int)
data class Segment(val trial: Int, val bins: Int)

data class Clip(
    val id: String, val kind: ClipKind, val day: Int, val date: String?,
    val offset: Int, val bins: Int, val segments: List<Segment>, val words: List<Word>,
) {
    val cue = words.joinToString(" ") { it.text }
    val trial get() = segments.first().trial
    val session get() = date ?: "Day $day"

    // Cut 800 ms from each joined pre-onset donor. Leave continuous clips
    // and April 7 inter-trial rest untouched, just like the iOS editor.
    val ranges: List<IntRange> = if (kind == ClipKind.SILENCE && day >= 0 && segments.size > 1) {
        var start = 0
        segments.mapNotNull {
            val span = start until (start + it.bins - 40)
            start += it.bins
            span.takeIf { _ -> it.bins - 40 >= CHUNK }
        }
    } else listOf(0 until bins)
    val playable = ranges.sumOf { it.last - it.first + 1 }

    fun matches(query: String, selectedDate: String?, reveal: Boolean): Boolean {
        if (selectedDate != null && date != selectedDate) return false
        val text = query.trim().lowercase()
        if (text.isEmpty()) return true
        if (id.lowercase() == text) return true
        val number = text.removePrefix("trial").trimStart().removePrefix("val-").removePrefix("#").trim()
        if (number.length <= 3 && number.toIntOrNull() != null) return number.toInt() == trial
        return date?.contains(text.replace('-', '.').replace('/', '.')) == true ||
            (reveal || kind == ClipKind.LISTENING) && cue.contains(text, ignoreCase = true)
    }
}

data class Block(val clip: Clip, val start: Int = 0, val bins: Int = clip.bins - start) {
    init {
        require(clip.playable > 0 && start >= 0 && bins > 0)
        require(if (clip.kind == ClipKind.SILENCE) bins <= 750 else start <= clip.bins - bins)
    }
    val words = clip.words.filter { it.start >= start && it.end <= start + bins }
    val looped get() = bins > clip.playable
    fun split(after: Int, donor: Clip, duration: Int): List<Block> {
        require(clip.kind == ClipKind.SPEECH && after in 1 until words.size && duration in pauseBins)
        require(donor.kind == ClipKind.SILENCE && donor.day == clip.day)
        val cut = minOf(words[after - 1].end + 32, words[after].start)
        return listOf(copy(bins = cut - start), Block(donor, bins = duration),
            copy(start = cut, bins = start + bins - cut))
    }
}

enum class Preset(val title: String) { PARTNER("Partner"), PAUSE("Mid-pause"), CONTRAST("Heard vs. tried"), QUIET("15 s quiet") }

class ConversationLibrary(val binary: File, val index: String, val clips: List<Clip>) {
    val speech = clips.filter { it.kind == ClipKind.SPEECH && it.day >= 0 }.sortedBy { it.trial }
    val partners = clips.filter { it.kind == ClipKind.LISTENING }
    fun donor(day: Int) = clips.firstOrNull { it.kind == ClipKind.SILENCE && it.day == day }
    fun trailingRest(blocks: List<Block>): Block? {
        val last = blocks.lastOrNull() ?: return null
        if ((last.clip.kind == ClipKind.SILENCE && last.bins >= 500) ||
            blocks.none { it.clip.kind == ClipKind.SPEECH }) return null
        return donor(last.clip.day)?.let { Block(it, bins = 500) }
    }

    fun preset(preset: Preset): List<Block>? {
        val first = speech.find { it.id == "val-9" } ?: speech.firstOrNull() ?: return null
        return when (preset) {
            Preset.PARTNER -> {
                val heard = partners.sortedByDescending { it.bins }
                if (heard.size < 2) return null
                val second = speech.find { it.id == "val-430" } ?: speech.find { it.id != first.id } ?: return null
                val rest = donor(second.day) ?: return null
                listOf(Block(first), Block(heard[0]), Block(rest, bins = 150), Block(second),
                    Block(heard[1]), Block(donor(-1) ?: rest, bins = 150))
            }
            Preset.PAUSE -> {
                val c = first.takeIf { it.words.size > 1 } ?: speech.find { it.words.size > 1 } ?: return null
                val rest = donor(c.day) ?: return null
                Block(c).split((c.words.size + 1) / 2, rest, 75) + Block(rest, bins = 400)
            }
            Preset.CONTRAST -> {
                val isolated = clips.filter { it.kind == ClipKind.SPEECH && it.day == -1 }
                val trial = isolated.find { it.cue == "choice" } ?: isolated.firstOrNull() ?: return null
                val heard = partners.find { it.cue == trial.cue } ?: return null
                listOf(Block(heard), Block(trial), Block(donor(-1) ?: return null, bins = 400))
            }
            Preset.QUIET -> {
                val rest = clips.find { it.kind == ClipKind.SILENCE && it.bins >= 750 && it.segments.size == 1 } ?: return null
                val trial = speech.find { it.day == rest.day && it.trial == rest.trial && it.words.first().start >= 750 } ?: return null
                listOf(Block(rest, bins = 750), Block(trial, start = 750), Block(rest, bins = 400))
            }
        }
    }

    /** Sampling is independent of decoder outputs. Distinct prompts can have
     * duplicate trial IDs across sources, and partner clips can share spans. */
    fun dice(previous: List<Block>, rng: Random = Random.Default): List<Block> {
        val old = previous.filter { it.clip.kind == ClipKind.SPEECH }.map { it.clip.cue }.toSet()
        val heard = previous.filter { it.clip.kind == ClipKind.LISTENING }.flatMap { it.clip.segments }.map { it.trial }.toSet()
        val preferred = speech.filter { it.words.size in 3..12 }
        val fresh = preferred.filter { it.cue !in old }
        val pool = listOf(fresh, preferred).firstOrNull { it.distinctBy(Clip::cue).size >= 2 } ?: speech
        val first = pool.random(rng)
        val second = pool.filter { it.cue != first.cue }.randomOrNull(rng)
        val replies = partners.shuffled(rng).sortedBy { it.segments.any { s -> s.trial in heard } }
        val reply = replies.firstOrNull()
        val used = reply?.segments.orEmpty().map { it.trial }.toSet()
        val nextReply = replies.find { it.segments.none { s -> s.trial in used } }
        val style = rng.nextInt(3)
        val result = mutableListOf<Block>()
        fun turn(clip: Clip, partner: Clip?, next: Clip?, hesitate: Boolean) {
            val start = maxOf(0, clip.words.first().start - 150)
            val lead = ((next?.words?.first()?.start ?: 0) - 32).coerceIn(0, 96)
            val rest = maxOf(0, 34 * CHUNK - (partner?.bins ?: 0) - lead)
            val last = clip.words.last().end
            val end = minOf(clip.bins, last + if (partner == null) rest else minOf(150, rest))
            val block = Block(clip, start, end - start)
            val pause = donor(clip.day)
            val cut = (2..clip.words.size - 2)
                .filter { clip.words[it].start - clip.words[it - 1].end in 16..64 }
                .minByOrNull { abs(it - (clip.words.size + 1) / 2) }
            if (hesitate && cut != null && pause != null &&
                clip.words.zipWithNext().none { (a, b) -> b.start - a.end >= 75 }) {
                result += block.split(cut, pause, 75)
            } else result += block
            val tail = end - last
            var remaining = rest - tail
            if (partner != null) {
                if (tail < 100 && pause != null) {
                    val extra = pauseBins.first { tail + it >= 100 }
                    result += Block(pause, bins = extra)
                    remaining -= extra
                }
                result += Block(partner)
            }
            if (remaining > 0) donor(partner?.day ?: clip.day)?.let {
                result += Block(it, bins = pauseBins.firstOrNull { n -> n >= remaining } ?: 500)
            }
        }
        if (style == 2) donor(first.day)?.takeIf { it.trial != first.trial }?.let { result += Block(it, bins = 75) }
        turn(first, reply, second, style == 1)
        if (second != null) turn(second, nextReply.takeIf { style == 0 }, null, false)
        return result
    }

    companion object {
        fun load(directory: File): ConversationLibrary {
            val m = directory.member("conversation_pack.json").readObject()
            val index = m.validationIndex()
            require(m.getInt("schema_version") == 1 && m.getString("participant") == "T15" &&
                m.getInt("channels") == CHANNELS && m.getInt("bin_ms") == BIN_MS &&
                m.getInt("chunk_bins") == CHUNK && m.getString("dtype") == "<f2" &&
                m.getString("file") == "conversation_pack.bin") { "Expected a T15 conversation pack" }
            val file = directory.member("conversation_pack.bin")
            require(file.length() in 1 until 900_000_000L && file.length() % FRAME_BYTES == 0L)
            var offset = 0
            val ids = hashSetOf<String>()
            val clips = m.getJSONArray("clips").objects { row ->
                row.checkRow(index)
                val id = row.getString("id")
                val kind = ClipKind.valueOf(row.getString("kind").uppercase())
                val day = row.getInt("day")
                val date = if (row.isNull("date")) null else row.getString("date")
                val bins = row.getInt("bins")
                require(id.validRecordingId() && ids.add(id) && day in -1..44 && bins > 0 &&
                    row.getInt("offset_bins") == offset && bins <= file.length() / FRAME_BYTES - offset)
                require(row.getString("normalization") == if (day == -1) "past_block12" else "released_t15")
                require(day == -1 || kind != ClipKind.LISTENING)
                if (day == -1) {
                    val isolated = m.getJSONObject("isolated")
                    require(date == "2024.04.07" && isolated.getString("stats_behavior") == "attempted" &&
                        isolated.getJSONArray("stats_blocks").run { length() == 1 && getInt(0) == 12 })
                }
                var remaining = bins
                val segments = row.getJSONArray("segments").objects { segment ->
                    segment.checkRow(index)
                    val count = segment.getInt("bins")
                    val trial = segment.getInt("trial")
                    require(count in 1..remaining && trial >= 0 && segment.getInt("start_bin") >= 0)
                    if (day == -1) require(segment.getInt("block") == if (kind == ClipKind.SPEECH) 19 else 15)
                    remaining -= count
                    Segment(trial, count)
                }
                require(remaining == 0)
                var last = 0
                val words = row.getJSONArray("words").objects { word ->
                    val w = Word(word.getString("text"), word.getInt("start_bin"), word.getInt("end_bin"))
                    require(w.start >= last && w.end in (w.start + 1)..bins && normalizedWords(w.text).size == 1)
                    last = w.end
                    w
                }
                require(words.isEmpty() == (kind == ClipKind.SILENCE))
                Clip(id, kind, day, date, offset, bins, segments, words).also {
                    require(it.playable > 0)
                    offset += bins
                }
            }
            require(clips.any { it.kind == ClipKind.SPEECH && it.day >= 0 } &&
                offset * FRAME_BYTES.toLong() == file.length())
            require(file.inputStream().sha256() == validDigest(m.getString("sha256"))) { "Recording checksum mismatch" }
            return ConversationLibrary(file, index, clips)
        }
    }
}

inline fun <T> JSONArray.objects(f: (JSONObject) -> T) = List(length()) { f(getJSONObject(it)) }

// Convert all finite IEEE binary16 values exactly, including subnormals.
// Decoding in Kotlin keeps the JVM tests and Android file reader identical.
private val halfValues by lazy {
    FloatArray(65536) { bits ->
        val sign = (bits and 0x8000) shl 16
        val exp = bits ushr 10 and 31
        val frac = bits and 1023
        when (exp) {
            0 -> if (frac == 0) Float.fromBits(sign) else (if (sign == 0) frac else -frac) * (1f / 16777216)
            31 -> Float.NaN
            else -> Float.fromBits(sign or ((exp + 112) shl 23) or (frac shl 13))
        }
    }
}

fun halfToFloat(bits: Short): Float = halfValues[bits.toInt() and 0xffff].also {
    require(it.isFinite()) { "Non-finite neural value" }
}

data class CueEvent(val bin: Int, val block: Int, val partner: Boolean, val text: String)

/** A seekable grid of real samples. Caller advances only after a successful
 * prediction. A splice inside a quantum never adds a flush or a time gap. */
class FrameReader(library: ConversationLibrary, val blocks: List<Block>) : Closeable {
    private val raw = ByteBuffer.allocateDirect(CHUNK * FRAME_BYTES).order(ByteOrder.LITTLE_ENDIAN)
    val samples: ByteBuffer = ByteBuffer.allocateDirect(CHUNK * CHANNELS * 4).order(ByteOrder.nativeOrder())
    private val archive = RandomAccessFile(library.binary, "r")
    private val starts = blocks.runningFold(0) { sum, block -> Math.addExact(sum, block.bins) }
    val total = starts.last()
    val events = blocks.flatMapIndexed { i, b ->
        val partner = b.clip.kind == ClipKind.LISTENING
        b.words.map {
            CueEvent(starts[i] - b.start + if (partner) it.start + 1 else it.end, i, partner, it.text)
        }
    }
    var day = 0
        private set
    var dayStart = 0
        private set
    var count = 0
        private set

    fun read(at: Int) {
        require(at in 0 until total)
        var i = starts.binarySearch(at).let { if (it >= 0) it else -it - 2 }
        count = minOf(CHUNK, total - at)
        var filled = 0
        dayStart = 0
        day = blocks[i].clip.day
        raw.clear()
        while (filled < count) {
            val b = blocks[i]
            val local = at + filled - starts[i]
            if (day != b.clip.day) {
                day = b.clip.day
                dayStart = filled
            }
            var source = (b.start + local) % b.clip.playable
            var rangeIndex = 0
            while (true) {
                val range = b.clip.ranges[rangeIndex]
                val length = range.last - range.first + 1
                if (source < length) break
                source -= length
                rangeIndex++
            }
            val span = b.clip.ranges[rangeIndex]
            val begin = source + span.first
            val n = minOf(count - filled, b.bins - local, span.last - begin + 1)
            raw.limit((filled + n) * FRAME_BYTES)
            var offset = (b.clip.offset.toLong() + begin) * FRAME_BYTES
            while (raw.hasRemaining()) {
                val bytes = archive.channel.read(raw, offset)
                check(bytes > 0) { "Truncated recording" }
                offset += bytes
            }
            filled += n
            if (local + n == b.bins) i++
        }
        raw.flip()
        samples.clear()
        while (raw.hasRemaining()) samples.putFloat(halfToFloat(raw.short))
        samples.flip()
    }

    fun decoderDay(awake: Boolean, boundDay: Int): Int {
        if (dayStart == 0) return day
        if (awake) return boundDay
        // Preroll from another day is invalid. Keep the 16-bin acquisition grid.
        for (i in 0 until dayStart * CHANNELS) samples.putFloat(i * 4, -100f)
        return day
    }

    override fun close() = archive.close()
}
