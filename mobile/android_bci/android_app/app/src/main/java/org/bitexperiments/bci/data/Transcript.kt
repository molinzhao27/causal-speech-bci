package org.bitexperiments.bci.data

import org.json.JSONObject

private val ignoredCharacters = Regex("[^a-zA-Z' -]")

fun normalizedWords(text: String): List<String> = text.replace(ignoredCharacters, "")
    .replace("- ", " ").lowercase().replace("--", "").replace(" '", "'")
    .split(' ').filter(String::isNotEmpty)

data class WordError(val edits: Int, val words: Int) {
    val rate: Double? get() = if (words == 0) null else edits.toDouble() / words
    val label get() = rate?.let { "%.1f%%".format(it * 100) } ?: "—"
}

private fun extendDistance(edge: IntArray, word: String, other: List<String>) {
    var diagonal = edge[0]
    edge[0]++
    for (i in other.indices) {
        val old = edge[i + 1]
        edge[i + 1] = if (word == other[i]) diagonal else 1 + minOf(diagonal, old, edge[i])
        diagonal = old
    }
}

fun wordError(reference: List<String>, hypothesis: List<String>): WordError {
    val row = IntArray(hypothesis.size + 1) { it }
    for (word in reference) extendDistance(row, word, hypothesis)
    return WordError(row.last(), reference.size)
}

/** Append only the new edges of the edit-distance table. An immutable snapshot
 * can be shared between live and released words, and saved at an endpoint for
 * recovery. Revisable drafts run against a temporary copy of the last column. */
class TranscriptDistance private constructor(
    private val words: List<String>, private val row: IntArray, private val column: IntArray,
) {
    val delivered = WordError(column.last(), column.lastIndex)

    fun advance(references: List<String>, released: List<String>): TranscriptDistance {
        if (references.size == column.lastIndex && released.isEmpty()) return this
        val nextRow = row.copyOf(row.size + released.size)
        val nextCol = column.copyOf(references.size + 1)
        for (i in column.lastIndex until references.size) {
            extendDistance(nextRow, references[i], words)
            nextCol[i + 1] = nextRow[words.size]
        }
        for (i in released.indices) {
            extendDistance(nextCol, released[i], references)
            nextRow[row.size + i] = nextCol.last()
        }
        return TranscriptDistance(if (released.isEmpty()) words else words + released, nextRow, nextCol)
    }

    fun displayed(references: List<String>, draft: List<String>): WordError {
        if (draft.isEmpty()) return delivered
        val copy = column.copyOf()
        for (word in draft) extendDistance(copy, word, references)
        return WordError(copy.last(), references.size)
    }

    companion object {
        val empty = TranscriptDistance(emptyList(), intArrayOf(0), intArrayOf(0))
    }
}

fun JSONObject.finite(key: String) = optDouble(key, Double.NaN).takeIf { it.isFinite() && it >= 0 }

data class QwenTelemetry(
    val cacheHitTokens: Int,
    val advancedTokens: Int,
    val rolledBack: Boolean,
    val memoHit: Boolean,
    val liveQwenMs: Double?,
    val liveCalls: Int = 0,
    val marginSkips: Int = 0,
    val escalations: Int = 0,
    val greedyFastPaths: Int = 0,
    val unionCandidates: Int = 0,
    val pass2Ms: Double? = null,
    val pass2Skipped: Boolean = false,
    val contextTurns: Int? = null,
    val questionScoring: Boolean = false,
) {
    companion object {
        fun parse(json: JSONObject): QwenTelemetry? {
            val calls = json.optInt("live_qwen_calls").coerceAtLeast(0)
            val skips = json.optInt("live_qwen_skipped_margin").coerceAtLeast(0)
            val escalations = json.optInt("live_escalations").coerceAtLeast(0)
            val fast = json.optInt("live_greedy_fast_paths").coerceAtLeast(0)
            val union = json.optInt("pass2_union_candidates").coerceAtLeast(0)
            val skipped = json.optBoolean("pass2_skipped")
            val context = json.optInt("cross_turn_context_turns", -1).takeIf { it in 0..2 }
            val question = json.optBoolean("question_scoring")
            if (json.isNull("cache_hit_tokens") && calls == 0 && skips == 0 &&
                escalations == 0 && fast == 0 && union == 0 && !skipped && context == null && !question) return null
            return QwenTelemetry(
                json.optInt("cache_hit_tokens").coerceAtLeast(0),
                json.optInt("advanced_tokens").coerceAtLeast(0),
                json.optBoolean("rolled_back"), json.optBoolean("memo_hit"), json.finite("live_qwen_ms"),
                calls, skips, escalations, fast, union, json.finite("pass2_ms"), skipped, context, question,
            )
        }
    }
}

data class Revision(val winner: String, val totalMs: Double?, val qwen: QwenTelemetry? = null)
data class Prediction(
    val text: String = "",
    val stable: Int = 0,
    val awake: Boolean = false,
    val score: Double = 0.0,
    val endpoint: String? = null,
    val revision: Revision? = null,
    val rescoreError: String? = null,
    val gpuMs: Double? = null,
    val hold: Int = 0,
    val holdGoal: Int = 0,
    val woke: Boolean = false,
    val rolled: Boolean = false,
    val refreshed: Boolean = false,
    val liveQwen: QwenTelemetry? = null,
    val liveQwenError: String? = null,
) {
    companion object {
        fun parse(json: JSONObject): Prediction {
            val words = json.optJSONArray("words")
            val text = if (words != null) (0 until words.length()).joinToString(" ") { words.getString(it) }
                else json.optString("text")
            val reason = when (val e = json.opt("endpoint")) {
                true -> json.optionalText("endpoint_reason") ?: "endpoint"
                is String -> e.takeUnless { it.lowercase() in listOf("", "false", "none", "null") }
                else -> null
            }
            val lm = if (reason != null) json.optJSONObject("rescore") else null
            val winner = lm?.optionalText("winning_text")?.takeIf { value ->
                normalizedWords(value).isNotEmpty() || (lm.optBoolean("preserve_digits") && value.any { it in '0'..'9' })
            }
            val error = json.optionalText("rescore_error") ?: lm?.optionalText("error")
            val live = lm?.optionalText("live_text") ?: text
            return Prediction(
                text = live, stable = json.optInt("stable"), awake = json.optBoolean("awake"),
                score = json.finite("score") ?: 0.0, endpoint = reason,
                revision = if (winner != null && error == null)
                    Revision(winner, lm.finite("total_ms"), QwenTelemetry.parse(lm)) else null,
                rescoreError = error, gpuMs = json.finite("gpu_ms") ?: json.optJSONObject("timing")?.finite("gpu_ms"),
                hold = json.optInt("hold"), holdGoal = json.optInt("hold_goal"),
                woke = json.optBoolean("woke"), rolled = json.optBoolean("rolled"),
                refreshed = json.optBoolean("refreshed"),
                liveQwen = QwenTelemetry.parse(json), liveQwenError = json.optionalText("live_qwen_error"),
            )
        }
    }
}

fun JSONObject.optionalText(key: String): String? = (opt(key) as? String)?.takeIf { it.isNotBlank() }

data class Message(
    val text: String,
    val original: String = text,
    val endpoint: String? = null,
    val revision: Revision? = null,
    val partnerBlock: Int? = null,
    val bin: Int,
)

data class Transcript(
    val messages: List<Message> = emptyList(),
    val draft: String = "",
    val stable: Int = 0,
    val references: List<String> = emptyList(),
    val draftIndex: Int = -1,
    private val deliveredScore: TranscriptDistance = TranscriptDistance.empty,
    private val originalScore: TranscriptDistance = deliveredScore,
    val releasedWer: WordError = WordError(0, 0),
    val displayedWer: WordError = WordError(0, 0),
    val liveWer: WordError = WordError(0, 0),
    val lastReleaseWer: WordError? = null,
    val releaseCount: Int = 0,
    val eventsSeen: Int = 0,
) {
    /** Observer only. Neither attempted cues nor partner messages are available
     * to the decoder. A quiet EOF leaves a visible draft undelivered. */
    fun observe(result: Prediction, events: List<CueEvent>, end: Int): Transcript {
        var refs = references
        var bubbles = messages
        var seen = eventsSeen
        while (seen < events.size && events[seen].bin <= end) {
            val event = events[seen++]
            if (event.partner) {
                val index = bubbles.indexOfLast { it.partnerBlock == event.block }
                if (index < 0) bubbles += Message(event.text, partnerBlock = event.block, bin = end)
                else {
                    val combined = bubbles[index].text + " · " + event.text
                    bubbles = bubbles.toMutableList().apply { set(index, get(index).copy(text = combined, original = combined)) }
                }
            } else refs += normalizedWords(event.text)
        }
        val release = result.endpoint != null && result.text.isNotBlank()
        val next = if (release) "" else result.text
        if (!release && next == draft && eventsSeen == seen) {
            return if (result.stable == stable) this else copy(stable = result.stable)
        }
        val insertion = draftIndex.takeIf { it in 0..bubbles.size } ?: bubbles.size
        val winner = result.revision?.winner ?: result.text
        if (release) {
            val message = Message(winner, result.text, result.endpoint, result.revision, bin = end)
            bubbles = bubbles.toMutableList().apply { add(insertion, message) }
        }
        val released = if (release) normalizedWords(winner) else emptyList()
        val original = if (release && result.revision != null) normalizedWords(result.text) else released
        val finalScore = deliveredScore.advance(refs, released)
        val liveScore = if (deliveredScore === originalScore && original == released) finalScore
            else originalScore.advance(refs, original)
        val draftTokens = if (next.isBlank()) emptyList() else normalizedWords(next)
        val delivered = finalScore.delivered
        val displayed = finalScore.displayed(refs, draftTokens)
        return Transcript(
            messages = bubbles, draft = next, stable = if (release) 0 else result.stable,
            references = refs, draftIndex = if (next.isBlank()) -1 else insertion,
            originalScore = liveScore, deliveredScore = finalScore, releasedWer = delivered,
            displayedWer = displayed, liveWer = if (finalScore === liveScore) displayed else liveScore.displayed(refs, draftTokens),
            lastReleaseWer = if (release) delivered else lastReleaseWer,
            releaseCount = releaseCount + if (release) 1 else 0, eventsSeen = seen,
        )
    }
}
