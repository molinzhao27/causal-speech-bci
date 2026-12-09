# Listening-data and turn-taking audit (Fable 5.2, read-only, validation only)

4 December 2026. No repo file was edited and BIT-test was never opened. Two CPU probes ran through gq
(`mac:194`, 37 min; `mac:195`, 8 min; both rc 0). Scripts and outputs are in this scratchpad.

## Verdict

**Go with conditions for T15 2024.04.07 only. No-go for both T12 files. Keep T15 2024.06.14 out of any headline.**

The listening score on 04.07 is set by the z-score reference, not by the listening. With the same checkpoints,
thresholds and blocks, it moves from 0 to 23 false words per minute when only the scaler changes. "Zero false text
while listening" can't be claimed from these files. What they can support is narrower: under a pre-specified,
speech-referenced scaler the wake gate showed no stimulus-locked response to heard words, while it fired on every
attempted word that day.

## 1. Dates

| File | Where it falls | Distance |
|---|---|---|
| T15 2024.04.07 isolated | Not one of the 45 cache days. Inside the historical calendar range, between day 31 (2024.03.17) and day 32 (2024.04.25) | 21 days after the nearest earlier training day, 18 before the next. Days 32 and 33 have no validation trials, so the nearest validation session is day 31 |
| T15 2024.06.14 interleaved | Cache day 35, a future day for every historical checkpoint | 47 days after the last training day (day 33, 2024.04.28) |
| T12 2023.08.15 isolated | After the whole cache (last day 23 = 2022.08.25) | 390 days after historical day 15, 355 after day 23 |
| T12 2024.04.11 interleaved | After the whole cache | 630 days after day 15, 595 after day 23 |

On 06.14, Kunz used blocks 3/4/5/7/8. The cache's day-35 block indices are 0/8/10 (train) and 11 (val), and they
are zero-based (day 28 shows 0/2/5/10/12 against the release's 1/3/6/11/13). So the release blocks are 1/9/11/12
and nothing overlaps.

## 2. Preprocessing, trial structure and the positive control

**Does the 04.07 format match the cache?** Converter: `ops/mechinterp/kunz_to_b2t.py`.

| Property | Status |
|---|---|
| 512-column layout (256 TX, then 256 SBP; identity channel order) | Exact on 2024.03.03 trials present in both releases. On 04.07, supported by correlation structure and now by decoding |
| TX threshold (−4.5 × RMS) | Proven on 03.03 only. On 04.07 the rates are consistent; not proven |
| SBP (raw power, no log) | Exact on 03.03 |
| 20 ms bins | Raw files are 10 ms; rebinned 2:1 per block (TX summed, SBP averaged). Exact on 03.03 |
| z-score | Same rule (this trial plus the previous 9, clip ±10), but pooled over 21–41 s of single-word clips against about 170 s of sentences in the cache |

The stored `kunz_b2t` clips equal a fresh conversion exactly (max difference 0.0).

**Listening trial structure.** Seven single-syllable words (ban, choice, day, feel, kite, though, were) plus
DO_NOTHING, played by the task computer. Each trial is 1.5 s with the audio cue, 0.5 s grey square, 0.49 s gap.
Two blocks (6 and 15) of 80 trials, 200 s each: 6.67 minutes, 140 heard words, 20 DO_NOTHING. The readme doesn't
say what a DO_NOTHING trial plays in a listening block.

**Three ways the stored clips don't fit a splice:**

- They are per-trial clips (attempted 4.1 s, listening 2.1 s). The time between trials is cut.
- `b2t/` z-scores listening against listening only. `ref/` uses fixed statistics from both attempted blocks.
- The cued arm forces a final commit. It produced text on 20 of 20 DO_NOTHING clips and 140 of 140 listening
  clips, so it can never score listening.

**Harness check.** On 8 day-31 validation trials my harness reproduced the archived cued transcripts and first
wake bins exactly (8/8, both checkpoints), at the archived train-calibrated thresholds (0.00184 base, 0.00063
Conv-FT).

**Positive control: 04.07 attempted, blocks 12 and 19 (140 word trials, 20 DO_NOTHING)**

| | v2b_base | v2b_convft |
|---|---|---|
| Uncued stream: word trials with the gate above threshold | 140 / 140 | 140 / 140 |
| Same, DO_NOTHING trials (with a wake) | 1 / 20 (0) | 3 / 20 (4) |
| Wakes in the go period / in the cue period | 55 / 0 | 39 / 0 |
| Uncued stream: cue word delivered | 33 / 140 | 33 / 140 |
| Cued clips: exact single word, all 7 words | 48 / 140 | 51 / 140 |
| Cued clips: the 5 words that occur in training text | 47 / 100 | 50 / 100 |
| Cued clips: "ban" and "kite" (0 training occurrences) | 1 / 40 | 1 / 40 |

Detection passes: every attempted word trips the gate and the cue period never does. Conv-FT also wakes on 4 of 20
DO_NOTHING trials. Word identity passes weakly. Misses are mostly sound-alikes ("where", "no", "cut", "band";
counting a hand-made list written after seeing the outputs gives 60 and 58 of 140), so the decoder is reading
articulation, but isolated words are far from the 9–10% sentence WER. This rules out "silent because of channel
mismatch or drift" on 04.07. It doesn't show accurate decoding there.

In the uncued attempted stream the controller sat in SPEAKING 82–87% of the time and closed 50 (base) and 33
(Conv-FT) turns for 140 words.

**Listening: 04.07 blocks 6 and 15, continuous, wakes / false words per block**

| Scaler | base, block 6 | base, block 15 | Conv-FT, block 6 | Conv-FT, block 15 |
|---|---|---|---|---|
| Listening-only rolling pool (as `b2t/`) | 22 / 117 | 32 / 37 | 19 / 41 | 20 / 38 |
| Attempted blocks 12 and 19 (as `ref/`) | 12 / 0 | 1 / 0 | 23 / 6 | 7 / 0 |
| Attempted block 12 only | 5 / 0 | 2 / 0 | 20 / 1 | 1 / 0 |

- Totals: 23.1 and 11.9 false words per minute with the listening-only pool; 0 and 0.9 with the attempted
  statistics. This is not a start-of-block effect (6 of 117 words fall in the first ten trials).
- **Only one cell is past-only:** block 15 with block-12 statistics (2 wakes, 0 words for base; 1 wake, 0 words
  for Conv-FT; 3.33 minutes each). Block 6 has no overt speech before it that day (blocks 3–5 are reading and
  imagined speech), so every speech-referenced number for block 6 uses later data.
- The heard word was never reproduced (0 of 140 in every condition).
- No stimulus-locked response: the share of gate-above-threshold moments is flat across the trial (base, block 15:
  0, 0, 1.4%, 1.6% in successive 0.64 s windows), and 33–57% of wakes fall in the stimulus period, which is 60% of
  the time.
- Heard-word trials were not more active than DO_NOTHING trials (AUROC 0.37–0.42), but what DO_NOTHING plays is
  unverified, so the within-trial profile above is the cleaner evidence.
- Attempted against listening separates without a threshold (AUROC 0.93–1.00).
- For scale: the existing same-day silence suite gives v2b_base 17.9 false words per minute over 1,197 s. Rest is
  already not silent in that suite.

**T15 06.14 (future day, zero-shot).** Like-for-like cued clips with attempted-referenced scaling: 21 and 17 of 154
exact, against 50 and 56 of 140 on 04.07. In the uncued stream (blocks 4 and 7) the calibrated gate fires on rest:
DO_NOTHING 5/10 (base) and 9/10 (Conv-FT), listening 42/70 and 62/70, attempted 68/70 and 70/70. The gate
statistic still ranks attempted above listening (AUROC 0.95 and 0.91). The scaler pool there is mostly non-speech,
so drift and scaling aren't separated; the date alone is enough to exclude it.

**T12.** Not usable:

- 2024.04.11 `spikePow` is byte-identical to `binnedTX`, so the file has no spike-band power.
- No channel correspondence could be found. Kunz lists arrays as 1–64 and 65–128. Five candidate mappings to the
  cache all scored inside the shuffle null (at most 0.054, null 99th percentile 0.057–0.086), while two cache days
  agree at 0.66–0.71.
- Threshold-crossing rates differ about 7× between the two T12 files.
- 2024.04.11 has no labelled listening cue (`word$0`, `(attempted)$1`, `(imagined)$1`).
- There is no T12 converter or golden test, and the cache's block and day standardisation can't be rebuilt.

## 3. Splice artifacts and statistics

**What a cross-session splice can show.** The model has no day-specific input, the gate looks at the last 0.64 s
and the idle buffer holds 2.88 s. Once a gap is longer than about 3 s the decoder sees only 04.07 data, so the
splice measures what the standalone blocks measure, plus two seams. The seams add two risks: a step in covariance
that the causal front end may read as an onset, and listening activity arriving while the previous turn is still
open, which can delay the endpoint or append words to the user's turn. The scaler problem gets worse: cache trials
exist only as z-scores, so the listening segment's scale relative to its neighbours has to be chosen, and section 2
shows that choice sets the result.

**Tests that isolate each effect** (same gaps, lengths and orderings, paired):

| Gap filled with | Tells you |
|---|---|
| A. Same-session silence donors (existing suite) | Baseline |
| B. 04.07 rest (DO_NOTHING and between-trial segments) | Seam effect = B − A |
| C. 04.07 listening stimulus segments | Listening effect = C − B |
| D. 04.07 attempted words | The gate still fires across this seam, as it must |

A version with no cross-session seam exists only inside 04.07: attempted single words as turns, listening trials
as the partner. Given the 82–87% SPEAKING time above, a partner trial will usually land inside an open turn.
Report that as the result it is.

**Multi-seed full-validation sequence.** K orderings of the same 535 trials are not K samples. They are one
sample rearranged. The spread across orderings is ordering sensitivity. SD/√K shrinks to zero as K grows while the
real uncertainty stays put, so it must not be reported as a confidence interval.

1. Point estimate: the pooled metric averaged over the K orderings.
2. Interval: bootstrap the 30 sessions (16 for T12) on per-session edit and word counts averaged over orderings.
   Paired contrasts share orderings and gaps; use the exact session sign-flip from the 3 December audit.
3. Report the ordering SD and range separately, labelled as ordering variability. I expect it to be small because
   the controller resets at each endpoint, but Conv-FT misses 64 of 535 turns in the archive, so carry-over is
   real and the K runs should measure it.
4. Make session-blocked recorded order primary. A full shuffle makes nearly every boundary a cross-session seam
   and spreads one session's carry-over into others, which weakens the session bootstrap.
5. Call them ordering seeds. There is one training seed, one participant, and a development set that also
   selected Conv-FT.

The listening rate has a limit the session bootstrap doesn't cover: one day, two blocks, 400 s. Filling 534 gaps
reuses that material several times, so n is segments or blocks, not gaps. A zero count bounds the rate at about
0.45 events per minute over 6.67 minutes (0.9 over the one past-only block), and only if events were independent,
which the block differences above contradict.

## 4. Protocol for Astra

1. **Freeze first:** checkpoint hashes, thresholds (train-calibrated, plus fixed 0.35 as a declared sensitivity
   row), wake mode, scaler, gap lengths, K, metrics and pass criteria. Tune nothing on 04.07.
2. **Add a block-continuous converter mode** for 04.07.
   - Primary scaler: statistics from attempted block 12, applied to listening block 15 (past-only).
   - Block 6 is reported separately and labelled as using later data.
   - Stress row: listening-only pool, as the prolonged-listening case. Report it every time.
3. **Positive control before any listening number**, same scaler and threshold. This audit has already looked at
   the attempted blocks, so set criteria on the untouched mouthed blocks (9, 17) or declare them post hoc.
   Suggested: gate fires on at least 90% of word trials and at most 10% of DO_NOTHING trials. Conv-FT's 3–4 of 20
   on the attempted blocks would not meet the second.
4. **Standalone listening is the primary listening result:** uncued controller, per block. Report wakes and false
   words per minute, time in SPEAKING, and the within-trial gate profile. Reading blocks (3, 13) are a second
   passive comparator. Find out what DO_NOTHING plays before using it as rest.
5. **Turn-taking:** the 04.07-only version first; the cross-session splice as a secondary stress test with arms
   A–D. Use each 04.07 segment at most once per ordering, or cluster by segment.
6. **Full sequence:** session-blocked order, K of 3 to 5, statistics as in section 3.
7. **Excluded:** both T12 files; 06.14 from headlines (its threshold-free gate ranking can go in a supplement,
   labelled future-day zero-shot); the cued arm for anything without speech; BIT-test.
8. **Wording:** "no stimulus-locked wake response on one session of isolated single words", with the scaler
   named. Not "zero false text" and not "listening to a partner".

## Limits of this audit

CPU, greedy, LA-3, one wake mode, no reviser, one training seed. My rolling scaler pools 25–50 s where the cache
pools about 170 s. Only two of the five 06.14 blocks were streamed. Where the audio falls inside a 06.14 listening
trial isn't documented.
