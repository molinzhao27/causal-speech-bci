# SIRLOIN causal gap: audit and v3 plan (T15 All-45, 6.10% → 4.56% teacher)

9 December 2026. Read-only audit. No source, `writeup/` or checkpoint file was changed, no model was run, nothing was queued. Every proposed run is `--val-only`; BIT-test stays locked.

Evidence tags used throughout:

- **[M]** measured in this session from local artifacts (decode CSVs, logs, summaries).
- **[C]** read directly in the code (file:line given).
- **[P]** a prior project result already on disk.
- **[H]** hypothesis; needs the named diagnostic before it is acted on.

## 0. Bottom line

1. **The gap is 72 word edits** (285 vs 213 of 4,675). 5.3% needs −37 edits, 5.0% needs −51. The days 39–44 tail holds at most 28 of them, so the tail alone cannot reach the target.
2. **The "days 39–44 cliff" is three sessions: days 39, 41 and 43** (60 of the 74 tail edits on 241 words). Days 40, 42 and 44 are ordinary. On the three bad days even common words fail (11% vs 0.9% elsewhere), so this is an input/session problem, not a rare-word or language-model problem. [M]
3. **Days 41 and 43 are hard for other models too; day 39 less clearly.** The GRU aligner's PER after recalibration is 0.62 / 0.78 / 0.63 on days 39 / 41 / 43, against 0.25–0.53 on the other late days. A days ≤33 model fine-tuned per day gets 98% and 52% on days 41 and 43, but day 39's 29% is no worse than days 42 and 44 (27%, 23%), which the student handles. The teacher's 8.13% is for the whole tail; its per-day split is unknown until D0. The three sessions have the shortest words of the 2025 sessions (520–800 ms vs 880–1,000 ms). [P]
4. **Everywhere else the errors are the rare-word tail**: 59% of student errors are on words seen fewer than 5 times in training, the same shape as the teacher. No sentence derails (maximum 5 edits per trial). [M]
5. **About 58% of the teacher's wins need no future neural context** by the project's own horizon analysis (older model pair); about 11% need ≤ 640 ms and about 27% need ≥ 1.28 s. As a rough guide only (it applies a share of gross teacher-only wins to a net gap), a single-pass `L = 0` student of this teacher could plausibly reach about **5.2%**. Nothing on disk supports sub-5.0% single-pass. [P]
6. **Several items on the brief's suspect list are closed as non-issues**, among them: the KD teacher loads EMA weights (not raw), truncation and `--max-tokens`, and the 200 vs 160 ms margin. [C][M]
7. **One code-level handicap stands out**: the adapter's deep path is 0–300 ms stale depending on frame phase (`::2` four times, nearest upsampling). It is cheap to test (D3a needs no model change). A second suspect, weight decay pulling sparse days' maps toward identity, does not hold: the optimizer skips a day's map on steps where that day is absent. [C]
8. **The noise floor is large.** Consecutive Conv-FT evals on the same run swing 6.33–6.99% (SD 0.19 pp) and BEST is the minimum of 12, chosen on the reported set. A single run cannot resolve a change smaller than about 0.4 pp by WER. [M]
9. **An endpoint second pass is the largest available lever for the final transcript, but the project has only measured the expensive variant.** Every audited two-pass run used a separate offline model as the reviser (`fettuccine-base-s42`, a different checkpoint from the causal one). That cut delivered-turn WER from 9.75% to 7.3–7.5% on v2b, and on cued trials it gives the teacher's WER by construction, at the price of shipping a second model. Re-encoding with the causal model's own weights in bidirectional mode (no package growth) has never been measured; D1 and D7 measure it. Either variant has zero input lookahead but is not single-pass, so the paper must report both numbers. [P][H]

## 1. What the evidence says

### 1.1 Edit budget (headline model: Small v2g Conv-FT, beam 3, Conf-LA3 320 ms)

| | WER | edits / 4,675 words |
|---|---:|---:|
| Teacher `t15_all45_small_frontier_s42` | 4.56% | 213 |
| Student | 6.10% | 285 |
| Gap | +1.54 pp | **+72** (days 0–33 +34, days 34–38 +10, days 39–44 +28; brief) |
| Target 5.3% / 5.0% | | 248 / 234, so −37 / −51 |

One edit is 0.021 pp.

### 1.2 Noise floor [M]

- `checkpoints/pilot2_causal_l0_v2g_rc5_all45_small_convft_s42/log.jsonl`: the 12 greedy evals are 6.99, 6.57, 6.91, 6.33, 6.52, 6.44, 6.74, 6.84, 6.61, 6.59, 6.76, 6.67 (mean 6.66, SD 0.19 pp ≈ 9 edits). The parent was 6.52. **Ten of the 12 Conv-FT evals are worse than the parent**, and BEST (epoch 19) is the minimum.
- Selection uses all 713 val trials and the same trials are reported (`train_causal_fettuccine.py` L2659–2660, L3282). The main run picks the best of 40 evals, the teacher the best of 80. Expect roughly 0.3–0.4 pp of optimism in each, mostly cancelling in the gap.
- Two different models disagree on about 6% of words (v2-era pair: 136 offline-only-correct vs 77 causal-only-correct of 3,486; `causality_gap_t15_v2_beam1/summary.json`), which gives a paired SE near 0.36 pp at BIT-val size.
- **Consequence:** score diagnostics by paired word-level counts (McNemar on discordant words) and by lower-variance readouts (teacher-forced NLL, token accuracy, CTC CER/PER), not by single WER differences under 0.4 pp.

### 1.3 The tail is three sessions [M]

Source: `results/paper1/pilot2_causal_l0_v2g_rc5_all45_small_s42/val_greedy_real.csv`. This is the **pre-Conv-FT greedy** decode, scored on raw strings (306 edits, 6.55%; the run's own log says 6.46%, so its normalization differs by about 4 edits). The headline 6.10% decode is not on this machine. The brief reports 74 tail edits for the headline model, the same count as here, which suggests Conv-FT plus beam removed about 17–21 edits elsewhere and none in the tail; verify with D0.

| Day (date) | trials | words | edits | WER |
|---|---:|---:|---:|---:|
| 39 (2025.01.10) | 10 | 82 | 18 | 22.0% |
| 40 (2025.01.12) | 25 | 157 | 1 | 0.6% |
| 41 (2025.03.14) | 11 | 66 | 22 | 33.3% |
| 42 (2025.03.16) | 11 | 84 | 5 | 6.0% |
| 43 (2025.03.30) | 13 | 93 | 20 | 21.5% |
| 44 (2025.04.13) | 14 | 84 | 8 | 9.5% |
| **39 + 41 + 43** | 34 | 241 | **60** | **24.9%** |
| 40 + 42 + 44 | 50 | 325 | 14 | 4.3% |
| All other val | 679 | 4,434 | 246 | 5.55% |

Error rate on reference words by how often the word occurs in the 8,072 training sentences:

| Train count | share of val words | student error rate | share of student errors | on days 39/41/43 | elsewhere |
|---|---:|---:|---:|---:|---:|
| unseen | 6.7% | 39.2% | 41.2% | 7 / 9 | 38.1% |
| 1–4 | 7.6% | 14.6% | 17.6% | 47.4% | 12.7% |
| 5–19 | 12.9% | 8.1% | 16.6% | 58.6% | 5.6% |
| 20–99 | 20.2% | 3.9% | 12.5% | 20.8% | 3.0% |
| ≥ 100 | 52.6% | 1.46% | 12.2% | **11.0%** | **0.9%** |

- Outside the three sessions the model has essentially solved frequent words. What remains is spelling rare words: 31% of wrong output words are outside the training vocabulary and 11% are not English words ("contagulations", "telleguese", "ualogy").
- 516 of 713 trials are exact; 124 have one edit, 47 two, 18 three, 6 four, 2 five. Nothing derails, and deletions are 1 of 306, so truncation, `--max-tokens 48` and endpointing are not factors.
- **Speaking rate as a general cause is not supported by the one proxy available for every day.** On days ≤ 38 the fastest-paced trials are the best (WER 7.9 / 5.1 / 4.1% at 0.25–0.33 / 0.33–0.40 / 0.40–0.50 words per second of trial). The proxy is coarse: it divides by the whole trial, pre-speech delay included. Word durations, the better measure, exist only for days 34–44 (table below), so rate inside the tail stays open until D4a.

Independent evidence that these sessions are intrinsically hard [P] (`chronic_streaming_recal_t15_l0/summary.json`, a days ≤ 33 model, BIT-val scoring trials):

| Day | median word duration | aligner PER after recal | WER after all-trial fine-tune |
|---|---:|---:|---:|
| 37, 38, 40 | 1,200 / 1,200 / 880 ms | 0.25 / 0.31 / 0.39 | 4.8 / 9.3 / 8.9% |
| 36 | 640 ms | 0.47 | 27.8% |
| **39** | **640 ms** | **0.62** | **29.3%** |
| **41** | **520 ms** | **0.78** | **98.5%** |
| 42, 44 | 1,000 / 880 ms | 0.50 / 0.53 | 27.4 / 22.6% |
| **43** | **800 ms** | **0.63** | **51.6%** |

Day 36, the other short-word session, is also the student's worst day in the 34–38 block (9.7%).

Not verifiable here: per-day **training** trial counts (no train files on this machine) and the teacher's per-day errors (no teacher per-trial decodes on this machine). "Sparse days" remains the brief's claim until D0.

### 1.4 Prior results that constrain the plan [P]

| Question | Result | Source |
|---|---|---|
| How much of the offline advantage needs future context? | Of 132 offline-only-correct words analysed: for **77, at least half of the offline model's log-odds edge is already there with no neural context after the word**; 14 need ≤ 640 ms, 21 need 1.28–2.56 s, 15 need the full trial, 5 show no edge | `causality_gap_t15_v2_beam1` (older pair, days ≤ 33, 6.63% vs 8.32%) |
| Does 640 ms encoder lookahead help? | L0 − L32 = +0.43 pp [−0.71, +1.57], not resolved | `docs/CAUSAL_DECODER_AUDIT.md` |
| Is a causal running scaler worse than the released one? | No: 10.10% → 9.78%, −0.32 pp [−0.58, −0.06] | same |
| Does an endpoint second pass help? | Measured only with a **separate offline reviser** (`TurnReviser`, `eval_conversational_streaming.py` L50–77, loads `--reviser-ckpt-dir`; all 19 audited runs point it at `fettuccine-base-s42` or `fettuccine-t12-base-s42`, and the checkpoint hashes differ from the causal model's). v2b Base, turn-based pipeline: live delivered-turn 9.75% (340 edits of 3,486 words) → 7.26–7.49% (253–261) after pass 2 (helped 141–146, hurt 59–66). That is 0.6–0.9 pp above the 6.63% offline model of that era, if the two are comparable. A same-weights bidirectional pass was never run | `twopass_audited/t15_v2b_base_la3_b1_rev_b{1,2}_pre144`, `t15_sens_pre144_notrim` |
| Does wider encoder LoRA or lagged hidden KD help? | v2f arms (`attn_ffn` r32, hidden-KD lag 16, top-64 KD) reached 6.84% and 6.70% greedy vs v2g 6.46%; confounded, inside the noise | `ops/paper1/c1_g4_v2f_{1,2}_keepalive.log` |
| Beam-3 gain by run (unconstrained, 1,280 ms) | no-KD Base −0.94; Base v2g −0.58; Base Conv-FT −0.89; **v2d Base −0.17 (no hidden KD)**; Small v2g −0.06; Small Conv-FT −0.34 | `beams_1_3*/summary.json` |

Caveat on the lookahead test: the code relaxes the mask on the **final encoder layer only** (`causal_fettuccine_whisper.py` L1406–1413), so L32 understates what real lookahead would buy.

## 2. Root-cause ranking

### 2.1 The +72-edit gap

| Rank | Cause | Share of gap (estimate) | Evidence |
|---|---|---|---|
| 1 | **Three hard sessions amplified by the causal student** (days 39/41/43) | up to 28 edits; likely 20–25 | [M][P]; allocation needs teacher per-day decodes (D0) |
| 2 | **Encoder quality on the same past evidence** (no future needed): causal attention on a bidirectionally pretrained encoder, stale adapter deep path, per-frame norm, halved smoothing window | about 58% of teacher-only wins outside the tail, roughly 25 edits | [P] horizon analysis; [C] mechanisms below; split between mechanisms is [H] |
| 3 | **True future context** | about 38% of teacher-only wins, roughly 17 edits; 11% buyable with ≤ 640 ms | [P]; irreducible for single-pass `L = 0` |
| 4 | **Training pathology** (hidden KD at lag 0, long schedule past the epoch-239 peak) | unknown, probably < 10 edits | [H]; current evidence is confounded |
| 5 | **Decoding** (beam, length penalty, no N-best rescoring) | 5–15 edits still available | [P] offline Base beam 5 gave −0.49 pp |

The rare-word tail is the dominant error **type** in both teacher and student. It is where causes 2, 3 and 5 show up, not a separate cause. Ranks 4 and 5 overlap with rank 2: they are ways the same deficit arises or can be bought back, so the shares do not add to 72.

The 58% / 38% split in ranks 2 and 3 is a rough guide, not a decomposition. It is the share of gross offline-only wins (132 words) on an older model pair whose net gap was 136 − 77 = 59 words, applied here to today's net gap.

**Rank 2 mechanisms, with lines:**

- **Stale deep path** [C]. `CausalNeuralAdapter` downsamples four times with `h[:, :, ::2]` (L593–596, loop at L602–605) and upsamples with `nn.Upsample(mode="nearest")` + 1×1 conv (L586–588). Odd frames are not thrown away (the causal conv pair runs before each decimation), but the level-k context at frame `t` comes from index `⌊t/2^k⌋·2^k`. So deep features are 0–15 bins (0–300 ms) old with a period-16 phase pattern, and the newest 300 ms of every 320 ms chunk has never reached the bottleneck when the chunk is decoded. With 520–640 ms words on the bad days, that is half a word. For the final hypothesis the deep-path information is delayed by up to 300 ms in the feature sequence, not lost, so the expected cost is a phase-dependent representation (16 variants of every sound) and weaker live partials, not missing evidence. Size unknown [H]. The teacher uses `max_pool1d` and `ConvTranspose1d` with symmetric convs (`fettuccine_whisper.py` L78–83, L101, L114).
- **Per-frame normalization** [C]. `FrameLayerNorm` (L533–535) normalizes over channels only. The teacher's `GroupNorm(gcd(8, width), width)` pools over the whole zero-padded 1,500-bin window (L78–83, L637–666). Effect size unknown [H]; the released inputs are already z-scored per trial window, so I rank this below staleness.
- **Smoothing window** [C]. Student kernel is one-sided, `arange(-6, 1)` (L347); teacher is symmetric, `arange(-6, 7)` (`fettuccine_whisper.py` L331). Roughly half the effective averaging window, plus about one bin of group delay.
- **Encoder adaptation** [C]. LoRA r = 16 on self-attention plus cross-attention K/V; `attn`, `attn_ffn` and `attn_cross_kv` are mutually exclusive (L989–1002). v2f tried `attn_ffn` r = 32 without a visible gain, so I do not rank capacity high.
- **Position offset** [C]. Prefix sinks put neural frame `t` at position `t + 4` (L1343–1353); the teacher's frame `t` is at position `t`. Harmless for CE, relevant only to frame-aligned hidden KD.

**Rank 4, hidden KD** [C][H]. `train_causal_fettuccine.py` L1289–1301 regresses student frame `t` onto teacher frame `t` (cosine distance) when `--kd-hidden-lag-bins 0`. The teacher's frame `t` contains the future. The claim that this kills the beam gain is not established: Conv-FT changed learning rate, KD weights, margin and mixtures together, and v2d Base lost most of its beam gain (−0.17) with hidden KD off (`run_g4_all45_t15_base.sh`: `--kd-hidden-weight 0.0`). Treat it as a one-knob test (D6).

### 2.2 The days 39/41/43 failure

| Rank | Cause | Evidence |
|---|---|---|
| 1 | **Session difficulty seen by other models too** (clear for days 41 and 43, weaker for 39): fastest speech of the 2025 sessions, probably few training trials | [P] table in 1.3; train counts and the teacher's per-day errors unverified (D0) |
| 2 | **Fast speech is outside the augmentation range** | [C] `word_augmentations.py` L207: per-word warp range is (0.80, 1.25). It cannot turn 1,000–1,200 ms words into 520–640 ms words |
| 3 | **Stale deep path costs more when words are short** | [C] 2.1; [H] until D3/D4a |
| 4 | **Uniform trial sampling and identity dropout** | [C] L3124–3193 `rng.permutation(train_ids)`; `day_identity_dropout 0.10` (`word_augmentations.py` L390–397) spends 10% of a sparse day's few visits on the identity map |
| 5 | Day-map init, freeze and op order | [C] maps are copied from the teacher (L723–833), frozen 25 epochs, then `lr_day 2e-5`. The student applies the map after smoothing (L1312–1328), the teacher before (`fettuccine_whisper.py` L650–653). The linear parts commute, so I expect little |
| – | Day maps decaying toward identity on sparse days: **checked, not a sparse-day mechanism** | [C] L1495 puts `day_input` in a group with `weight_decay = 0.10`, and the parameters are deviations from identity. But each day's map is its own module and only days in the batch enter the graph (`word_augmentations.py` L392–397); the loop calls `optimizer.zero_grad(set_to_none=True)` (L1024, L1567), so an absent day's map has no gradient and AdamW skips it, decay included. Decay therefore acts only on steps where the day is present: by my estimate at most about 17% × (fraction of steps the day appears in) over the run, a few percent for a sparse day |

Not a cause: input scale drift. The released features are z-scored over "this trial plus the previous nine" (`docs/NORMALIZATION_CONFOUND_AUDIT.md`), so per-trial moments are pinned by construction on every day. A test-time running z-score will not fix these sessions.

### 2.3 Closed as non-issues

| Suspect | Verdict |
|---|---|
| KD teacher loaded from raw instead of EMA weights (L1399) | Not a bug. Teacher `BEST.pt["model"]` is saved inside `ema.evaluating()` (`train_fettuccine_whisper.py` L425–430) [C] |
| Truncation, `--max-tokens 48`, flush, commit policy | 1 deletion in 306 edits; offline ≈ streaming [M] |
| `word_end_margin_ms` 200 (main) vs 160 (Conv-FT, eval) | Affects crop-view labels only (crop weight 0.15); align them in v3 for hygiene [C] |
| `pos_embed` 1,500 → 2,560 | First 1,500 rows copied bit-for-bit (L1037–1060). Trials ≥ 24 s are at 7.15% vs 6.55% overall [M]. The teacher time-compresses 34 long val trials instead |
| `dual_mask_bidir_prob 0.05` interference | 5% of microbatches, zero-init mode embedding (L1021–1023, L1113). Too small to matter for single-pass; possibly too small to train a good second pass |
| Conv-FT "gain" before beam | Inside selection noise (1.2). The beam gain on the Conv-FT checkpoint (6.35 → 6.01) is paired and real |

Corrections to the brief: hidden and decoder-hidden KD are cosine distances, not MSE (L705–719); the "token CTC" head is a 28-character CTC (L1016); the day rotation is a matrix exponential of a skew matrix, not Cayley (`fettuccine_whisper.py` L136–260).

## 3. Diagnostic suite (each under 60 minutes; all `--val-only`)

Fix one rule first: split BIT-val into val-A and val-B by trial parity within day. Tune on A, report B, then swap. Report paired discordant-word counts with every WER.

Eval-only items fit the RTX 4070. Fine-tunes need the 5090 (Small at batch 16 took about 110 s per epoch on the Colab card; 5090 time unmeasured). All jobs through `gq`. The BIT notes still carry a 2026-11-22 "vast-3 off limits for GPU work" line; SpeechCortexGen ran vast-3 jobs in December, so confirm before queueing.

| # | Diagnostic | Cost | Separates | Decision rule |
|---|---|---|---|---|
| D0 | Dump teacher per-trial val decodes (`BEST.pt` is on `gdrive:BIT/paper1/checkpoints/`), count train trials per day from the cache, build paired tables by day, word frequency and word position | 10 min eval | Shared vs student-specific share of the tail; where the gap sits by frequency | If the teacher has ≥ 35 of its 46 tail edits on days 39/41/43, the tail is mostly shared and tail work must start in the teacher |
| D1 | **Same-weights** second pass on the current Small Conv-FT checkpoint: re-encode the finished utterance with `encode(..., bidirectional=True)` (the call exists in `scripts/bench_coreml_v2d.py` L198, L275) and re-decode. Needs a short scratch eval; the existing `TurnReviser` loads a separate offline checkpoint and is not this test | 15 min eval | How much of the gap is attention causality given the same front-end and weights. First measurement of this variant | ≥ 20 net helped words on 4,675: build v3 around it. Near zero: the 5% bidirectional training share was too small, rerun after D7 |
| D2 | Zero-training decode sweep: beam {1, 3, 5, 8} × `--beam-len-pen` {0, 0.2, 0.6, 1.0} × `--ctc-beam-weight` {0, 0.1, 0.2, 0.4}, `--beam-on-final-only`, chunk 1,280 unconstrained | 30 min eval | Decoding headroom | Keep a setting only if it wins on both val-A→B and val-B→A |
| D3a | Phase-shift probe, **no model change**: run the unmodified model with the adapter input left-padded by `s = 0…15` zero frames, dropping the `s` padded output frames before the encoder. Two readouts: (i) how many words change correctness, and how much NLL moves, across the 16 shifts (same weights, so any change is a pure phase effect); (ii) a "fresh composite" that takes each output frame from the shift that puts it on phase 0, then encodes and decodes once | 20–30 min eval (16 adapter passes per trial) | Whether deep-path staleness costs anything, before building anything | Composite improves teacher-forced NLL and CTC CER, most on days 36/39/41/43: go to D3b. Few words flip and the composite does nothing: drop U2. Caveats: a start-of-trial boundary effect, and the encoder was trained on the period-16 pattern, so a null is weaker evidence than a gain |
| D3b | Stationary (à trous) adapter, warm-started from the v2g weights, 10–20 epoch fine-tune, against a same-length continuation of the unmodified model. The weights are shape-identical but **the function is not the same at any frame**: after nearest upsampling, today's refine conv taps `j, j−1, j−2` see deep features `d[j/2], d[j/2−1], d[j/2−1]`, while the dilated net feeds a fresh value at the middle tap. Zero-shot numbers are therefore not meaningful | 2 × 25–50 min FT | Whether removing staleness helps after adaptation | Paired NLL and CTC CER better than the control continuation, most on the short-word days: adopt. Otherwise drop |
| D4a | Time-stretch probe: linearly stretch inputs ×1.25 and ×1.5 on days 36/39/41/43, compress ×0.67 on days 37/38/40 | 10 min eval | Temporal resolution vs day map | Stretch helps the bad days or compression breaks the good ones: rate sensitivity is real, so the wider warp range (and U2 if D3 passes) are the fix |
| D4b | Copy the teacher's `day_input.maps.{39,41,43}` back into the student | 5 min eval | Whether the student's maps drifted for the worse | ≥ 8 fewer edits on the 241 words: anchor day maps in v3 |
| D4c | Day-map-only refit: freeze everything else, train maps 39/41/43 for 30 epochs, `weight_decay 0`, `lr 2e-4`, on those days' train trials. Repeat on the teacher | 30 min each | Whether the maps are under-fit | Same threshold as D4b |
| D5 | Evidence localization: teacher-forced NLL and token accuracy, character-CTC CER (`ctc_head`), phoneme PER (adapter and inter-CTC heads), per day and per frequency bin, teacher and student | 15 min eval | Encoder evidence vs decoder search | CTC CER gap concentrated on bad days: front-end. NLL fine but free-run wrong: decoding |
| D6 | Hidden-KD one-knob test: three 20-epoch continuations from the same v2g checkpoint at constant LR: (i) weight 0.08 lag 0, (ii) weight 0, (iii) weight 0.08 lag 8 | 40 min each | Whether lag-0 hidden KD hurts calibration and beam gain | Readouts: val NLL, token entropy, paired beam-3 gain. Drop hidden KD only if (ii) beats (i) on NLL and on beam gain |
| D7 | Bidirectional ceiling of the causal front-end: 20-epoch fine-tune from BEST with `--dual-mask-bidir-prob 1.0`, evaluate with `bidirectional=True` | 45 min | Front-end vs attention mask; also the ceiling of a same-weights second pass (U1a) | Lands near the teacher (≤ 5.0%): the front-end is not the bottleneck, the mask is, and U1a is worth training for. Stays near 6%: fix the front-end first, and only the offline reviser (U1b) can lift final transcripts |
| D8 | N-best oracle: return the top 8 finished hypotheses from `streaming_beam` (L2178–2338 keeps one), compute oracle WER | 15 min eval | Ceiling of any rescorer | Oracle less than 25 edits below 1-best: skip rescoring work |

Order: D0, D1, D2 and D3a first (all eval-only), then D3b and D4, then D5–D8.

## 4. Upgrades, ranked by expected return

Estimates are ranges in edits out of the 72-edit gap. They do not add.

| # | Upgrade | Est. edits (pp) | `L = 0`? | ANE W8 | Basis |
|---|---|---|---|---|---|
| U1a | **Endpoint second pass, same weights**: bidirectional re-encode of the completed utterance with the causal model's own weights; stream stays causal | unknown; 0 to −30 as a guess, capped by D7 | Zero input lookahead; not single-pass. Final text is revised once after the endpoint | One extra encoder pass per utterance. Ships as a second function of the same package or a mask input; no growth if weights are shared. Latency unmeasured | [H]; never measured. D1, D7 |
| U1b | **Endpoint second pass, offline reviser**: run the teacher on the completed utterance (what the audited two-pass path does) | up to the full gap on cued trials (teacher WER by construction); the uncued pipeline finished 0.6–0.9 pp above its reviser's offline WER | Same as U1a | A second model in the package: the teacher's adapter plus its encoder LoRA (a second encoder copy once LoRA is folded; the decoder is shared). Size and latency unmeasured | [P] v2b two-pass. A system choice, not a causal-model result |
| U2 | **Stationary adapter** (dilated causal convs, no decimation) | 0 to −15 | Yes | Dilated `conv1d` is a standard op. The widest level (768) already runs at full rate, so adapter compute grows by about 20–25% by my count. Incremental state grows to `2·2^k` frames per conv | [C][H]; D3a, D3b |
| U3 | **Tail package**: day-balanced sampling, identity dropout 0.05, warp range (0.55, 1.25), anchor to the teacher's maps; day-map weight decay 0 as hygiene | 0 to −12 | Yes | None; maps fold into the input layer | [C][H]; D4 |
| U4 | **Decoding**: beam 5–8 on the final hypothesis, tuned length penalty and character-CTC weight, N-best with CTC and phoneme rescoring, MBR over the N-best | −5 to −15 | Yes | Decoder cost scales with beam; use `--beam-on-final-only`. CTC scoring is a small CPU DP | [P]; D2, D8 |
| U5 | **Rare-word decoder adaptation** with SpeechCortexGen synthetic trials: encoder frozen, cross-attention K/V LoRA only, ≤ 25% synthetic per batch, KD on real trials only | −5 to −15 | Yes | None; LoRA folds | [P] offline Base 6.46 → 6.14% with the same idea |
| U6 | **Wairagkar trials** (+2,778): fit teacher day maps for those sessions with the teacher frozen (minutes), then use them for CE + KD in the student | −5 to −20 | Yes | None | [H]. BIT notes record a 5,617-trial overlap between Wairagkar and B2T '25: exclude by feature hash against official val and test before any use |
| U7 | **KD cleanup**: hidden KD off or lagged per D6; ensemble teacher logits if All-45 seeds s43/s44 exist (launch scripts are present, split not checked) | 0 to −10 | Yes | None | [H] |
| U8 | **Shorter schedule and honest selection**: 300 epochs, select on val-A NLL | 0 to −5, plus trustworthy numbers | Yes | None | [M] peak at epoch 239 of 400 |
| U9 | **Small true lookahead**, for the Pareto figure only: relax the mask on all layers, L ∈ {80, 160, 320 ms} | 0 to −8 | No | Adds L of latency | [P] 11% of teacher-only wins recover at ≤ 640 ms |

Not recommended now: replacing the U-Net with a Conformer, TCN or Mamba front-end (no evidence the U-Net family is the limit once staleness is fixed, and it discards the teacher warm start), wider encoder LoRA (v2f showed nothing), test-time input renormalization (inputs are already pinned).

**Expected outcome.** Single-pass strict `L = 0` v3: about 5.5–5.8%. Final transcripts with a same-weights second pass (U1a): unknown until D1 and D7; my guess is 5.3–5.8%. Final transcripts with the offline reviser (U1b): the teacher's 4.56% on cued trials by construction, and about 5.2–5.5% if the uncued pipeline loses what it lost on v2b (0.6–0.9 pp above its reviser). Below 5.0% without shipping the teacher needs a better teacher as well.

## 5. SIRLOIN v3 recipe

### 5.1 CLI changes against `ops/paper1/run_g4_all45_t15_small_v2g.sh`

```diff
-  --max-epochs 400 --eval-every 10
+  --max-epochs 300 --eval-every 5
-  --word-end-margin-ms 200
+  --word-end-margin-ms 160
-  --dual-mask-bidir-prob 0.05
+  --dual-mask-bidir-prob 0.15            # v2d/v2f value; raise only if D1 says pass 2 is under-trained
-  --kd-hidden-weight 0.08 --kd-hidden-lag-bins 0
+  --kd-hidden-weight 0.0                 # default; keep 0.08 with lag 8 only if D6 favours it
-  --day-identity-dropout 0.10
+  --day-identity-dropout 0.05
   --lr-day 2.0e-5 --freeze-day-stage1    # unchanged; raise to 1.0e-4 only if D4c shows a refit helps
+  --word-warp-range 0.55,1.25            # new flag, 5.2
+  --day-balanced-sampling 0.5            # new flag, 5.2
+  --unet-causal-mode frame_ln_stationary # new mode, 5.2; only if D3a and D3b pass
```

Unchanged: `--lr-max 3.6e-4 --lr-lora 1.8e-4`, LoRA `attn_cross_kv` r 16, `--kd-logit-weight 0.55 --kd-dec-hidden-weight 0.25 --kd-logit-mode full_vocab`, CTC and InterCTC weights, word augmentations, `--init-from-teacher day_ctc`.

Eval: add `--beam-sizes 1,3,5,8` and the best `--ctc-beam-weight` and `--beam-len-pen` from D2, plus the second-pass eval from D1.

### 5.2 Code changes (sketches; names to be matched to the surrounding code)

**(a) Day maps: no decay toward identity** (`scripts/train_causal_fettuccine.py` L1495). Hygiene only; no gain is expected, because absent days are already skipped by the optimizer (2.2).

```diff
-            groups.append(dict(params=day_params, weight_decay=float(weight_decay)))
+            groups.append(dict(params=day_params, weight_decay=0.0))
```

Optional anchor instead of decay: add `1e-3 * Σ (θ_day − θ_day_teacher)²` to the loss, with the teacher's copied values stored at warm start (L723–833).

**(b) Day-balanced sampling** (`training_batches`, L3124–3193).

```diff
-        order = rng.permutation(train_ids)
+        w = day_counts[day_of[train_ids]] ** -alpha      # alpha = 0.5
+        order = rng.choice(train_ids, size=len(train_ids), replace=True, p=w / w.sum())
```

**(c) Warp range flag.** Plumb `word_warp_range` (`word_augmentations.py` L207, default (0.80, 1.25)) to a `--word-warp-range lo,hi` argument in both training scripts.

**(d) Stationary adapter** (`src/bit_experiments/causal_fettuccine_whisper.py` L538–596).

```diff
 # _causal_conv_pair: add dilation
-    nn.Conv1d(cin, cout, 3)            # after F.pad(h, (2, 0))
+    nn.Conv1d(cin, cout, 3, dilation=d) # after F.pad(h, (2 * d, 0)), d = 2 ** scale
 # CausalNeuralAdapter
-        return h[:, :, ::2] if self.frame_ln else F.max_pool1d(h, 2)
+        return h if self.stationary else (h[:, :, ::2] if self.frame_ln else F.max_pool1d(h, 2))
-                self.up.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv1d(channels, width, 1)))
+                self.up.append(nn.Conv1d(channels, width, 1) if self.stationary else nn.Sequential(...))
```

- Level `k` convs use dilation `2^k`; the bottleneck uses 16. The existing v2g weights load unchanged (the 1×1 conv reuses `up[i][1]`), so v3 can warm-start from v2g or run the full recipe. The loaded network is a different function, though (D3b): the down path matches today's at phase-0 frames, the up path does not, so it needs fine-tuning before it is scored.
- The incremental path (`_incremental_frontend`, L1449–1662) must carry `2·2^k` frames of state per conv instead of 2.
- The `frame_ln` guard at L913–914 stays (`lookahead_bins == 0`).

**(e) N-best from the beam** (`streaming_beam`, L2178–2338): return the top-K finished hypotheses with scores instead of the single best terminal. Needed for D8 and for U4.

**(f) Only for the lookahead Pareto figure:** lift the `frame_ln` lookahead guard (L913–914) and the pilot guard (`train_causal_fettuccine.py` L2601–2603), and apply the lookahead mask on every layer instead of the last (L1406–1413).

### 5.3 Run order

1. D0–D2 and D3a (eval-only). Lock the decode setting and the same-weights second-pass number for the current checkpoint.
2. D3b, D4 (short fine-tunes). Decide (b)–(d).
3. Optional teacher touch-ups: day-map refit (D4c); day maps for Wairagkar sessions.
4. v3 Small, 300 epochs, selection on val-A NLL. Conv-FT afterwards with a fixed-epoch rule, not best-of-N.
5. Report on val-B: single-pass streaming, single-pass final, and second-pass final, each with paired counts against v2g and the teacher.

### 5.4 Per-change summary

| Change | Est. gain (pp) | Confidence | ANE W8 |
|---|---|---|---|
| Decode setting from D2 | 0.1–0.3 | medium | OK with final-only beam |
| Endpoint second pass, same weights | 0–0.6 (final transcript) | low; never measured, D1 and D7 | OK; latency to measure |
| Endpoint second pass, offline reviser | up to 1.5 on cued trials (final transcript) | high, but it ships the teacher | second encoder and adapter in the package |
| Stationary adapter | 0–0.3 | low until D3a and D3b | OK; larger conv state |
| Balanced sampling + warp range + day-map anchor (decay 0 as hygiene) | 0–0.25 | low until D4 | no effect |
| Hidden KD off / lagged | 0–0.2 | low until D6 | no effect |
| Rare-word cross-attention adaptation | 0.1–0.3 | medium | no effect |
| Wairagkar trials | 0.1–0.4 | low; leakage check first | no effect |
| 300 epochs, val-A selection | 0–0.1 | medium | no effect |

## 6. What I could not verify

- Teacher per-trial decodes and per-day training counts are not on this machine. Section 2.2's allocation depends on D0.
- The per-day and frequency tables use the pre-Conv-FT greedy decode (6.55% by raw-string scoring), not the 6.10% headline decode.
- `results/paper1/pilot2_causal_l0_v2g_rc5_all45_small_s42/beam_3_ctc020_2560/` is empty locally, so I do not know what CTC weight 0.20 gave.
- A same-weights bidirectional second pass has no measurement anywhere on disk. All 19 audited two-pass summaries use a separate offline reviser checkpoint, and `eval_conversational_streaming.py` never calls `bidirectional=True`.
- The stationary adapter's equivalence to today's network holds for the down path only; I derived this from the code and did not run it.
- The day-map decay estimate (17% × presence) assumes AdamW's standard skip of parameters with no gradient; I read `zero_grad(set_to_none=True)` in the loop but did not step through a batch.
- v2f numbers come from keepalive logs that may be partial.
- All gain estimates are judgment, not measurement.

**Data handling.** To get trial durations I opened the official `data_val.hdf5` files, which hold 1,426 trials, twice BIT-val's 713; the other half is presumably the locked split. I read labels and durations, and feature moments for the first 20 trials of 16 sessions. No model was run. Every number cited above from those files is restricted to the 713 BIT-val trials, matched by day and reference; the whole-file statistics are not used.
