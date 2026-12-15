# Consult: Conv-FT headline run for SIRLOIN Paper 1 (Opus 5.5, xhigh)

*2026-12-10. Read-only review of `results/paper1/convft_headline_brief_20261210.md` against the code, launch scripts, logs and result files. I ran no training or evaluation jobs and changed no code; this file is my only write. I used validation data only and never touched BIT-test.*

How to read the labels below:
- **Measured** means read from a log, run.json, summary or report file.
- **Code** means read from source, with `file:line`.
- **Estimate** means my arithmetic, not measured.
- **Judgment** means a call to pre-register, not a fact.

---

## 0. Verdict

1. **The "5.4–5.5% strictly causal" figure is not the system the device benchmark measured.**
   - The Core ML bundle exports only `decode_step_b1` and `decode_step_b3` (`bundle_manifest.json` functions). The 5.41% figure is beam 8 through `eval_ood_rerank_ilme_mbr.py`, and the 5.45% figure uses the unconstrained commit policy.
   - On the benchmarked configuration (320 ms chunks, `confla3_075_hyst015` policy, beam 3) the current numbers are 5.60% (pc:772), 5.58% (v3-Stat S2 T15-aug) and 5.63% (pc:771). Those differ by one or two words out of 4,675.
   - All of these are BEST checkpoints, selected as the minimum of 8–15 evaluations on the same 713 trials. Without that selection, I expect about **5.7–5.9%** at 320 ms, beam 3 (estimate; §5.4).
2. **None of the audio-rehearsed checkpoints has ever been run through the conversational suites.** The same is true of v2g after Conv-FT: on the PC, `paper1_v2g_controls/results/` holds only the `*_preconvft_*` directories.
   - The only T15 post-Conv-FT suite numbers come from v2b Conv-FT, which used the identical mixture (0.20 / 0.15 / 0.05). It passed pure silence but **missed 64 of 535 turns (12%)**.
   - So "conv robustness inherited from v2g Conv-FT" is not evidence; the brief's table says the same ("full conv suites NOT rerun yet"). Missed turns are the failure to guard against.
3. **The selection step cannot see that failure.**
   - The selection WER decodes with `allow_wait=False` (`train_causal_fettuccine.py:1877`).
   - `conv_score` saturated at 1.000 from the first evaluation in v2g Conv-FT.
   - `conv_rank` is lexicographic, and the parent is seeded as an eligible "best" by fiat (§2, Q1-c).
   - So the headline checkpoint must be either selection-free (`FINAL_EMA.pt`) or selected on val-A and reported on val-B.
4. **The v3-Stat Core ML pre-flight has never run.** gq job mac:236 failed in 3 s: the launcher creates `$BUNDLE/reports` before export, and `export_bundle` refuses a non-empty directory (`coreml_ane_v2d.py:725–726`).
   - The fix is to swap two lines (§4, Gate 0).
   - The real risks are not latency. They are:
     - (a) the multiscale front end skips the ANE layout rewrites, so placement is untested;
     - (b) there's no evidence the `pass2_bidir` export path for multiscale has ever been exercised;
     - (c) there is only **5.3 MB** of RAM headroom against 450 MB.
5. **Recipe: a single stage, "S2-Conv".** Take pc:782's exact flags, add the v2b/v2g conversational mixture, and start from v3-Stat S1 BEST.
   - It runs after pc:782 on the PC. It needs only pc:782's stage-2 streaming summary, to settle clean vs T15-aug audio (Gate 3).
   - pc:782 then serves as the matched "no Conv-FT" control.
   - Headline = `FINAL_EMA.pt`.
   - Fallback: Conv-FT on pc:772 (frame_ln), used only if the v3-Stat device gate fails (§3, §4).
6. **The brief's "≤ 0.10–0.15 pp regression" target can't be resolved.** On 4,675 words, 0.1 pp is 4.7 words, and consecutive evaluations of one run vary with SD 0.10–0.19 pp (S2 T15-aug 0.10, pc:771 0.17, v2g Conv-FT 0.19; measured). Use a non-inferiority margin instead (§5).

---

## 1. Corrections to the brief

| Brief says | Repo says | Source |
|---|---|---|
| pc:771 = 36 ep, 25% clean audio, w = 0.6 | **60 ep, prob 0.30, w 0.80**, eval-every 5 | `ops/paper1/run_pc_rehearsal_ft_v2_nokd.sh:42,57` |
| pc:772 = 30% audio, w = 0.75 | **prob 0.15, w 0.35**, 16 ep, EMA 0.998, bidir 0.15 | `ops/paper1/run_pc_rehearsal_cooldown_v3.sh:40,54–55` |
| pc:772 improved on pc:771 | Its BEST is cooldown eval 1 (5.925% selection WER), and **0 of 8** evals beat its parent's 5.775% (range 5.925–6.182%). Its streaming "gains" (5.63 → 5.60% beam 3) are 1–2 words. | PC `sirloin_rehearsal_cooldown_v3_small_s42/log.jsonl` (measured) |
| pc:782 ETA ~12:18 PT | Epochs take 560–583 s on the 4070 (not ~360 s). 28 epochs plus evals ends training at about **14:00 PT**; the job's own streaming and OOD evaluations add roughly 1 h. gq's "ends 12:18" comes from the 3 h `--est`. | `gq log pc:782` (measured) |
| pc:782 results "TBD" | Epoch 1: val 6.20% (290/4,675); epoch 3: 6.14%. Parent S1 BEST re-evaluated: 6.16% (288). Audio steps 135/505 (27%), audio CE 0.51, **audio CTC 1.50** (flat over epochs 0–1), neural CTC 0.345. | PC `…s2_nokd_clean_small_s42/log.jsonl` (measured) |
| `scripts/eval_listening_controls.py` | **Doesn't exist.** Listening controls are the suites `passive_listening` and `listening_splice_4arm` in `scripts/eval_conversational_streaming.py`. The scaler control is the `full_seq` suite with `--causal-scaler`. | `eval_conversational_streaming.py:310–361`; `ops/paper1/run_pc_paper1_controls.sh:57–72` |
| "Zero-KD" lineage | Applies to the **final stage only**. v3-Stat S1 trained with KD for 180 epochs, and v2g Conv-FT (pc:771/772's ancestor) used KD at 0.35 / 0.15. The paper should say "no distillation in the final stage". | `run_vast3_v3_stationary_rehearsal_2stage.sh` S1; `run_g4_paper1_v2g_finish_chain.sh:161–162` |
| v2g Conv-FT "Full Conv-FT" status | Its training-time probes passed, but **no conversational suite exists after Conv-FT**. | PC `paper1_v2g_controls/results/` lists only `*_preconvft_*` |
| "Proved" insights (−3.2 pp unseen, drift wins) | Counts are small:<ul><li>unseen_0: 103 vs 113 errors out of 311 words (≈ 1.5 SE)</li><li>days 39–44: 62 vs 73 out of 566</li><li>day_41: 15 vs 22 out of 66</li></ul>All are BEST-vs-BEST comparisons. These are leads, not proofs. | Arithmetic on the brief's numbers |
| vast-3 "free (0 CU)" | The project notes (CLAUDE.md, 2026-11-22) say **vast-3 is off limits for GPU work until further notice** (rack power), yet vast3:573 ran S1 in December. **The user should confirm** before any vast-3 submission. I assume PC only. | CLAUDE.md |
| `day-anchor-l2 1e-3` in v3-Stat | Used in **S1 only**. S2 T15-aug and pc:782 don't pass it (default 0). | `run_vast3_v3_stationary_rehearsal_2stage.sh:47` vs `:88–103`; pc:782 script |
| "100% ANE" | Measured on v2g, this holds for the encoder functions only (`causal_step`, `ingest_cross_chunk`, `pass2_bidir`: 100% ANE cost). `decode_step_b1`, `decode_step_b3` and `prefill` are **96.3–96.7%**, with 23 CPU ops each. | v2g `swift_report.json` `plan` |

---

## 2. Code audit

Severity: **H** = changes what you can claim or which checkpoint you'd pick; **M** = could change a gate outcome; **L** = note only.

### Q1-a. Gradient balance when `audio_backward` fires on silent or short conversational batches (L)

- **What fires when (code):**
  - The `rehearse` flag is drawn once per optimizer step (`train_causal_fettuccine.py:3505`).
  - The audio backward runs once, after all neural micro-batches have called `loss.backward()` (`:1471–1473`).
  - A single joint `clip_grad_norm_(…, 5.0)` follows (`:1474–1476`), then Adam and EMA.
  - Audio loss is `w·(CE/n_tokens + ctc_w·CTC)` within the audio batch (`AudioRehearsal.backward`, `:944–1054`), so it doesn't depend on which neural batch it lands on.
- **Mega-bucket normalisation (code, `:3446–3484`):** the neural loss is divided by `nb × mega-mean tokens`. A bucket of short or silence-heavy examples therefore has a small neural loss, and on that step the audio share of the gradient rises.
- **Size (measured, pc:782 epochs 0–1):**
  - On an audio step, audio loss ≈ 0.70 × (0.51 + 0.10 × 1.50) ≈ 0.46, against ≈ 1.37 neural, so about 25% of that step's loss.
  - Averaged over all steps it is ≈ 8%.
  - About 1/16 of steps carry the shortest bucket, so audio-dominated steps are rare: about 0.28 × 1/16 ≈ 2% (estimate).
- **Verdict:**
  - No bug: per-token normalisation stays consistent within each side, and Adam's per-parameter scaling absorbs the occasional audio-heavy step.
  - Long-silence negatives contribute one `wait` token each (`ConversationalMixture`, `:295–411`), about 0.4% of decoder tokens at probability 0.05. They are weak because they are rare, not because of the audio interaction.
  - Grad norms aren't logged per source, so I can't measure clipping interplay.

### Q1-b. Does clean LibriSpeech work against silence suppression, `nocaptions` or `ctc_head` wake calibration? (M: one real coupling)

1. **Shared CTC head (code + measured).**
   - The causal Whisper stem feeds the shared encoder, LoRA, `prefix_sink`, `ctc_head` and `inter_ctc_head` (`causal_fettuccine_whisper.py:1609`, `encode_audio_rehearsal`).
   - On an audio step, the LibriSpeech CTC term on `ctc_head` is 0.70 × 0.10 × **1.50** ≈ 0.105. The neural CTC term is 0.25 × 0.345 ≈ 0.086.
   - The audio CTC loss isn't falling (1.503 → 1.505), so this is a persistent pull on the head that drives the wake gate (`ctc_gated_decoder`).
   - The gate threshold is re-calibrated per checkpoint on training windows at FPR ≤ 1% (`eval_conversational_streaming.py:805–885`). Pre-Conv-FT v2g gave 0.00103, and the fixed 0.35 threshold reached only 53.4% sensitivity.
   - The calibration uses training days 0–33 only by default (`historical_days=range(34)`, `:805`), so the late days 34–44, where drift is largest, never enter the wake threshold. Report false wakes and missed turns by day block.
   - What matters is whether neural blank versus non-blank separation degrades, and the calibration's sensitivity at 1% FPR measures that directly.
   - The pair that isolates audio rehearsal is **v2g Conv-FT vs pc:772**: same frame_ln lineage, conversation-trained, then 76 epochs of audio with no conversational flags (pc:771 + pc:772). Step 0 (§5.1) runs the suites on both; it also tests the brief's "inherited robustness" claim.
   - Rule (judgment): if pc:772's wake sensitivity at 1% FPR is more than 5 points below v2g Conv-FT's, or its pure-silence committed false words/min or uncued missed turns are clearly worse, audio is eroding conversational behaviour. Then the next S2-Conv variant drops audio CTC (`--audio-rehearsal-ctc-weight 0`).
   - Caveat: S2-Conv trains conversation *jointly* with audio, while pc:771/772 trained audio *after* Conv-FT, so this pair bounds the risk rather than predicting S2-Conv. S2-Conv's own suites decide.
2. **No stop-token conflict (code).**
   - Audio targets are `ids + [eos_id]` (`:958`), and full-view neural targets also end with `eos_id` (`:148`).
   - `wait` (nocaptions) appears only in neural prefix crops and conversational negatives.
   - So audio never teaches "emit on silence" directly. It only biases the shared decoder and `prefix_sink` toward emitting text.
3. **Silence supervision already in pc:782 (measured).** `silent_crop_frac` is 0.37: about a third of prefix crops are pre-speech and target `wait`, up to a 96-bin pre-onset cap.
   - That is why pre-speech hallucination is 0.000 everywhere.
   - But pre-Conv-FT v2g also scored 0.000 on that probe and still produced 46 false turns on silence. **The prefix probe doesn't predict the conversational suites.**
4. **The mega CTC norm down-weights the silence-blank term (code, L).**
   - A silent example counts as 1 in `b_ctc`, and `ctc_scale = b_ctc/(nb·mean_ctc)` multiplies that batch's per-example CTC mean (`:3478–3484`, applied at `:1305–1306`).
   - Long-silence negatives (96–768 bins) sort into the shorter buckets, so their blank term is scaled down, by roughly 0.5–0.8× (estimate, not measured).
   - v2b and v2g Conv-FT ran with `--length-bucket-mult 1` (no mega), so scale 1.
   - Keep mega so S2-Conv stays matched to pc:782. If pure-silence false wakes come out worse than v2b's, this is the second knob, after the audio CTC weight.
5. **Two-turn gaps are capped at 4 quanta (1.28 s) (code, L).** `quanta_range(args.twoturn_gap_quanta, 4)` at `:306`. Only midpause (≤ 6.4 s) and long-silence negatives (≤ 15.4 s, target `wait`) train longer gaps, so `pause_sweep` at 15–60 s depends on the controller's reset. This isn't a bug, but say so when reporting 60 s gaps.
6. **Donor coverage (code, unverified).**
   - A day with no silence donor silently gets **no** conversational augmentation (`if branch < 3 and day in self.leads`, `:341`).
   - `silence_donor_ranges` falls back to trailing silence (`conversational_streaming.py:12–28`), so I expect few or none uncovered.
   - I couldn't check, because the cache and alignments are on the PC. A read-only check counting `len(leads)` against the 45 training days is worth 2 minutes.
7. **Untested combination (L).** No test enables the conversational mixture and audio rehearsal together. `tests/test_conv_train_mixture.py` has no audio reference and `tests/test_audio_rehearsal.py` has no conversational one. Treat epoch 0 of S2-Conv as the smoke test (§3.4).

### Q1-c. `conv_rank`, `conv_score` and `parent_val_wer` traps (H)

1. **The ranking is lexicographic** (`:2494–2500`): `(eligible, conv_score, −wer)`.
   - `conv_score` is the mean of two rates over 32 windows each, from a fixed `default_rng(42)` (`:1973`, `:2071`), so its granularity is **1/64**.
   - One flipped window outranks any WER difference.
   - In v2g Conv-FT `conv_score` was 1.000 at every evaluation from epoch 4, so in practice the ranking reduces to WER among eligible epochs, and a single 63/64 evaluation silently drops out.
2. **The parent is seeded as best, eligible by fiat** (`:3299–3309`): `best_conv_rank = (True, parent_conv_score, −parent_wer)`. The parent's eligibility is never tested.
   - From a parent that wasn't conversation-trained, conv_score is below 1.0 (v2g's non-conversational parent scored 0.6875; S1's value will appear in the epoch-0 `parent_prefix`). The first eligible child with conv_score 1.0 replaces it even if its WER is worse, within the ceiling.
   - If no child is eligible, `BEST.pt` *is the parent*. The only sign is `best_from_parent_fallback: true` in `run.json` (`:3617`).
3. **`parent_val_wer` is a selection minimum, re-evaluated** (`:3296–3304`). The child's ceiling is `parent_val_wer + conv_max_wer_regression` (`:3600–3601`).
   - When the parent is itself a BEST (min of N evaluations), its re-evaluated WER keeps that luck, and children plateau about 0.2–0.4 pp above it:

     | Run | Plateau / mean | BEST |
     |---|---|---|
     | v2g Conv-FT | 6.66 | 6.33 |
     | S2 T15-aug (15 evals, all below parent 6.18) | 5.917 | 5.711 |
     | S1 (last 7 of 18 evals) | 6.637 | 6.182 (epoch 109) |
     | pc:771 (12 evals) | 6.224 | 5.775 (neighbours 6.075 / 6.267) |
     | pc:772 (8 evals) | 6.091 | 5.925 (parent 5.775) |

     All measured from the runs' `log.jsonl` (PC disk and Drive).

   - So a tight regression ceiling (the default is 0.002) rejects good plateau epochs.
   - **Evidence:** T15 v2b Conv-FT finished with `eligible_conv_epochs = 1` (`checkpoints/pilot2_causal_l0_v2b_convft_s42/run.json`).
4. **The selection WER is blind to waiting** (`predict_full_val`, `:1842`, `allow_wait=False` at `:1877`). Over-waiting and missed turns, the known Conv-FT failure, can't lower an epoch's rank.
5. **The recall floors are the only conversation-aware guard:** `aligned_complete_word_recall` and `post_pause_recovery_rate` must be ≥ max(0.50, parent − 0.05). For S2-Conv the parent is S1 (prefix recall 92.2% in the brief), so the floor is ≈ 0.87; read the exact value from the epoch-0 `parent_prefix`. That's reasonable.
6. **On the brief's specific question:** the parent's `hallucination = 0.000` doesn't matter, because `conv_rank` never reads `pre_speech_hallucination_rate`.

**Consequences for the recipe:**
- Headline = `FINAL_EMA.pt`, which is always written (`:3680–3683`) and involves no selection.
- Pass `--save-eval-snapshots` so val-A/val-B selection is possible afterwards.
- Treat `best_from_parent_fallback: true` as a hard stop before any evaluation.
- Starting from S1 (parent 6.16%), the default 0.002 ceiling of 6.36% is loose enough. Option A (from pc:782 BEST) needs 0.004 (§3.3).

### Q2. Core ML for `frame_ln_stationary` (H for the gate, L for latency)

| # | Finding | Ref |
|---|---|---|
| C1 | **The pre-flight never ran.** mac:236 failed in 3 s because `mkdir -p "$BUNDLE/reports"` runs before `export_bundle`, which raises `FileExistsError` on a non-empty directory. | gq log mac:236; `coreml_ane_v2d.py:725–726` |
| C2 | **The multiscale front end bypasses every ANE rewrite.** `Frontend.__init__` returns early for `MultiscaleCausalAdapter` (`:170–176`). `forward` calls the PyTorch `adapter.run_padded(h.squeeze(2), state)` on rank-3 `[1,C,16]` (`:219–228`), not the `ConvPair`/`LayerNormANE` BC1S path (`:136–150`) that frame_ln uses. Inside: 18 `CausalConv1d(k=3)` with dilations 1/2/4/8 (down/refine) and 16 (bottleneck), 18 `FrameLayerNorm` (transpose → last-axis LayerNorm → transpose, `causal_fettuccine_whisper.py:543`), and state concatenation on the time axis (`causal_fettuccine_whisper.py:810–837`). Whether all of this lands on the ANE is **unknown**; the only test is CPU_ONLY parity on a tiny model (`tests/test_sirloin_v3.py:140–187`). | code |
| C3 | **State is small.** 18 convs with left_pad = 2·dilation give 44,032 fp16 values = 86 KB, packed as `(1, 1376, 1, 32)` with 32-element padding for 64-byte MLState alignment (`:172–176`). Not a RAM factor. | code + arithmetic |
| C4 | **Compute:** 12.9 M MAC per frame → **206 M MAC per 16-bin chunk**, versus about 165 M for the decimating frame_ln U-Net (+25%). That is about 13% of the Whisper-Small encoder's ~1.36 G MAC per chunk (projections and FFN only). On the ANE it adds tenths of a millisecond to `causal_step` (p50 6.56 ms). Even a full CPU fallback costs a few ms plus transitions. **Latency is not the risk** (p99 58.5 ms against 320 ms). | estimate |
| C5 | **Package and LoRA:** the stationary adapter has ≈ 12.9 M parameters versus ≈ 13.8 M for frame_ln (no stride reducers, two bottleneck convs instead of three), so the package is the same size or slightly smaller. `attn_ffn_cross_all` r24/16 folds into the same base shapes, so the 0 MB LoRA overhead holds (fold exactness is tested at `test_sirloin_v3.py:123`). W8 accuracy after folding the FFN LoRA is **not** measured on full val; v2g's W8 check used 64 trials / 417 words (greedy 4.80% W8 vs 5.04% PyTorch). | code + estimate |
| C6 | **`pass2_bidir` for multiscale has never been exported.** `build_functions` adds `pass2_bidir` whenever `model.mode_embedding` exists (`coreml_ane_v2d.py:602–604`). Every v3-Stat checkpoint has it (bidir 0.10 in S1/S2, 0.01 in pc:782; `causal_fettuccine_whisper.py:1282`). The only test uses a model without it and asserts that pass2 is absent (`test_sirloin_v3.py:150`). Pass 2 runs the stationary front end at full rate over 1,536 bins: skip tensors are 1,440 × 1,536 fp16 ≈ **4.4 MB**, against ≈ 3.1 MB for frame_ln, plus full-rate refine inputs. That is a few MB of extra transient activation, the same order as the **5.3 MB headroom** (estimate). | code + estimate |
| C7 | **Comparable RAM numbers need the same modes.** v2g's 444.7 MB was measured with `modes = beam3, greedy, pass2` (`swift_report.json`). mac:236 used `--modes greedy,beam3`, which may read low against 444.7 MB (whether Replay loads pass 2 lazily is unverified). Run both (Gate 0). | measured + code |
| C8 | **Encoder constraint:** `(lookahead, sinks, chunk) == (0, 4, 16)` (`coreml_ane_v2d.py:338`). The stationary adapter's quantum of 1 doesn't allow smaller chunks on device, so "chunk-size invariance" is a property of the PyTorch model only, not of the deployed system. | code |

---

## 3. Q3 recipe: the headline training run

### 3.1 Design (judgment, with reasons)

**Primary: S2-Conv.** This is v3-Stat S1 BEST followed by one 28-epoch stage, with **pc:782's flags plus the conversational mixture**. I recommend this over Conv-FT on top of pc:782 because:
- **A matched ablation for free.** pc:782 is the same stage without the conversational flags, so "cost of conversational training" = S2-Conv FINAL_EMA − pc:782 FINAL_EMA. It is a single-variable contrast, with the RNG stream differing.
- **No stacked selection.** Conv-FT from pc:782 BEST inherits a min-of-14 parent and the ceiling trap (§2 Q1-c).
- **The mixture and dynamics are known to work at S2's settings.** Conversational probes saturate by the first evaluation (v2g Conv-FT: epoch 4). S2 T15-aug beat its parent (6.18%) at 15 of 15 evaluations (mean 5.917%, measured), so 28 epochs at S2 learning rates is enough.
- **It's surgical, which answers the brief's Q1.1.** v2g Conv-FT's 60 epochs peaked at epoch 19 (6.33%) and drifted to a 6.66% mean. Longer runs add selection noise, not quality.
- **Timing:** the PC has one GPU, so S2-Conv starts after pc:782's job ends either way, roughly 15:30 PT. It needs no result from pc:782 except the clean-vs-T15-aug rule (§4, Gate 3). **Hold the submission until pc:782's stage-2 streaming summary exists** (Gate 3 takes minutes), so the audio block is settled before it queues.

**Fallback A: Conv-FT on pc:782 BEST.** Use this only if S2-Conv can't run (for example, if pc:782 is wanted as the parent for other reasons). Same flags, plus:

`--init-from-ckpt <pc:782>/BEST.pt --max-epochs 16 --warmup-epochs 1 --lr-max 3e-5 --lr-lora 1.5e-5 --lr-day 3e-6 --lr-min 1e-6 --conv-max-wer-regression 0.004`

The 0.004 absorbs the parent's selection luck (§2 Q1-c).

**Fallback C: Conv-FT on pc:772 (frame_ln).** Use this only if the v3-Stat device gate fails (§4). Keep pc:772's architecture flags (frame_ln, `attn_cross_kv` r16, LoRA dropout and encoder settings exactly as in `run_pc_rehearsal_cooldown_v3.sh`, bidir 0.15). Then:
- set the schedule to `--max-epochs 16 --eval-every 2 --warmup-epochs 1 --ema-decay 0.999 --lr-max 3e-5 --lr-lora 1.5e-5 --lr-day 3e-6 --lr-min 1e-6`;
- keep audio at **0.15 / 0.35** (pc:772's own dose);
- add the conversational block of §3.2 and `--conv-max-wer-regression 0.004 --save-eval-snapshots`.

### 3.2 Flag table (S2-Conv)

Source codes:
- **782** = copied from pc:782 (`ops/paper1/run_pc_v3_stationary_s2_clean_nokd.sh:40–62`);
- **CFT** = identical in T15 v2b and v2g Conv-FT (`run.json` `settings`; `run_g4_paper1_v2g_finish_chain.sh:163–166`);
- **J** = judgment.

| Flag | Value | Src | Rationale |
|---|---|---|---|
| `--init-from-ckpt` | `$ROOT/checkpoints/sirloin_v3_stationary_rehearsal_s1_small_s42/BEST.pt` | 782 | Same parent as pc:782, so the contrast is matched |
| `--hf-model` | `$TEACHER/backbone` | 782 | |
| `--max-epochs / --eval-every` | `28 / 2` | 782 | 14 evaluations; probes saturate early |
| `--warmup-epochs` | `2` | 782 | Explicit (the default is 3 with `init_from_ckpt`, `:2814`) |
| `--ema-decay` | `0.999` | 782 | Time constant ≈ 1,000 steps ≈ 2 epochs at 505 steps/epoch |
| `--lr-max / --lr-lora / --lr-day / --lr-min` | `5e-5 / 2.5e-5 / 5e-6 / 1e-6` | 782 | v2g Conv-FT's 8e-5 was tuned for a KD run from a frame_ln parent; don't mix regimes |
| `--weight-decay / --day-weight-decay` | `0.05 / 0.0` | 782 | |
| `--label-smoothing` | `0.05` | 782 | |
| `--day-anchor-l2` | *(omit = 0)* | 782 | S2 stages never used it |
| `--day-balanced-sampling` | `0.35` | 782 | |
| `--day-identity-dropout` | `0.05` | 782 | |
| `--batch-size / --micro-batch-size / --eval-batch-size` | `16 / 4 / 16` | 782 | Fits the 12 GB 4070; check two-turn composite memory in epoch 0 |
| `--length-bucket-mult / --bucket-token-norm / --bucket-ctc-norm` | `16 / mega / mega` | 782 | Keep matched; see §2 Q1-b.4 for the silence-blank caveat |
| `--dual-view-crop-weight` | `0.20` | 782 = CFT | |
| `--train-preonset-cap-bins` | `96` | 782 = CFT | |
| `--full-jitter-max` | `16` | 782 = CFT | |
| `--word-end-margin-ms / --final-flush-pad-ms` | `160 / 480` | 782 = CFT | |
| `--stop-token` | `nocaptions` | 782 | Required with conversational training (`:2854–2855`) |
| `--unet-causal-mode` | `frame_ln_stationary` | 782 | |
| LoRA | `--lora-rank 24 --lora-ffn-rank 16 --lora-targets attn_ffn_cross_all --lora-dropout 0.20 --unfreeze-encoder-ln` | 782 | |
| `--encoder-dropout / --encoder-layerdrop` | `0.10 / 0.06` | 782 | |
| CTC | `--ctc-tap encoder --ctc-weight 0.25 --aux-phoneme-ctc-weight 0.10 --inter-ctc-layer 6 --inter-ctc-weight 0.15` | 782 = CFT (ctc 0.25) | Nothing shows a different CTC weight sharpens the wake gate. The gate is re-calibrated per checkpoint, so separation matters, not scale. |
| `--silence-ctc-weight` | `0.2` (default; pass it explicitly) | CFT | Both T15 Conv-FTs used it; no evidence for changing it |
| Word augmentation | `--word-warp-prob 0.9 --word-warp-range 0.65,1.25 --word-gain-sd 0.6 --word-crop-prob 0.4 --word-splice-prob 0.30` | 782 | |
| `--day-input-mode` | `shift_scale_ortho --rezero-masks-after-day-input` | 782 | |
| `--dual-mask-bidir-prob` | `0.01` | 782 | Needed so `mode_embedding` exists for `restore()`. The headline is causal; 1% bidirectional costs nothing measurable. Answers the brief's Q1.4: yes, 0.01. |
| **`--midpause-aug-prob / --midpause-quanta-range`** | **`0.20 / 4,20`** | CFT | The only mixture with T15 conversational-suite evidence (v2b: silence pass, but 12% missed turns) |
| **`--twoturn-aug-prob / --twoturn-gap-quanta`** | **`0.15 / 1,4`** | CFT | The code caps it at 4 quanta anyway (`:306`) |
| **`--long-silence-neg-prob / --long-silence-quanta-range`** | **`0.05 / 6,48`** | CFT | |
| `--conv-max-wer-regression` | `0.002` (default; pass it explicitly) | J | The parent is S1 at 6.16%, so the ceiling is 6.36%, above S2-like plateaus (~5.9%) |
| `--conv-recall-floor / --conv-recall-tolerance` | `0.50 / 0.05` | CFT | |
| `--save-eval-snapshots` | on | J | Needed for val-A/val-B selection afterwards |
| Audio rehearsal | `--audio-rehearsal-cache $AUDIO_CACHE --audio-rehearsal-prob 0.28 --audio-rehearsal-weight 0.70 --audio-rehearsal-batch-size 8 --audio-rehearsal-ctc-weight 0.10 --audio-rehearsal-causal-stem` | 782 | Matched. Clean, no silence padding: a silence pad would teach "text after silence" through the shared decoder. Switch to the T15-aug set only under Gate 3. |
| KD | `--kd-hidden-weight 0 --kd-dec-hidden-weight 0 --kd-logit-weight 0` | 782 | |
| `--compile` | **omit** | 782 | Dynamo guard thrashing with stationary + audio (brief) |
| `--seed` | `42` | 782 | One seed. Say so in the paper. |

### 3.3 Launch

Make a new script `ops/paper1/run_pc_v3_stationary_s2conv_clean_nokd.sh` as a copy of `run_pc_v3_stationary_s2_clean_nokd.sh` with exactly these edits:

```bash
NAME="sirloin_v3_stationary_s2conv_nokd_clean_small_s42"
# append to the train_causal_fettuccine.py call:
    --midpause-aug-prob 0.20 --midpause-quanta-range 4,20 \
    --twoturn-aug-prob 0.15 --twoturn-gap-quanta 1,4 \
    --long-silence-neg-prob 0.05 --long-silence-quanta-range 6,48 \
    --silence-ctc-weight 0.2 --conv-max-wer-regression 0.002 \
    --conv-recall-floor 0.50 --conv-recall-tolerance 0.05 --save-eval-snapshots
# stages 2/3: point eval at a FINAL_EMA staging dir (eval_causal_streaming.py,
# bench and export hard-code BEST.pt: eval_causal_streaming.py:1858, bench_coreml_v2d.py:44):
# FINAL_EMA.pt and BEST.pt share one format (export_weights, train_causal_fettuccine.py:2503-2511).
# /mnt/bigd is NTFS, so copy rather than symlink:
FINAL="$CKPT/final_ema_view"; mkdir -p "$FINAL"
cp "$CKPT/FINAL_EMA.pt" "$FINAL/BEST.pt"; cp "$CKPT/run.json" "$FINAL/run.json"; cp -R "$CKPT/backbone" "$FINAL/backbone"
# then run stage 2 twice: --checkpoint-dir "$CKPT" (BEST, secondary) and "$FINAL" (headline).
```

Upload the new script to `gdrive:BIT/paper1/code/` first (pc:782's job pulls its script from there). Then submit it the same way as pc:782; it queues behind pc:782 on the single 4070:

```bash
gq submit --on pc --project bit --name paper1-v3-stat-s2conv-clean-nokd --gpu --est 7h -- \
  bash -c '/home/molin/.local/bin/rclone copyto gdrive:BIT/paper1/code/run_pc_v3_stationary_s2conv_clean_nokd.sh /tmp/run_pc_v3_stationary_s2conv_clean_nokd.sh && bash /tmp/run_pc_v3_stationary_s2conv_clean_nokd.sh'
```

- From zsh, put the command in a bash array and redirect stdin from `/dev/null` (a known gq gotcha), then check it with `gq show`.
- The estimate is 28 × ~10.5 min (pc:782's rate, plus ~10% for longer two-turn composites) plus evaluations.

### 3.4 Pre-registered checks during and after training

1. **After epoch 0 (~10 min), cancel if any of these fail:**
   - `audio_steps / steps ≈ 0.28 ± 0.04`;
   - no out-of-memory error, and finite losses.
   - Don't gate on `ce_loss`: about 40% of examples become composites with `wait` targets, so the token mix differs from pc:782's.
2. **At the first evaluation (epoch 1):** `val_prefix.conv_score` exists, and `aligned_complete_word_recall` ≥ the code's floor (S1's `parent_prefix` value − 0.05, ≈ 0.87).
3. **After training:**
   - `run.json: best_from_parent_fallback == false` (otherwise stop: BEST is S1);
   - list `eligible_conv_epochs`.
4. **The headline checkpoint is `FINAL_EMA.pt`.** The secondary checkpoint is chosen on val-A among the `EVAL*.pt` snapshots:
   - take the lowest val-A greedy WER among snapshots whose `conv_score ≥ 62/64` and which pass the recall floors;
   - report it on val-B only.
   - Use the within-day parity split (364 / 349) already used by the diag scripts, e.g. `diag_small_v2g_convft/summary.json`.

---

## 4. Architecture decision gate (pc:782 v3-Stat vs pc:772 frame_ln)

### Gate 0: device pre-flight on v3-Stat

Run it now, on the Mac, with the existing local checkpoint `checkpoints/sirloin_v3_stationary_rehearsal_s2_nokd_t15aug_small_s42` (`frame_ln_stationary`, `attn_ffn_cross_all` r24/16, bidir 0.10; the graph is identical to pc:782 and S2-Conv).

Fix mac:236 by exporting first and creating `reports/` afterwards, and add a pass-2 run so the RAM figure is comparable:

```bash
set -euo pipefail
cd /Users/molin/Documents/BIT-Experiments
PY=/Users/molin/envs/bit-mac/bin/python
CKPT=checkpoints/sirloin_v3_stationary_rehearsal_s2_nokd_t15aug_small_s42
BUNDLE=results/paper1/preflight_coreml_v3_stat_w8
rm -rf "$BUNDLE"
"$PY" -u scripts/export_causal_v2d_ane.py --checkpoint-dir "$CKPT" --out "$BUNDLE" --val-only \
  --arch-variant ane_bc1s --attn-impl matmul4d --quant w8
mkdir -p "$BUNDLE/reports"
"$PY" -u mobile/iphone_causal_bci/Verification/export_val_replay.py --val-only --bundle "$BUNDLE" \
  --checkpoint-dir "$CKPT" --wer-trials 64 --out "$BUNDLE/corpora/64val"
for modes in greedy,beam3 greedy,beam3,pass2; do
  mobile/iphone_causal_bci/Verification/build/Replay --val-only --v2d "$BUNDLE" \
    --corpus "$BUNDLE/corpora/64val/iphone_benchmark_bundle.json" --compute CPU_AND_NE --modes "$modes" \
    --out "$BUNDLE/reports/swift_CPU_AND_NE_64val_${modes//,/_}.json"
done
```

Submit it with `gq submit --on mac --project bit --name preflight-coreml-v3-stat-w8 --gpu --est 30m -- bash <file>`. This is a submission for the parent thread; I ran nothing.

**Pass criteria** (v2g reference values in brackets):

| Item | Pass | v2g |
|---|---|---|
| Export | Succeeds, including `pass2_bidir` (C6) | — |
| `plan.causal_step` | `ane_cost_pct == 100`, 0 CPU ops | [100] |
| `plan.pass2_bidir` | `ane_cost_pct == 100` | [100] |
| Decoder functions | ≥ 96% | [96.3–96.7] |
| `chunks_over_320ms` | = 0 | — |
| `full_chunk_b3` p99 | ≤ 100 ms | [58.5] |
| `causal_step` p50 | ≤ 10 ms | [6.56] |
| `run_peak_phys_footprint_mb`, greedy + beam 3 + pass 2 | ≤ 449 | [444.7] |
| `run_peak_phys_footprint_mb`, greedy + beam 3 | ≤ 449 | — |

**Outcomes:**
- **All pass:** v3-Stat is deployable, and the headline line is v3-Stat.
- **Export crashes inside `pass2_bidir`:** this is a code fix for the parent thread, not a verdict on v3-Stat. `export_causal_v2d_ane.py` has no flag to skip pass 2; `build_functions` adds it whenever `mode_embedding` exists (`coreml_ane_v2d.py:602–604`).
- **Only the pass-2 footprint fails:** still v3-Stat, but the on-device headline becomes causal-only, with pass 2 not loaded (pass 2 is secondary per the brief). Say this in the paper.
- **`causal_step` is below 100% ANE, or the causal-only footprint exceeds 449 MB:** the headline line is frame_ln. Run Fallback C on pc:772 and keep S2-Conv as a PyTorch-only result.

### Gate 1: conversational acceptance

The §5.2 targets apply to whichever line is the candidate.

### Gate 2: cued WER between lines

This applies only if both lines get conversational training (Gate 0 failed and was later fixed, or the user wants the A/B).

- Metric: FINAL_EMA versus FINAL_EMA, 320 ms, `confla3_075_hyst015`, beam 3, all 713 trials. Use a paired sentence bootstrap (10,000 resamples) plus McNemar on sentence-exact.
- frame_ln wins only if it is better by **≥ 0.30 pp (≈ 14 words)** with paired p < 0.05. Otherwise v3-Stat wins.
- **Tie-break reason (judgment):** v3-Stat S2 T15-aug improved over its parent at 15 of 15 evaluations; pc:772 never beat its parent at any of 8, and its BEST is its first evaluation (all measured).
- Latency is pass/fail only. Both lines sit far under the 320 ms budget, so it can't separate them.

**Should the pc:772 refresh run as an A/B anyway? Only if:**
- Gate 0 fails, or
- pc:772 FINAL_EMA beats pc:782 FINAL_EMA by ≥ 0.30 pp with p < 0.05 on the Gate 2 metric (a cheap evaluation-only comparison, once pc:782 finishes).

Otherwise don't spend the ~3 h of PC GPU time.

### Gate 3: clean vs T15-aug audio

Decide this on pc:782's stage-2 streaming summary, before submitting S2-Conv (§3.1 Timing).

- Compare pc:782 BEST with S2 T15-aug BEST, both BEST-selected from 14–15 evaluations, so similarly biased.
- Use **clean** (as specified above) unless pc:782 is worse by ≥ 0.30 pp at 320 ms beam 3 with paired p < 0.05.
- If it is, swap the audio block for the S2 T15-aug block (prob 0.25, w 0.65, plus its augmentation flags from `run_vast3_v3_stationary_rehearsal_2stage.sh:103–107`).
- `unseen_0` doesn't decide this: 311 words can't resolve 3 pp reliably.

---

## 5. Minimal evaluation matrix (`--val-only`, all on the PC unless marked Mac)

### 5.1 Step 0: baselines that don't exist yet (evaluation only)

The PC has one GPU, so step 0 runs after S2-Conv unless the user clears vast-3. It doesn't gate S2-Conv's launch; it decides how to read S2-Conv and whether the audio-CTC follow-up (§2 Q1-b.1) is needed. Use `--max-silence-sessions 41` for every row here and in §5.2 (not the template's 16), so before/after is like-for-like.

| Checkpoint | Suites | Why |
|---|---|---|
| v2g Conv-FT BEST (`pilot2_causal_l0_v2g_rc5_all45_small_convft_s42`) | single + multi + listening (the template already exists: `ops/paper1/run_pc_small_v2g_convft_evals.sh:46–80`; never run) | The reference for the proven mixture on T15 Small. It tells you whether the 12% missed-turn rate is a mixture problem or a v2b problem. |
| pc:772 BEST | single + multi (same template) | Isolates audio rehearsal on a conversation-trained frame_ln model (v2g Conv-FT → 76 audio epochs). Tests the "inherited robustness" claim, keys the audio-CTC rule (§2 Q1-b.1), and is Fallback C's parent. |
| pc:782 BEST | `uncued_single,pure_silence` (ctc_gated_decoder) | Wake-gate calibration (sensitivity at FPR ≤ 1%) with audio and no conversational training. This is the "no Conv-FT" row of the paper's ablation. |

### 5.2 Headline candidate (S2-Conv FINAL_EMA; the same rows for pc:782 FINAL_EMA as the control)

**Cued streaming.** `eval_causal_streaming.py` with the pc:782 stage-2 flags:

`--chunk-ms 1280,640,320 --word-end-margin-ms 160 --policies "$POLICIES" --primary-policy confla3_075_hyst015 --max-source-positions 2560 --beam-sizes 1,3,5 --beam-len-pen 0.2 --save-nbest 8`

Point `--checkpoint-dir` at the FINAL_EMA staging directory.

| Measure | Target | Basis |
|---|---|---|
| **Headline: 320 ms, confla3, beam 3** | Δ vs pc:782 FINAL_EMA ≤ **+0.20 pp**, and paired 95% CI upper bound ≤ **+0.50 pp** (non-inferiority, ≈ 23 words) | J. The brief's ±0.10–0.15 pp is ≈ 5–7 words, below the 0.10–0.19 pp evaluation-to-evaluation SD. |
| Beam 1 (on-device greedy) | Report | Deployable |
| Beam 5 | Report as "PyTorch-only reference" | Not in the bundle |
| Beam 8 / OOD rerank | Appendix only | Not deployable |
| 640 / 1280 ms | Report (Pareto) | |
| Word lag, flicker / revisions | Report | Committed in the preregistration and still missing from the paper (review note, 2026-12-06) |
| unseen_0 / rare_1_4 / days 39–44 / day_41 | Report error **counts** with paired CIs; claim only where the CI excludes 0 | n = 311 / 357 / 566 / 66 words |

**Conversational.** `eval_conversational_streaming.py`, flags copied from the template `run_pc_small_v2g_convft_evals.sh:58–62`:

`--val-only --all-days --checkpoint-file FINAL_EMA.pt --calibrate-ctc-on-train --quiet-tail-quanta 8 --policy confla3_075_hyst015 --beam-size 3`

| Run | Extra flags | Target | Basis |
|---|---|---|---|
| single | `--suites uncued_single,pure_silence,confidence --wake-modes ctc_gated_decoder,decoder_only --max-silence-sessions 41` | See the two rows below | |
| Pure silence (ctc_gated_decoder) | — | **Committed false words/min ≤ 0.10**, with the 95% Poisson upper bound reported (0 events over ~41 min → UB ≈ 0.073/min); extra turns ≤ 1; report false wakes/min without gating on it | v2b Conv-FT 0.1 fwpm, 12.2 wakes/min; v2g pre-Conv-FT 9.09 fwpm, 46 extra turns. Use 41 sessions, not 16, if sessions are per day (check the `pure_silence` construction): 16 min with 0 events only bounds the rate at 0.19/min. |
| Uncued single | — | **Missed turns ≤ 2% (≤ 14/713)**; extra turns ≤ 1%; uncued WER ≤ cued beam 3 + 2.0 pp. Report the breakdown: wake miss vs decoder wait-through. | J, bracketed by T12 v2d Conv-FT (0.7%) and T15 v2b (12.0%); v2g pre-Conv-FT 13.41% WER |
| multi | `--suites chains,pause_sweep,midpause --wake-modes ctc_gated_decoder,ctc_or_nsp,decoder_only --chain-turns 5 --all-turn-wake-modes --w-preroll 48 --max-chains 12 --max-midpause-trials 60` | Midpause 1.5 / 3 / 5 s: extra-turn (fragmentation) rate ≤ 5%; 5 s WER ≤ cued + 2.0 pp. Pause sweep: committed false words/min in gaps ≤ 0.2; 60 s gap WER ≤ cued + 2.0 pp. Chains: per-turn missed ≤ 2%. | v2g pre-Conv-FT: midpause 5 s 26.16%, 60 s gap 102.6%. Flags identical to the pre-Conv-FT run, so it is a like-for-like before/after. |
| listening | `--suites passive_listening,listening_splice_4arm --wake-modes ctc_gated_decoder,decoder_only --w-preroll 144 --listening-mat $MATS/t15.2024.04.07_listening_raw.mat --attempted-mat …_attempted_raw.mat --mouthed-mat …_mouthed_raw.mat --reading-mat …_reading_raw.mat` | Arms A–C (same-session silence, rest, listening) and passive listening: committed listening words/min ≤ 0.2, 0 preferred. Arm D (attempted speech) is the positive control and must wake and decode. | J. The pre-Conv-FT run left `trials.jsonl` but no `summary.json` on the PC. Anchor to it once it's summarised. |
| scaler | `--suites full_seq --seeds 42,43,44 --full-seq-gap-sec 5.12 --wake-modes ctc_gated_decoder --w-preroll 144 --causal-scaler {none,turn_gated_fixed_mix,all_frame_ema}`; the last two need `--raw-val-h5 <T15 raw>` | `turn_gated_fixed_mix` no worse than `none` by > 0.3 pp WER and no extra committed listening words. `all_frame_ema` is the control. | Pattern from `run_pc_paper1_controls.sh:57–72` (T12). **A T15 raw val h5 may not exist yet;** build it with `ops/paper1/build_raw_val_scaler_h5.py` (CPU). |

**Device (Mac).** Use the Gate 0 commands on the **headline FINAL_EMA** checkpoint (staging directory). Use `--wer-trials 713` for the replay corpus and run Swift on all 713 trials (≈ 80k chunks, ≈ 30 min). Also run `scripts/bench_coreml_v2d.py --val-only --bundle <bundle> --checkpoint-dir <final view> --compute-units CPU_AND_NE --modes greedy,beam3,pass2 --wer-trials 713`.

| Measure | Target |
|---|---|
| W8 vs PyTorch WER, beam 1 and beam 3, 713 trials | \|Δ\| ≤ 0.20 pp |
| Bytes | Package bytes reported; 0 LoRA modules after folding |
| Footprint and latency | Gate 0 thresholds |

The iPhone run is the same Replay corpus on the physical device. Record the OS build: the device runs iOS 27.0 (24A437), and iOS 18 is only the deployment target.

### 5.3 Statistics (pre-register)

- Report all 713 trials for FINAL_EMA, plus val-A → val-B for the selected secondary checkpoint.
- Paired sentence bootstrap with 10,000 resamples for every Δ; McNemar on sentence-exact.
- **Resolution:** 4,675 words, so 0.1 pp = 4.7 words.
  - The evaluation-to-evaluation SD within one run is 0.10–0.19 pp (S2 T15-aug 0.10 over 15 evaluations; pc:771 0.17 over 12; v2g Conv-FT 0.19 over 12; measured).
  - Paired differences between two checkpoints need ≈ 0.4–0.5 pp to clear p < 0.05 (estimate).
- Subset claims need their own CI: unseen_0 ±≈ 2.7 pp binomial on 311 words, before trial clustering.
- One seed throughout. State it.

### 5.4 Expected headline (estimate)

Using S2 T15-aug's plateau − BEST gap (5.92 − 5.71 ≈ 0.2 pp) on the beam 3 streaming number (5.58%), a selection-free 320 ms beam 3 result lands at about **5.7–5.9%**, before any Conv-FT cost. Report it as it comes. Don't select to reach 5.4–5.5%.

---

## 6. T12 All-24 port

The exact recipe needs a **T12 v3-Stat S1 first**: none exists. I found no `frame_ln_stationary` launcher that mentions T12. The two-stage S1 is 180 epochs with KD from `t12_all24_small_frontier_s42`.

Flags to change; everything else is identical, including the §3.2 conversational, audio and selection flags:

| Flag | T12 value | Source |
|---|---|---|
| `--dataset-preset` | `t12` | `run_g4_all24_t12_small.sh:141–147` |
| `--cache` | `/mnt/bigd/bit-e2e/data/t12_b2t24_cache.h5` (PC) | `run_pc_paper1_controls.sh:8` |
| `--alignments` | `…/alignments/t12_all24_gru_align` | `run_g4_all24_t12_small.sh:13` |
| `--day-identity-dropout` | `0.10` | same, ×3 |
| `--word-splice-prob` | `0.25` | same, ×3 |
| S1 `--teacher-ckpt` | `t12_all24_small_frontier_s42/BEST.pt` | `run_g4_all24_t12_small.sh:40` |
| Evaluation | Same suites. T12 has no 2024.04.07 listening mats, so skip the listening arms. Scaler: `--raw-val-h5 $MATS/t12_raw.h5`. | `run_pc_paper1_controls.sh:7,65` |
| Reviser min lead (if Pass 2 is used) | 16 | Earlier T12 runs |

- Input channels (256) and arrays come from the preset.
- Keep `day-balanced-sampling 0.35` and `max-source-positions 2560`.
- Don't adopt T12 v2d Conv-FT's own mixture (0.18 / 0.18 / 0.12, KD 0.35, lr 1.2e-4). Porting "the exact winning recipe" means T15's.
- Flag any T12 change larger than 0.3 pp as a recipe-transfer finding, not a tuning target.

---

## 7. Not verified, and what would change my advice

- **Silence-donor coverage per training day.** Cache and alignments are on the PC (§2 Q1-b.6).
- **Grad norms by source.** Not logged.
- **Whether `pure_silence` sessions are per day,** which decides 16 vs 41 for `--max-silence-sessions`.
- **Whether a T15 raw val h5 for the scaler suite exists.**
- **vast-3 availability.** If the user clears vast-3, S2-Conv could run there in parallel with pc:782 at about 221 s per epoch (brief). Until then, PC only.
- **If step 0 shows v2g Conv-FT also misses more than 5% of uncued turns,** the mixture, not the lineage, is the problem. Before the headline run, a midpause-light variant (midpause 0.10, long silence 0.10) would be the next single-variable test (judgment).

**Main files read:**
- `scripts/train_causal_fettuccine.py` (§2 line references);
- `src/bit_experiments/causal_fettuccine_whisper.py` (543, 748–850, 1282, 1609, 2065);
- `src/bit_experiments/coreml_ane_v2d.py` (136–268, 335, 564–604, 720–750);
- `src/bit_experiments/conversational_streaming.py` (12–28);
- `scripts/eval_conversational_streaming.py` (310–361, 805–885);
- `tests/test_sirloin_v3.py`, `tests/test_conv_train_mixture.py`, `tests/test_audio_rehearsal.py`;
- launch scripts under `ops/paper1/` named above;
- `checkpoints/*convft*/run.json` and `log.jsonl`;
- `results/paper1/coreml_v2g_small_convft_w8/` (manifest and Swift report);
- gq logs for pc:782 and mac:236.
