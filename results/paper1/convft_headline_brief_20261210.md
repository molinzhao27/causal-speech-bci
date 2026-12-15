# SIRLOIN Paper 1 Headline Consultation Brief — Real-Time Causal Conversational Lightweight Decoder
*Date: 2026-12-10 PT | Scope: Strictly `--val-only` (`BIT-test` LOCKED — NEVER load, score, or touch `BIT-test`)*

## 1. Headline Goal & Positioning
We want Paper 1 (`SIRLOIN`) to headline a **single, unified, real-time, strictly-causal (`L = 0.000 ms`), conversational, lightweight on-device (`W8` Apple Neural Engine, `< 450 MB` RAM, `+0.0 MB` inference overhead, zero external LM)** speech BCI decoder on T15 All-45 (`n = 713` `BIT-val`, `4,675` words across 41 val days spanning 45 recording days) — and later port the exact winning recipe cleanly to T12 All-24.

**User priority directives:**
1. **Headline = Real-time causal (`L = 0.000 ms`) conversational lightweight decoder** (NOT offline bidirectional revision; bidirectional Pass 2 is strictly secondary / optional ablation).
2. **Zero external LM, `+0.0 MB` W8 Core ML / ANE overhead, `< 320 ms` real-time chunk latency, `< 450 MB` peak physical RAM.**
3. **Must preserve our new `5.4–5.5%` strictly-causal WER breakthrough while achieving full conversational robustness** (near-zero false words/min on pure silence & inter-turn gaps, high uncued live recall & post-pause recovery, zero playback echo leaks on `2024.04.07` listening/splice controls).
4. **Fast, cleanly scoped training run** with zero hyperparameter guesswork or subtle code/schedule traps.

---

## 2. Verified Baseline & Recent Experimental Ladder (`T15 All-45`, `BIT-val` `n = 713`, `4,675` words)

| Model / Run | Architecture & Stage | Greedy `b1` `320ms` | `320ms` Primary `b3` / `b5` | `320ms` Unc `b3` | `b8` (`lp0.2` / `lp0`) | `unseen_0` (311w) | `rare_1_4` (357w) | `days 39–44` (566w) | `day_41` (66w) | `beam8_oracle` | Conv-FT Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Offline Bidir Teacher** | Acausal Whisper-Small (`4.56%` `b1`, `4.39%` FETTUCCINE lit) | — | — | — | `4.56%` (b1) | — | — | — | — | — | None (acausal) |
| **`v2g` Pre-Conv-FT** | `frame_ln` stride-16, `attn_cross_kv r=16`, KD, 400 ep | `6.14%` | `6.05%` (`b3`) | `5.97%` | — | — | — | — | — | — | **FAILS conv** (46 false turns on 16 silence clips; `13.41%` uncued WER; `26.16%` 5s midpause; `102.6%` 60s gap) |
| **`v2g Conv-FT`** | +60 ep Conv-FT (`kd-logit 0.35`, `kd-dec-h 0.15`, NO audio rehearsal) | `6.10%` | `6.07%` (`b3`) | `6.01%` | `5.93%` (`b8`) | `36.33%` | `15.13%` | `12.90%` | `34.85%` | `2.70%` | Full Conv-FT (CoreML W8 verified: **`444.7 MB` peak RAM, `20.7 ms` p50 / `58.5 ms` p99 chunk `b3`, `0 / 7,322` chunks > 320 ms, `0` bytes delta**) |
| **`pc:771` (`v2_nokd`)** | `v2g Conv-FT` + 36 ep **Zero-KD + 25% Clean Audio Rehearsal** (`w=0.6`) | `6.03%` | `5.63%` (`b3`) | `5.60%` | `5.52%` | `33.76%` | `14.57%` | `12.01%` | `37.88%` | `2.65%` | Inherited from `v2g Conv-FT` (prefix hall=`0.000`, recall=`94.2%`, full conv suites NOT rerun yet) |
| **`pc:772` (`cooldown_v3`)** | `pc:771` + 16 ep low-LR **Zero-KD + 30% Clean Audio** (`w=0.75`, `lr 2e-5/1e-5`) | `5.93%` | `5.60%` / `5.56%` | **`5.45%`** | **`5.41%`** (`253` ed) | **`33.12%`** | `14.01%` | `11.84%` | `33.33%` | `2.57%` | Inherited from `v2g Conv-FT` (prefix hall=`0.000`, recall=`94.8%`, full conv suites NOT rerun yet) |
| **`pc:773` (`v4_t15aug`)** | `v2g Conv-FT` + 36 ep **Zero-KD + 25% Heavy T15-Aug Audio** | `6.10%` | `5.80%` / `5.75%` | `5.75%` | `5.67%` | `35.37%` | **`13.17%`** | `12.54%` | `33.33%` | **`2.55%`** | Inherited from `v2g Conv-FT` |
| **`v3-Stat S1` (`vast3:573`)** | **Scratch 180 ep** `frame_ln_stationary` + `attn_ffn_cross_all r=24/16` + `day-anchor-l2 1e-3` + `day-bal 0.35` + KD + 12% clean audio | `6.18%` | `5.88%` (`b3`) | — | `5.88%` | `36.01%` | `15.69%` | `11.31%` | **`22.73%`** | `2.84%` | **NONE yet** (`0.000` prefix hall, `92.2%` prefix recall) |
| **`v3-Stat S2 T15-Aug`** | `v3-Stat S1` + 30 ep **Zero-KD + 25% Heavy T15-Aug Audio** | **`5.67%`** | **`5.58%`** / **`5.54%`** | `5.58%` | `5.54%` (`259` ed) | `36.33%` | `13.73%` | **`10.95%`** | `25.76%` | `2.63%` | **NONE yet** (`0.000` gap between `320ms` & `1280ms`!) |
| **`pc:782` (RUNNING, ETA ~12:18 PM PT)** | `v3-Stat S1` + 28 ep **Zero-KD + 28% CLEAN Audio** (`w=0.70`, `bidir=0.01`) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | **NONE yet** — expected to combine `v3-Stat` drift/greedy wins with clean-audio `-3 pp` `unseen_0` win |

### Key Empirical Insights We Already Proved
1. **Teacher KD (`kd-logit 0.35`) fights Clean-Audio Rehearsal:** In `v1_kd` (`pc:770`, KD + 25% audio), KD pulled Whisper back toward T15's 8k-sentence Zipf prior (`~6.0%` WER, zero unseen gain). Dropping KD completely (`Zero-KD`) unlocked `-0.52 pp` overall and **`-3.2 pp` on `unseen_0`** (`36.33% → 33.12%`).
2. **Clean un-augmented LibriSpeech beats heavy stacked mel distortion for `unseen_0`:** Keeping `audio_ce_loss ~ 0.65–0.75` anchors Whisper's frozen `conv1+conv2` acoustic manifold and slashes `unseen_0` by `-3 pp`; heavy stacked distortions (`stretch 1.3–2.3× + SpecAug + noise 0.12 + sil pad`) push `audio_ce ~ 1.5–3.5`, helping `rare_1_4` slightly (`13.17%`) while losing the `unseen_0` gain.
3. **`v3-Stationary` (`frame_ln_stationary` + `attn_ffn_cross_all r=24/16` + `day-anchor-l2 1e-3` + `day-balanced-sampling 0.35`)** dramatically improves chronic drift (`days 39–44`: `10.95%` vs `12.90%`, `day_41`: `22.7–25.8%` vs `33.3–37.9%`), slashes greedy `320 ms` WER (`5.67%` vs `5.93–6.10%`), and eliminates chunk-boundary lag penalty (`320 ms` = `1280 ms` = `5.54%`).
4. **Old `v2g Conv-FT` recipe (`ops/paper1/run_g4_paper1_v2g_finish_chain.sh:142-167`) is outdated for our new regime:**
   - Old flags: `60 ep`, `lr-max 8e-5 / lr-lora 4e-5 / lr-day 1e-5 / lr-min 1e-6`, `warmup 3`, `eval-every 5`, `ema 0.999`, `dual-view-crop-weight 0.20`, `dual-mask-bidir-prob 0.05`, **`kd-logit 0.35`, `kd-dec-hidden 0.15`**, **`audio-rehearsal-prob 0`**, `midpause-aug-prob 0.20 (4,20)`, `twoturn-aug-prob 0.15 (1,4)`, `long-silence-neg-prob 0.05 (6,48)`, `conv-max-wer-regression 0.008`, `conv-recall-floor 0.50`, `conv-recall-tolerance 0.05`.
   - Running old KD-based Conv-FT without audio rehearsal on `pc:782` (or `v3-Stat`) would almost certainly **erase our `-3 pp` `unseen_0` win and add `+0.4–0.6 pp` WER**!
5. **Code & Core ML Facts:**
   - `scripts/train_causal_fettuccine.py` ALREADY supports combining Conv-FT (`--midpause-aug-prob`, `--twoturn-aug-prob`, `--long-silence-neg-prob`, `conv_rank` gating) with `--audio-rehearsal-cache` / `--audio-rehearsal-prob` AND `--day-anchor-l2` / `--day-balanced-sampling`!
   - `src/bit_experiments/coreml_ane_v2d.py` ALREADY supports `frame_ln_stationary` (`cw.FRAME_CAUSAL_MODES`, `self.multiscale`, explicit packed state `unet_state_shape`) and folds `attn_ffn_cross_all` LoRA cleanly to `0` LoRA modules!
   - Note on `mode_embedding`: `v3-Stationary S1 BEST.pt` contains `mode_embedding.weight`; `cw.restore()` requires `--dual-mask-bidir-prob > 0` (e.g. `0.01`) so `mode_embedding` is instantiated.
   - Note on `torch.compile`: NEVER pass `--compile` with `frame_ln_stationary` + `audio_rehearsal` (causes Dynamo guard thrashing); eager FlashAttention SDPA is fast (`~221 s/ep` on `vast3` RTX 5090, `~360 s/ep` on `pc` RTX 4070).
   - Note on **compute budget**: Both `pc` (RTX 4070, 12 GB, `0 CU`) and `vast3` (RTX 5090, 32 GB, `0 CU`, respecting `scg` queue etiquette) are free (`0 CU`). A 24–40 epoch Conv-FT run takes only **~1.5–2.5 hours** on `vast3` (or ~2.5–4 hours on `pc`).

---

## 3. Exact Questions to Scope Out Quantitatively

Please inspect the actual repo code (`scripts/train_causal_fettuccine.py`, `src/bit_experiments/causal_fettuccine_whisper.py`, `src/bit_experiments/conversational_streaming.py`, `src/bit_experiments/coreml_ane_v2d.py`, `scripts/eval_conversational_streaming.py`, `scripts/eval_listening_controls.py`, `scripts/bench_coreml_v2d.py`) and give concrete, mathematically/empirically grounded recommendations on:

### Q1. Exact **Clean-Audio-Rehearsed, Zero-KD Conv-FT** Hyperparameter Recipe
Assuming we initialize from the best strictly-causal `S2` checkpoint (`pc:782` `v3-Stat S2 Clean`, or `pc:772` `cooldown_v3` if `pc:782` doesn't beat it):
1. **Exact training schedule & LRs:** `max-epochs`, `warmup-epochs`, `eval-every`, `ema-decay`, `lr-max`, `lr-lora`, `lr-day`, `lr-min`, `weight-decay`, `label-smoothing`, `day-anchor-l2`, `day-balanced-sampling`, `day-identity-dropout`. Should Conv-FT be **fast & surgical (e.g., 20–36 epochs, lower LR)** or longer (50–60 ep)? Why?
2. **Exact conversational mixture (`CONV_SETTINGS`):** What are the optimal `midpause-aug-prob`, `midpause-quanta-range`, `twoturn-aug-prob`, `twoturn-gap-quanta`, `long-silence-neg-prob`, `long-silence-quanta-range`, `dual-view-crop-weight`, `silence-ctc-weight`, and `train-preonset-cap-bins` so that:
   - Pure silence (`n=16`) & inter-turn gaps (`pause_sweep 0.5–60s`) hit **near-`0.00` false words/min** (vs `46` false turns pre-Conv-FT),
   - `uncued_single` (`n=713`) minimizes `missed_turns` and closes the gap to cued `5.4–5.6%` WER,
   - `midpause` (`1.5s, 3.0s, 5.0s`) achieves high post-pause recovery without fragmenting into extra turns,
   - **AND** cued `320 ms` WER regresses by **`<= 0.10–0.15 pp`** (or improves!)?
3. **Exact Clean-Audio Rehearsal dose during Conv-FT:**
   - What exact `--audio-rehearsal-prob`, `--audio-rehearsal-weight`, `--audio-rehearsal-ctc-weight`, `--audio-rehearsal-batch-size`, and augmentation flags (pure clean vs tiny silence-pad?) keep `unseen_0 <= 33%` WITHOUT teaching Whisper to emit text on pure neural silence?
   - **CRITICAL CODE AUDIT:** Check `scripts/train_causal_fettuccine.py` for any subtle bug or interaction when **both** `conv` (`midpause` / `twoturn` / `long_silence`) **and** `audio_rehearsal` are active simultaneously! Specifically check:
     - Does `audio_rehearsal` affect `ctc_head`, `prefix_sink`, `nocaptions` / `WAIT` calibration, or `encoder_ln` / LoRA in a way that fights silence suppression (`long-silence-neg-prob` / `silence-ctc-weight`)?
     - Does `train_dual_view_batch` scale gradients properly when `rehearse=True` on a `conv` batch (especially `long_silence` batches with few lexical tokens)?
     - Does `conv_rank()` + `parent_val_wer` + `conv_max_wer_regression` work cleanly when `init_from_ckpt` is a non-Conv-FT `v3-Stat S2` checkpoint whose `parent_prefix` already has `hallucination = 0.000`? Look closely at `conv_score` and `conv_rank()`! Could a strict `conv_max_wer_regression` or `conv_score` tie-breaker accidentally reject good epochs or pick a noisy epoch?
4. **`--dual-mask-bidir-prob` & `--ctc-weight` / `--inter-ctc-weight` / `--aux-phoneme-ctc-weight`:**
   - With Molin prioritizing strictly-causal `L=0` WER, should we use `--dual-mask-bidir-prob 0.01`?
   - Notice `ctc_calibration` on pre-Conv-FT `Small v2g` had `threshold = 0.00103` (`fixed_threshold = 0.35` only had `53.4%` sensitivity!). Does `silence-ctc-weight` or `ctc-weight` during Conv-FT meaningfully sharpen CTC wake/endpointing (`quiet_tail_quanta = 8`)?
5. **1-Stage vs 2-Stage Question & `pc:772` Refresh Control:**
   - Should we run **Conv-FT + Clean-Audio on `pc:782`** (`v3-Stat S2 Clean`), OR also consider a **short 12–16 ep Conv-FT + Clean-Audio refresh on `pc:772`** as a fast fallback / architecture A/B? What decision rule should pick the winner once `pc:782` finishes (~12:18 PM PT)?

### Q2. Lightweight / Mobile ANE (`W8`) Verification & Risk Audit for `frame_ln_stationary`
Inspect `src/bit_experiments/coreml_ane_v2d.py` (`Frontend` `self.multiscale` path vs stride-16 `frame_ln`) and `src/bit_experiments/causal_fettuccine_whisper.py`:
1. Will `v3-Stationary` (`frame_ln_stationary` + `attn_ffn_cross_all r=24/16`) fold cleanly with `0` LoRA modules and achieve **`< 450 MB` peak RAM** and **`<< 320 ms` chunk latency** on Apple Neural Engine (`CPU_AND_NE`)?
2. Are there ANY ANE latency/memory traps in `self.multiscale` (`run_padded`, dilated causal convs, `unet_state_shape`, `h.squeeze(2)` 3D vs 4D BC1S layout on ANE!) compared to `v2g`'s verified `20.7 ms` p50 / `58.5 ms` p99 / `444.7 MB` RAM?
3. If `frame_ln_stationary`'s `run_padded` uses 3D tensors (`[1, C, T]`) instead of 4D ANE `BC1S` (`[1, C, 1, T]`), could Core ML fall back to CPU for the frontend or blow up chunk latency? Should we run a **5-minute pre-flight Core ML export + M5 Pro ANE benchmark on `v3-Stat S1` / `S2` RIGHT NOW (via `gq --on mac --gpu`) BEFORE running Conv-FT on `v3-Stat`**?

### Q3. Exact Headline Evaluation Matrix & Acceptance Gates (`--val-only`)
Define the minimal, publication-grade evaluation suite that proves all 4 pillars (**Real-Time + Strictly Causal + Conversational + Lightweight**) without wasted GPU hours:
1. **Cued Streaming (`L = 0 ms`):** Exact beams (`1, 3, 5, 8`), chunk sizes (`320 ms` primary + `640/1280 ms` Pareto), latency (`median_word_lag_ms`), flicker/revisions, `unseen_0`, `rare_1_4`, `days 39–44`, `day_41`.
2. **Conversational Autonomy:** `eval_conversational_streaming.py` exact flags (`quiet_tail_quanta`, `preroll`, `wake_mode`, `beam`), suites (`pure_silence`, `uncued_single`, `midpause 0/1.5/3/5s`, `chains`, `pause_sweep 0.5–60s`), and exact acceptance targets (e.g., pure-silence false words/min, uncued WER, missed turns, midpause recovery).
3. **Listening / Playback Rejection & Adaptive Raw Scaling:** `2024.04.07` standalone listening + 4 paired splice arms (`A–D`) + recorded-order turn-gated adaptive scaler vs all-frame EMA control.
4. **On-Device Lightweight (`W8` ANE):** Package bytes, folded `0`-byte LoRA parity, peak physical memory (`< 450 MB`), `p50/p95/p99` chunk latency (`0` overruns vs `320 ms` real-time budget), plus physical iPhone benchmark plan.
5. **Exact T12 All-24 Generalization Plan:** Once T15 headline passes all acceptance gates, what exact minimal flags change for T12 (`256 ch`, `2×128` arrays, `24 days`, `440 val trials`)?

---

## 4. Required Output Format
Write a concise, decision-ready technical memo with:
1. **Exact CLI command / hyperparameter table** for our headline Clean-Audio-Rehearsed Zero-KD Conv-FT run (every flag specified with crisp rationale).
2. **Code-level audit findings** (any bugs, `conv_rank` pitfalls, `audio_rehearsal` × `conv` gradient/silence conflicts, or `coreml_ane_v2d.py` `frame_ln_stationary` ANE pitfalls, with exact `file:line` references).
3. **Architecture & Decision Gate** (`pc:782` `v3-Stat` vs `pc:772` `frame_ln` — exact WER + ANE latency criteria).
4. **Minimal Headline Evaluation Matrix & Acceptance Targets** (`--val-only`).
