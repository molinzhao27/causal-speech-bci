# Technical Brief: Pushing SOTA Strictly-Causal (`L = 0 ms`) Neural-to-Text Speech Decoding (`SIRLOIN` / T15 All-45)

*Prepared 2026-12-09 for parallel expert consultation (GPT-6 Pro, Gemini 4 Carbon `high`, Claude Fable 5.2 `xhigh`).*

---

## 1. Objective & Hard Constraints

We are building **SIRLOIN** (Paper 1): an **always-on, zero-lookahead (`L = 0 ms`), zero-external-LM** neural-to-text speech BCI decoder (`Whisper`-based, inspired by FETTUCCINE, NeurIPS 2026 Spotlight) targeting **real-time on-device smartphone deployment** (`iPhone 18 Pro Max` Apple Neural Engine, `W8` quantization, `< 320 ms` chunk budget; currently running `20.7 ms` p50 per `320 ms` chunk on Mac ANE / `256 MB` combined Core ML packages).

**Current disappointment on T15 All-45 (`n = 713` `BIT-val` trials, `4,675` words, 41 validation days across 45 recording sessions; `8,072` training trials; `BIT-test` strictly locked):**
- Our **offline whole-utterance bidirectional `Whisper-Small.en` Teacher** (`t15_all45_small_frontier_s42`, 800 ep, zero external LM): **`4.56%` WER / `2.82%` CER** (beats published FETTUCCINE Small `4.39%` only slightly behind on val half, and beats FETTUCCINE Base `6.61%` massively).
- Our **strictly causal (`L = 0 ms`) `SIRLOIN Base v2g Conv-FT` (`74M`)**: **`7.32%` WER / `4.33%` CER** (`7.81%` pre-Conv-FT → `-0.49 pp` negative Conv-FT tax!).
- Our **strictly causal (`L = 0 ms`) `SIRLOIN Small v2g Conv-FT` (`244M`)**: **`6.10%` WER / `3.67%` CER** (`6.40%` pre-Conv-FT → `-0.30 pp` negative Conv-FT tax; `1280/640 ms`: `6.07%` / `3.66%` CER; `unconstrained`: `6.01%`).
- **We want to push `T15 All-45` Causal Speech-to-Text MUCH closer to the `4.56%` offline ceiling (ideally `< 5.0–5.3%` WER at strictly `L = 0 ms`, or understand the exact physical/architectural Pareto frontier if tiny lookahead or a different causal architecture breaks through `5.0%`!).**

**Hard project constraints:**
- **Strictly `--val-only`** (`BIT-test` is locked until final frozen evaluation).
- **Zero external LM** (self-contained end-to-end neural-to-text Whisper decoder; no 5-gram + LLM rescoring cascade).
- **Deployable on mobile ANE (`W8`)** within `< 320 ms` chunk budget and `< ~450 MB` RAM (so Whisper-Small `244M` or Whisper-Base `74M` or a modest adapter/backbone upgrade that fits in `< ~400 MB` `W8` is fair game; Whisper-Large `1.5B` will not fit on ANE).
- **Always-on conversational capable** (silence suppression + pause recovery + `Conv-FT` compatibility).
- **Compute available:** `1,226 CU` on Colab (`G4` / `A100`), plus `0-CU` local RTX 5090 (`vast3`, 32 GB) and RTX 4070 (`pc`, 12 GB).

---

## 2. Exact Current Architecture (`SIRLOIN v2g`)

Input: `512`-channel intracortical neural features (`256` Utah-array electrodes × threshold crossings TX + spike-band power SBP) at `50 Hz` (`20 ms/bin`).

1. **Per-Day Input Alignment (`DayInputAlignment`, `shift_scale_ortho`):**
   - Block-diagonal `4 × 128` orthogonal matrix $Q_d \in O(128)^4$ (Cayley/matrix-exp parameterized per physical 64-electrode Utah array) + per-channel affine scale/shift (`day_identity_dropout = 0.10`, `rezero_masks_after_day_input = True`).
   - Initialized from the 800-ep offline Teacher (`--init-from-teacher day_ctc`), frozen for first 25 epochs (`--freeze-day-stage1`), then trained with `--lr-day 2e-5`.

2. **Strictly Causal Neural Adapter (`CausalNeuralAdapter`, `unet_causal_mode="frame_ln"`):**
   - 4-level causal U-Net (`widths = [768, 384, 192, 96]`, bottleneck `192`, quantum = `16` bins = `320 ms`, `~13.3M` params for Small).
   - **CRITICAL DETAIL #1 (Normalization):** Offline FETTUCCINE Teacher uses `ChannelGroupNorm` (normalizes across BOTH channels AND the entire utterance time axis — non-causal!). To guarantee exact `0.00000000` fp64 `L = 0 ms` causality, `CausalNeuralAdapter` replaces `ChannelGroupNorm` with **`FrameLayerNorm`** (per-frame `LayerNorm` over channels only, **zero temporal context**!).
   - **CRITICAL DETAIL #2 (Downsampling):** Offline Teacher uses `F.max_pool1d(h, 2)`. To prevent odd frame `2k+1` from leaking into even frame `2k` upon nearest-neighbor upsampling, `CausalNeuralAdapter` (`frame_ln`) replaces `max_pool1d(2)` with **hard even-index decimation `h[:, :, ::2]` across all 4 levels (`::2, ::4, ::8, ::16`)** and `Upsample(scale_factor=2, mode="nearest") + Conv1d(k=1)`!
   - **CRITICAL DETAIL #3 (Conv kernel & receptive field):** Each level has 2 `CausalConv1d(k=3)` layers (left-padded by 2), GELU, Dropout `0.1` (`0.25` in bottleneck), final `Conv1d(k=1)` projecting to `d_model = 768` (`50 Hz`, same frame rate as input — note Whisper's native audio stem `conv1+conv2` is bypassed; adapter feeds directly into Whisper encoder positional embeddings + blocks, up to `max_source_positions = 2560`, i.e., `51.2 s` vs Whisper's default `1500`!).
   - **Wait:** Notice the `CausalNeuralAdapter` operates at `50 Hz` (`20 ms/bin`) without stride-2 reduction into Whisper, matching FETTUCCINE (`1500` bins = `30 s` at `50 Hz`).

3. **Causal Whisper-Small.en Encoder (`12` layers, `d_model = 768`, `12` heads):**
   - Prepending `4` learned **prefix sink bins** (`prefix_sink_bins = 4`) before neural frames so causal self-attention has an attention sink.
   - Strictly **lower-triangular causal self-attention mask** (`lookahead_bins = 0`, `L = 0 ms`), with `dual_mask_bidir_prob = 0.05` (5% bidirectional batches for optional Pass-2).
   - **LoRA + LayerNorms:** Frozen pretrained Whisper weights + `LoRA` (`r = 16`, `lora_dropout = 0.25`, `lora_targets = "attn_cross_kv"`, i.e., encoder self-attn `q,k,v,o` + decoder cross-attn `encoder_attn.{k,v}_proj`; folds into linear weights with `0` extra Core ML bytes/ops) + unfrozen encoder LayerNorms (`unfreeze_encoder_ln = True`) + `encoder_dropout = 0.10`, `encoder_layerdrop = 0.08`.
   - **Auxiliary CTC heads:** Token CTC (`0.25`) + 41-phoneme CTC (`0.10`) on final encoder layer + intermediate CTC (`0.15`) on layer `6`.

4. **Training Objective (`Small v2g`, 400 ep, `bs = 16`, AdamW `wd = 0.10`, cosine `lr_max = 3.6e-4`, `lr_lora = 1.8e-4`, `ema = 0.9996`):**
   - **Augmentations:** FETTUCCINE Table 11 channel gain/white noise/time & channel masks + word-level augmentations (`word_warp_prob = 0.9`, `word_gain_sd = 0.6`, `word_crop_prob = 0.4`, `word_splice_prob = 0.30`).
   - **Dual-view streaming objective:** Full utterance CE + prefix-crop CE (`dual_view_crop_weight = 0.15`, `crop_frac ≈ 1.0`, `silent_crop_frac ≈ 0.37` with `<|nocaptions|>` WAIT token, `word_end_margin_ms = 200`, `final_flush_pad_ms = 480`).
   - **Teacher Distillation (from `4.56%` offline Small Teacher):**
     - On `Small v2g`: `kd_hidden_weight = 0.08` (lag = 0 bins, encoder hidden MSE), `kd_dec_hidden_weight = 0.25` (decoder hidden MSE), `kd_logit_weight = 0.55` (`full_vocab` KL, `T = 2.0`, `<EOS>`-inclusive, trimmed flush).
     - On `Base v2g` (cross-size from Small Teacher): **`kd_hidden_weight = 0.0`, `kd_dec_hidden_weight = 0.0`**, ONLY `kd_logit_weight = 0.55` (`full_vocab` KL).
   - **Stage 2 (`Conv-FT`, 60 ep):** Low-LR fine-tuning (`lr_max = 8e-5`, `lr_lora = 4e-5`, `lr_day = 1e-5`) adding mid-pause (`20%`), 2-turn (`15%`), and long-silence (`5%`) mixtures, with `kd_hidden_weight = 0.0`, `kd_dec_hidden_weight = 0.15`, `kd_logit_weight = 0.35`.

5. **Streaming Decode (`320 ms` chunks, `beam = 3`, `Conf-LA3` with hysteresis `0.15`, `beam_len_pen = 0.2`):**
   - `offline_causal` (`beam=1`): `6.35%`; `320 ms` `beam=1`: `6.40%`; `320 ms` `beam=3` `unconstrained`: `6.07%` (`1280 ms` `unc`: `6.01%`); `320 ms` `beam=3` `Conf-LA3`: **`6.10%`**.

---

## 3. Hard Empirical Forensics & Ablations We Just Measured

### A. Complete Results Table (`T15 All-45`, `n = 713`, `4,675` words, zero external LM)
| Model | Lookahead | Params | `beam=1` (`320 ms`) | `beam=3` (`320 ms`) | `beam=3` (`1280 ms`) | CER (`320 ms b3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Offline `Small` Teacher (800 ep) | Full (bidir) | 244M | `4.56%` (offline) | — | — | `2.82%` |
| `Base v2g` — **No-KD Ablation** | `L = 0 ms` | 74M | `11.12%` | `10.16%` | `10.22%` | `6.44%` |
| `Base v2g` (logit-only KD, 400 ep) | `L = 0 ms` | 74M | `8.34%` | `7.81%` | `7.76%` | `4.62%` |
| `Base v2g Conv-FT` (+60 ep) | `L = 0 ms` | 74M | `8.17%` | **`7.32%`** | `7.36%` | `4.33%` |
| `Small v2g` (hidden+dec+logit KD, 400 ep) | `L = 0 ms` | 244M | `6.52%` | `6.40%` | `6.37%` | `3.90%` |
| `Small v2g Conv-FT` (+60 ep) | `L = 0 ms` | 244M | `6.40%` | **`6.10%`** | `6.07%` | `3.67%` |

*(Also notable: on `T12 All-24`, `Small v2g` hit `14.79%` greedy by Ep 189 vs `10.94%` offline T12 Small Teacher, already beating offline FETTUCCINE Base `15.56%` & Small `15.00%`.)*

### B. Trial-by-Trial Forensics: Where the `+1.54 pp` (`+72` word edits) Gap Lives
1. **Day-bucket breakdown (`Small v2g Conv-FT` vs `4.56%` Offline Teacher, `713 / 713` matched):**
   - `days 0–33` (`n=535`, `3,486` w): Teacher `4.45%` (`155`) → Student `5.42%` (`189`) | **Gap = `+0.98 pp` (`+34` edits)**
   - `days 34–38` (FETT-5, `n=94`, `623` w): Teacher `1.93%` (`12`) → Student `3.53%` (`22`) | **Gap = `+1.61 pp` (`+10` edits)**
   - **`days 39–44` (2025 tail, `n=84`, `566` w): Teacher `8.13%` (`46`) → Student `13.07%` (`74`) | Gap = `+4.95 pp` (`+28` edits — 39% of the entire causality gap from 12% of words!)**
   - Worst day (`day 41`, `n=11`, `66` w): Student **`31.82%`** (`21/66` edits) vs Teacher much cleaner (`REF: "i hope everything works out up there"` → Teacher `0` edits, Student `"a easy ways out here"`).
   - Trial-level win/tie/loss (`Student` vs `Teacher`): `59` wins, `550` ties, `104` losses.
2. **Error type & word-position breakdown:**
   - **`96.9%` (`283 / 292`) substitutions**, `1.4%` (`4`) deletions, `1.7%` (`5`) insertions — streaming commit/endpointing is NOT causing truncation (`offline_causal = 6.35%`, `beam=3 unc = 6.01%`, `beam=3 320 ms = 6.10%`).
   - Word position:
     - Teacher (`4.56%`): `first = 3.65% | mid = 4.52% | last = 5.61%`
     - `Small v2g Conv-FT` (`6.10%`): `first = 5.33% (+1.68 pp) | mid = 5.91% (+1.39 pp) | last = 7.71% (+2.10 pp)`
     - `Base v2g Conv-FT` (`7.32%`): `first = 5.89% | mid = 7.51% | last = 7.85%`
3. **Training-curve pathology on `Small v2g` (NOT seen on `Base v2g`!):**
   - `Small v2g` peaked at **Ep `239` (`6.46%` greedy, `CER 3.89%`)** while `lr = 1.31e-4` was still high, then **overfit for 160 epochs** (`loss: 1.461 → 1.307`, while `val WER` degraded to `6.63–7.06%`, `CER 4.08–4.37%`)!
   - Even weirder: `Small v2g` got ONLY `-0.06 pp` from `beam=3` (`6.46% → 6.40%`), whereas `Base v2g` (trained with `kd_hidden=0, kd_dec_hidden=0`, logit-only KD) NEVER overfit, got `-0.60 pp` from `beam=3`, and dropped another `-0.49 pp` in `Conv-FT` (`7.81% → 7.32%`). When `Small Conv-FT` turned OFF `kd_hidden` (`0.08 → 0.0`), `beam=3` immediately jumped from `-0.06 pp` to `-0.34 pp` (`6.35% → 6.01%`)!
4. **Rare-word concentration (from our sister project `SpeechCortexGen`):**
   - On `T15 All-45` `BIT-val`, frozen `Base` Teacher (`6.52%`) gets **`26.80%` on `rare_lt5`** (`35.05%` on unseen words, `19.61%` on `1–4`-count words) vs **`1.46%` on `common_ge100`** (`58.7%` of ALL errors sit in `<5`-count words!).

---

## 4. WIP Generative Intracortical Synthesizer (`/Users/molin/Documents/SpeechCortexGen`, referred to as `GenerativeIC`)

Molin is also building a conditional generative intracortical speech-motor-cortex model (`SpeechCortexGen`) targeting FETTUCCINE Whisper models:
- Built a zero-leakage 60,000-sentence generic text corpus (`24,966` unique train-rare words, `0` 4-gram overlap with T15 train/val/test).
- Also converted `~2,778` extra T15 attempted-speech trials (`+34%` real T15 neural speech data!) from **Wairagkar 2025** (`R² TX = 0.89 / SBP = 0.94`, Arm A readout `9.4%` converted vs `6.6%` real).
- Current `LinearGenerator` (`alpha = 0.25`) + adapter-frozen decoder-LoRA (`r=8`) fine-tuning on offline FETTUCCINE Base (`6.46%` zero-shot) already dropped greedy WER by **`-0.32 pp` (`6.46% → 6.14%`)** on `real_linear` vs `6.40%` `real_only`, while unfrozen adapter drifted after Ep 1 because raw-spike linear samples still have a domain gap (`52.6%` frozen readout vs `6.46%` real). Next stage there is testing whether latent-space (`z_adapter`) synthesis / flow matching closes that gap.

---

## 5. Questions for Your Deep Analysis

We believe we can **substantially break through `6.10%`** and approach SOTA (`~4.8–5.3%` or better) for strictly causal (`L = 0 ms`, or sharply quantified minimal-latency) neural-to-text speech decoding on T15 All-45. Please give us your **sharpest, most concrete, prioritized engineering & scientific battle plan**:

1. **Root-Cause Ranking of the `+1.54 pp` (`4.56% → 6.10%`) Gap:**
   - How much of `4.56% → 6.10%` is **(a) `Small v2g` training/KD pathology** (`kd_hidden` / `kd_dec_hidden` forcing causal frames to regress onto future-peeking bidirectional hidden states, causing Ep-239 overfit + overconfident logits that kill `beam=3`), **(b) `CausalNeuralAdapter` architectural handicap** (`FrameLayerNorm` losing all temporal statistics + `h[:, :, ::2]` hard even-index decimation throwing away odd frames across 4 U-Net levels + 4-level U-Net vs causal Conformer/TCN/SSM/Mamba/ConvNeXt), **(c) Whisper encoder/decoder adaptation limits** (only LoRA `r=16` on `attn_cross_kv` vs full encoder/decoder adaptation, or causal self-attention inside Whisper encoder fighting Whisper's pretrained bidirectional encoder representations), **(d) `day_input` & sparse 2025 tail days (`days 39–44`, `+4.95 pp` cliff!)**, and **(e) irreducible `L = 0 ms` acoustic causality physics**?
2. **Highest-ROI Architectural & Modeling Breakthroughs (still `L = 0 ms` & ANE `W8`-deployable!):**
   - What **exact** changes to the causal frontend (`CausalNeuralAdapter` replacement or fix: e.g., **causal running/EMA temporal normalization** or **causal RMS/GroupNorm** instead of pure `FrameLayerNorm`, **causal strided conv / causal anti-aliased pooling** instead of `::2`, **causal ConvNeXt / Conformer / Gated-Conv / Depthwise-Separable Multi-Scale TCN**), **Whisper encoder adaptation** (e.g., **full-rank / higher-rank encoder adaptation or selective unfreezing**, **chunked vs frame-causal attention**, **learned causal bias / ALiBi / RoPE**, **multi-scale / delayed hidden KD** vs **logit-only + CTC-posterior KD**), and **decoding** (e.g., **encoder+phoneme hybrid CTC-attention rescoring**, **beam=5/8**, **temperature/length calibration**, **self-distillation / iterative causal-to-causal KD** or **lookahead-annealed curriculum `bidir → L=320ms → L=160ms → L=0ms`**!) will deliver the **biggest single-run WER drop**?
   - What about **solving the `days 39–44` (`+4.95 pp`) sparse-day cliff** specifically (e.g., frozen/anchored Teacher `day_input`, day-balanced sampling, per-day test-time causal EMA normalization, or stronger low-N day regularization)?
   - What about **data & generative augmentation**: how much gain can we get from **(i) Wairagkar 2025's `+2,778` real T15 attempted-speech trials** (if aligned/adapted cleanly for T15), **(ii) `SpeechCortexGen` synthetic rare-word trials** (especially in causal `z_adapter` latent space or decoder-only cross-attention adaptation so the frozen causal encoder doesn't drift!), and **(iii) stronger neural SpecAugment / Mixup / time-warping / Whisper-Medium-to-Small cross-size logit distillation**?
3. **Diagnostic-First Verification Plan (Fast, Cheap, Falsifiable):**
   - Before spending 10+ hours training blind, what **2–4 fast diagnostic experiments** (each `< 30–60 min` on `vast3` RTX 5090 or `pc`) will cleanly separate **which** bottleneck owns how many percentage points (e.g., zero-training decoder/beam/CTC tests, frozen-causal-encoder vs bidirectional-encoder swap, `day_input` swap from Teacher, short `Base` / `Small` causal-adapter ablations)?
4. **Target `SIRLOIN v3` Recipe:**
   - Give us your single highest-conviction **`SIRLOIN v3`** concrete recipe (exact architecture, normalization, KD schedule, adaptation scope, regularization, training schedule, and decoding) with **estimated WER impact per component** and **exact ANE `W8` compatibility check**.
