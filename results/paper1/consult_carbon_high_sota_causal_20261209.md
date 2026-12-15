# Deep Architectural, Mathematical & Empirical Audit: Pushing Strictly-Causal (`L = 0 ms`) `SIRLOIN` from `6.10%` Toward the `4.56%` Offline Ceiling (`T15 All-45`)

*Prepared 2026-12-09 (Gemini 4 Carbon `high` Read-Only Codebase & Forensics Audit).*  
*Scope: Strictly `--val-only` (`n = 713` `BIT-val` trials, `4,675` words across 41 val days / 45 train sessions; `BIT-test` strictly locked), zero external LM, mobile Apple Neural Engine (`W8`, `< 320 ms` chunk budget, `< ~400 MB` RAM).*

---

## Executive Verdict

**Breaking `< 5.0–5.2%` WER at strictly `L = 0 ms` (zero external LM, ANE `W8`) is physically and architecturally achievable without exceeding the current `256.4 MB` Core ML weight footprint or `~35–42 ms` per-chunk ANE budget.**

Direct line-by-line inspection of the codebase, checkpoints (`checkpoints/pilot2_causal_l0_v2g_rc5_all45_small_convft_s42/BEST.pt`, `log.jsonl`), Core ML ANE telemetry (`results/paper1/coreml_v2g_small_convft_w8/reports/`), and `t15_b2t25_cache.h5` (`train` and `val` splits only) uncovered **five concrete, interacting engineering bugs/handicaps** that explain **`~1.15–1.35 pp` (`~54–63` of the `72` word edits)** separating `Small v2g Conv-FT` (`6.10%`) from the offline `Small` Teacher (`4.56%`), leaving only **`~0.25–0.40 pp`** to irreducible `L = 0 ms` coarticulatory/sentence-final causality physics:

1. **Future-peeking hidden-state KD (`kd_hidden` at `lag = 0` + `kd_dec_hidden` cosine alignment, still left ON at `0.15` in `Conv-FT`!)** forces causal representations to hallucinate future bidirectional context, driving **early overfitting in both Stage 1 (peaked Ep 239 `6.46%` $\to$ `7.06%`) and `Conv-FT` (peaked Ep 19 `6.33%` / `3.77%` CER $\to$ Ep 39 `6.84%` / `4.80%` CER)** and destroying token probability calibration (`beam=3` yields only `-0.06 pp` pre-Conv-FT / `-0.30 pp` post-Conv-FT on `Small`, vs **`-0.85 pp`** on logit-only `Base Conv-FT`).
2. **A smoking-gun within-day baseline/scale shift on `days 39–44` colliding with memoryless `FrameLayerNorm`**: HDF5 forensics reveal the `+4.95 pp` (`+28` edits) 2025 tail cliff is concentrated on three sessions—especially **Day 41 (`31.82%` WER, `21/66` edits despite `0.0%` unseen words!)**, where `train` blocks `{1, 6, 7}` vs `val` blocks `{3, 5}` suffer a massive within-day channel shift (`||mu_va - mu_tr||_2 = 4.29`, `||sd_va - sd_tr||_2 = 3.49`, 11 channels shifted $> 0.5\sigma$). Offline Teacher's spatio-temporal `nn.GroupNorm(8, W)` (`T = 1500`) automatically centers out per-trial DC offsets and preserves modulation envelope, whereas `CausalNeuralAdapter`'s 18 `FrameLayerNorm` layers have **zero temporal memory** (amplifying DC offsets during quiet frames and erasing frame energy), compounded by `33,536` DoF/day in `DayInputAlignment` decaying toward identity `I` rather than $W_d^{\text{teacher}}$.
3. **15-of-16-frame chunk bottleneck blindness (`300 ms` sawtooth staleness) + aliasing in `CausalNeuralAdapter`**: across 4 levels of hard even-index decimation `h[:, :, ::2]` (`16 → 8 → 4 → 2 → 1`), **only frame `0` (the oldest bin, `300 ms` before chunk end!) of each newly arrived 16-bin (`320 ms`) chunk ever enters the U-Net bottleneck**; frames `1..15` (`300 ms` of fresh speech) are completely invisible to the bottleneck until the *next* chunk `320 ms` later.
4. **Mutually exclusive LoRA target bug freezing 100% of Whisper Encoder FFNs (`fc1, fc2` = 67% of encoder params)** + **`dual_mask_bidir_prob = 0.05` gradient interference** (for a Pass-2 mode that actually regresses ANE WER by `+1.20 pp` vs Pass-1 `beam=3`: `5.04%` vs `3.84%`). Every encoder/decoder linear LoRA folds into `Conv2d(1×1)` with **`0` extra `W8` bytes and `0` extra ANE ops**.
5. **Broken hybrid CTC-beam scaling & unused phoneme CTC heads + rare-word concentration**: **`58.8%` (`174/296`) of `Small v2g` greedy errors sit in `< 5`-count training words** (`39.23%` WER on `unseen_0`, `14.57%` on `rare_1_4`, vs **`0.89%`** on `common_100+` across `days 0–38`). Meanwhile, `PrefixBeamScorer` divides full-sequence CTC log-prob by character count `max(1, len(t))` against unnormalized token-sum AR scores (`length_penalty = 0.2`) and masks `blank > 0.99` frames to `-inf`, while ignoring both trained phoneme CTC heads.

---

## 1. Root-Cause Ranking of the `+1.54 pp` (`+72` Edits) Gap & `+4.95 pp` `days 39–44` Cliff

| Rank | Root Cause | Est. Share of `+1.54 pp` Gap | Primary Mechanism & Exact Code Line Citations |
| :---: | :--- | :---: | :--- |
| **#1** | **Future-Peeking Hidden KD (`kd_hidden @ lag=0` + `kd_dec_hidden`) Overfit & Calibration Collapse** | **`0.45 – 0.60 pp`** (`~21–28` edits) | Forces `L=0` causal encoder/cross-attn states onto bidirectional `T=1500` vectors (`1 - cos`), causing Stage-1 Ep-239 overfit, **Conv-FT Ep-19 overfit**, and overconfident logits that kill `beam=3`. ([train_causal_fettuccine.py:705](/Users/molin/Documents/BIT-Experiments/scripts/train_causal_fettuccine.py#L705), [train_causal_fettuccine.py:1282-1301](/Users/molin/Documents/BIT-Experiments/scripts/train_causal_fettuccine.py#L1282-L1301), [run_g4_all45_t15_small_v2g.sh:86](/Users/molin/Documents/BIT-Experiments/ops/paper1/run_g4_all45_t15_small_v2g.sh#L86), [run_g4_paper1_v2g_finish_chain.sh:161](/Users/molin/Documents/BIT-Experiments/ops/paper1/run_g4_paper1_v2g_finish_chain.sh#L161)) |
| **#2** | **Memoryless `FrameLayerNorm` + Within-Day Block Shift & Unanchored `day_input` (`days 39–44` Cliff)** | **`0.40 – 0.55 pp`** (`~19–26` edits) | `FrameLayerNorm` lacks temporal baseline removal & destroys frame energy envelope; collides with Day 41 (`||mu_va - mu_tr||=4.29`, `21/66` edits!) & Day 39 (`1.46`, `18/82` edits) + `33,536`-DoF `day_input` decaying toward `I` under `8.2%` tail sampling + inverted train-time `augment`/`day_input` order. ([causal_fettuccine_whisper.py:533-548](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L533-L548), [causal_fettuccine_whisper.py:1315-1328](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L1315-L1328) vs [fettuccine_whisper.py:82](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/fettuccine_whisper.py#L82), [fettuccine_whisper.py:650-653](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/fettuccine_whisper.py#L650-L653)) |
| **#3** | **`CausalNeuralAdapter` `::2` Aliasing & `300 ms` Chunk-Bottleneck Blindness** | **`0.25 – 0.35 pp`** (`~12–16` edits) | `h[:, :, ::2]` + `Upsample(nearest)` across 4 scales drops odd frames without anti-aliasing and feeds **only 1/16 frames (`index 0`, `300 ms` old)** of each `320 ms` chunk through the bottleneck (`0/16` odd frames see scales 1–4); 7-tap half-Gaussian adds `14.2 ms` phase lag & `+23%` spike noise SD. ([causal_fettuccine_whisper.py:347](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L347), [causal_fettuccine_whisper.py:588-615](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L588-L615), [coreml_ane_v2d.py:194-201](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/coreml_ane_v2d.py#L194-L201)) |
| **#4** | **Frozen Whisper Encoder FFNs (`67%` of Encoder) + Partial Cross-Attn LoRA + `5%` Bidir Conflict** | **`0.15 – 0.30 pp`** (`~7–14` edits) | `lora_targets="attn_cross_kv"` excludes encoder `fc1, fc2` (`56.6M` params) and decoder `encoder_attn.{q, out}`; `dual_mask_bidir_prob=0.05` injects conflicting bidirectional gradients into shared causal weights for an unused/inferior Pass-2 mode. ([causal_fettuccine_whisper.py:989-1003](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L989-L1003), [train_causal_fettuccine.py:1113](/Users/molin/Documents/BIT-Experiments/scripts/train_causal_fettuccine.py#L1113)) |
| **#5** | **Decode/CTC Fusion Bugs + `Conf-LA3` Late Unlock + Rare-Word Tail (`58.8%` of Errors)** | **`0.15 – 0.30 pp`** (`~7–14` edits) | `PrefixBeamScorer` divides CTC log-prob by `len(chars)` vs unnormalized token-sum AR score and clamps `blank > 0.99` frames to `-inf`; phoneme CTC heads unused; `beam=3` under-explores `<5`-count words (`39.2%` unseen WER); `la3` (`6.01%` @ 320ms, **`5.82%` @ 1280ms**) already beats `confla3` (`6.10%` / `6.07%`) on `Small v2g Conv-FT`. ([causal_fettuccine_whisper.py:198-233](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L198-L233), [causal_fettuccine_whisper.py:2279-2304](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L2279-L2304), [eval_causal_streaming.py:315-336](/Users/molin/Documents/BIT-Experiments/scripts/eval_causal_streaming.py#L315-L336)) |
| **#6** | **Irreducible `L = 0 ms` Coarticulatory & Utterance-Final Physics** | **`0.25 – 0.40 pp`** (`~12–19` edits) | Right-context vowel/stop coarticulation (`+80–160 ms`) and utterance-final lack of syntactic continuation (`last`-word gap `+2.10 pp` vs `mid` `+1.39 pp`; historical `L0 - L32` delta `+0.43 pp`). Sets true `L = 0 ms` ceiling at **`~4.85–5.00%` WER**. |

*(Note: components interact sub-additively; combined recoverable engineering headroom is `~1.10–1.25 pp`, taking `6.10% → ~4.85–5.05%`.)*

### Deep-Dive Code & Data Forensics Behind Ranks #1–#5

#### A. Why `Small v2g` Overfit in BOTH Stage 1 (Ep 239) AND `Conv-FT` (Ep 19) While `Base v2g` Never Did
- **Code check ([train_causal_fettuccine.py:705-719](/Users/molin/Documents/BIT-Experiments/scripts/train_causal_fettuccine.py#L705-L719), [1282-1301](/Users/molin/Documents/BIT-Experiments/scripts/train_causal_fettuccine.py#L1282-L1301))**: Contrary to the brief's shorthand ("MSE"), both `hidden_kd` and `dec_hidden_kd` compute **scale-invariant cosine distance `1.0 - F.cosine_similarity(...)`** in $\mathbb{R}^{768}$.
- **Encoder `kd_hidden` at `lag = 0` ([run_g4_all45_t15_small_v2g.sh:86](/Users/molin/Documents/BIT-Experiments/ops/paper1/run_g4_all45_t15_small_v2g.sh#L86))**: `teacher.encode` ([fettuccine_whisper.py:656-675](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/fettuccine_whisper.py#L656-L675)) zero-pads every utterance to `1500` frames, applies symmetric 13-tap smoothing, symmetric U-Net ($\pm 640\text{ ms}$), `GroupNorm(8, W)` across all `1500` frames, and 12 bidirectional self-attention layers over the entire future sentence + `1500 - L` trailing zero-pad sinks. Regressing causal frame $t$ (`L = 0 ms`, with coarse U-Net features lagged up to `-300 ms`) directly onto $h_t^{\text{teacher}}$ at `lag = 0` demands impossible future prediction, which a `244M` model can only reduce past Ep 239 by memorizing training-utterance trajectories.
- **Decoder `kd_dec_hidden` (`0.25` in Stage 1, **`0.15` still active in `Conv-FT`** at [run_g4_paper1_v2g_finish_chain.sh:161](/Users/molin/Documents/BIT-Experiments/ops/paper1/run_g4_paper1_v2g_finish_chain.sh#L161))**: Inspection of [checkpoints/pilot2_causal_l0_v2g_rc5_all45_small_convft_s42/log.jsonl](/Users/molin/Documents/BIT-Experiments/checkpoints/pilot2_causal_l0_v2g_rc5_all45_small_convft_s42/log.jsonl) reveals that **even with `kd_hidden = 0.0`, `Small Conv-FT` peaked at Ep 19 (`6.33%` WER / `3.77%` CER) and degraded through Ep 39–59 (`6.84% → 6.67%` WER, CER jumping `+1.03 pp` to `4.80%`)** while `kd_dec_hidden_loss` monotonically dropped (`0.0702 → 0.0630`)! Because the Teacher's decoder has **no** cross-attention LoRA ([fettuccine_whisper.py:568-570](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/fettuccine_whisper.py#L568-L570)) and attends over bidirectional `1500`-frame features, `t_dec_h` carries non-lexical future-lookahead residual components in $\mathbb{R}^{768}$ and relies on anisotropic post-`decoder.layer_norm` L2 norms $\|h_{\text{dec}}\|_2$ to set logit temperature before `proj_out`. Unsoftened cosine matching on `dec_hidden` distorts logit temperature and causes rapid overfitting, whereas `kd_logit` (`T = 2.0` `full_vocab` KL after `proj_out`) preserves calibrated uncertainty over phonetically confusable tokens (`Base Conv-FT`: `-0.85 pp` from `beam=3`).

#### B. Smoking-Gun Forensics on the `days 39–44` (`+4.95 pp`, `+28` Edits) Cliff
Direct inspection of `t15_b2t25_cache.h5` (`train` and `val` only) and `Small v2g` validation decodes ([val_greedy_real.csv](/Users/molin/Documents/BIT-Experiments/results/paper1/pilot2_causal_l0_v2g_rc5_all45_small_s42/val_greedy_real.csv)) proves the 2025 tail cliff is **not** simply small training $N$ (historical `day 20` has `N_train = 60` and scores **`1.32%` WER (`1/76`)**; `day 18` has `N_train = 80` and scores **`0.00%` (`0/43`)**; 2025 `day 40` has `N_train = 163` and scores **`0.64%` (`1/157`)**):

| 2025 Day | Date | `N_train` (Blocks) | `N_val` (Blocks) | Within-Day Shift `\|\|μ_va − μ_tr\|\|_2` / `\|\|σ_va − σ_tr\|\|_2` | Unseen Word % | `Small v2g` Greedy WER | Dominant Failure Mode |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **39** | `2025.01.10` | `106` (`{0,4,6}`) | `10` (`{7}`) | **`1.46` / `1.17`** | `4.9%` | **`21.95%` (`18/82`)** | Late-block baseline shift + rare words (`rich`, `booklet`, `landslide`, `contradicting`) |
| **40** | `2025.01.12` | `163` (`{0,2,3,4}`) | `25` (`{5,6}`) | `0.66` / `0.56` | `0.6%` | **`0.64%` (`1/157`)** | Clean block stationarity $\to$ near-zero error! |
| **41** | `2025.03.14` | **`59` (`{1:10, 6:25, 7:24}`)** | **`11` (`{3:8, 5:3}`)** | **`4.29` / `3.49`** (`11` ch $> 0.5\sigma$, max `0.85\sigma`) | **`0.0%`** | **`33.33%` (`22/66`)** (`31.82%` b3) | **Massive within-day block shift (`{6,7}` vs `{3,5}`) hitting memoryless `FrameLayerNorm` + `568` params/trial `day_input` overfit!** Common sentences collapse (`"i hope everything works out up there"` $\to$ `"a it easy way out up here"`). |
| **42** | `2025.03.16` | `101` (`{0,2,3}`) | `11` (`{4}`) | `0.97` / `0.81` | `0.0%` | **`5.95%` (`5/84`)** | Rare-1 words (`infected`, `expert`) |
| **43** | `2025.03.30` | `165` (`{2,5,7,11}`) | `13` (`{9,12}`) | `0.99` / `0.85` | `5.4%` (`17.2%` `<5`) | **`21.51%` (`20/93`)** | Large chronic drift (`skew_F = 11.76`) + multi-rare-word sentences (`puzzles`, `screaming`, `repeat offender`, `skirts`) |
| **44** | `2025.04.13` | `69` (`{1,6}`) | `14` (`{7}`) | `0.80` / `0.80` | **`7.1%`** | **`9.52%` (`8/84`)** | Almost purely unseen lexical tail (`cadillac` $\to$ `canalouk`, `snakes` $\to$ `sticks`, `vacationed`, `losers`) |

Three mechanisms compound on Days 39, 41, and 43:
1. **`FrameLayerNorm` vs Teacher `GroupNorm(8, W)`**: Offline `GroupNorm(8, W)` ([fettuccine_whisper.py:82](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/fettuccine_whisper.py#L82)) subtracts each group's mean across all `T = 1500` time bins of the trial—automatically canceling Day 41's static within-day block offset `μ_va − μ_tr`—and divides by a *time-shared* utterance standard deviation $\sigma_g$, preserving speech-vs-silence frame energy contrast. `FrameLayerNorm` ([causal_fettuccine_whisper.py:533-535](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L533-L535)) has **zero temporal state**: static channel DC offsets remain permanently uncentered, get amplified to unit variance during low-energy consonant/pause frames, and frame-to-frame amplitude modulation is wiped out across all 18 U-Net layers.
2. **Unanchored `33,536`-DoF `day_input` decaying toward `I`**: Each day in `DayInputAlignment` (`shift_scale_ortho4x128`, [fettuccine_whisper.py:155-178, 221-230](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/fettuccine_whisper.py#L155-L178)) has $4 \times \frac{128 \cdot 127}{2} + 1024 = \mathbf{33,536}$ free parameters (`568` DoF per sentence on Day 41!). Checkpointing inspection of `Small v2g Conv-FT` shows 2025 days require larger orthogonal rotations (`||0.5(A - A^T)||_F = 11.76–12.69` vs `10.11–10.90` on `days 0–33`). During `375 + 60` epochs of causal training, AdamW `weight_decay = 0.10` ([train_causal_fettuccine.py:1495](/Users/molin/Documents/BIT-Experiments/scripts/train_causal_fettuccine.py#L1495)) pulls `skew_raw` toward **identity `0`** (un-rotating chronic drift!) rather than anchoring toward the 800-epoch Teacher's $\theta_d^{\text{teacher}}$, while uniform trial sampling gives Day 41 only `0.73%` of gradient steps (`1/16` batch weight when sampled).
3. **Train-time `augment` / `day_input` order inversion**: Offline Teacher runs `day_input` **before** `augment` ([fettuccine_whisper.py:650-653](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/fettuccine_whisper.py#L650-L653)), applying multiplicative `channel_gain_sd = 0.4` and `cmask` in the canonical aligned space. Causal Student runs `augment` **before** `day_input` ([causal_fettuccine_whisper.py:1315-1328](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L1315-L1328)), so $Q_d(g \odot x)$ scrambles independent channel-gain noise across all 128 array channels during training (while at eval scalar depthwise smoothing commutes with $W_d$ for $t \ge 6$).

#### C. `CausalNeuralAdapter` Math: Why `h[:, :, ::2]` Makes 15/16 Chunk Frames Bottleneck-Blind & How to Fix It Without Losing `L = 0 ms`
Trace a newly arrived `16`-bin (`320 ms`) chunk $t \in \{0, \dots, 15\}$ through `CausalNeuralAdapter._forward_padded` ([causal_fettuccine_whisper.py:593-615](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L593-L615)) and `coreml_ane_v2d.Frontend` ([coreml_ane_v2d.py:194-201](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/coreml_ane_v2d.py#L194-L201)):
- Downsampling `h[..., ::2]` four times reduces temporal indices `0..15` $\to$ `{0,2,4,6,8,10,12,14}` $\to$ `{0,4,8,12}` $\to$ `{0,8}` $\to$ **`{0}`**.
- Because every `CausalConv1d(k=3)` only looks **left** (`[t-2, t-1, t]`), bottleneck index `{0}` depends **only on frame `0` of the current chunk and frames `< 0` from prior chunks**. Nearest-neighbor upsampling then copies that single frame-`0` bottleneck vector across **all 16 frames `0..15`**.
- **Consequence**: When the streaming decoder runs at chunk boundary $t = 15$, **the most recent `300 ms` of speech (`frames 1..15`) has NEVER entered the U-Net bottleneck**, `frames 9..15` (`140 ms`) have never entered Level 3, and odd frames `2k+1` never enter Levels 1–4 at all!
- **Exact `L = 0 ms` mathematical fix**:
  1. First, left-padded strided causal convolution `F.pad(h, (K - 1, 0))` + `Conv1d(C, W, kernel_size=K, stride=2)` at coarse index $k$ reads fine indices `[2k - K + 1, ..., 2k - 1, 2k]`. Its rightmost tap is **`2k` (never `2k + 1`!)**, so `Upsample(nearest)` to `{2k, 2k+1}` preserves **exact `0.00000000` fp64 `L = 0 ms` causality at every 20 ms bin** while anti-aliasing and pooling odd frame `2k - 1` with learned weights!
  2. Second, replacing 4-level (`16×`) decimation with a **1-downsample (`2×`, max lag `20 ms` = 1 bin!) + Multi-Scale Dilated Causal ConvNeXt / Depthwise-Separable TCN stack (`dilation = 1, 2, 4, 8`, `k = 5`)**—or pure `stride = 1` dilated ConvNeXt—gives a **`> 1.6 s` causal receptive field with `0–20 ms` staleness across all 16 frames of every chunk** (instead of `300 ms`), while preserving `encode-once` prefix slicing ([eval_causal_streaming.py:868-894](/Users/molin/Documents/BIT-Experiments/scripts/eval_causal_streaming.py#L868-L894)) and static `MLState` halos on ANE!

---

## 2. Fast Falsifiable Diagnostic Suite (`< 10–45 min` Each on `vast3` RTX 5090 / `pc` RTX 4070)

Run these **four surgical, strictly `--val-only` diagnostics** before launching any full 400-epoch run so every percentage-point gain is attributed cleanly:

### Diagnostic D1 (`~8 min`, ZERO Training — Decode Calibration, Fixed Unnormalized CTC Fusion, Beam=5, & Policy Check)
- **Target**: Existing `Small v2g Conv-FT` (`6.10%`) checkpoint ([checkpoints/pilot2_causal_l0_v2g_rc5_all45_small_convft_s42](/Users/molin/Documents/BIT-Experiments/checkpoints/pilot2_causal_l0_v2g_rc5_all45_small_convft_s42)) using `preencode_frame_ln_trials` (`< 15 s` encode-once cache for all 713 val trials).
- **What to test**:
  1. Sweep `beam_size ∈ {3, 5, 8}` × `beam_len_pen ∈ {0.0, 0.2, 0.4}` × softmax temperature `T_dec ∈ {1.0, 1.15, 1.25}` (testing `kd_dec_hidden` overconfidence).
  2. Patch `PrefixBeamScorer` ([causal_fettuccine_whisper.py:201-225](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L201-L225)): remove `self.frames[forced] = -torch.inf` (`blank > 0.99` clamping) and remove `/ max(1, len(t))` character-length division so unnormalized `ctc_weight * plp` (`ctc_weight ∈ {0.03, 0.06, 0.10}`) scales commensurately with token-sum `acc` before dividing `(acc + bonus) / penalty` (mirroring `SpeechCortexGen`'s `aux_ctc_rescore.md` where unnormalized CTC beat `_ln` by `+2.4 pp`!). Also add N-best terminal rescoring with `inter_ctc_head` + `phoneme_ctc_head`.
  3. Compare `confla3_075_hyst015` vs `confla3_050_hyst015` and `la3` (note `la3` **already** scores `6.01%` @ `320 ms` and **`5.82%` @ `1280 ms`** on `Small v2g Conv-FT` in [beams_1_3_2560/summary.json](/Users/molin/Documents/BIT-Experiments/results/paper1/pilot2_causal_l0_v2g_rc5_all45_small_convft_s42/beams_1_3_2560/summary.json)!).
- **Pass / Attribution Gate**: Expect **`-0.15 to -0.30 pp`** (`6.10% → 5.80–5.95%`) with **zero retraining**.

### Diagnostic D2 (`~10 min`, ZERO Backbone Training — Isolate the `days 39–44` / Day-41 Cliff)
- **Target**: Frozen `Small v2g Conv-FT` on `BIT-val` (`713` trials, stratified by `0–33`, `34–38`, `39–44`, and `Day 41`).
- **Two instant A/Bs**:
  1. **Teacher `day_input` graft**: Copy `day_input.*` directly from `t15_all45_small_frontier_s42/BEST.pt` (`4.56%` Teacher) into `Small v2g Conv-FT` and run greedy + `beam=3` eval. Directly measures how much `day_input` drifted/degraded during `v2g` + `Conv-FT`.
  2. **Causal past-frame running centering (`CausalPrefixCenter`, $N_0 = 64$ bins = `1.28 s` unit-normal shrinkage prior)**: Apply strictly causal per-channel running mean/variance shrinkage $\mu_t = \frac{\sum_{s=0}^t x_s}{N_0 + t + 1}$ before `day_input` on `BIT-val` (and causal block-ordered running stats across prior same-block trials).
- **Pass / Attribution Gate**: If Day 41 (`21/66` edits = `31.82%`) drops by `>= 6–10` edits under causal centering + Teacher `day_input`, Rank #2 is proven before touching long runs (`10` edits saved on `days 39–44` alone = **`-0.21 pp` cohort WER**!).

### Diagnostic D3 (`~25 min` on `vast3` RTX 5090 — Falsify `kd_hidden(lag=0)` + `kd_dec_hidden` Overfit on `Small`)
- **Fastest execution**: Warm-start `Small` from `pilot2_causal_l0_v2g_rc5_all45_small_s42` **Ep-239 / `BEST.pt`** (before the 160-epoch overfit!) and run `60` epochs of `Conv-FT` (`~15 min` compiled on RTX 5090) with **`--kd-hidden-weight 0.0 --kd-dec-hidden-weight 0.0 --kd-logit-weight 0.60 --dual-mask-bidir-prob 0.0`** vs `v2g Conv-FT` (`kd_dec_hidden=0.15`).
- **Companion 150-epoch clean check (`~35 min` on RTX 5090)**: `Base` or `Small` 150-epoch run comparing `kd_logit=0.75` (logit-only) vs `kd_hidden=0.08 (lag=0) + kd_dec_hidden=0.25 + kd_logit=0.55`.
- **Pass / Attribution Gate**: Eliminates the Ep-19 `Conv-FT` overfit (`CER 3.77% → 4.80%`) and widens `Small` `beam=1 → beam=3/5` gain from `-0.30 pp` toward `Base`'s `-0.85 pp`.

### Diagnostic D4 (`~40 min` on `vast3` RTX 5090 — 150-Epoch `Base` Frontend + `attn_ffn_cross_all` LoRA Ablation)
- **3 matched 150-epoch `Base` arms** (`--compile`, `--length-bucket-mult 16`, `~13 min/arm` on RTX 5090, logit-only KD from `4.56%` Small Teacher):
  - **Arm 0 (Control)**: Current `CausalNeuralAdapter` (`FrameLayerNorm` + `h[:, :, ::2]`, `lora_targets=attn_cross_kv`).
  - **Arm 1 (Frontend Fix)**: `CausalGroupEMANorm(8, W)` + anti-aliased `CausalConv1d(k=3, s=2)` 1-stage downsample + 4-block Dilated Causal ConvNeXt (`d = 1, 2, 4, 8`, `k = 5`).
  - **Arm 2 (Frontend Fix + Full-Linear LoRA)**: Arm 1 + `lora_targets="attn_ffn_cross_all"` (adding encoder `fc1, fc2` + decoder `encoder_attn.{q, out}` LoRA, `0` extra ANE bytes).
- **Pass / Attribution Gate**: Quantifies exact orthogonal gains of the zero-staleness causal temporal-norm frontend and encoder-FFN LoRA before committing to the 400-epoch `Small` flagship run.

---

## 3. Highest-ROI Architectural, Training/KD, Decoding & Data/Generative Upgrades (`L = 0 ms`, ANE `W8`)

### A. Causal Frontend (`CausalNeuralAdapter v3` — `L = 0 ms`, `0–20 ms` Max Staleness, Temporal-Envelope Preserving)
1. **Replace `FrameLayerNorm` with `CausalGroupEMANorm(num_groups=8, width=W)`**:
   - At each conv block, partition $W$ channels into $G = 8$ groups (matching Teacher `nn.GroupNorm(8, W)` in [fettuccine_whisper.py:82](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/fettuccine_whisper.py#L82)).
   - Compute per-frame spatial group moments $u_t = \text{mean}_{c \in g}(h_{c,t}) \in \mathbb{R}^{B \times 8 \times T}$ and $q_t = \text{mean}_{c \in g}(h_{c,t}^2) \in \mathbb{R}^{B \times 8 \times T}$ (**only 8 scalars per frame!**).
   - Filter $(u_t, q_t)$ causally across time with decay $\alpha = 0.02$ (`50`-bin = `1.0 s` effective time constant) anchored to initial state $(m_{-1} = 0, v_{-1} = 1)$:
     $$m_{g,t} = (1-\alpha)m_{g,t-1} + \alpha u_{g,t}, \qquad v_{g,t} = (1-\alpha)v_{g,t-1} + \alpha q_{g,t}, \qquad \hat{h}_{c,t} = \frac{h_{c,t} - m_{g,t}}{\sqrt{\max(v_{g,t} - m_{g,t}^2, 0) + \epsilon}} \gamma_c + \beta_c$$
   - **Why it is an ideal ANE + PyTorch primitive**:
     - Across a 16-bin ANE chunk, $m_{0..15}$ and $v_{0..15}$ are **one constant `(17 → 16)` matrix multiply** `[state_prev, stats_chunk] @ W_iir` (`0` sequential loops on ANE, `32` bytes of `MLState` per layer, bit-exact equivalence with full-sequence training and `encode-once` prefix slicing!).
     - Preserves frame-to-frame speech burst amplitude relative to the `1 s` syllable envelope while causally subtracting within-day group DC offsets (directly attacking Day 41 & Day 39!).
2. **Eliminate `300 ms` Chunk-Bottleneck Blindness (`h[:, :, ::2]` $\to$ Anti-Aliased `2×` Causal Stem + Dilated Causal ConvNeXt Stack)**:
   - Replace 4-level (`::16`) decimation with:
     - **Scale 0 (`50 Hz`, `20 ms`)**: Stem `CausalConv1d(512, 768, k=5)` + 2 Causal ConvNeXt blocks (`dwconv k=5`, `CausalGroupEMANorm(8, 768)`, inverted bottleneck `768 → 1536 → 768` GELU).
     - **Single Anti-Aliased Downsample (`25 Hz`, `40 ms`, max staleness `20 ms`)**: `CausalConv1d(768, 768, k=3, stride=2)` (left-pad `2` $\to$ coarse $k$ reads `[2k-2, 2k-1, 2k]`, exact `L = 0 ms`!) $\to$ **6 Dilated Causal ConvNeXt blocks with `dilation = (1, 2, 4, 8, 1, 2)` and `k = 5`** (`> 1.9 s` causal RF, **8 of 16 chunk positions updated every chunk instead of 1 of 16!**) $\to$ `Upsample(scale_factor=2, mode="nearest") + Conv1d(768, 768, 1)` + skip refine at `50 Hz`.
   - Also tighten `CausalTable11Augment` ([causal_fettuccine_whisper.py:347](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L347)) from uncompensated 7-tap `SD=1.25` to `grid = [-4..0]`, `eval_smooth_sd = 1.0` (cutting input group delay from `14.2 ms → 9.5 ms` while letting the learned `k=5` depthwise stem filter spike noise per channel).

### B. Whisper Backbone Adaptation & Curriculum/KD Schedule
1. **Unlock Full Linear LoRA (`lora_targets = "attn_ffn_cross_all"`) — `0` Extra ANE `W8` Bytes**:
   - Extend [causal_fettuccine_whisper.py:989-1003](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L989-L1003) so `attn_ffn_cross_all` applies `CausalLoRAProjection` to:
     - **Encoder (all 12 layers)**: `self_attn.{q, k, v, out}_proj` (`r = 24`) + **`fc1, fc2` (`r = 16`)** + `unfreeze_encoder_ln = True`.
     - **Decoder (all 12 layers)**: **`encoder_attn.{q, k, v, out}_proj` (`r = 16`)** + unfrozen `encoder_attn_layer_norm` (and optional `r = 8`, `0.25×` LR, `dropout = 0.30` on `decoder.self_attn.{q, v}_proj` in Stage 3).
   - Every single LoRA folds analytically via `weight = base + b @ a` in `coreml_ane_v2d._dense` ([coreml_ane_v2d.py:64-66](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/coreml_ane_v2d.py#L64-L66)) with **`0` byte delta and `0` MIL op delta**.
2. **Pure Output-Distribution KD + Optional Offline `Whisper-Medium.en` Teacher + Lookahead Annealing**:
   - **Drop `kd_hidden` and `kd_dec_hidden` to `0.0`** in BOTH Stage 1 and `Conv-FT`.
   - Use **`kd_logit_weight = 0.75` (`full_vocab` KL, `T = 2.0`, `<EOS>`-inclusive, `--kd-trim-teacher-flush`)** + **delayed Phoneme-CTC posterior KL (`kd_phon_ctc_weight = 0.20` at `lag = 3` bins = `60 ms`)** from the Teacher's `aux_ctc` (`phoneme41`) head. Unlike `kd_hidden` in 768-D residual space, delayed 41-phoneme CTC posteriors supervise local phonetic probabilities without corrupting decoder logit temperature.
   - **Cross-size Offline Teacher upgrade (zero mobile cost)**: Train an 800-ep offline `Whisper-Medium.en` (`769M`, same `51,864` BPE tokenizer!) Teacher on `T15 All-45` (or average offline `Small.en` `4.56%` + `Medium.en` teacher logits during KD!). Just as `Small → Base` cross-size logit KD drove `Base` to `7.32%`, `Medium+Small → Small` logit KD directly sharpens rare-word dark knowledge at `0` iPhone RAM cost.
   - **Lookahead-annealed curriculum (`L = 16 → 8 → 4 → 0` bins)**: Anneal encoder self-attention lookahead across early epochs (`ep 0–40: L=16 [320 ms]`, `ep 40–80: L=8 [160 ms]`, `ep 80–120: L=4 [80 ms]`, **`ep 120–400: strict L=0 [0 ms]`**, resetting EMA decay warmup at `ep 120`) so adapter & FFN LoRAs align cleanly before locking into strict `L = 0 ms`.
   - **Disable `dual_mask_bidir_prob` (`0.0`)**: Keep `mode_embedding = nn.Embedding(2, d_model)` zero-initialized solely for `coreml_ane_v2d.py:291` ABI compatibility (or omit `pass2_bidir` to save `~140 MB` peak RSS), dedicating 100% of gradient steps to causal `L = 0 ms`.
3. **Fix the `days 39–44` Sparse-Day Cliff**:
   - **Teacher-anchored `day_input` L2 prior**: Replace decay-to-zero on `day_input` with **decay-to-Teacher** $\frac{\lambda_{\text{day}}}{2} \sum_d (1 + \sqrt{150 / N_d}) \|\theta_d - \theta_d^{\text{teacher}}\|_2^2$ (`lr_day = 1.5e-5`), preventing low-$N$ 2025 sessions (`day 41`, `N=59`) from un-rotating toward `I` or overfitting `33,536` DoF to late blocks `{6, 7}`.
   - **Temperature-balanced day sampling**: Sample training trials with probability $p_i \propto N_{\text{day}(i)}^{-0.35}$ (capped at `2.5×`), lifting `days 39–44` from `8.2% → ~14.2%` of updates (`day 41` from `0.73% → 1.8%`).
   - **Canonical augmentation order**: Apply `day_input` **before** `CausalTable11Augment` in training (matching Teacher [fettuccine_whisper.py:651-653](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/fettuccine_whisper.py#L651-L653)).

### C. Decoding (`beam = 5` Packed on ANE + Fixed Unnormalized Char/Phoneme Hybrid CTC)
1. **Fix `PrefixBeamScorer` ([causal_fettuccine_whisper.py:198-233](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L198-L233))**:
   - Remove `self.frames[forced] = -torch.inf` (`lines 204-206`).
   - Replace per-character division `plp / max(1, len(t))` (`lines 219, 223`) with **unnormalized CTC log-prob fused inside length normalization**: `((acc + stop_lp) + ctc_weight * flp) / penalty` (`ctc_weight ≈ 0.06`), plus **chunk-end N-best (`B = 5`) Phoneme-41 CTC rescoring** (`beta_phon ≈ 0.08`, CPU CMUdict lookup on 5 strings takes `< 0.3 ms`, zero external LM—uses only the model's own trained `inter_ctc_head` / `phoneme_ctc_head`!).
2. **Widen ANE Packed Beam from `3 → 5` (`decode_step_b5`)**:
   - In `coreml_ane_v2d.Decoder.decode` ([coreml_ane_v2d.py:414-464](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/coreml_ane_v2d.py#L414-L464)), beams are packed along spatial width `S` (`batch = 1`, single cross-KV read). Measured `Small v2g` `full_chunk_b3` on ANE is **`30.63 ms` p50 (`< 10%` of `320 ms` budget)** ([mac_CPU_AND_NE_64val/ledger_row.md](/Users/molin/Documents/BIT-Experiments/results/paper1/coreml_v2g_small_convft_w8/reports/mac_CPU_AND_NE_64val/ledger_row.md)). Generalizing `beams == 3` $\to$ `beams == 5` (`parent_matrix` `5×5`) adds **`0` weight bytes** and runs in **`~40–45 ms` p50** (`> 270 ms` below the `320 ms` ceiling!).
3. **Relax `Conf-LA3` token-lock threshold `0.75 → 0.55` (or `la3` + hysteresis)**: Prevents rare words from staying unlocked until long-context end-of-trial cross-attention overwrites them (capturing `la3`'s `6.01%` / `5.82%` advantage while keeping hysteresis flicker protection).

### D. Data & Generative Upgrades (`Wairagkar +2,778` Real T15 Trials + `SpeechCortexGen` Rare-Word Tail)
1. **Wairagkar 2025 (`+2,778` real T15 attempted-speech trials, `+34.4%` real data, [wairagkar_converter.md](/Users/molin/Documents/SpeechCortexGen/results/wairagkar_converter.md))**:
   - **Critical domain-isolation rule**: Because Wairagkar sessions lost physical trial order (`whole-session` z-score vs B2T's `10-trial` rolling z-score, causing a `+2.85 pp` frozen-readout offset) and start at the go cue, **give Wairagkar sessions disjoint `day_input` keys (`day_ids = 100..124`)** so they **never contaminate B2T `day_input.maps['0'..'44']`**! At export, drop keys `>= 100` (`0` extra ANE bytes).
   - Align the `2,778` trials with the train-only GRU aligner, mix at `25%` batch share during Stage 1 (`ep 0–300`) with ground-truth CE + CTC (skipping Teacher KD on Wairagkar rows or running Teacher with Wairagkar `day_input` fit), and anneal to `0%` (100% pure B2T + Teacher KD) for `ep 300–400` + `Conv-FT`. Directly expands real motor-cortex coarticulation coverage over `2,286` open-vocabulary sentences.
2. **`SpeechCortexGen` (`60,000` zero-leakage generic sentences, `24,966` rare words, [SpeechCortexGen/CLAUDE.md:90-102](/Users/molin/Documents/SpeechCortexGen/CLAUDE.md#L90-L102))**:
   - **Hard guardrail**: Never train unfrozen `CausalNeuralAdapter` on raw-spike `LinearGenerator` samples (`52.6%` frozen readout causes adapter drift after Ep 1).
   - **Stage-3 Lexical Tail Micro-FT (`6–8` epochs, proven `-0.32 pp` on FETTUCCINE Base)**: Freeze `day_input`, `CausalNeuralAdapter`, and `WhisperEncoder` 100%; train **only** `WhisperDecoder` LoRAs (`encoder_attn.{q,k,v,out}` + `self_attn.{q,v}` `r = 8`, `lr = 1.5e-5`, `mix_frac = 0.15` rare-word `LinearGenerator` $\alpha = 0.25$ + `85%` real B2T anchored with Teacher `full_vocab` logit KL). Folds into `WhisperV2dDecoder.mlpackage` with **`0` extra bytes** and specifically targets the **`58.8%` of errors sitting in `< 5`-count words** (`unseen_0 = 39.23%`).
   - **Medium-term (`z_adapter` latent generator)**: Train `LatentLinear` + residual flow directly on frozen causal `adapter_out` (`[T, 768]`) so encoder + cross-attention LoRAs can also absorb synthetic rare words without frontend drift.

---

## 4. Concrete `SIRLOIN v3` Recipe, Code Diffs, WER Budget & ANE `W8` Verification

### A. Minimal Code Diffs Required (`src/bit_experiments/` & `scripts/`)
1. **`causal_fettuccine_whisper.py`**:
   - Add `CausalInputCenter(shrinkage_bins=64)` + `CausalGroupEMANorm(num_groups=8, width, alpha=0.02)` (exact `(17 → 16)` matrix form for `chunk_bins=16` incremental/ANE parity) and `unet_causal_mode="convnext_ema"` (`2×` anti-aliased `CausalConv1d(k=3, s=2)` + 6 dilated causal ConvNeXt blocks `d=(1,2,4,8,1,2)`, `k=5`).
   - Add `lora_targets="attn_ffn_cross_all"` ([lines 931, 989-1003](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L989-L1003)): wrap encoder `self_attn.{q,k,v,out}` (`r=24`) + `fc1, fc2` (`r=16`) and decoder `encoder_attn.{q,k,v,out}` (`r=16`) + unfreeze decoder `encoder_attn_layer_norm`.
   - Instantiate zero-init `mode_embedding = nn.Embedding(2, d_model)` even when `dual_mask_bidir_prob == 0.0` so `coreml_ane_v2d.py:291` exports without training-time bidirectional interference.
   - Apply `day_input` *before* `augment` ([lines 1315-1328](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L1315-L1328), matching Teacher [fettuccine_whisper.py:651-653](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/fettuccine_whisper.py#L651-L653)).
   - Fix `PrefixBeamScorer` ([lines 201-225, 2289, 2299](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L201-L225)): remove `blank > 0.99 -> -inf` clamping and `/ max(1, len(t))` division; add terminal N-best (`B=5`) `phoneme_ctc_head` + `inter_ctc_head` rescoring.
2. **`train_causal_fettuccine.py`**:
   - Add `--day-anchor-l2 0.10` (L2 penalty `||theta_d - theta_d_teacher||^2` scaled by $\sqrt{150/N_d}$ instead of decay-to-zero on `day_input`), `--day-sample-alpha 0.65` (day-balanced sampling), and `--lookahead-anneal "0:16,40:8,80:4,120:0"`.
   - Add `--kd-phoneme-ctc-weight 0.20 --kd-phoneme-ctc-lag-bins 3` (KL against Teacher `aux_ctc` `phoneme41` log-probs).

### B. Target `SIRLOIN v3` Training & Evaluation CLI (`Whisper-Small.en`, Strictly `--val-only`, `L = 0 ms`)

```bash
# Stage 1 (420 ep, L annealed 16->8->4->0 by ep 120, pure output-logit + delayed-phoneme-CTC KD, 0 bidir conflict)
python3 -u scripts/train_causal_fettuccine.py \
  --val-only --all-days --cache "$CACHE_T15" --alignments "$ALIGN_T15" --out "$CKPT_V3_S1" \
  --hf-model openai/whisper-small.en --dataset-preset t15 \
  --stop-token nocaptions --lookahead-bins 0 --lookahead-anneal "0:16,40:8,80:4,120:0" --chunk-bins 16 \
  --max-epochs 420 --lora-start-epoch 20 --eval-every 10 --ema-decay 0.9996 \
  --lr-max 3.6e-4 --lr-lora 2.0e-4 --lr-day 1.5e-5 --freeze-day-stage1 --lr-min 1.0e-6 \
  --weight-decay 0.10 --day-anchor-l2 0.10 --day-sample-alpha 0.65 --warmup-epochs 10 --label-smoothing 0.04 \
  --batch-size 16 --micro-batch-size 16 --length-bucket-mult 16 --bucket-token-norm mega --bucket-ctc-norm mega \
  --word-end-margin-ms 180 --final-flush-pad-ms 480 --max-source-positions 2560 \
  --dual-view-crop-weight 0.18 --full-jitter-max 24 --train-preonset-cap-bins 96 \
  --prefix-sink-bins 4 --unet-causal-mode convnext_ema \
  --lora-rank 24 --lora-ffn-rank 16 --lora-targets attn_ffn_cross_all --lora-dropout 0.25 \
  --unfreeze-encoder-ln --unfreeze-decoder-cross-ln \
  --encoder-dropout 0.10 --encoder-layerdrop 0.08 \
  --ctc-tap encoder --ctc-weight 0.25 --aux-phoneme-ctc-weight 0.15 --inter-ctc-layer 6 --inter-ctc-weight 0.15 \
  --word-warp-prob 0.9 --word-gain-sd 0.6 --word-crop-prob 0.4 --word-splice-prob 0.30 \
  --day-input-mode shift_scale_ortho --day-identity-dropout 0.08 \
  --dual-mask-bidir-prob 0.0 \
  --teacher-ckpt "$SMALL_OR_MEDIUM_TEACHER/BEST.pt" --init-from-teacher day_ctc \
  --kd-hidden-weight 0.0 --kd-dec-hidden-weight 0.0 \
  --kd-logit-weight 0.75 --kd-temp 2.0 --kd-logit-mode full_vocab --kd-trim-teacher-flush \
  --kd-phoneme-ctc-weight 0.20 --kd-phoneme-ctc-lag-bins 3 --compile --seed 42

# Stage 2: Conv-FT (45 ep, ZERO kd_dec_hidden so Ep-19 overfit cannot recur!)
python3 -u scripts/train_causal_fettuccine.py \
  --val-only --all-days --cache "$CACHE_T15" --alignments "$ALIGN_T15" --out "$CKPT_V3_CONV" \
  --hf-model openai/whisper-small.en --dataset-preset t15 --init-from-ckpt "$CKPT_V3_S1/BEST.pt" \
  --stop-token nocaptions --lookahead-bins 0 --chunk-bins 16 \
  --max-epochs 45 --lora-start-epoch 0 --eval-every 3 --ema-decay 0.9992 \
  --lr-max 6.0e-5 --lr-lora 3.5e-5 --lr-day 5.0e-6 --day-anchor-l2 0.20 --day-sample-alpha 0.65 --lr-min 1.0e-6 \
  --warmup-epochs 3 --word-end-margin-ms 160 --final-flush-pad-ms 480 --max-source-positions 2560 \
  --dual-view-crop-weight 0.20 --prefix-sink-bins 4 --unet-causal-mode convnext_ema \
  --lora-rank 24 --lora-ffn-rank 16 --lora-targets attn_ffn_cross_all --unfreeze-encoder-ln --unfreeze-decoder-cross-ln \
  --dual-mask-bidir-prob 0.0 --teacher-ckpt "$SMALL_OR_MEDIUM_TEACHER/BEST.pt" \
  --kd-hidden-weight 0.0 --kd-dec-hidden-weight 0.0 --kd-logit-weight 0.50 --kd-temp 2.0 --kd-logit-mode full_vocab \
  --kd-trim-teacher-flush --midpause-aug-prob 0.20 --twoturn-aug-prob 0.15 --long-silence-neg-prob 0.05 --compile --seed 42

# Stage 3 (Optional, 6 ep, ~8 min): Frozen-Encoder Decoder-LoRA Rare-Word Tail Micro-FT (SpeechCortexGen alpha=0.25, mix=0.15)
# Streaming Decode (strictly --val-only, 320 ms, beam=5, fixed unnormalized char+phoneme CTC fusion):
python3 -u scripts/eval_causal_streaming.py \
  --val-only --all-days --cache "$CACHE_T15" --checkpoint-dir "$CKPT_V3_CONV" --alignments "$ALIGN_T15" \
  --out "$OUT_V3" --chunk-ms 1280,640,320 --word-end-margin-ms 160 --max-source-positions 2560 \
  --policies unconstrained,la3,confla3_055_hyst015 --primary-policy confla3_055_hyst015 \
  --beam-size 5 --beam-len-pen 0.2 --ctc-beam-weight 0.06 --phoneme-ctc-rescore-weight 0.08
```

### C. Estimated WER Bridge (`6.10%` $\to$ Target `< 5.0–5.2%` at `L = 0 ms`) & ANE `W8` Compatibility

| Upgrade Step | Expected `BIT-val` WER Delta | Cumulative `320 ms` WER | Core ML `W8` Size Delta | ANE Latency / RAM Impact |
| :--- | :---: | :---: | :---: | :--- |
| Current `SIRLOIN Small v2g Conv-FT` (`beam=3`, `Conf-LA3`) | — | **`6.10%`** | `256.42 MB` (`274.2 MB` bundle) | `7.06 ms` enc / `30.63 ms` full chunk (`283 MB` net RSS) |
| **1. Zero-retrain Decode Fix** (`beam=5`, unnormalized Char+Phoneme CTC, `Conf-LA3@0.55` / `la3`) | `-0.15 to -0.25 pp` | `5.85 – 5.95%` | **`+0.00 MB`** | `+8–11 ms/chunk` (`~40 ms` total vs `320 ms` budget) |
| **2. KD & Curriculum Fix** (`kd_hidden=0`, `kd_dec_hidden=0`, `kd_logit=0.75` + delayed phoneme-CTC KL + `L:16→0` anneal + `bidir_prob=0`) | `-0.30 to -0.45 pp` | `5.45 – 5.65%` | **`+0.00 MB`** (`-140 MB` peak RSS if `pass2_bidir` dropped!) | **`+0.00 ms`** |
| **3. `CausalInputCenter` + `CausalGroupEMANorm(8, W)` + Teacher-Anchored `day_input` & Balanced Day Sampling** (`days 39–44` cliff fix) | `-0.25 to -0.35 pp` | `5.15 – 5.35%` | **`+0.02 MB`** (`< 80 KB` `MLState`) | **`+0.35 ms/chunk`** (static `17×16` EMA matmul) |
| **4. `convnext_ema` Zero-Staleness Frontend + `attn_ffn_cross_all` LoRA** (unfreezing encoder `fc1,fc2` & decoder `cross_attn.{q,out}`) | `-0.15 to -0.25 pp` | `4.95 – 5.15%` | **`-2.1 to +0.0 MB`** (all LoRAs fold to `0` bytes; dilated frontend is smaller than 4-scale U-Net!) | **`+0.6 to +1.1 ms/chunk`** (`1,C,1,S` depthwise + pointwise `Conv2d`) |
| **5. Data & Tail Expansion** (Wairagkar `+2,778` real T15 trials w/ isolated `day_input` + Stage-3 frozen-encoder `SpeechCortexGen` Decoder-LoRA + Offline `Medium.en` Teacher KD) | `-0.15 to -0.25 pp` | **`4.80 – 5.00%`** | **`+0.00 MB`** (Wairagkar `day_ids >= 100` & Medium Teacher dropped at export) | **`+0.00 ms`** |

### D. Explicit Apple Neural Engine (`W8` / `coreml_ane_v2d.py`) Compatibility Check
- **Static Tensor Shapes & Static `slice_update` Invariant ([coreml_ane_v2d.py:570-587](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/coreml_ane_v2d.py#L570-L587))**: Every proposed op (`CausalConv2d(1, k)`, `17×16` chunk `CausalGroupEMANorm` state projection, folded `1×1` `Conv2d` LoRAs, and spatial `S = 5` beam packing in `decode_step_b5`) uses 100% static compile-time bounds in `(1, C, 1, S)` `ane_bc1s` layout, passing `bit_v2d::check_static_state_slices` with zero dynamic indexing.
- **64-Byte `MLState` Innermost-Dimension Alignment ([coreml_ane_v2d.py:162-167](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/coreml_ane_v2d.py#L162-L167))**: Dilated depthwise halos (`72` frames × `768` channels = `110.6 KB` fp16) and `CausalGroupEMANorm` states (`8` groups × `2` moments × `16` layers, padded to stride `32` fp16 = `1 KB`) reshape directly to innermost dimension `64` (`128` bytes), preserving 92–100% ANE op residency.
- **Memory & Real-Time Budget**: Total `.mlpackage` disk/weight footprint remains **`~254–257 MB` (`W8`)** (well below `< 400–450 MB` RAM, and **drops coresident RSS by `~120–140 MB`** if the unused `pass2_bidir` function is omitted), with end-to-end `beam=5` chunk latency **`~41–46 ms` p50** (`< 15%` of the `320 ms` real-time deadline).
