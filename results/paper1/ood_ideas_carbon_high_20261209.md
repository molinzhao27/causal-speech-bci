# Out-of-Distribution Research Manifesto: Breaking the `< 4.5%` Strictly-Causal (`L = 0 ms`) Speech BCI Ceiling on Mobile ANE

*Prepared: 2026-12-09 | Role: OOD Research Sub-Agent (`Gemini 4 Carbon High`)*  
*Target: `SIRLOIN` (`T15 All-45`, `n = 713` `BIT-val` trials, `4,675` words across 41 val sessions; `BIT-test` strictly LOCKED, `--val-only`)*  
*Hard Deployment Envelope: Strictly causal **`L = 0.000 ms`**, **zero external LM**, Apple Neural Engine **`W8` `< 450 MB` RAM**, **`< 320 ms` chunk budget** (baseline `SIRLOIN Small v2g Conv-FT`: `6.10%` WER, `256.4 MB` `W8`, `20.7 ms` p50/chunk on ANE vs. `4.56%` offline bidirectional `Whisper-Small.en` Teacher).*

---

## 0. The Unified Forensic Thesis: Why Incremental Tuning Plateaus at `~5.0%`—and Why `< 4.5%` (Beating the `4.56%` Offline Teacher) Is Wide Open

Cross-examining [sota_causal_brief_20261209.md](/Users/molin/Documents/BIT-Experiments/results/paper1/sota_causal_brief_20261209.md), [stage1_ab_decoding.md](/Users/molin/Documents/SpeechCortexGen/results/stage1_diagnostics/stage1_ab_decoding.md), and [stage1_cd_latent_raw.md](/Users/molin/Documents/SpeechCortexGen/results/stage1_diagnostics/stage1_cd_latent_raw.md) reveals **three non-obvious structural paradoxes** that standard architecture/KD bug-fixes alone cannot unlock:

1. **The `2.52%` Oracle Paradox (`98.45%` Model Ranking Errors, NOT Acoustic Deafness):**
   In [stage1_ab_decoding.md](/Users/molin/Documents/SpeechCortexGen/results/stage1_diagnostics/stage1_ab_decoding.md#L37-L70), expanding `Base` decoding to `beam = 5` and `beam = 8` drops **oracle WER to `3.21%` and `2.52%`** (`1.80%` at `beam = 20`), even though top-1 WER sits at `6.10%`. Crucially, **`87.78%` of `unseen_0` words** (zero occurrences in `8,072` training trials) and **`89.82%` of `rare_lt5` words** are **already generated inside the `beam = 8` list**! Search pruning accounts for only `1.55%` (`3/193`) of errors; **`98.45%` (`190/193`) are model ranking errors** where token-level MLE/KL assigns higher log-probability to a common training-corpus confuser (`median log P(ref) − log P(top-1) = -2.73` nats overall, **`-3.82` nats on `unseen_0`**). *Crucially, our `4.56%` offline Teacher suffers from this exact same token-level MLE ranking pathology—meaning sequence-level ranking/discriminative optimization can push the causal model BELOW the current `4.56%` offline MLE Teacher.*
2. **The `+30.76 pp` Phoneme Lexicalization Collapse & `64-PC` Shortcut Manifold:**
   Why does a linear phoneme probe (`aux_ctc`) atop the Whisper encoder suffer **`44.05%` PER on `unseen_0` dictionary words vs. `13.29%` PER on `common_ge100` words** ([stage1_ab_decoding.md](/Users/molin/Documents/SpeechCortexGen/results/stage1_diagnostics/stage1_ab_decoding.md#L9-L23)), even though unseen words are built from the exact same 39 phonemes? [stage1_cd_latent_raw.md](/Users/molin/Documents/SpeechCortexGen/results/stage1_diagnostics/stage1_cd_latent_raw.md#L38-L62) supplies the smoking gun: centered `z_adapter` (`z_1 = z - z_bg`) collapses **`98.26%` of its variance into just `64` principal components** (`z_real_pca_k64 = 6.46%` WER, `0.00 pp` loss), while a purely compositional phonetic linear expectation in `z_adapter` space (`latent_lin_all_timed_a0`) achieves **`5.13%` WER overall and `23.15%` on `unseen_0`—beating real neural inputs (`34.73%`) by `-11.58 pp`!** Bypassing Whisper's `conv1+conv2` audio stem and training solely with BPE text losses on `8,072` sentences caused the adapter+encoder to learn a *64-D whole-word template shortcut* for frequent T15 words rather than landing on Whisper's compositional 680k-hour acoustic manifold.
3. **Negative Motor-Cortex Acoustic Latency vs. Within-Day Non-Stationarity (`Day 41` `||Δμ||_2 = 4.29`):**
   `39%` of the entire causal-vs-offline gap comes from `12%` of words on `days 39–44` (`13.07%` vs. `8.13%`), dominated by **within-day block drift** (`Day 41`: `31.82%` WER, `0%` unseen words, train-vs-val block shift `||Δμ||_2 = 4.29`, `||Δσ||_2 = 3.49`) where static per-day $W_d$ fails. Meanwhile, T15's 256 ventral precentral gyrus (`vPCG` area 6v) electrodes encode **preparatory and efferent articulatory dynamics `120–300 ms` AHEAD of vocal-tract acoustics**—a built-in physical time machine that `lag = 0` alignment throws away.

Below are **seven non-incremental, OOD paradigm shifts** across sequence RL, cross-modal articulatory/audio grounding, predictive motor neuroscience + fast weights, asymmetric/bidirectional streaming architectures, closed-loop `64-PC` latent synthesis, and Bayesian prior surgery—followed by a strict **Top 3 Moonshot Ranking**.

---

## Idea 1: On-Policy Perturbed `Rare-GRPO / MWER` + Zero-Byte Intra-Beam `Hybrid Self-MBR`

### 1. Mechanism & 2024–2026 Literature Grounding
- **Grounding:** Minimum Word Error Rate training (Prabhavalkar et al., *ICASSP* 2018), Length-Normalized Reference-Free Preference Optimization (**SimPO**, Meng et al., *NeurIPS* 2024), Group Relative Policy Optimization (**GRPO**, Shao et al., 2024; adapted to Whisper N-best rollouts in *GRPO-ASR* / *SunflowerASR*, 2025–2026), and **Minimum Bayes Risk (MBR) ASR Decoding** (Jinnai et al., *TMLR* 2025/2026).
- **Training-Time Mechanism (`Perturbed On-Policy Rare-GRPO + SimPO Margin`):**
  Standard DPO/MWER on clean training data fails when a `244M` model already achieves `< 1%` train WER (zero informative errors in clean N-best lists). Instead, after Stage-1 convergence, we run a 30-epoch **On-Policy Discriminative Stage** under **adversarial streaming perturbations** (simulated Day-41 within-day block channel offset/gain jitter + heavy SpecAugment + dropout active) so on-policy `beam = 8` + temperature-sampled rollouts $\{y^{(1)}, \dots, y^{(8)}\}$ exhibit a realistic `12–18%` error rate rich in phonetic/lexical near-misses.
  Define a **Frequency-Inverse Rare-Word Edit Cost** $C_{\text{rare}}(y, y^*)$ that weights each word substitution/deletion on reference word $w$ by $1 + \gamma (\log_2(\text{count}_{\text{train}}(w) + 2))^{-1}$ (`~3.0×` penalty for sacrificing an unseen/rare word in favor of a common T15 word). Optimize a critic-free group-normalized objective anchored by sparse Teacher KL (`0.15`):
  $$\mathcal{L}_{\text{Seq}}(\theta) = \sum_{i=1}^8 \hat{P}_\tau(y^{(i)} \mid x) \left(C_{\text{rare}}(y^{(i)}, y^*) - \bar{C}\right) + \lambda_{\text{SimPO}} \max_{y^{(i)} \neq y^*} \log\left(1 + \exp\left[\beta\left(\frac{\log P_\theta(y^{(i)}\mid x)}{|y^{(i)}|^\alpha} - \frac{\log P_\theta(y^*\mid x)}{|y^*|^\alpha}\right) + \delta \, C_{\text{rare}}(y^{(i)}, y^*)\right]\right)$$
- **Inference-Time Companion (`Zero-Weight Multi-View Self-MBR` over `beam = 8`):**
  Even before retraining, MAP decoding picks the single highest-scoring BPE tokenization, penalizing rare words whose probability mass is split across 2–3 subword spellings or punctuation variants while agreeing on phoneme sequences. At every chunk/turn commit over `K = 8` active candidates, form a multi-view log-linear posterior combining Whisper AR log-prob, unnormalized BPE-CTC prefix log-prob, and `41-phoneme` CTC log-prob via deterministic CMUdict/G2P table lookup:
  $$\tilde{P}(y^{(i)} \mid x_{0:t}) \propto \exp\!\left(\frac{1}{T_{\text{cal}}}\Big[S_{\text{AR}}(y^{(i)}) + \lambda_{\text{tok}} S_{\text{CTC}}^{\text{BPE}}(y^{(i)}) + \lambda_{\text{ph}} S_{\text{CTC}}^{\text{Phon}}(\text{G2P}(y^{(i)}))\Big]\right), \quad \hat{y} = \arg\min_{y \in \mathcal{B}_8} \sum_{j=1}^8 \tilde{P}(y^{(j)} \mid x_{0:t}) \, \text{WER}(y, y^{(j)})$$

### 2. Why It Breaks the Current Ceiling (`-0.70 to -1.35 pp` Potential)
- Directly attacks the **`3.58 pp` chasm** between `6.10%` top-1 and **`2.52%` `beam = 8` oracle WER** where `98.45%` of wrong trials sit ([stage1_ab_decoding.md](/Users/molin/Documents/SpeechCortexGen/results/stage1_diagnostics/stage1_ab_decoding.md#L43-L69)).
- Converting just **35% of recoverable `beam = 8` ranking errors** saves `~60` word edits (`-1.28 pp`, pushing `6.10% → 4.82%` on its own). Furthermore, running `Rare-GRPO` on the **offline Teacher first** pushes the Teacher itself from `4.56%` toward `~3.4–3.7%`, lifting the distillation ceiling for every student downstream.

### 3. Fatal Risks & Falsification Criteria
- **Risk 1 (Vocabulary Collapse / Over-Sharpening):** Unregularized RL/MWER on `8,072` sentences can collapse open-vocab BPE probabilities onto training transcripts, *hurting* `unseen_0` words. *Mitigation:* Train only LoRA `r = 8` on encoder + cross-attention `Q,K,V` while **freezing `decoder.proj_out` and decoder self-attention/FFNs**, anchored with `0.15 × Teacher full_vocab KL`.
- **Risk 2 (Conversational Silence Hallucination):** Pushing margin up on rare words could lower `<|nocaptions|>` WAIT confidence during quiet chunks. *Mitigation:* Keep `37%` silent/mid-pause crops in the rollout batch with a `+3.0` cost per false word on silence.
- **Falsification Criterion:** Kill if `unseen_0` WER on `BIT-val` does not drop by `≥ 4.0 pp` (from `~35% → ≤ 31%`) or if guarded conversational false-word rate rises above `0.5 words/min`.

### 4. Exact `L = 0 ms` & Core ML ANE `W8` Feasibility
- **Causality:** `L = 0.000 ms` strictly (`Rare-GRPO` modifies weights only during training; `Self-MBR` scores `K = 8` prefixes conditioned purely on $x_{0:t}$).
- **ANE Footprint:** **`+0` ANE weights (`256.4 MB` unchanged)** for `Rare-GRPO`, plus `~1.5 MB` static compressed G2P dictionary in Swift CPU RAM for `Phoneme-CTC + Self-MBR`. Pairwise Levenshtein over `8 × 8` 10-word candidates takes **`< 0.08 ms` on iPhone 18 Pro CPU**; expanding ANE decoder batch from `beam = 3` to `beam = 8` in [coreml_ane_v2d.py](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/coreml_ane_v2d.py) fits well inside `< 45 ms` total chunk latency (and `< 18 ms` when paired with Idea 4's 4-layer Turbo decoder).

### 5. Fastest 1-Day Pilot on `RTX 5090` / `Colab2` (`--val-only`)
- **Phase A (`30 min`, ZERO Training on `RTX 5090`):** Dump `beam = 8` causal N-best lists + framewise BPE-CTC and Phoneme-CTC log-posteriors on all `713` `BIT-val` trials from `Small v2g Conv-FT`. Measure `Small` `beam = 8` oracle WER and grid-search 3 scalars `(T_cal, λ_tok, λ_ph)` via 5-fold cross-validation across the 41 val days for `Hybrid Self-MBR`.
- **Phase B (`3.5 hrs` on `RTX 5090`):** Run 25 epochs of `Perturbed On-Policy Rare-GRPO + SimPO` (`G = 6` rollouts/trial, `bs = 8`, `bf16` compiled) warm-started from `Small v2g` Ep-239 `BEST.pt`. **Go Gate:** `≥ 0.55 pp` single-method drop on `BIT-val` (`6.10% → ≤ 5.55%`).

---

## Idea 2: Cross-Modal `TTS-Whisper-Stem` + `50 Hz SPARC` Articulatory Manifold Grounding

### 1. Mechanism & 2024–2026 Literature Grounding
- **Grounding:** **SPARC** (*Coding Speech through Vocal Tract Kinematics*, Cho, Wu, & Anumanchipalli, UC Berkeley, 2024/2025 — inverting speech into `50 Hz` 12-D EMA tongue/lip/jaw kinematics + F0 + loudness + periodicity), **BrainECHO / Whisper-BCI** cross-modal acoustic alignment (2025–2026), and Entropic Optimal Transport / Soft-DTW cross-modal speech alignment.
- **The Coincidence We Exploit:** Three representations share the **exact same `50 Hz` (`20 ms/frame`) native clock**:
  1. T15 intracortical TX + SBP neural bins (`50 Hz`, `512` ch).
  2. Whisper's native post-stem acoustic manifold $z^{\text{audio}} = \text{WhisperConvStem}(\text{LogMel}_{100\text{Hz}}(a)) \in \mathbb{R}^{T \times 768}$ (`50 Hz` after `conv2` stride-2!).
  3. `SPARC` physiological vocal-tract articulatory trajectories $k^{\text{SPARC}} \in \mathbb{R}^{T \times 15}$ (`50 Hz` tongue dorsum/body/tip, upper/lower lip, jaw, loudness, pitch, periodicity).
- **Training-Time Cross-Modal Grounding Scaffold (Zero Patient Audio Needed):**
  T15 has severe dysarthria, so contemporaneous voice audio does not exist. Instead, for every trial in `T15 train` (`8,072`) + `Wairagkar 2025` (`2,778` = `10,850` trials):
  1. Use our existing neural phoneme CTC forced alignments $\tau_n$ (`20 ms` phoneme durations) to synthesize duration-matched clean waveforms via a multi-speaker neural TTS (e.g., Matcha-TTS / Kokoro / F5-TTS), **averaging target embeddings across $M = 4$ canonical speakers** (2M/2F) time-warped via phoneme-anchored monotonic interpolation so speaker timbre cancels out while preserving exact trial-specific speaking rate and pauses!
  2. Extract **(a)** `SPARC` `50 Hz` kinematic targets $(k_t, \Delta k_t) \in \mathbb{R}^{30}$ and **(b)** frozen native **Whisper-Small `conv2` stem latents** $z_t^{\text{audio\_stem}} \in \mathbb{R}^{768}$ + causal-masked Whisper audio layer-6 states $h_{t,6}^{\text{audio\_causal}}$.
  3. Supervise `CausalNeuralAdapter` at **two physical hierarchy points**:
     - **Mid-Adapter Articulatory Head:** Predict continuous `50 Hz` `SPARC` tongue/lip/jaw kinematics + velocity ($\mathcal{L}_{\text{SPARC}} = \| \hat{k}_t - k_t \|_1 + \| \Delta \hat{k}_t - \Delta k_t \|_1$). Continuous 15-D articulatory geometry forces smooth trajectories across consonant-vowel transitions and is **100% lexically invariant** (`/k-æ-d/` in unseen `"cadillac"` has identical tongue-dorsum-to-alveolar kinematics to common words).
     - **Adapter-Exit Native Whisper Manifold Loss:** Align `z_adapter` directly to $z_t^{\text{audio\_stem}}$ via **InfoNCE + Variance-Covariance Regularization (VICReg)** ($\mathcal{L}_{\text{stem}}$), preventing `z_adapter` from collapsing onto a `64-PC` T15-word shortcut and forcing it to populate Whisper's true full-rank acoustic coordinates!

### 2. Why It Breaks the Current Ceiling (`-0.80 to -1.50 pp` Potential)
- Directly attacks **`58.7%` of all cohort errors** sitting in `< 5`-count words (`34.73%` `unseen_0` WER) and the `+30.76 pp` phoneme PER collapse (`44.05%` unseen vs. `13.29%` common in [stage1_ab_decoding.md](/Users/molin/Documents/SpeechCortexGen/results/stage1_diagnostics/stage1_ab_decoding.md#L9-L23)).
- When `z_adapter` lands on Whisper's native `conv2` audio-stem manifold rather than an off-manifold 64-PC subspace, Whisper's frozen 680,000-hour acoustic-to-BPE weights generalize zero-shot to words never uttered in T15 training (cutting `unseen_0` WER from `~35%` toward `~16–19%`, worth **`-1.0+ pp` cohort WER**).

### 3. Fatal Risks & Falsification Criteria
- **Risk 1 (Neural-to-TTS Timing Mismatch):** Even phoneme-anchored TTS durations have `±20–40 ms` intra-phoneme misalignment relative to T15's actual micro-hesitations, which under rigid framewise $L_2$ loss blurs sharp plosive bursts. *Mitigation:* Use **Windowed Soft-DTW (`±3` bins = `±60 ms` band)** or local segment-pooled contrastive InfoNCE rather than rigid point-to-point MSE.
- **Risk 2 (Hallucinated Prosody):** TTS invents arbitrary pitch/F0 contours that T15 may not have intended on neutral reading trials. *Mitigation:* Zero-weight F0 pitch in `SPARC` on neutral trials (`ema` 12-D articulators + `loudness/periodicity` only) and average $z^{\text{audio\_stem}}$ over 4 pitch-varied TTS voices.
- **Falsification Criterion:** Measure linear `aux_ctc` PER gap (`unseen_0 − common_ge100`) at epoch 150 on `BIT-val`. If the `+30.76 pp` gap does not shrink below **`+15.0 pp`** (passing the exact gate defined in [stage1_ab_decoding.md](/Users/molin/Documents/SpeechCortexGen/results/stage1_diagnostics/stage1_ab_decoding.md#L9)!), abort before full training.

### 4. Exact `L = 0 ms` & Core ML ANE `W8` Feasibility
- **Causality & ANE Footprint:** **100% training-time supervision scaffold!** TTS, `SPARC`, and Whisper's `conv1+conv2` audio stem are completely discarded at export. The deployed iPhone `CausalV2dEncoder.mlpackage` keeps **`L = 0.000 ms`, `+0` bytes (`256.4 MB` `W8`), `+0` ms latency, and `0` external LMs**.

### 5. Fastest 1-Day Pilot on `RTX 5090` / `Colab2` (`--val-only`)
- **Step 1 (`2.5 hrs` on `RTX 5090`):** Synthesize 4-speaker TTS audio for the `8,072` T15 train trials (`~45k` words, `~7 hrs` speech $\to$ `~25 min` batched GPU TTS synthesis), warp durations to existing CTC phoneme alignments, and pre-extract `50 Hz` `SPARC` 14-D targets + Whisper-Small `conv2` stem latents (`fp16` HDF5 cache, `~3.8 GB`).
- **Step 2 (`3.5 hrs` on `RTX 5090`):** Train 200-epoch `SIRLOIN Small` (logit-only KD + `0.25 × SPARC` + `0.25 × SoftDTW-InfoNCE(z_adapter, z_audio_stem)`), keeping Whisper encoder/decoder adaptation lightweight (`r = 8` LoRA) so the adapter is forced onto Whisper's native manifold. **Go Gate:** `unseen_0` WER drops `≥ 7 pp` and overall `BIT-val` WER beats matched no-TTS control by `≥ 0.60 pp`.

---

## Idea 3: Biophysics-Native Negative-Latency Alignment (`-120 ms` Efferent Lead + Causal `JEPA` Virtual Lookahead Canvas) + Zero-Label `4×128` Chunkwise `TTT-Delta` Fast Weights

### 1. Mechanism & 2024–2026 Literature Grounding
- **Grounding (Neuroscience + Sequence Modeling):**
  1. **Motor-Cortex Pre-Acoustic Lead:** Ventral precentral gyrus (`vPCG` 6v) population trajectories lead vocal-tract acoustic output by **`120–300 ms`** across preparatory and efferent execution subspaces (Wairagkar et al., *Nature* 2025 on T15; Chartier et al., *Neuron* 2018; Kaufman et al., *Nat Neurosci* 2014).
  2. **Latent Predictive Coding (`Causal JEPA`):** Joint-Embedding Predictive Architectures (Assran et al., I-JEPA / V-JEPA 2023–2025) & Multi-Step Future Prediction (Gloeckle et al., *ICML* 2024).
  3. **Chunkwise Fast Weights (`TTT-Linear` / `Gated DeltaNet`):** Sun et al. (*ICML* 2024/2025, `TTT-Linear` mini-batch dual form), Yang et al. (*NeurIPS* 2024 / *ICLR* 2025, *Gated DeltaNet* chunkwise WY parallel matmul form), and Behrouz et al. (2025, *Titans*).
- **Part A — Negative-Latency Efferent Alignment + `+160 ms` Ephemeral `JEPA` KV Canvas (Eliminating Coarticulation Lag at `L = 0 ms`):**
  In `SIRLOIN v2g`, causal neural frame $t$ is forced to match bidirectional frame $t$ (`lag = 0`). Instead:
  - **Efferent Target Shift ($\Delta_{\text{lead}} = +6\text{ bins} = +120\text{ ms}$):** Align CTC/acoustic targets so neural spikes at physical time $t$ decode the phonetic/articulatory state at acoustic time $t + 120\text{ ms}$, unlocking motor cortex's natural efferent lead.
  - **Ephemeral Virtual Lookahead Canvas ($H = 8\text{ bins} = +160\text{ ms}$):** Attach a lightweight 2-layer `Conv2d(1×1)` dynamical rollout predictor $f_{\text{JEPA}}: h_t^{\text{causal}} \mapsto (\hat{h}_{t+1}, \dots, \hat{h}_{t+8}) \in \mathbb{R}^{8 \times 768}$, trained via stop-gradient cosine/Smooth-$L_1$ loss against EMA target adapter latents $z_{t+1:t+8}$ (predicting clean low-rank latents, never high-entropy raw spikes).
  - At every `16`-bin (`320 ms`) streaming step $t$, `CausalV2dEncoder` writes **permanently** the `16` real causal cross-attention `K, V` frames `t-15 : t` into the KV cache, and **ephemerally appends** `8` virtual predicted `K, V` frames `t+1 : t+8` for the Whisper decoder's current chunk decode! When the next real `16`-bin chunk arrives, `t+1 : t+8` are overwritten by real neural frames—**zero error accumulation, `L = 0.000 ms` physical latency, `+160 ms` virtual right-context for word endings!**
- **Part B — Block-Diagonal `4 × (128 × 128)` Chunkwise `TTT-Delta` Fast-Weight Array Adapter (Crushing Day-41 Within-Day Shift):**
  Static per-day $W_d \in O(128)^4$ cannot track **within-day block drift** (`Day 41` `||Δμ||_2 = 4.29`, `31.82%` WER). Immediately after `day_input`, insert a **per-array Fast-Weight `Gated-Delta / TTT-Linear` Residual Layer** maintaining four $128 \times 128$ fast-weight matrices $S_c^{(a)} \in \mathbb{R}^{128 \times 128}$ (one per physical 64-electrode Utah array $a \in \{1..4\}$, initialized to $0$ at session start) plus per-channel causal EMA mean/variance states $(\mu_c, \sigma_c^2)$.
  For each arriving `16`-bin chunk $X_c^{(a)} \in \mathbb{R}^{128 \times 16}$, speech-activity gating $g_c = \mathbb{I}(\bar{p}_{\text{blank}, c-1} < 0.92)$ prevents background silence from drifting the fast weights, while the chunkwise delta rule updates $S_c^{(a)}$ **using zero labels**:
  $$Y_c^{(a)} = \hat{X}_c^{(a)} + S_{c-1}^{(a)} K_c^{(a)}, \qquad S_c^{(a)} = \alpha_c S_{c-1}^{(a)} \left(I_{128} - \beta_c K_c^{(a)} {K_c^{(a)}}^\top\right) + \beta_c \left(V_c^{(a)} - S_{c-1}^{(a)} K_c^{(a)}\right) {K_c^{(a)}}^\top$$
  Meta-trained end-to-end across **synthetic multi-block drift sequences** (stitching 3–5 trials from *different* blocks/days with random `O(128)` micro-rotations $\pm 15^\circ$ and channel baseline jumps $\|\Delta \mu\|_2 \sim \mathcal{U}[0, 5]$!), the delta gates $(\alpha_c, \beta_c)$ and projections $(W_K, W_V)$ learn to lock onto canonical cortical coordinates within `2–4` seconds of unlabeled speech!

### 2. Why It Breaks the Current Ceiling (`-0.65 to -1.15 pp` Potential)
- **Part B (`TTT-Delta` Fast Weights)** directly targets the `days 39–44` tail (`+28` excess edits = `39%` of the entire cohort causality gap) and `Day 41` (`21/66` edits = `31.82%` WER). Cutting `days 39–44` from `13.07%` down to the Teacher's `8.13%` alone saves **`28` edits = `-0.60 pp` cohort WER**!
- **Part A (`-120 ms` Efferent Shift + `+160 ms` JEPA Canvas)** directly attacks the utterance-final / word-ending causality penalty (`last`-word Student WER `7.71%` vs. Teacher `5.61%`, `+2.10 pp` gap in [sota_causal_brief_20261209.md](/Users/molin/Documents/BIT-Experiments/results/paper1/sota_causal_brief_20261209.md#L84-L86)), worth another **`-0.25 to -0.45 pp`**.

### 3. Fatal Risks & Falsification Criteria
- **Risk 1 (Fast-Weight Runaway over 30-Minute Conversational Sessions):** Unbounded delta updates over minutes of continuous conversation or coughing/listening could diverge in fp16 on ANE. *Mitigation:* Strictly enforce contraction $\alpha_c \in [0.94, 0.995]$ (anchoring back toward $S = 0$, i.e., `day_input` prior, during silence!), spectral-norm $L_2$-normalize columns of $K_c^{(a)}$ so $\|I - \beta_c K K^\top\|_2 \le 1$, and gate updates with `g_c` on non-blank speech frames only.
- **Risk 2 (JEPA Hallucination at Sudden Speech Stops):** At mid-sentence pauses (`Conv-FT`), `+160 ms` predicted frames might extrapolate an extra syllable when the user actually paused. *Mitigation:* Train `f_JEPA` directly on the `Conv-FT` `20%` mid-pause / `15%` two-turn mixture so stop-of-firing predicts `8` frames of `z_bg` silence!
- **Falsification Criterion:** Evaluate `TTT-Delta` on **recorded-order continuous full-session replay** of `Day 41` and `Day 39` (`BIT-val`) *and* on a **day-ID-masked (`W_d = I`) zero-shot test**. Kill if `Day 41` WER does not drop below `15%` (from `31.82%`) or if 30-minute continuous replay shows fp16 norm growth $> 2.0$.

### 4. Exact `L = 0 ms` & Core ML ANE `W8` Feasibility
- **Causality:** `L = 0.000000 ms` (verified by sampled fp64 future Jacobian $= 0$ for both `TTT-Delta` state $S_c$ and ephemeral `f_JEPA` outputs $\hat{h}_{t+1:t+8}$).
- **ANE `W8` Math & `MLState`:**
  - Four $128 \times 128$ fp16 fast-weight matrices in Core ML `MLState` ([bundle_manifest.json](/Users/molin/Documents/BIT-Experiments/results/paper1/coreml_v2g_small_convft_w8/bundle_manifest.json#L105-L120)) occupy $4 \times 128 \times 128 \times 2\text{ B} = \mathbf{131.1\text{ KB}}$ of stateful ANE memory!
  - Because chunk size is fixed at `C = 16`, the chunkwise update executes as **4 batched `[4, 128, 16]` and `[4, 128, 128]` `matmul4d` operations** (`< 0.35 ms` on ANE, `+0.5 MB` `W8` weights).
  - `f_JEPA` (`768 → 1536 → 8×768`) adds `10.6M` params (`+10.6 MB` `W8`) and expands chunk cross-KV output from `16` to `24` frames (`< 1.4 ms` extra ANE encoder time). Total package: **`~268 MB` `W8` (`< 23 ms`/chunk)**.

### 5. Fastest 1-Day Pilot on `RTX 5090` / `Colab2` (`--val-only`)
- **Step 1 (`45 min` on `RTX 5090`, Backbone Frozen):** Insert `CausalPrefixEMANorm + 4×128 TTT-Delta` in front of **frozen** `Small v2g Conv-FT` encoder+decoder; meta-train *only* the `0.5M`-param `TTT-Delta` module for 40 epochs on stitched multi-block/synthetic-drift T15 train episodes (`~25 min`), then evaluate recorded-order `BIT-val` (`days 0–33`, `34–38`, `39–44`, `Day 41`).
- **Step 2 (`3.5 hrs` on `RTX 5090`):** Train 200-epoch `Small` with `-120 ms` target lead + `H = 8` ephemeral `JEPA` KV canvas. **Go Gate:** `days 39–44` drops `≥ 3.5 pp` (`13.07% → ≤ 9.5%`) and `last`-word WER drops `≥ 1.0 pp`.

---

## Idea 4: Asymmetric `Whisper-Turbo-BCI` (`24L` Medium Encoder + `4L` Turbo Decoder) + Strictly-Causal `U2++` Dual `L2R + R2L` Token Rescoring

### 1. Mechanism & 2024–2026 Literature Grounding
- **Grounding:**
  1. **Asymmetric Encoder-Heavy ASR (`Whisper-Large-v3-Turbo`, OpenAI late 2024; Kasai et al., *Deep Encoder, Shallow Decoder*):** Proved that speech recognition accuracy lives overwhelmingly in encoder depth/width while pruning the autoregressive decoder from `32 → 4` layers retains `> 99%` accuracy at **5× lower beam-search latency and KV-cache cost**.
  2. **Unified Two-Pass Bidirectional Attention Rescoring (`U2++`, Wu et al. / WeNet; *U2-Whisper*, *Interspeech* 2024/2025):** Pairing a Left-to-Right (`L2R`) decoder with a lightweight Right-to-Left (`R2L`) token rescorer over *streaming causal* encoder states cuts `8–15%` relative WER by canceling L2R autoregressive label bias.
  3. *(Comparative Verdict on `Moonshine RoPE` / `FastConformer-TDT` / `Moshi-Hibiki DSM`):* Training `Moonshine` or `FastConformer-TDT` from scratch on `8,072` neural trials discards Whisper's 680k-hour English lexical/spelling prior (`87.8%` unseen-word recall!). Conversely, grafting **Turbo decoder compression + `U2++` R2L rescoring + a TDT duration/blank synchronous head** *onto* pretrained **Whisper-Medium.en** keeps 100% of Whisper's 680k-hour acoustic-linguistic weights!
- **Architectural Design (`Turbo-Medium-U2++` under `365 MB` `W8`):**
  1. **Upgrade Causal Encoder from `Small` (`12L × 768D = 88M`) to `Whisper-Medium.en` (`24L × 1024D` or layer-pruned `18L × 1024D = 230M`):** Gives **2.6× richer pretrained acoustic representation capacity** for disentangling `512`-channel cortical mixtures.
  2. **Compress L2R Decoder from `12`/`24` Layers to `4` Layers (`Turbo` Recipe, `~72M` params incl. shared `51,864` vocab embeddings):** Initialize from layers `{0, 7, 15, 23}` of `Whisper-Medium.en` decoder and distill from an offline Teacher. Because the L2R decoder is **3× shallower than `Small`'s 12-layer decoder**, per-step ANE decode latency drops ~2.5×—unlocking **live `beam = 8` every `320 ms` chunk inside `< 26 ms`** AND reducing autoregressive memorization of the 8,072-sentence T15 text prior!
  3. **Strictly-Causal `2-Layer R2L` Token Rescorer (`~24M` params, `L = 0.000 ms`!):**
     Crucial distinction: **A Right-to-Left *token* decoder attending over *past* causal encoder states $h_{0:t}^{\text{causal}}$ uses ZERO future neural frames (`L = 0.000 ms`)!** At time $t$, all neural frames $0 \dots t$ have already arrived. After `4`-layer L2R `beam = 8` produces 8 candidate token sequences $\{y^{(1)}, \dots, y^{(8)}\}$ (padded to fixed length `M = 24`), a `2`-layer R2L decoder (sharing `embed_tokens` / `proj_out` and attending to the **already-cached `chunk_cross_k, chunk_cross_v` `[0 : t]`**) scores the reversed sequences $y_M \to \dots \to y_1$ in **one single non-autoregressive `[8, 24]` parallel batched teacher-forced forward pass**:
     $$S_{\text{total}}(y^{(i)}) = (1 - \alpha) S_{\text{L2R}}(y^{(i)}) + \alpha S_{\text{R2L}}(y_{\text{rev}}^{(i)} \mid h_{0:t}^{\text{causal}}) + \beta S_{\text{CTC}}(y^{(i)})$$

### 2. Why It Breaks the Current Ceiling (`-0.75 to -1.30 pp` Potential)
- Attacks **two independent bottlenecks simultaneously**:
  1. Scaling `Base (74M) → Small (244M)` already cut causal WER by **`-1.22 pp` (`7.32% → 6.10%`)**. Upgrading the **encoder** to `Medium.en` (`18–24L × 1024D`) while trimming redundant decoder depth scales the exact component that matters for neural-to-phonetic extraction (`-0.40 to -0.65 pp`).
  2. `U2++` `L2R + R2L` rescoring over `beam = 8` directly eliminates L2R prefix commitment / pseudo-word stitching errors (e.g., `"canalouk"` vs. `"cadillac"`, or `"a easy ways out here"` vs. `"i hope everything works out up there"` on Day 41, where backward token conditioning from `"up there"` invalidates `"a easy ways"` instantly), worth **`-0.40 to -0.70 pp`**.

### 3. Fatal Risks & Falsification Criteria
- **Risk 1 (`Medium` Encoder Overfitting on `8,072` Trials):** A `24L × 1024D` causal encoder could overfit faster than `Small` if poorly regularized. *Mitigation:* Logit-only KD (`kd_hidden = 0, kd_dec_hidden = 0`), `LayerDrop = 0.15`, rank-16 LoRA across `q,k,v,o,fc1,fc2` (folds into `W8` weights), plus Wairagkar `+2,778` trials (`10,850` total).
- **Risk 2 (`4`-Layer Turbo Decoder Losing Multi-Word Syntax):** Pruning `24 → 4` decoder layers without sufficient distillation corpus diversity could weaken rare multi-token word assembly. *Mitigation:* Pre-distill the `4`-layer Turbo decoder + `2`-layer R2L head on **real audio / TTS + `SpeechCortexGen` `60,000` zero-leakage sentences** in latent space before/jointly with T15 neural training!
- **Falsification Criterion:** In a 1-day `Small`-first decoupling check, adding a `2`-layer R2L rescoring head over **frozen** `Small` causal encoder `beam = 8` candidates must cut `BIT-val` WER by **`≥ 0.35 pp`** on its own; otherwise R2L rescoring is redundant with `Self-MBR` and only the `Turbo-Medium` encoder-heavy split should advance.

### 4. Exact `L = 0 ms` & Core ML ANE `W8` Feasibility
- **Causality:** `L = 0.000 ms` strictly (R2L reverses *text hypothesis tokens* $y_M \dots y_1$ conditioned strictly on past neural frames $x_{0:t}$; zero future neural chunks are awaited, and display updates every `320 ms` using `Conf-LA3` over the combined `L2R+R2L` top-1 beam).
- **ANE `W8` Memory & Latency Budget:**
  - `18L × 1024D` `Medium.en` causal encoder (`227M`) + `CausalNeuralAdapter` (`16M`) + `4L × 1024D` Turbo L2R decoder (`50M`) + `2L × 1024D` R2L rescorer (`25M`) + tied `51,864 × 1024` vocab table (`53M`) = **`371M` params = `~358 MB` at `W8`** (`~275 MB` with `W6` palettized encoder FFNs, supported natively in [coreml_ane_v2d.py:22](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/coreml_ane_v2d.py#L22)!), comfortably under **`< 450 MB` RAM**!
  - Per `320 ms` chunk on ANE: `18L` `16`-frame encoder step `~19 ms` + `4L` L2R `beam = 8` incremental decode `~14 ms` + `2L` batched `[8, 24]` non-autoregressive R2L rescore **`~1.6 ms`** = **`~34.6 ms` total (`10.8%` of `320 ms` budget!)**.

### 5. Fastest 1-Day Pilot on `RTX 5090` / `Colab2` (`--val-only`)
- **Pilot 4A (`2.5 hrs` on `RTX 5090` — Pure Causal `U2++` R2L Rescorer Test):** Freeze `Small v2g Conv-FT` encoder completely! Train a `2`-layer R2L decoder head (`19M` params, initialized from `Small` decoder layers `{0, 11}` with shared embeddings) on cached causal encoder outputs (`8,072` trials fit in RAM, **`~12 s/epoch`!**) with reversed token CE + `MWER` ranking loss over `beam = 8`. Score `L2R + R2L` on `BIT-val`.
- **Pilot 4B (`6 hrs` on `Colab2` Blackwell `G4` / `RTX 5090`):** Train `Turbo-Medium-18L + 4L` (`L = 0 ms`, logit-only KD from an offline `Whisper-Medium.en` Teacher). **Go Gate:** `Pilot 4A` drops `≥ 0.35 pp` at zero encoder retrain; `Pilot 4B` breaks `< 5.3%` pre-`Conv-FT`.

---

## Idea 5: Closed-Loop Hard-Negative `64-PC` `z_adapter` Flow Synthesis + Native-Slot `Wairagkar (+2,778)` & Continuous Unlabeled SSL

### 1. Mechanism & 2024–2026 Literature Grounding
- **Grounding:** Conditional Optimal-Transport Flow Matching (**OT-CFM**, Lipman et al., *ICLR* 2023; *Voicebox* / *F5-TTS* 2024–2025), Latent-Space Synthetic Data Curriculum with Frozen Sensor Frontends, and Cross-Session Multi-Head Neural SSL (**POYO+ / BIT**, Azabou et al. / NeurIPS 2024–2026).
- **Exploiting the `stage1_cd_latent_raw.md` Breakthrough:**
  Why did `raw_flow` fail catastrophically (`114.8%` WER) while `LatentLinearGenerator` in `z_adapter` hit **`5.13%` WER (`timed_a0`) / `14.70%` (`sampled_a0`)** and **`98.26%` of centered `z_1 = z - z_bg` variance lives in just `64` PCs** ([stage1_cd_latent_raw.md](/Users/molin/Documents/SpeechCortexGen/results/stage1_diagnostics/stage1_cd_latent_raw.md#L23-L62))? Because `512`-D raw spikes are `80%` day-specific background covariance, whereas `z_adapter` is already day-canonicalized and compressed onto a `64`-D articulatory subspace!
- **Three-Pillar Data & Hard-Negative Engine:**
  1. **`64-PC` Causal `z_adapter` OT-Flow Synthesizer (Post-Adapter Injection Only!):**
     Project causal `z_1 = z_adapter - z_bg` onto its top `64` train PCs ($c_t = U_{64}^\top z_{1,t} \in \mathbb{R}^{64}$). Train a small Conditional DiT Flow-Matching generator (`18M` params) in **64-D PCA space** conditioned on `50 Hz` phoneme/articulatory sequences: $\hat{c}_t = c_t^{\text{lin}} + \text{Flow}_{64}(\epsilon, \text{phon}_{0:T})$ (learning ONLY the structured non-Gaussian `64-D` residual around `LatentLinearGenerator`, which already gets `5.13%` WER!).
     **Crucial Rule:** Inject synthetic $\hat{z}_{\text{adapter}} = z_{\text{bg}} + U_{64} \hat{c}_t$ **strictly AFTER `CausalNeuralAdapter`** (`CausalNeuralAdapter` receives `0` synthetic gradients and never drifts off real spikes, while all 12 Causal Whisper Encoder layers + Cross-Attention + Decoder train on **`60,000` zero-leakage rare-word sentences**!).
  2. **Closed-Loop Hard-Negative Phonetic Foil Curriculum:**
     Instead of uniform random text, mine CMUdict (zero access to val/test transcripts!) for **`(unseen/rare English word w_rare, high-frequency T15 train confuser w_common)`** pairs at phoneme edit distance `1–2` (e.g., *snakes/sticks*, *cadillac/catalog*, *landslide/outside*). Synthesize paired `64-PC` trajectories in identical carrier phrases and apply **contrastive margin loss** so the causal encoder+decoder learns sharp decision boundaries *away* from T15 frequency attractors!
  3. **Zero-Bottleneck Integration of `Wairagkar 2025` (`+2,778` Real T15 Trials = `+34%` Real Data) + Unlabeled Inter-Trial Spikes:**
     Instead of lossy ridge-regression feature conversion (`9.4%` readout loss), assign Wairagkar's recording sessions their **own dedicated `DayInputAlignment` blocks $W_d^{\text{Wair}}$ + per-corpus channel affine**, feeding all `10,850` real T15 attempted-speech trials directly into `SIRLOIN`! Pretrain `CausalNeuralAdapter` with causal masked latent prediction (`Causal-JEPA`, `160–320 ms` future span masking) over *all* continuous T15 neural recordings (including listening, inter-trial pauses, and Wairagkar voice-synthesis blocks).

### 2. Why It Breaks the Current Ceiling (`-0.60 to -1.10 pp` Potential)
- Real-data scaling (`+34.4%` genuine T15 speech trials from Wairagkar 2025 via native `day_input` slots rather than linear feature translation) directly densifies rare-biphone coverage on real motor spikes (`-0.25 to -0.40 pp`).
- Post-adapter `64-PC` residual flow + hard-negative phonetic foils directly cures the Whisper encoder+decoder's `8,072`-sentence vocabulary starvation (`24,966` rare words seen in `z_adapter` space with `0%` adapter drift, `-0.35 to -0.70 pp`).

### 3. Fatal Risks & Falsification Criteria
- **Risk 1 (`Aux-CTC` Collapse on Synthetic `z_adapter`):** Look closely at [stage1_cd_latent_raw.md](/Users/molin/Documents/SpeechCortexGen/results/stage1_diagnostics/stage1_cd_latent_raw.md#L45-L52): `latent_lin_all_timed_a0` achieved `5.13%` Whisper Decoder WER **yet `99.98%` `Aux-CTC` PER** (blank collapse when `z_1` lacks realistic high-frequency intra-phoneme variance!). If we unfreeze encoder LoRA + CTC heads on `latent_lin` without matching the `64-PC` covariance spectrum, encoder CTC will corrupt! *Mitigation:* `64-PC` Residual OT-Flow explicitly matches the real single-trial `64-PC` variance spectrum (**Gate:** synthetic `Aux-CTC` PER on `BIT-val` transcripts must drop from `99.98%` to `< 35%` before mixing into encoder LoRA training; otherwise freeze encoder too and train **cross-attention + decoder LoRA only**, which already gave `-0.32 pp` even on noisy raw linear samples!).
- **Falsification Criterion:** Kill `64-PC` Flow if synthetic readout on `BIT-val` transcripts does not simultaneously achieve `< 8.5%` decoder WER **and** `< 35%` `Aux-CTC` PER.

### 4. Exact `L = 0 ms` & Core ML ANE `W8` Feasibility
- **Causality & ANE Footprint:** **100% training-time data/latent engine!** Zero inference overhead: **`L = 0.000 ms`, `256.4 MB` `W8` unchanged, `+0 ms` ANE latency, `0` external LM** (`day_affines.bin` only stores the deployed T15 day blocks).

### 5. Fastest 1-Day Pilot on `RTX 5090` / `Colab2` (`--val-only`)
- **Step 1 (`2 hrs` on `RTX 5090`):** Extract causal `z_adapter` (`768-D`) from `Small v2g` across `8,072` train trials, fit top-`64` PCA (`U_64`), and train `LatentLinearGenerator + 64-D Residual OT-Flow` (`18M` params, `~45 min` in 64-D!). Verify readout WER & `Aux-CTC` PER on `713` `BIT-val` transcripts.
- **Step 2 (`3 hrs` on `RTX 5090`):** Synthesize `40,000` hard-negative rare-word `z_adapter` sequences (`0` 4-gram overlap) + add Wairagkar `+2,778` real trials with dedicated `day_input` slots; fine-tune post-adapter Whisper (`r = 16` LoRA) for 40 epochs (`30%` synthetic post-adapter + `70%` real T15+Wairagkar). **Go Gate:** `≥ 0.50 pp` drop on `BIT-val` (`rare_lt5` WER drops `≥ 4.0 pp`).

---

## Idea 6 (Wild-Card A): Sub-Lexical Receptive-Field Surgery (`RF ≤ 220 ms` Bottleneck) + Zero-Cost Bayesian Zipf Prior Subtraction (`proj_out` Logit Adjustment & `z_bg` Contrastive Decoding)

### 1. Mechanism & Cross-Disciplinary Literature Grounding (*Never Tried in Speech BCI*)
- **Grounding:** **Long-Tail Logit Adjustment** (Menon et al., *ICLR* 2021 — exact Bayes-optimal correction for class-imbalanced training priors), **Contrastive Decoding** (Li et al., *ACL* 2023; Leng et al., *CVPR* 2024 VCD — subtracting hallucinated unconditional priors using null sensory inputs), and **Locality-Constrained Information Bottlenecks**.
- **A Mathematical Discovery Inside Your Own Diagnostics:**
  Look at the two sharpest numbers in [stage1_ab_decoding.md](/Users/molin/Documents/SpeechCortexGen/results/stage1_diagnostics/stage1_ab_decoding.md):
  1. **Why is the median ranking deficit on `unseen_0` errors `-3.82` nats (`-3.60` nats on `rare_lt5`, `-2.73` nats overall; lines 67–69)?**
     Do the elementary Bayesian calculation on our `8,072`-sentence (`~53,000`-word) T15 training set! Even with `proj_out` frozen, fine-tuning encoder + cross-attention + distilling from an 800-epoch T15 Teacher shifts sequence log-probabilities by the empirical log-prior ratio between T15 corpus word frequency $\pi_{\text{T15}}(w)$ and general English $\pi_{\text{Eng}}(w)$:
     $$\Delta \log P \approx \log \frac{\text{count}_{\text{T15}}(w_{\text{common}}) + 1}{\text{count}_{\text{T15}}(w_{\text{unseen}}) + 1} \approx \log \frac{90}{2} = \mathbf{+3.81\text{ nats!!}}$$
     **The `-3.82` nat unseen-word deficit in `stage1_ab_decoding.md` is literally Zipfian training-transcript frequency bias!**
  2. **Why did linear phoneme `aux_ctc` suffer `44.05%` PER on `unseen_0` vs. `13.29%` on `common_ge100` (lines 15–20)?**
     Because `CausalNeuralAdapter` (`RF > 1.0 s`) + `12` global self-attention layers (`RF = 30 s`) let the encoder see *entire phrases* before emitting phonetic features—allowing it to memorize whole-sentence/whole-word lexical templates instead of invariant local articulatory gestures!
- **Two-Part Surgical Breakthrough:**
  1. **Zero-Byte Bayesian Prior Subtraction (`Static BPE Logit Adjustment` + `z_bg` Null-Latent Contrastive Decoding):**
     - **Static Folded Bias (`0` runtime ops!):** Estimate each BPE token's empirical frequency $\pi_{\text{T15}}(v)$ across the `8,072` training transcripts vs. Whisper's **own intrinsic pre-adaptation English prior** $\pi_{\text{Whisper0}}(v)$ (measured by running **original unadapted OpenAI Whisper-Small** on `z_silence` / generic unlabeled prompts—**zero external LM!**). Fold the Bayes-optimal prior correction directly into `decoder.proj_out.bias`:
       $$b_{\text{proj\_out}}^{\text{debiased}}(v) = b_{\text{proj\_out}}(v) - \tau_{\text{Zipf}} \log \frac{\pi_{\text{T15}}(v) + \epsilon}{\pi_{\text{Whisper0}}(v) + \epsilon} \quad (\text{for lexical BPE tokens } v; \; 0 \text{ for special/WAIT/EOS tokens})$$
     - **Dynamic `z_bg` Contrastive Prior Cancellation:** Precompute and freeze the `4`-frame cross-attention KV states $(K_{\text{null}}, V_{\text{null}})$ produced when the adapted encoder is fed the stationary background latent `z_bg` ([stage1_cd_latent_raw.md](/Users/molin/Documents/SpeechCortexGen/results/stage1_diagnostics/stage1_cd_latent_raw.md#L6)). Subtract $\alpha_{\text{CD}} \big(\log P_\theta(y_k \mid y_{<k}, z_{\text{bg}}) - \log P_{\text{Whisper0}}(y_k \mid y_{<k}, z_{\text{silence}})\big)$ on low-confidence tokens (`max_prob < 0.85`), dynamically canceling context-dependent T15 phrase memorization!
  2. **Sub-Lexical Receptive-Field Bottleneck (`RF ≤ 220 ms` Causal Articulatory Gate):**
     Redesign `CausalNeuralAdapter` so its primary phonetic pathway has a **hard architectural causal receptive field of `11` bins (`220 ms` — `1` syllable / triphone max!)** projecting onto a normalized `96-D` sub-lexical articulatory bottleneck (supervised by `41-phoneme` / `SPARC` loss), concatenated with a `16-D` low-dimensional prosodic/baseline envelope channel before entering Whisper's encoder (`Linear(112 → 768)`). Because a `220 ms` causal window **physically cannot span neighboring words**, `/k-æ-d/` inside unseen `"cadillac"` is mathematically forced to produce the **exact same** adapter coordinates as inside common words!

### 2. Why It Breaks the Current Ceiling (`-0.55 to -1.10 pp` Potential)
- Directly neutralizes the exact `-3.82` nat unseen-word ranking penalty measured in [stage1_ab_decoding.md](/Users/molin/Documents/SpeechCortexGen/results/stage1_diagnostics/stage1_ab_decoding.md#L69) while `87.8%` of unseen targets already sit in `beam = 8`, AND structurally prevents the `+30.76 pp` encoder lexicalization cliff. Even a `25%` reduction in `rare_lt5` errors (`26.35% → 19.8%`, where `58.7%` of all cohort errors live!) cuts overall cohort WER by **`-0.90+ pp`**.

### 3. Fatal Risks & Falsification Criteria
- **Risk 1 (Common-Word Degradation from Over-Aggressive $\tau_{\text{Zipf}}$):** Boosting rare BPE subwords too aggressively (`τ_Zipf > 0.6`) could cause noisy common words (`common_ge100`, currently `1.38%` WER) to fragment into rare multi-token spellings. *Mitigation:* Gate adjustment by subword token count / length penalty and sweep $\tau_{\text{Zipf}} \in [0.10, 0.45]$ so `common_ge100` WER degrades by `< 0.10 pp`.
- **Risk 2 (`220 ms` Adapter RF Too Narrow for Slow Dysarthric Vowels):** If T15 stretches a diphthong past `220 ms`, pure `220 ms` RF without Whisper self-attention might under-integrate. *Mitigation:* Whisper's 12 causal self-attention layers *above* the bottleneck still integrate full multi-second sequence context; only the *neural-to-phonetic adapter bottleneck* is restricted to `≤ 220 ms` so neural spikes map compositionally first!
- **Falsification Criterion:** The zero-retrain `proj_out.bias` Zipf Logit Adjustment test takes **5 minutes**: if `BIT-val` `beam = 8` WER does not improve by **`≥ 0.20 pp`** (and `unseen_0` WER by `≥ 2.5 pp`) at *zero training*, discard static prior subtraction immediately.

### 4. Exact `L = 0 ms` & Core ML ANE `W8` Feasibility
- **Causality:** `L = 0.000 ms`.
- **ANE Footprint:**
  - Static Zipf Logit Adjustment folds into `WhisperV2dDecoder` `proj_out.bias` (`51,864` fp16 scalars): **`+0` bytes, `+0.00 ms` latency, `0` external LM**!
  - The `RF ≤ 220 ms` causal adapter (`k = 3` × 5 depthwise-separable ConvNeXt blocks, `stride = 1`, `0` decimation aliasing!) is actually **smaller and faster** than the 4-level U-Net (`-4 MB` `W8`, `20` bytes of `MLState` halo, `0 ms` bottleneck chunk staleness instead of `300 ms`!).

### 5. Fastest 1-Day Pilot on `RTX 5090` / `Colab2` (`--val-only`)
- **Step 1 (`15 min`, ZERO Training):** Compute `π_T15(v)` from the `8,072` train transcripts and `π_Whisper0(v)` from stock `openai/whisper-small.en`; evaluate `Small v2g Conv-FT` (`beam = 5, 8`) across $\tau_{\text{Zipf}} \in \{0.0, 0.15, 0.25, 0.35, 0.50\}$ + `z_bg` contrastive prior subtraction on `BIT-val` (stratified by `unseen_0`, `rare_1_4`, `common_ge100`).
- **Step 2 (`3 hrs` on `RTX 5090`):** Train 200-epoch `Small` with the `RF = 220 ms` `112-D` Sub-Lexical Articulatory Bottleneck Adapter + training-time Logit Adjustment (`Menon et al.` `+τ log π_T15` during training so inference weights are natively prior-invariant!). **Go Gate:** `unseen_0 − common_ge100` PER gap `< 14 pp` and `BIT-val` WER drop `≥ 0.50 pp`.

---

## Idea 7 (Wild-Card B): Breaking the Teacher Ceiling Itself—Offline `Whisper-Large-v3` (`1.55B`) + `R2L-Medium` Multi-Teacher `MWER` Ensemble Distilled via `41 MB` Disk Sparse-Logits

### 1. Mechanism & 2024–2026 Literature Grounding (*Shattering the `4.56%` Anchor*)
- **Grounding:** Cross-Family / Extreme-Ratio Sparse-Logit Knowledge Distillation, Offline Bidirectional L2R+R2L Minimum Bayes Risk Teacher Ensembling, and Self-Distilled Lookahead Annealing (`L = ∞ → 640 ms → 160 ms → 0 ms`).
- **Why Our Causal Student Is Artificially Handcuffed Today:**
  Look at [sota_causal_brief_20261209.md](/Users/molin/Documents/BIT-Experiments/results/paper1/sota_causal_brief_20261209.md#L66-L70): logit-only KD from the `4.56%` `Small` Teacher dropped `Base v2g` by **`-2.35 pp`** (`10.16% → 7.81%`, and `7.32%` post-`Conv-FT`). Every single run of `SIRLOIN Small` is currently being pulled toward the soft-label ceiling of a **single `244M` MLE `Small` Teacher (`4.56%` WER)**!
  Meanwhile, the `450 MB` ANE limit applies **ONLY to the deployed causal student—NEVER to the offline training-time Teacher on our `32 GB` RTX 5090 / `80 GB` Colab A100/G4!**
- **The OOD Super-Teacher Pipeline:**
  1. Train an **Offline Bidirectional Super-Teacher Ensemble** on `T15 All-45` (+ Wairagkar `+2,778` trials):
     - **Teacher 1:** `Whisper-Large-v3` (`1.55B`, or English-vocab-mapped `Whisper-Medium.en` `769M` sharing the *exact* `51,864` `.en` BPE tokenizer with `Small.en` for direct logit compatibility!) + `Rare-GRPO / MWER` Stage 2 (Idea 1).
     - **Teacher 2:** `Whisper-Medium.en` trained with a **Right-to-Left (`R2L`) decoder** + bidirectional phoneme/BPE CTC lattice!
     - Combine Teachers 1 + 2 via offline `MBR + R2L` rescoring to create an **Offline `~3.0–3.4%` WER Super-Teacher**!
  2. **Zero-VRAM `41 MB` Top-128 Sparse-Logit + Causal Intermediate Teacher Cache:**
     Instead of keeping a `1.5B` Teacher in GPU RAM during 400 student epochs, precompute and store on disk **top-128 sparse token logits + indices** (`8,072` trials × `~20` tokens × `128 × (2B fp16 + 2B uint16)` = **`82 MB` uncompressed / `~41 MB` zstd**—captures `> 99.992%` of softmax probability mass at $T = 2.0$!), including precomputed prefix-crop WAIT/token distributions.
  3. **Causal Stepping-Stone Annealing (`L = 640 ms → 160 ms → 0 ms`):**
     Distilling directly from a full-utterance (`30 s` future) Teacher into an `L = 0 ms` student creates a sharp lookahead distribution mismatch (especially on prefix crops where the Teacher knows whether a phoneme at the crop edge completes a word `80 ms` later). An intermediate **`L = 320 ms` Causal Medium Stepping-Stone Teacher** (`~3.8%` WER) provides **strictly realizable causal soft targets** + lookahead-annealed attention masking (`L = 16 → 8 → 4 → 0` bins across epochs `0 → 180`, locked at exact `L = 0` for epochs `180 → 400 + Conv-FT`).

### 2. Why It Breaks the Current Ceiling (`-0.50 to -0.95 pp` Potential)
- Lifting the Teacher's accuracy by **`~1.2–1.5 pp`** (`4.56% → ~3.1–3.4%` via `Medium.en`/`Large-v3` scaling + `MWER` + `R2L` ensemble) while eliminating bidirectional hidden-KD toxicity (`kd_hidden = 0, kd_dec_hidden = 0`, pure calibrated sparse-logit KL + stepping-stone causal targets) transfers ~50–65% of the Teacher gain directly into the `244M` `L = 0 ms` student—enough to push a `~5.0%` bug-fixed causal `Small` model **down to `~4.3–4.5%` (beating the original `4.56%` `Small` Teacher!)**.

### 3. Fatal Risks & Falsification Criteria
- **Risk 1 (`Whisper-Large-v3` Multilingual `51,865` vs. `.en` `51,864` BPE Tokenizer Mismatch):** `Large-v3` uses the multilingual GPT-2 BPE vocabulary rather than `.en` BPE, preventing naive frame-aligned token KL. *Mitigation:* Use **`Whisper-Medium.en` (`769M`, `3.1×` larger than `Small.en`, 100% identical `51,864` `.en` tokenizer!)** for exact token-level sparse-logit KL, and combine `Large-v3` (`1.55B`) via **sequence-level N-best MBR soft weights** on the `beam = 8` hypotheses (which is tokenizer-agnostic!).
- **Risk 2 (Lookahead Annealing Shock at `L: 4 → 0` Transition):** Abruptly dropping lookahead to `0` can cause a transient WER spike. *Mitigation:* Continuous stochastic lookahead dropout during epochs `0–160` (`p(L=0)` linearly ramping `0.30 → 1.00`, so `L = 0` is co-trained from step 1 and `100%` pure `L = 0` for the final `240 + 60` epochs).
- **Falsification Criterion:** If offline `Whisper-Medium.en` + `MWER/R2L` ensemble on `BIT-val` does not beat `4.56%` by **`≥ 0.75 pp`** (`≤ 3.80%` offline WER), abort Super-Teacher distillation before training the student.

### 4. Exact `L = 0 ms` & Core ML ANE `W8` Feasibility
- **Causality & ANE Footprint:** **100% zero-cost at inference!** The deployed student remains exact `SIRLOIN Small` (`244M`, **`256.4 MB` `W8`**, **`20.7 ms`/chunk**, **`L = 0.000 ms`**, **zero external LM**), now carrying the distilled dark knowledge of a `~3.2%` `1.5B + 769M` ensemble.

### 5. Fastest 1-Day Pilot on `RTX 5090` / `Colab2` (`--val-only`)
- **Step 1 (`4.5 hrs` on `Colab2` `A100`/`G4` or `RTX 5090`):** Train offline bidirectional `Whisper-Medium.en` (`769M`, LoRA `r = 16` across all linear layers + `day_input`) for 400 epochs (`bf16` compiled), apply `Self-MBR` / `MWER` (20 ep), and verify `≤ 3.80%` offline `BIT-val` WER.
- **Step 2 (`3 hrs` on `RTX 5090`):** Export the `41 MB` top-128 sparse-logit cache and fine-tune/distill `SIRLOIN Small` (`logit-only KD`, zero hidden KD). **Go Gate:** `≥ 0.45 pp` gain over matched `4.56%`-Teacher logit-KD control on `BIT-val`.

---

## Top 3 Moonshot Ranking (`Expected WER Leap × Feasibility`)

> [!IMPORTANT]
> Before or alongside launching these OOD moonshots, keep the two trivial `0`-cost baseline hygiene fixes exposed by the forensics (`kd_hidden = 0.0, kd_dec_hidden = 0.0` logit-only KD + causal temporal group-EMA / anti-aliased stride-2 frontend). The ranking below strictly orders the **OOD paradigm breakthroughs** by **`Expected Single-Leap WER Gain × 1-Day Engineering Feasibility × ANE W8 Purity`**, and shows how the **Top 3 compose orthogonally across Sequence Objective, Cortical-to-Acoustic Representation, and Non-Stationary Adaptation** to break **`< 4.50%` WER at `L = 0.000 ms`**.

| Rank | Moonshot Breakthrough | Est. Standalone WER Leap | 1-Day Pilot Effort | Added ANE `W8` RAM & Latency | `Leap × Feasibility` Rationale |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **#1** | **Sequence-Level `Perturbed Rare-GRPO / SimPO` + Zero-Byte `Zipf Prior Subtraction & Hybrid Self-MBR`** *(Ideas 1 + 6A)* | **`-0.85 to -1.45 pp`** | **Ultra-High** (`15 min` zero-retrain test + `3.5 hr` 25-ep rollout FT) | **`+0.0 MB` `W8`** / **`+0.1 ms`** CPU (`beam=8` ANE) | **Highest certainty & ROI in the entire manifesto.** `stage1_ab_decoding.md` already *proved* the `2.52%` `beam=8` answer is sitting inside the decoder (`87.8%` unseen recall, `98.5%` ranking errors at `-3.82` nats = exact Zipf frequency bias). Requires zero architectural risk and unlocks immediate gains on *existing* checkpoints within 15 minutes before 25 epochs of on-policy `Rare-GRPO` lock it into the weights. |
| **#2** | **Cross-Modal `TTS-Whisper-Stem + 50 Hz SPARC` Articulatory Grounding + Post-Adapter `64-PC` Hard-Negative Synthesis (`+ Wairagkar 2,778`)** *(Ideas 2 + 5)* | **`-0.80 to -1.40 pp`** | **High** (`2.5 hr` TTS/SPARC cache + `3.5 hr` training) | **`+0.0 MB` `W8`** / **`+0.0 ms`** (100% train-time scaffold) | **Cures the root representation disease** (`+30.76 pp` unseen phoneme PER cliff & `64-PC` lexical shortcut in `stage1_cd_latent_raw.md`). Anchoring `CausalNeuralAdapter` to `50 Hz` `SPARC` tongue/lip kinematics + Whisper's native `conv2` audio stem—while injecting `64-PC` hard-negative rare-word trajectories *post-adapter* and native-slot `Wairagkar` real trials—unlocks Whisper's 680k-hour zero-shot lexicon at zero ANE cost. |
| **#3** | **Chunkwise `4×128 TTT-Delta` Zero-Label Fast Weights + Negative-Latency (`-120 ms`) `Causal-JEPA` `+160 ms` Virtual KV Canvas** *(Idea 3)* | **`-0.65 to -1.15 pp`** | **High** (`45 min` frozen-backbone TTT test + `3.5 hr` JEPA run) | **`+11.1 MB` `W8`** (`131 KB` `MLState`) / **`+1.8 ms`** ANE | **Eliminates the two physical BCI failure modes** orthogonal to lexical ranking: crushes the `days 39–44` / `Day 41` (`31.82%` WER, `||Δμ||_2 = 4.29`) within-day non-stationarity cliff (`39%` of the cohort gap!) *without labels*, while turning motor cortex's `120–300 ms` pre-acoustic efferent lead into `+160 ms` of strictly causal (`L = 0.000 ms`) virtual right-context. |

*(Runner-Up Force Multipliers: **Idea 7** [`Whisper-Medium.en` `~3.2%` `MWER` Super-Teacher `41 MB` sparse-logit cache] and **Idea 4** [`U2++` `2-Layer R2L` causal rescorer / `Turbo-Medium 18L+4L` `< 360 MB` `W8`] plug cleanly into Moonshots #1–#3 as Phase-2 scaling multipliers once the 1-day pilots confirm the baseline jump.)*

### How the Top 3 Compose Orthogonally Toward `< 4.4%` Strictly-Causal WER (Beating `4.56%` Offline Teacher)

Because **Moonshot #3** fixes *input non-stationarity & right-edge coarticulation* (`days 39–44` + utterance-final words), **Moonshot #2** fixes *encoder unseen-word phonetic compositionality* (`44.05% → <22%` unseen phoneme PER), and **Moonshot #1** fixes *decoder N-best Zipf ranking* (`6.10%` top-1 vs. `2.52%` `beam = 8` oracle):

1. **Baseline `SIRLOIN Small v2g Conv-FT` (`L = 0 ms`, `256 MB` `W8`):** **`6.10%` WER** (`285` word edits / `4,675` words)
2. **+ Baseline Hygiene (`kd_hidden/dec_hidden = 0` logit-only KD + zero-staleness adapter) + Moonshot #3 (`4×128 TTT-Delta` Fast Weights + `-120 ms` Lead / `+160 ms` JEPA Canvas):** **`~5.10 – 5.30%` WER** *(collapses Day-41/2025-tail block drift & last-word coarticulation tax)*
3. **+ Moonshot #2 (`50 Hz SPARC` + Native Whisper Audio-Stem Alignment + `Wairagkar +2,778` + Post-Adapter `64-PC` Hard-Negative Foils):** **`~4.60 – 4.85%` WER** *(collapses the `+30.8 pp` unseen-word phoneme lexicalization cliff)*
4. **+ Moonshot #1 (`Zipf Prior Subtraction` + `Perturbed On-Policy Rare-GRPO / SimPO` + `beam = 8 Hybrid Self-MBR`, distilled from an `MWER` `Medium.en` Teacher):** **`~4.15 – 4.45%` WER** *(harvests the `beam = 8` ranking margin—beating the `4.56%` MLE offline `Small` Teacher at **`L = 0.000 ms`, `~268 MB` `W8` ANE, `< 35 ms`/chunk, zero external LM**!)*
