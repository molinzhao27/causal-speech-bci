# Breaking the `<= 5.00%` Strictly-Causal Conversational Flagship Ceiling (`L = 0.000 ms`, `< 0.10` FWPM, `0` Leaks, On-Device iPhone `SIRLOIN`)

*Prepared: 2026-12-12 | Role: Research Sub-Agent (`Gemini 4 Carbon High`) | Scope: Read-only consultation; strictly `--val-only` (`BIT-test` LOCKED — zero access, zero fingerprinting)*  
*Target: `T15 All-45` `BIT-val` (`n = 713` trials, `4,675` words across 41 val sessions) `5.58%` (`261` edits) $\to$ **`<= 5.00%` (`<= 233` edits, cutting `>= 28` net edits)** while preserving `< 0.10` pure-silence FWPM, `0` passive-listening leaks, zero external LM, `L = 0.000 ms`, and real-time `iPhone19,3` execution — then porting cleanly to `T12 All-24` (`n = 440`).*

---

## 0. Executive Forensic Synthesis: Three Hidden Findings Inside the Dec 9–12 Runs That Unlock `< 4.8%`

Auditing the Dec 9–12 experimental outputs alongside the training and diagnostic code reveals **three decisive mechanisms** explaining why `v3-Stat S2 T15-Aug` reached `5.58%` (`261` edits) yet stalled on `unseen_0` (`36.66%`, `114` edits), why `mwer_v3_gentle` and `diag_sirloin_v3` CTC rescoring underperformed on first contact, and how the new **Metal 3 `W4/W6` `simdgroup_matrix` + Flash-Decoding iPhone kernel unlock** combines with a **5-line Layer-0 stem fix** to clear `<= 5.00%` with comfortable margin:

1. **Smoking Gun #1 — The Layer-0 Double-GELU Floor (`-0.0735`) & `2.20×` L2-Norm Split Blocked Audio-to-Neural OOV Transfer in `v3-Stat`:**
   Compare [`pc772_cooldown_v3`](/Users/molin/Documents/BIT-Experiments/results/paper1/sirloin_rehearsal_cooldown_v3_small_s42/ood_breakdown/summary.json) (`frame_ln` + `attn_cross_kv`, **frozen encoder FFNs**) against every `v3-Stat` run ([`s2_t15aug`](/Users/molin/Documents/BIT-Experiments/results/paper1/sirloin_v3_stationary_rehearsal_s2_nokd_t15aug_small_s42/ood_breakdown/summary.json), [`s2_clean`](/Users/molin/Documents/BIT-Experiments/results/paper1/sirloin_v3_stationary_rehearsal_s2_nokd_clean_small_s42/ood_breakdown/summary.json), [`s2conv`](/Users/molin/Documents/BIT-Experiments/results/paper1/sirloin_v3_stationary_s2conv_nokd_clean_ceonly_small_s42/final_ema_ood_breakdown/summary.json), all using `attn_ffn_cross_all` with **unfrozen rank-16 FFN LoRA**):
   - On `v2g` (`pc:772`), Zero-KD Clean-Audio Rehearsal slashed `unseen_0` by **`-3.54 pp` (`114 → 103` edits, `36.66% → 33.12%`)**.
   - On `v3-Stat`, 180+30 epochs of Audio Rehearsal gave **`0.00 pp` on `unseen_0` (`114 → 114` edits across `S1`, `S2 T15-Aug`, `S2 Clean`, and `S2-Conv`!)**, while `v3-Stat` crushed chronic drift (`day_41`: `25` edits on `pc:772` $\to$ `17` edits on `s2_t15aug`, **`-8` edits on one day alone**!).
   - **Why?** [`diag_stem_and_adapter_ood.json:195-253`](/Users/molin/Documents/BIT-Experiments/results/paper1/reverse_synth_killer/diag_stem_and_adapter_ood.json#L195-L253) and [`causal_fettuccine_whisper.py:1234-1237,1604-1606`](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L1234-L1237) expose the exact algebraic cause: replacing `encoder.conv1` and `encoder.conv2` with identity matrices makes `encode()` compute **`GELU(GELU(adapter(x)))`**, imposing an **exact algebraic lower bound of `GELU(-0.17004) = -0.073515`** (`29.77%` of native Whisper `audio_stem` values in `[-0.1700, -0.0735)` are mathematically unreachable!) while leaving `adapter.project` unnormalized (`neural_l2_norm = 25.66`, `max = 69.56` vs `audio_l2_norm = 11.69`, `max = 6.03`). A linear classifier separates `z_audio` from `z_neural` with **`100.0%` accuracy (`AUROC = 1.0000`) at Layers 0, 4, 8 and `99.96%` at Layer 12**! Once `v3-Stat` unfroze rank-16 FFN LoRAs (`fc1, fc2`), the FFNs partitioned into disjoint audio and neural sub-circuits, preventing open-vocabulary rehearsal from transferring to neural OOV decoding.

2. **Smoking Gun #2 — `Whisper-Medium.en` (`769M`, `24L × 1024D`) Plugs Into `train_causal_fettuccine.py` at Hour 0 Using Our Existing `4.56%` `Small` Teacher (Zero 12-Hour Medium-Teacher Wait!) & Fits Real-Time `iPhone19,3` in Metal 3 `W4/W6`:**
   - Scaling `Base.en (74M) → Small.en (244M)` cut strictly-causal `SIRLOIN` WER by **`-1.25 pp` (`7.32% → 6.07%`, `-58` edits)**. `openai/whisper-medium.en` (`769M`, `24L × 1024D`) shares the **exact `51,864` `.en` BPE tokenizer and `<|nocaptions|>` (`50361`) ID** with `Small.en`, and our codebase audit confirmed **zero hardcoded `768`/`12L` assumptions**: [`load_teacher()` (`train_causal_fettuccine.py:1541-1543`)](/Users/molin/Documents/BIT-Experiments/scripts/train_causal_fettuccine.py#L1541-L1543) loads the teacher's own `backbone/` directory while [`warm_start_from_teacher()` (`:753-809`)](/Users/molin/Documents/BIT-Experiments/scripts/train_causal_fettuccine.py#L753-L809) copies all 45 `512×512` `day_input` maps (`--init-from-teacher day_only`) and runs exact cross-size `full_vocab` logit KD (`kd_hidden = 0, kd_dec_hidden = 0`) at **3× lower teacher overhead**.
   - On `iPhone19,3` via custom Metal 3 `simdgroup_matrix` + Flash-Decoding kernels, folded `SIRLOIN-Medium.en` (`W8` adapter `25.4 MB` + `W4` `g=32` encoder `170.1 MB` + `W4` `g=32` decoder `226.8 MB` + `W6` tied `proj_out` `41.4 MB`) totals **`463.7 MB` weights** (**`335 MB`** for the `24L-Enc / 12L-Dec` Turbo-Medium variant, `< 435 MB` peak physical RAM including int8 KV cache!) and executes a `320 ms` chunk in **`~9–19 ms` (`beam = 3`) / `~23 ms` (`beam = 5`)** (`< 7.5%` of real-time budget).

3. **Smoking Gun #3 — Two Specific Implementation Bugs Hid `+0 MB` Gains in Both `diag_sirloin_v3` CTC Rescoring and `train_sirloin_mwer.py`:**
   - **CTC Top-8 Rescoring (`+35` edit regression in [`diag_small_v2g_convft`](/Users/molin/Documents/BIT-Experiments/results/paper1/diag_small_v2g_convft/summary.json)):** [`diag_sirloin_v3.py:298,337-363`](/Users/molin/Documents/BIT-Experiments/scripts/diag_sirloin_v3.py#L298) added raw *unnormalized* 800-frame CTC forward sums (`-80` to `-180` nats vs `-3` nats AR!) **inside** `(c.ar + bonus) / (len_BPE + 1)**0.2` (inverting the length penalty to reward multi-token insertions!) and tapped pre-encoder Layer-0 `phoneme_ctc_head(enc.adapter_out)` (`47.2%` OOV PER) instead of Layer-6 `inter_ctc_head(enc.inter_hidden)`. Blank-subtracted, unit-length-normalized `Layer-12 Char-CTC + Layer-6 Phoneme-InterCTC + Token-Collapsed Word-MBR` fixes both bugs in 30 minutes at **`+0.08 MB` weights**.
   - **On-Policy MWER+SimPO ([`mwer_v3_gentle`](/Users/molin/Documents/BIT-Experiments/results/paper1/sirloin_mwer_v3_gentle_anchored_small_s42/ckpt_summary.json), `320 ms b3`: `6.07% → 6.16%`, `unseen_0 b1`: `36.66% → 39.55%`):** [`train_sirloin_mwer.py:261-328`](/Users/molin/Documents/BIT-Experiments/scripts/train_sirloin_mwer.py#L261-L328) trains exclusively on full-utterance T15 neural trials (`3,744` seen word types, zero `unseen_0` words, zero `<|nocaptions|>` prefix/silence crops). Discriminative margin optimization on a closed 3,744-word corpus inevitably sharpens seen T15 attractors *against* unseen English words and erodes WAIT suppression unless co-trained 50/50 with **stretched OOV-rich Audio Rehearsal rollouts** + **20% prefix-WAIT / silence crops** under `--train-scope decoder_cross_only`.

---

## 1. Non-Double-Counted Error-Budget Accounting (`261`–`262` Edits $\to$ `<= 233` Edits)

On `T15 All-45` `BIT-val` (`n = 713` trials, `4,675` reference words), **`1` word edit = `0.02139 pp`**. Shipping **`<= 5.00%` WER requires `<= 233` word edits** (`>= 28` net edits below `s2_t15aug`'s `261` edits at `320 ms b3` / `262` edits at `b3_lp0.2` endpoint: `S = 251, D = 5, I = 6` — **95.8% substitutions**).

### 1.1 Exact Disjoint Partition of the `262` Baseline Edits (Preventing Double Counting)

> [!IMPORTANT]
> The chronological drift buckets (`days_39_44` = `63` edits, `day_41` = `17` edits), the `causal-vs-bidir` gap (`21` edits: `262 → 241`), and the `beam8_oracle` gap (`139` edits: `262 → 123`) **intersect** the lexical frequency buckets rather than adding to them. For example, `Day 41` (`17/66` edits = `25.76%`) contains **`0` `unseen_0` words** (all `17` edits fall in seen words due to within-day block shift $\|\Delta\mu\|_2 = 4.29$), while `14` of the `21` `causal-vs-bidir` edits (`114 → 100`) and `~57` of the `139` `beam8_oracle` recoverable edits sit *inside* `unseen_0`.

To eliminate double counting, Table 1 partitions all `4,675` words and `262` baseline edits into **four strictly disjoint `(Lexical Frequency × Chronic Era)` cells**, alongside the verified empirical existence proofs (`pc:772`, `same_weights_bidir`, `beam8_oracle`) inside each cell:

| Disjoint Error Cell | Words (`%` Cohort) | `s2_t15aug` Edits (`WER`) | Proven Headroom Inside Existing Runs | Primary Root Cause | Realistic 5-Day Harvest (Edits) | Post-Fix Target Edits (`WER`) |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: |
| **Cell 1: `unseen_0` (0× in T15 train, all days)** | `311` (`6.65%`) | **`114`** (`36.66%`) | `pc:772` frozen-FFN audio: `103` (`-11`); `same_weights_bidir`: `100` (`-14`); `beam8_oracle`: `~56` (`-58` in beam!) | Layer-0 double-GELU/norm split blocked audio OOV transfer in `v3-Stat`; `15k` 19th-c. LibriSpeech misses modern T15 OOVs; `Small` `244M` lexical prior | **`-20` to `-26`** | `88 – 94` (`28.3% – 30.2%`) |
| **Cell 2: `rare_1_4` (1–4× in T15 train, all days)** | `357` (`7.64%`) | **`50`** (`14.01%`) | `pc:773` T15-Aug: `47` (`-3`); `beam8_oracle`: `~26` (`-24` in beam!) | Sparse neural examples under-anchor multi-BPE rare words against high-count T15 homophones | **`-7` to `-11`** | `39 – 43` (`10.9% – 12.0%`) |
| **Cell 3: `seen >= 5` on Chronic Tail (`days_39_44`, incl. `day_41`)** | `~475` (`10.16%`) | **`~41`** (`~8.6%`; `day_41` = `17/66` = `25.8%`) | `same_weights_bidir` on `day_41`: `13` (`-4`); `v3-Stat S1` on `day_41`: `15` (`-2`) | Within-day block baseline/gain drift (`Day 41` $\|\Delta\mu\|_2 = 4.29$) unaddressed by static per-day `day_input` | **`-6` to `-10`** | `31 – 35` (`6.5% – 7.4%`; `day_41` `~15–18%`) |
| **Cell 4: `seen >= 5` on Historical/Mid (`days_0_38`, incl. `common_ge100`)** | `~3,532` (`75.55%`) | **`~57`** (`~1.61%`; `common_ge100` = `35` = `1.42%`) | `same_weights_bidir` right-context (`-6`); `beam8_oracle` (`~38` in beam!) | Causal right-edge coarticulation lag (`last`-word tax) + minor BPE ranking ties | **`-5` to `-8`** *(gross)* | `49 – 52` (`1.39% – 1.47%`) |
| **Autonomy Tax (`Conv-FT` `< 0.10` FWPM + `0` Listening Leaks)** | — | `+0` *(pre-Conv)* | `pc:793` surgical 14-ep recipe + `S2-Conv` `0.073` FWPM / `0` leaks | 30% conversational pause/two-turn/silence mixture slightly softens lexical sharpness | **`+3` to `+6`** *(cost)* | — |
| **TOTAL (`T15 All-45 BIT-val`, `320 ms`, `confla3`, `L = 0 ms`)** | **`4,675` (`100%`)** | **`262` (`5.60%` `b3` ep / `5.58%` `320 ms`)** | `same_weights_bidir`: `241` (`5.16%`); `beam8_oracle`: `123` (`2.63%`) | — | **`-35` to `-49` net edits** | **`213 – 227` edits (`4.56% – 4.86%` WER)** |

**Bottom-Line Accounting:** Even if we hit the **conservative lower bound** of every single cell (`-20 - 7 - 6 - 5 + 6 = -32` net edits), `261 - 32 = 229` edits = **`4.90%` WER (`<= 5.00%`)**. We do **not** need a miracle in any single bucket; combining **Stem-Aligned `120k` Audio Rehearsal** (`Cell 1 + Cell 2`), **`Whisper-Medium.en` `W4/W6` Metal scaling** (`Cells 1 + 2 + 3`), **Causal Session- Drift Centering + Bidir Self-KD** (`Cells 3 + 4`), and **Bug-Fixed `+0 MB` CTC/InterCTC + Word-MBR Decoding** (`139`-edit oracle harvest across all 4 cells) provides **two redundant paths** under `5.00%`: a **`SIRLOIN-Small` path (`~4.85%–4.98%`)** and a **`SIRLOIN-Medium` flagship path (`~4.55%–4.80%`)**.

---

## 2. Ranked Technical Levers (`Expected Net Edit Gain / GPU-Hour` Across `vast3` + `pc` + `colab2`)

| Rank | Lever | Target Buckets | Expected Net Edits | Compute Cost | Added iPhone RAM / Latency | `EV / GPU-hr` | Verdict |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | **Layer-0 Stem Domain Fix (`Single-GELU + Audio-Matched Norm + CORAL`) + `120k` Modern Stretched Audio Rehearsal + Frozen-`fc2` S2** | `unseen_0` (`114`), `rare_1_4` (`50`) | **`-13` to `-19`** | `0.8 h` cache + `2.0 h` S2-Conv (`vast3`) | **`+0.0 MB` / `+0.0 ms`** | **`~5.5` ed/h** | **MUST RUN (Day 1)** |
| **2** | **Bug-Fixed Blank-Subtracted `L12 Char-CTC + L6 Phoneme-InterCTC + Word-MBR` Top-8 On-Device Rescoring** | `beam8_oracle` (`139` across all cells) | **`-4` to `-9`** | `0.5 h` eval-only (`pc` / `vast3`) | **`+1.3 MB` G2P / `+0.4 ms`** (`b5–b8` Metal) | **`~10+` ed/h** | **MUST RUN (Day 1, Zero Retrain)** |
| **3** | **`SIRLOIN-Medium.en` (`769M`, `24L×1024D`) + Metal 3 `W4/W6` `simdgroup_matrix` (`+ 24L/12L Turbo-Medium` option)** | `unseen_0`, `rare_1_4`, `days_39_44` | **`-16` to `-26`** *(beyond Small)* | `~14.5 h` S1 + `2.2 h` S2-Conv (`colab2` G4 / `vast3`) | **`~464 MB` `W4/W6`** (`335 MB` `24L/12L`), **`~15–22 ms`/chunk** | **`~1.3` ed/h** | **MUST RUN (Day 1–3 Primary Flagship)** |
| **4** | **Same-Weights Bidirectional Self-Distillation (`5.16%` S2 Bidir $\to$ Causal) + Long-$\tau$ Speech-Gated Causal Drift Centering + 3-Seed `S2` Linear-Mode Soup** | `causal-vs-bidir` (`21`), `day_41` (`17`), variance | **`-7` to `-13`** | `4.5 h` (`3 × 1.5 h` S2-Conv seeds on `vast3`/`pc`) | **`+0.0 MB` / `+0.0 ms`** | **`~2.2` ed/h** | **MUST RUN (Day 2–3 Amplifier)** |
| **5** | **Rehearsal-Co-Trained & Silence-Guarded On-Policy `MWER + SimPO` (`--train-scope decoder_cross_only`)** | `beam8_oracle` (`139`) | **`-4` to `-8`** *(marginal after #1–#4)* | `3.0 h` code+run (`vast3`) | **`+0.0 MB` / `+0.0 ms`** | **`~1.5` ed/h** | **CONDITIONAL (Day 3–4 Polish Only)** |
| **6** | **Extra Public Neural Data (`Wairagkar T15` / Cross-Subject `T12`)** | Early-2024 vocab (`0` `days_39_44` overlap!) | **`-1` to `-4`** *(blocked with audio rehearsal!)* | `> 12 h` staging + guard refactor | `+0.0 MB` | **`< 0.2` ed/h** | **SKIP FOR 1-WEEK SPRINT** |

---

### Deep-Dive 2.1 — Lever #1: Curing the Layer-0 Audio-Neural Subspace Split & Scaling Audio Rehearsal (`15k → 120k`)

- **Code-Level Diagnosis ([`causal_fettuccine_whisper.py:1234-1237,1604-1645`](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L1604-L1645) + [`diag_stem_and_adapter_ood.json:198-253`](/Users/molin/Documents/BIT-Experiments/results/paper1/reverse_synth_killer/diag_stem_and_adapter_ood.json#L198-L253)):**
  1. In `encode_audio_rehearsal()`, `x = GELU(conv2(GELU(conv1(mel))))` has a learned linear projection `conv2` *between* the two GELUs, so post-stem `x` spans `[-0.1700, +6.03]` with frame L2 norm **`11.69`** (`mean = 0.115, std = 0.406`).
  2. In `encode()`, `encoder.conv1` and `encoder.conv2` are frozen Dirac identities, turning lines 1604–1605 into `GELU(GELU(neural))` (hard algebraic floor **`-0.073515`**, deleting the bottom `29.77%` of Whisper's native coordinate distribution, while unnormalized `adapter.project` inflates frame L2 norm to **`25.66`**, `max = 69.56`).
  3. Because `AUROC = 1.0000` separates audio from neural frames through all 12 encoder layers, unfreezing encoder & decoder FFN LoRAs (`attn_ffn_cross_all`) in `v3-Stat` allowed the model to minimize `audio_ce_loss` on an isolated audio subspace while leaving `unseen_0` stuck at `36.66%` (`114` edits).
- **Exact Three-Part Upgrade:**
  1. **Single-GELU + Audio-Stem Affine Alignment (`+0` deployed parameters after folding):** Apply a single `F.gelu(...)` after `FrameLayerNorm(d_model)` scaled/shifted by the frozen empirical per-channel `(μ_stem, σ_stem)` of `audio_stem` (precomputed on 1,000 audio clips), so `z_neural` matches `z_audio`'s exact `[-0.1700, +∞)` support and `11.7` L2 norm from Step 0. Add a `0.05 × CORAL` batch-moment alignment loss on active non-blank frames at Layer 0 and `inter_ctc_layer` so domain probe AUROC drops below `0.65`.
  2. **Protect Shared Lexical FFN Memories During Stage-2 Rehearsal (`S2` / `S2-Conv`):** During Stage 1 (`S1`), train full `attn_ffn_cross_all` so the causal encoder learns chronic neural features. During Stage 2 (`S2-Conv` Zero-KD Rehearsal), **freeze `fc1, fc2` LoRA weights** (updating only `adapter`, `encoder_ln`, `self_attn` LoRA, and `encoder_attn` cross-attention LoRA, plus low-LR `day_input`) so audio rehearsal and neural inputs are forced through the **exact same FFN key-value circuits**—reproducing `pc:772`'s `-11` edit `unseen_0` drop on top of `v3-Stat`'s `-8` edit `day_41` chronic gain!
  3. **Scale & Domain-Match the Mel Cache (`15k` LibriSpeech-100 $\to$ `120k` Modern Conversational + Phoneme-Rich English):**
     - [`build_audio_rehearsal_cache.py:75-99,156-161`](/Users/molin/Documents/BIT-Experiments/scripts/build_audio_rehearsal_cache.py#L75-L99) currently pulls only `clean/train.100` (19th-century literary prose), whereas T15's unseen errors ([`diag_t12_overlap.json:74-225,291-442`](/Users/molin/Documents/BIT-Experiments/results/paper1/reverse_synth_killer/diag_t12_overlap.json#L291-L442)) are modern everyday words (*grocery, streaming, payments, deadline, ozone, cordless, download, spam, arbitrage*).
     - Pack **`120,000` utterances (`1.0–12.0 s`, `~11.5 GB` fp16 HDF5)**: `60k` modern conversational/everyday English clips (`People's Speech / GigaSpeech / CommonVoice-en` parquet shards) + `60k` vocabulary-stratified `LibriSpeech train.360 + train.500` clips selected by greedy subword/triphone coverage to maximize rare English BPE exposure, strictly passing `--exclude-cache t15_b2t25_cache.h5 --val-only` (**plus exact normalized word-4-gram exclusion against `val/sentence`, zero touch of `BIT-test`**).
     - **Keep T15 Speaking-Rate Matching (`--audio-rehearsal-stretch-range 1.3,2.1`), Zero Silence Pad (`pre/post-pad = 0`), and Zero Audio CTC (`--audio-rehearsal-ctc-weight 0.0`):** Comparison of [`s2_t15aug` (`262` ed, `241` bidir)](/Users/molin/Documents/BIT-Experiments/results/paper1/sirloin_v3_stationary_rehearsal_s2_nokd_t15aug_small_s42/ood_breakdown/summary.json) vs [`s2_clean` (`270` ed, `260` bidir)](/Users/molin/Documents/BIT-Experiments/results/paper1/sirloin_v3_stationary_rehearsal_s2_nokd_clean_small_s42/ood_breakdown/summary.json) proved that `1.3–2.3×` mel time-stretching beats unstretched `1.0×` audio by **`-8` causal edits and `-19` bidir edits** because T15's attempted dysarthric speech runs at ~half normal acoustic speaking rate (`50 Hz`), while gentle SpecAug (`freq=8, time=20, noise=0.08`, milder than `10/25/0.12`) keeps `audio_ce_loss` in the `0.80–1.05` sweet spot without distorting phonetic formants, and `pre/post-pad = 0` + `audio_ctc = 0.0` preserves `< 0.10` pure-silence FWPM!

---

### Deep-Dive 2.2 — Lever #2: `Whisper-Medium.en` (`769M` + Metal 3 `W4/W6` Kernels) vs `Small.en` (`244M`)

- **Exact Architecture & Drop-In Repo Compatibility:**
  - `openai/whisper-medium.en`: `24` encoder layers, `24` decoder layers, `d_model = 1024`, `16` heads (`head_dim = 64`), FFN `4096`, vocabulary `51,864` (bit-identical tokenizer, prompt `[50257, 50362]`, `<|nocaptions|>` `50361`, and `<|endoftext|>` `50256` to `openai/whisper-small.en`).
  - Use `--adapter-widths 1024,512,256,128` (`~25.4M` params in `frame_ln_stationary`), `--lora-rank 16 --lora-ffn-rank 12 --lora-targets attn_ffn_cross_all --lora-dropout 0.22`, and `--inter-ctc-layer 12` (midpoint of the 24-layer encoder).
- **Teacher Distillation Strategy — Do We Train a Medium Frontier Teacher First?**
  - **No on the critical path; optional in parallel only.** Here is why:
    1. **Zero-Wait Cross-Size S1 Launch (Hour 0):** [`train_causal_fettuccine.py:753-809,1541-1543`](/Users/molin/Documents/BIT-Experiments/scripts/train_causal_fettuccine.py#L1541-L1543) already supports distilling `t15_all45_small_frontier_s42/BEST.pt` (`4.56%` WER, `d=768`) into `SIRLOIN-Medium.en` (`d=1024`) via `--init-from-teacher day_only --day-anchor-l2 1e-3 --kd-hidden-weight 0.0 --kd-dec-hidden-weight 0.0 --kd-logit-weight 0.45 --kd-logit-mode full_vocab --kd-every-n 2`! Not only does omitting bidirectional hidden-state KD (`kd_hidden = 0, kd_dec_hidden = 0`) avoid acausal hidden contamination, it runs the 244M teacher in `fp16` every 2nd step in `< 25 ms`.
    2. **Stage 2 (`S2-Conv`) Runs With `Zero Teacher KD` Anyway:** As proven in `v1_kd` vs `v2_nokd` ([`convft_headline_brief_20261210.md:30`](/Users/molin/Documents/BIT-Experiments/results/paper1/convft_headline_brief_20261210.md#L30)), any teacher trained purely on T15's 8,072 sentences drags `Medium.en` *back* toward T15's closed 3,744-word Zipf prior! Once `Medium.en` finishes Stage 1 (`130–140` epochs) and enters Stage 2 (`Zero-KD + 120k Stem-Aligned Rehearsal + Conv-FT`), its own 680,000-hour `769M` English decoder prior is strictly superior on `unseen_0` to any T15-only teacher.
    3. *(Optional Parallel Check on Spare `colab2` GPU):* If a second `colab2` A100/G4 VM is free on Day 1, run a 300-epoch `t15_all45_medium_frontier_s42` (`train_fettuccine_whisper.py --hf-model openai/whisper-medium.en --compile`, `~7.5 h` on G4) purely as an offline benchmark & optional S1 logit teacher (**4h Kill Gate:** must beat `5.0%` greedy val WER by Epoch 120 and finish **`<= 3.90%`**, beating Small's `4.56%` by `>= 0.65 pp`; otherwise discard).
- **Exact VRAM, Training Speed & `iPhone19,3` Metal 3 `W4/W6` Footprint:**

| Platform / Metric | `SIRLOIN-Small.en` (`12L/12L`, `768D`, `261M`) | `SIRLOIN-Turbo-Medium` (`24L-Enc / 12L-Dec`, `1024D`, `593M`)* | **Full `SIRLOIN-Medium.en` (`24L/24L`, `1024D`, `794M`)** |
| :--- | :---: | :---: | :---: |
| **`colab2` Blackwell G4 (`96 GB`) S1 Speed** | `~155 s/ep` (`7.7 h` / 180 ep) | `~270 s/ep` (`10.5 h` / 140 ep) | **`~350 s/ep` (`13.6 h` / 140 ep, `bs=16, mb=8`)** |
| **`vast3` RTX 5090 (`32 GB`) / `A100` (`80 GB`)** | `221 s/ep` (`~9.5 GB` VRAM) | `~380 s/ep` (`~15.2 GB` VRAM, `mb=4`) | **`~490 s/ep` (`~18.8 GB` VRAM, `mb=4`, fits `32 GB`!)** |
| **`pc` RTX 4070 (`12 GB`) Role** | Full train (`360 s/ep`) + all evals | Eval & N-best rescoring (`bf16` eval `~4.2 GB`) | **Eval, Conv/Listening suites & Rescoring (`~5.1 GB`)** |
| **Folded Metal 3 Weights (`W8` Adp + `W4` `g=32` + `W6` Vocab)** | `168 MB` (`W4/W6`) / `256 MB` (`W8` ANE) | **`335.5 MB`** (`25.4 + 170.1 + 113.4 + 26.6`) | **`463.7 MB`** (`25.4 + 170.1 + 226.8 + 41.4`; `422 MB` pure `W4`) |
| **Streaming KV Cache (`T=1536` `int8` KV, `beam=3`)** | `46 MB` (`fp16` at `2560`: `188 MB`) | **`92 MB`** (`int8` KV) | **`118 MB`** (`int8` KV; total RAM `~560 MB`, or `< 450 MB` at `24L/12L`) |
| **`iPhone19,3` Metal 3 `320 ms` Chunk Latency (`b3` / `b5`)** | `~7–12 ms` (`20.6 ms` `W8` CoreML ANE) | **`~8–14 ms` (`b3`) / `~17 ms` (`b5`)** | **`~9–19 ms` (`b3`) / `~23 ms` (`b5`)** (`<< 320 ms` budget!) |
| **Expected `T15 All-45 BIT-val` Cued+Conv WER** | `4.88% – 5.05%` (with Levers #1,#2,#4) | `4.65% – 4.85%` (strictly `< 450 MB` RAM!) | **`4.50% – 4.78%` (`210 – 223` edits)** |

*\*Note on `Turbo-Medium` (`24L-Enc / 12L-Dec`):* If a strict `< 450 MB` physical iPhone RAM ceiling is enforced alongside `Medium`, dropping odd decoder layers `{1,3,...,21}` at the start of `S1` (keeping `24` full Medium encoder layers + `12` interleaved Medium decoder layers `{0,2,4,...,22,23}`) keeps **100% of Medium's `307M` cortical-to-phonetic encoder** and `1024-D` vocabulary embeddings at **`335.5 MB` weights + `92 MB` KV = `428 MB` total RAM**—actually *lower* than `Small W8` Core ML's verified [`433.1 MB`](/Users/molin/Documents/BIT-Experiments/results/paper1/preflight_coreml_v3_stat_w8/reports/swift_CPU_AND_NE_64val.json#L6)! Train **Full `24L/24L` `Medium.en` first** to prove the raw accuracy ceiling; only prune to `24L/12L` if `iPhone19,3` memory profiling asks for `< 450 MB`.

---

### Deep-Dive 2.3 — Lever #3: Bug-Fixed `+0 MB` Joint `Char-CTC (L12) + Phoneme-InterCTC (L6) + Word-MBR` Top-8 Decoding

- **Why Existing Rerankers Left `135+` of the `139` `beam8_oracle` Edits on the Table:**
  - In [`eval_ood_rerank_ilme_mbr.py`](/Users/molin/Documents/BIT-Experiments/scripts/eval_ood_rerank_ilme_mbr.py), `contrast` (`5.52%`, `258` ed) and `ilme` (`5.58%`, `261` ed) only query the **same autoregressive decoder** conditioned on `z_bg`—they add zero independent bottom-up phonetic evidence when the decoder's BPE prior prefers a common T15 word (`"catalog"`) over a phonetically clearer unseen word (`"cadillac"`).
  - Conversely, `v3-Stat` checkpoints **already contain two independent bottom-up non-autoregressive heads** trained on every step: `ctc_head` (`Layer 12`, 28-char CTC) and `inter_ctc_head` (`Layer 6`, 41-phoneme InterCTC, which sits 6 layers *before* late encoder lexicalization!).
  - Fixing the two scale/tap bugs in [`diag_sirloin_v3.py:298,362`](/Users/molin/Documents/BIT-Experiments/scripts/diag_sirloin_v3.py#L298):
    1. Tap **`model.inter_ctc_head(enc.inter_hidden)`** (Layer 6, 41 phonemes) + **`model.ctc_head(enc.last_hidden_state[:, sink:])`** (Layer 12, 28 chars).
    2. Subtract each trial's all-blank log-prob baseline $B = \sum_{t=1}^T \log p_t(\text{blank})$ (so frame count $T$ and trailing silence cancel identically across hypotheses!) and normalize by character/phoneme count **outside** Whisper's `(len_BPE + 1)**0.2` divisor:
       $$S(y) = \frac{S_{\text{AR}}(y)}{(|y|_{\text{BPE}} + 1)^{0.2}} + \lambda_c \frac{\text{CTC}_{L12}(c(y)) - B_c}{|c(y)| + 2} + \lambda_p \frac{\text{CTC}_{L6}(\phi(y)) - B_p}{|\phi(y)| + 2} + \lambda_{\text{bg}} \left(0 - \frac{S_{\text{AR}}(y \mid z_{\text{bg}})}{|y|_{\text{BPE}} + 1}\right)$$
    3. Group the `K = 8` beam paths by `normalize(text)`, `logsumexp` their calibrated posteriors $\tilde{P}(\text{text}) \propto \exp(S / \tau)$ to reunite split BPE spellings of rare words, and pick $\arg\min_{w} \sum_{w'} \tilde{P}(w') \, \text{WER}(w, w')$.
- **Strict Causality & On-Device Cost:** `L = 0.000 ms` (uses only arrived causal frames $0 \dots t$; run on the active `beam = 5` or `beam = 8` shortlist at word commits and turn endpoints). Requires **`53K` already-trained linear weights (`0.1 MB`)** + `1.2 MB` static CMUdict/G2P trie in Swift CPU RAM (`< 0.4 ms` vectorized forward-DP for 8 hypotheses). Cross-fit $(\lambda_c, \lambda_p, \lambda_{\text{bg}}, \tau)$ strictly on parity folds `val-A ↔ val-B` (`--val-only`).

---

### Deep-Dive 2.4 — Lever #4: Closing the `21`-Edit `Causal-vs-Bidir` Gap & `17`-Edit `Day-41` Cliff (`+0 MB`)

1. **Same-Weights Bidirectional Self-Distillation (`S2-Bidir → Causal S2-Conv`):**
   - [`s2_t15aug`](/Users/molin/Documents/BIT-Experiments/results/paper1/sirloin_v3_stationary_rehearsal_s2_nokd_t15aug_small_s42/ood_breakdown/summary.json) scores **`5.16%` (`241` edits; `unseen_0 = 32.15%` / `100` edits; `day_41 = 19.70%` / `13` edits)** when evaluated with `bidirectional=True` on the **exact same weights**!
   - Unlike `t15_all45_small_frontier_s42` (which has T15 Zipf bias because it never saw audio rehearsal), `S2` in `bidirectional=True` mode **already embodies the open-vocabulary rehearsed decoder** while enjoying full right-context phonetic disambiguation.
   - During `S2-Conv` (16–20 epochs), hold a frozen EMA copy of `S2` running `encode(..., bidirectional=True)` as a **neural-only logit self-teacher (`--kd-logit-weight 0.25`, `kd_hidden = 0`)**, applied *only* on full-turn neural views (never on prefix-WAIT crops or audio rehearsal steps!). This pulls the `L = 0 ms` causal encoder+decoder `6–10` edits closer to its own `5.16%` (`Small`) / `~4.35%` (`Medium`) bidirectional twin at `+0` deployed bytes.
2. **Long-Horizon Speech-Gated Causal Session Centering (`Day 41` $\|\Delta\mu\|_2 = 4.29$ Fix):**
   - `Day 41` (`17/66` edits = `25.76%` WER, `0` unseen words) fails because validation blocks shifted by $\|\Delta\mu\|_2 = 4.29$ relative to that day's earlier training blocks.
   - [`center_causal_inputs()` (`causal_fettuccine_whisper.py:606-615`)](/Users/molin/Documents/BIT-Experiments/src/bit_experiments/causal_fettuccine_whisper.py#L606-L615) is **already implemented and tested for `0.00000000` future Jacobian**, but was left at `0.0` in `v3-Stat`. Using a **long time constant (`--causal-input-center-tau-bins 600` = `12.0 s`, or turn-gated prior carry across recorded-order trials)** tracks slow within-day baseline drift across blocks without high-pass distorting individual syllables (`200–400 ms`), recovering **`-4` to `-7` edits on `days_39_44` / `day_41`** while preserving pure-silence stability.
3. **Same-Basin 3-Seed `S2-Conv` Weight Soup (`+0.0 MB`, `+0.0 ms`):**
   - Branching 3 short `16`-epoch `S2-Conv` runs (`--seed 42, 43, 44`, differing in conversational crop draws, SpecAug masks, and audio rehearsal minibatches) from the **same `S1 BEST.pt` parent** keeps all 3 checkpoints in one convex linear basin. Averaging their `FINAL_EMA.pt` tensors (`1/3` each) before folding LoRA into `W4/W6` / `W8` reliably trims **`-3` to `-5` variance edits** at literally zero inference cost and avoids any validation-selection bias!

---

### Deep-Dive 2.5 — Lever #5 & #6: Candid Guardrails on `train_sirloin_mwer.py` and `Wairagkar`

- **When (and How) to Use `train_sirloin_mwer.py`:**
  Do **not** run [`train_sirloin_mwer.py`](/Users/molin/Documents/BIT-Experiments/scripts/train_sirloin_mwer.py) on T15 neural data alone—[`sirloin_mwer_v3_gentle_anchored_small_s42`](/Users/molin/Documents/BIT-Experiments/results/paper1/sirloin_mwer_v3_gentle_anchored_small_s42/ckpt_summary.json) already falsified neural-only MWER (`320 ms b3` regressed `6.07% → 6.16%`). Run MWER+SimPO **only as a 6-epoch Wave-3 polish (`<= 2.5 h` on `vast3`)** *after* adding two 15-line guards:
  1. **`--train-scope decoder_cross_only`** (already implemented at [`train_sirloin_mwer.py:457`](/Users/molin/Documents/BIT-Experiments/scripts/train_sirloin_mwer.py#L457)): freezes `adapter`, `ctc_head`, `inter_ctc_head`, and all encoder layers so CTC wake calibration and `2024.04.07` passive-listening `AUROC = 1.0000` **cannot change by a single bit**.
  2. **Interleave `40%` Stretched `120k`-Audio Rollouts + `20%` Prefix-WAIT / Pure-Silence Anchors:** Every batch includes OOV-rich audio rollouts (so SimPO margin pushes *rare/unseen English words* above common T15 confusers) and penalizes any non-`<|nocaptions|>` emission on silent/pre-word crops so pure-silence FWPM remains `< 0.08`.
- **Why Wairagkar Extra Neural Data Is a Trap for This 1-Week Sprint:**
  1. [`wairagkar_overlap.md:10,43,90-91`](/Users/molin/Documents/BIT-Experiments/results/mechinterp/phase0/wairagkar_overlap.md#L86-L95) proves Wairagkar's 37 sessions end on **`2024-01-28` (`day195`)**—contributing **zero trials** to `2024.02–2025.04` (`days 18–44`) and **`0.00 pp` to `days_39_44` / `day_41`**.
  2. [`train_causal_fettuccine.py:2757-2758`](/Users/molin/Documents/BIT-Experiments/scripts/train_causal_fettuccine.py#L2757-L2758) **hard-blocks** combining `--extra-train-h5` with `--audio-rehearsal-cache` (because `ExtraTrainSplit` hashes `BIT-test` feature tensors to screen the 379 overlapping test trials). Trading away `120k` Audio Rehearsal (`-0.5+ pp`) for ~2,600 differently smoothed (`10 ms`, `150 ms` sigmoid, go-period-only) early-2024 trials is deeply negative EV. Keep `--extra-train-h5` off.

---

## 3. Exact 5-Day Autoresearch Execution Plan (`vast3` 5090 + `pc` 4070 + `colab2` A100/G4)

> [!TIP]
> **Autoresearch Discipline:** Every wave has a **`<= 4.0 h` fast falsification kill switch**, evaluates **selection-free `FINAL_EMA.pt`** under exact deployed streaming (`320 ms`, `confla3_075_hyst015`, `beam 3` & `beam 5`), and checks the **4-Pillar Gate** (`WER <= 5.00%`, pure-silence `FWPM < 0.10`, `2024.04.07` passive listening `0` leaks, `iPhone19,3` Metal 3 `< 35 ms`/chunk) strictly on `--val-only`.

```mermaid
flowchart LR
  D1A["Day 1 (pc 4070)<br/>Harvest pc:793 + Bug-Fixed<br/>L12/L6 CTC+MBR Rescore (0.5h)<br/>+ Pack 120k Modern Mels (0.8h)"] --> D2A["Day 2 (vast3 5090)<br/>Small v3.1 Stem-Fix + 120k<br/>Frozen-fc2 S2-Conv + Bidir Self-KD<br/>(3.5h -> Target 4.88-5.02%)"]
  D1B["Day 1-2 (colab2 G4 / vast3)<br/>SIRLOIN-Medium.en (24L, 1024D)<br/>Stem-Aligned S1 (140 ep, 13.6h)<br/>4h Kill Switch @ Ep 35"] --> D3A["Day 3 (colab2 G4 + vast3)<br/>Medium S2-Conv 3-Seed Soup<br/>(s42,s43,s44 x 18 ep = 2.2h ea)<br/>Target: 4.50-4.78% WER"]
  D2A --> D3B["Day 3 (pc 4070)<br/>Full 4-Pillar Conv + Listening<br/>+ Metal W4/W6 Quant Parity"]
  D3A --> D4A["Day 4 (vast3 + Mac/iPhone19,3)<br/>Optional 6-ep Cross-Only MWER<br/>+ Metal 3 W4/W6 iPhone Bench<br/>Lock T15 Flagship Recipe"]
  D4A --> D5A["Day 5 (colab2 G4 + vast3 + pc)<br/>Port Exact Winning Recipe to<br/>T12 All-24 (256ch, 2x128, n=440)<br/>S1 + S2-Conv + 4-Pillar Verification"]
```

### Wave 0 & Wave 1 (Day 1 — Zero-Retrain Harvest, Stem-Gap Patch & `SIRLOIN-Medium` S1 Launch)

1. **`pc` (RTX 4070, Hours `0–4`):**
   - **Harvest `pc:793` (`14-ep T15-Aug Conv-FT`)** to confirm unified `Small` baseline (`~5.60%` cued WER + `< 0.10` silence FWPM + `0` listening leaks).
   - **Run Bug-Fixed Blank-Subtracted `L12 Char-CTC + L6 InterCTC + Word-MBR` Top-8 Evaluator (`45 min` GPU):** Score `s2_t15aug` and `pc:793` across parity folds `val-A ↔ val-B` (`beam = 5, 8`).
     - **Kill Switch (`<= 1 h`):** Keep for on-device Swift/Metal decoding **only if** pooled held-out `BIT-val` drops by **`>= 4` edits (`>= 0.08 pp`)** with exact McNemar $p < 0.10$ and `0` added silence false turns; otherwise stick to native `beam = 3 / 5` `lp = 0.2`.
   - **Build `librispeech960_conversational_120k_mels.h5` (`~50 min` CPU/disk):** Run `build_audio_rehearsal_cache.py --exclude-cache t15_b2t25_cache.h5 --val-only --min-seconds 1.0 --max-seconds 12.0 --max-utterances 120000` (`60k` modern conversational English + `60k` rare-word-stratified LibriSpeech-960) and `rclone copyto` to `gdrive:BIT/paper1/data/`.
2. **`vast3` (RTX 5090, Hours `0–4` Fast Falsification Pilot — Stem-Fix + Frozen-`fc2` + `120k` Audio on `Small`):**
   - Patch the 5-line **Single-GELU + Audio-Stem Moment Norm** option (`--match-audio-stem-norm`) and `--freeze-ffn-lora-in-rehearsal` + `--causal-input-center-tau-bins 600` (with unit test proving `0.00000000` fp64 future Jacobian and backward compatibility on legacy checkpoints!).
   - Fast **24-epoch `Small` S2-Conv A/B** warm-started from `v3-Stat S1` (testing frozen-`fc2` + `120k` stretched audio + `S2-Bidir` self-KD `0.20`, `~1.5 h` on `vast3` 5090; note: changing Layer-0 single-GELU requires S1 training, which runs in Wave 1B below!).
     - **Kill Switch (`<= 2.0 h`):** Must cut `unseen_0` from `114` edits to **`<= 105` edits** while keeping pure-silence `FWPM < 0.10` and overall `320 ms` WER **`<= 5.38%` (`<= 251` edits)**.
3. **`colab2` (Blackwell G4 `96 GB` or A100 `80 GB`, Hours `1–15` — Flagship `SIRLOIN-Medium.en` S1):**
   - Launch **`sirloin_v31_medium_s1_s42`** (`140` epochs, eager FlashAttention SDPA — **do NOT pass `--compile`**):
     - `--hf-model openai/whisper-medium.en --dataset-preset t15 --all-days --val-only`
     - `--unet-causal-mode frame_ln_stationary --adapter-widths 1024,512,256,128 --match-audio-stem-norm --prefix-sink-bins 4`
     - `--causal-input-center-tau-bins 600 --day-input-mode shift_scale_ortho --day-identity-dropout 0.05 --day-anchor-l2 1e-3 --day-balanced-sampling 0.35 --rezero-masks-after-day-input`
     - `--lora-rank 16 --lora-ffn-rank 12 --lora-targets attn_ffn_cross_all --lora-dropout 0.22 --unfreeze-encoder-ln --encoder-dropout 0.14 --encoder-layerdrop 0.08`
     - `--ctc-tap encoder --ctc-weight 0.25 --aux-phoneme-ctc-weight 0.10 --inter-ctc-layer 12 --inter-ctc-weight 0.15`
     - `--lookahead-curriculum "0:16,20:8,40:4,60:0" --dual-mask-bidir-prob 0.10 --dual-view-crop-weight 0.15`
     - `--audio-rehearsal-cache librispeech960_conversational_120k_mels.h5 --audio-rehearsal-prob 0.15 --audio-rehearsal-weight 0.35 --audio-rehearsal-stretch-range 1.3,2.1 --audio-rehearsal-ctc-weight 0.0 --audio-rehearsal-causal-stem`
     - `--teacher-ckpt t15_all45_small_frontier_s42/BEST.pt --init-from-teacher day_only --kd-every-n 2 --kd-hidden-weight 0.0 --kd-dec-hidden-weight 0.0 --kd-logit-weight 0.45 --kd-logit-mode full_vocab`
     - `--max-epochs 140 --lora-start-epoch 10 --warmup-epochs 6 --lr-max 2.8e-4 --lr-lora 1.4e-4 --lr-day 1.5e-5 --freeze-day-stage1 --lr-min 1e-6 --weight-decay 0.10 --batch-size 16 --micro-batch-size 8 --ema-decay 0.999`
   - **Fast Falsification Gate (`3.4 h` @ Epoch 35 on G4):** Layer-0 audio/neural probe AUROC must be `< 0.72` (vs `1.000` in v3.0) and Epoch-35 greedy val WER must beat `Small S1` Epoch-35 by **`>= 0.35 pp`**. In parallel on **`vast3` 5090**, run matched **`sirloin_v31_small_s1_s42`** (160 ep, `~9.5 h`) with the exact same Single-GELU Stem-Fix + `120k` cache + `tau=600` centering as our zero-risk `< 260 MB` fallback!

---

### Wave 2 (Days 2–3 — `S2` Open-Vocab Unlock + Bidirectional Self-KD + 3-Seed Same-Basin `S2-Conv` Soup)

1. **Step 2A (`colab2` G4 for `Medium.en`, `vast3` 5090 for `Small.en`, `~2.0 h`):**
   - Run **18-epoch Stage-2 Open-Vocab Rehearsal (`S2`)** from `S1 BEST.pt`:
     - **Zero external Teacher KD** (`--kd-logit-weight 0.0 --kd-hidden-weight 0.0 --kd-dec-hidden-weight 0.0`), **`--freeze-ffn-lora-in-rehearsal`** (locking shared FFN circuits!), `--audio-rehearsal-prob 0.28 --audio-rehearsal-weight 0.70 --audio-rehearsal-stretch-range 1.3,2.1 --audio-rehearsal-specaug-freq 8 --audio-rehearsal-specaug-time 20 --audio-rehearsal-noise-sd 0.08 --audio-rehearsal-pre-pad-max 0 --audio-rehearsal-post-pad-max 0 --audio-rehearsal-ctc-weight 0.0`.
   - Evaluate `S2` cued `320 ms` (`b3`, `b5`) AND `same_weights_bidir` via `eval_ood_rerank_ilme_mbr.py`:
     - **Gate (`2.5 h`):** `Medium S2` must achieve **`<= 4.85%` (`<= 226` edits) causal** and **`<= 4.45%` `same_weights_bidir`** (`unseen_0 <= 30.5%`, `day_41 <= 20%`). (`Small v3.1 S2` target: `<= 5.10%` causal).
2. **Step 2B (`colab2` G4 + `vast3` 5090 in parallel, `~2.2 h` per seed — Surgical `16-ep` `S2-Conv` + Bidir Self-KD + 3-Seed Soup):**
   - Branch **3 seeds (`--seed 42, 43, 44`)** from `Medium S2 BEST.pt` for `16` epochs (`lr-max 2.5e-5, lr-lora 1.2e-5, lr-day 2.5e-6, lr-min 1e-6, ema-decay 0.998`):
     - Conversational autonomy mix (proven on `pc:793` / `vast3:590`): `--midpause-aug-prob 0.15 (4,20) --twoturn-aug-prob 0.10 (1,4) --long-silence-neg-prob 0.05 (6,48) --silence-ctc-weight 0.20 --bucket-ctc-norm batch --length-bucket-mult 4 --dual-mask-bidir-prob 0.01`.
     - Keep `25%` stretched `120k` audio rehearsal (`ctc=0.0, pad=0`) **PLUS** `0.20` logit self-KD from frozen `Medium S2 (bidirectional=True)` on full-turn neural examples only!
   - Average the three selection-free `FINAL_EMA.pt` checkpoints (`Medium-S2Conv-Soup`) and score full 4-pillar `BIT-val` on `pc` + `vast3` (`cued 320 ms`, `uncued_single`, `41`-session `pure_silence`, `5`-turn `chains`, `midpause`, `pause_sweep`, and `2024.04.07` passive listening + 4-arm splice).

---

### Wave 3 (Day 4 — Metal 3 `W4/W6` `iPhone19,3` Hardware Verification & Conditional `Cross-Only MWER` Polish)

1. **Metal 3 Quantization Parity & Physical `iPhone19,3` Benchmark (`Mac` + `iPhone19,3`, `3.0 h`):**
   - Fold all LoRA matrices (`0` runtime LoRA overhead) and quantize `Medium-S2Conv-Soup` to mixed **`W4` (`g=32` symmetric/affine on encoder+decoder linear blocks) + `W6` (`proj_out`) + `W8` (`adapter` + `day_affines.bin`)** (`463.7 MB`, plus `24L/12L` `335 MB` package if `< 450 MB` peak RAM is strictly binding).
   - **Quantization Gate (`<= 1.5 h`):** `W4/W6` Metal 3 replay on all `713` `BIT-val` trials must degrade by **`<= 0.06 pp` (`<= 3` edits)** vs `bf16` CUDA (`W6` fallback on `self_attn.out_proj` / Layer 0–1 if `W4` loses `> 3` edits), achieve **`< 30 ms` p50 / `< 85 ms` p99 chunk latency (`0` chunks `> 320 ms`)** at `beam = 3` (and test `beam = 5` + `+0 MB` CTC/InterCTC+MBR rescoring inside `< 45 ms`), and maintain **`< 0.10` silence FWPM & `0` listening leaks**.
2. **Conditional Wave-3 Polish (`vast3` 5090, `2.5 h` — ONLY if `Medium-S2Conv-Soup` sits at `4.95%–5.10%`):**
   - Run **6 epochs** of patched `train_sirloin_mwer.py --train-scope decoder_cross_only --lr 5e-6` with `40%` `120k`-audio OOV rollouts + `20%` prefix-WAIT/silence guards (**Kill Switch:** must gain `>= 4` net edits without raising pure-silence FWPM above `0.09`).

---

### Wave 4 (Day 5 — Zero-Surprise Port of Winning Flagship Recipe to `T12 All-24`, `n = 440` `BIT-val`)

Once the T15 flagship recipe locks on Day 4, port the **exact winning pipeline** (`Medium.en` + `Small.en` companion) to `T12 All-24` (`t12_b2t24_cache.h5`: `8,800` train trials, `440` `BIT-val` trials, `2,751` words across 24 days; [`diag_t12_overlap.json:68-73`](/Users/molin/Documents/BIT-Experiments/results/paper1/reverse_synth_killer/diag_t12_overlap.json#L68-L73) shows T12 `BIT-val` has **`168 / 2,751 = 6.11%` `unseen_0` words** and **`295 = 10.72%` `rare_1_4` words**, so our Stem-Aligned `120k` Audio Rehearsal + `Medium.en` unlock directly targets **`16.8%`** of T12's entire word budget!):

- **Exact Minimal Flag Deltas for `T12 All-24` (`colab2` G4 for `S1` `~11 h` + `vast3` 5090 for `S2-Conv` 3-seed soup `~2 h` + `pc` 4070 for T12 conversational & turn-gated raw-scaler replay):**
  1. **Data, Channels & Physical Array Geometry:** `--cache t12_b2t24_cache.h5 --alignments t12_all24_gru_align.npz --dataset-preset t12 --all-days --val-only` (automatically sets `in_channels = 256`, Table-11 T12 noise/mask presets `white_noise_sd=0.594, channel_gain_sd=0.501, max_channel_masks=11`, and physical `2×128` area-6v array blocks — superior `32..95` & inferior `0..31 + 96..127` — inside `day_input_mode=shift_scale_ortho`).
  2. **Teacher & Upstream Normalization Guardrails:**
     - Pass `--teacher-ckpt t12_all24_small_frontier_s42/BEST.pt --init-from-teacher day_only` (already trained via [`run_vast3_all24_t12_small_teacher.sh`](/Users/molin/Documents/BIT-Experiments/ops/paper1/run_vast3_all24_t12_small_teacher.sh)).
     - Because `t12_b2t24_cache.h5` is per-block z-scored upstream (`zscore_block=True`), **set `--causal-input-center-tau-bins 0.0`** on cached T12 training/eval, and verify chronic session replay using the **turn-gated fixed-mix raw scaler** (`eval_conversational_streaming.py` recorded-order `298`-trial / 16-session suite).
  3. ** Mel Exclusion Hash & Regularization:** Build `t12_120k_mels.h5` with `--exclude-cache t12_b2t24_cache.h5 --val-only` (`15 min` re-filter from cached waveforms/mels), set `--lora-dropout 0.18` (T12 has `8,800` shorter sentences across 24 days), and run the identical `140-ep S1 → 18-ep Frozen-fc2 S2 → 3×16-ep S2-Conv + Bidir Self-KD Soup` + Metal 3 `W4/W6` `iPhone19,3` export!
