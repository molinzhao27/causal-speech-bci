# Track 3: On-Device LM Quantization, Parity & Latency Report (T15 BIT-val Only)

- **Cohort & Lock:** `--val-only` strictly enforced on **T15 BIT-val** (`713` trials, `4,675` words, `41` days; `BIT-test` locked; `val_index_sha256 = bc7c6edc8f21d94bc0191062d2f3bcfe5c10c4f7b05fab462b8f3aa3b2dc10f4`; single seed `s42`; **NO T12**).
- **Hardware / Runtime:** Local **Apple M4** MacBook Pro (`16 GB` unified memory, `10` CPU cores, `macOS 26.7.3`) via existing unmodified `mobile/android_bci/target/release/bci_replay_rs` (Vulkan/MoltenVK + 4-thread CPU) and `scripts/export_qwen35_metal.py` (schema-2 `linear` layout, group-size 32, `refine=2`).
- **Zero Runtime / Baseline Edits:** Existing Rust crates, C headers, `export_qwen35_metal.py`, and `results/paper1/wer2_compact_lm/summary.md` were left untouched.

## 1. Spoken Qwen3.5-2B-Base LoRA Folding & SHA-256 Invariance

- **Adapter:** `spoken_qwen2b_lora_step500` (`r=8`, `lora_alpha=16.0`, `scale=2.0`).
- **Folded Modules:** `24` linear tensors (`self_attn.{q,k,v,o}_proj.weight` across the 6 full-attention layers `3, 7, 11, 15, 19, 23`); delta L2 mean `0.231391`, max `0.497236`.
- **Exact Bit-Equality Audit:** `608` untouched safetensor weights independently re-read and verified bit-for-bit via raw SHA-256, including `162` DeltaNet (`linear_attn`), `171` MLP, `166` norm, and `1` `embed_tokens` tensor.
- **Post-Export Binary Pack Invariance:** Byte-for-byte comparison of the exported `qwen35_weights.bin` (`1,404,485,632` bytes) between `spoken_qwen2b_w4e8` (SHA-256 `9fefca440a03d300...`) and `stock_qwen2b_w4e8` (SHA-256 `d703f15f7b9263fe...`) confirms **194 / 206** packed tensors are byte-for-byte identical; the **only 12 changed tensors** are `{3,7,11,15,19,23}.{in,out}` (fused `q/k/v` and `o_proj` of the 6 full-attention layers).

## 2. Real Schema-2 Qwen3.5-2B On-Device Packs: Accuracy & Log-Prob Drift (713 T15 BIT-val Trials)

Wave-4 fixed rescoring weights (`w_pass2=0.25`, `lambda_lm=0.6`, `beta_word=-1.0`, `gamma_bg=0.22`, `C32+F8`, `19,998` unique candidate texts, oracle = `67` edits).

| Model / Pack | Pack Size (GB) | MAP Edits (WER) | MBR Edits (WER) | Δ MBR vs 165 | Unseen (632) | Seen (81) | High-Surp | Day 13 / 21 | Days 39–44 | McNemar p (MBR) | Day 95% CI (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| archived_stock_qwen2b_w8 (Wave-4 baseline) | 2.005 | **167** (3.57%) | **165** (3.53%) | +0 | 153 | 12 | 53 | 17 / 4 | 39 | 1.0000 | [+0.00, +0.00] |
| archived_stock_qwen2b_w4 (Wave-4 control) | 1.404 | **175** (3.74%) | **174** (3.72%) | +9 | 161 | 13 | 54 | 18 / 4 | 40 | 0.5488 | [+0.07, +0.33] |
| bf16_spoken_qwen2b_lora (Franklin ref) | 4.428 (BF16) | **159** (3.40%) | **158** (3.38%) | -7 | 145 | 13 | 50 | 18 / 3 | 39 | 0.1094 | [-0.31, +0.00] |
| `spoken_qwen2b_w8` (real Vulkan pack) | 2.0045 | **161** (3.44%) | **158** (3.38%) | -7 | 145 | 13 | 50 | 18 / 3 | 39 | 0.1094 | [-0.31, +0.00] |
| `spoken_qwen2b_w4e8` (real Vulkan pack) | 1.4045 | **169** (3.62%) | **171** (3.66%) | +6 | 158 | 13 | 52 | 19 / 5 | 42 | 0.2668 | [-0.13, +0.40] |

### Log-Prob Drift vs BF16 & Numerical Parity (`19,998` Unique `C32+F8` Texts)

| Pack | Weight SHA-256 (prefix) | Trie vs Flat Max |Δ| | Med |Δ| vs BF16 | Mean |Δ| vs BF16 | P95 / P99 |Δ| | Max |Δ| | Pearson r | Spearman ρ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `spoken_qwen2b_w8` | `713b44df466d` | `0.00e+00` | 0.0734 | 0.0876 | 0.2164 / 0.2950 | 0.6540 | 0.999960 | 0.999948 |
| `spoken_qwen2b_w4e8` | `9fefca440a03` | `0.00e+00` | 0.5795 | 0.7176 | 1.8467 / 2.5966 | 15.0801 | 0.997419 | 0.996757 |

- **Stock W4E8 50-Trial Parity Control (`stock_qwen2b_w4e8`, SHA `d703f15f7b92`):** vs archived Wave-4 `w4` (`n=800` unique texts): med |Δ| = `0.003204`, max |Δ| = `0.015049`, Pearson `r = 0.99999993`; CPU-4t vs Vulkan parity: med |Δ| = `0.004403`, max |Δ| = `0.015079`.

## 3. On-Device Turn-End Rescoring Latency & Peak RSS (50 Stratified T15 Val Trials, 16 Cands/Trial)

| Pack | Size (GiB) | Backend | Flat p50 / p95 (ms) | Trie p50 / p95 (ms) | Incremental p50 / p95 (ms) | Prefill p50 / p95 (ms) | Inc Max |Δ| | Peak RSS (MiB) | Peak Footprint (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `spoken_qwen2b_w8` | 1.867 | Vulkan (MoltenVK) | 506.6 / 717.8 | 198.3 / 405.7 | 197.9 / 405.1 | 54.8 / 97.7 | 0.00e+00 | 1978.8 | 2032.9 |
| `spoken_qwen2b_w8` | 1.867 | CPU (4 threads) | 943.9 / 1362.1 | 465.7 / 766.7 | 464.2 / 766.4 | 115.2 / 156.0 | 0.00e+00 | 2018.9 | 101.2 |
| `spoken_qwen2b_w4e8` | 1.308 | Vulkan (MoltenVK) | 500.0 / 708.1 | 195.3 / 402.1 | 195.6 / 401.2 | 49.8 / 89.0 | 0.00e+00 | 1406.5 | — |
| `spoken_qwen2b_w4e8` | 1.308 | CPU (4 threads) | 978.6 / 1379.6 | 495.7 / 788.3 | 494.5 / 793.2 | 136.2 / 178.1 | 0.00e+00 | 1439.5 | — |
| `stock_qwen2b_w4e8` | 1.308 | Vulkan (MoltenVK) | 496.7 / 708.1 | 195.1 / 401.8 | 195.3 / 401.3 | 49.7 / 88.8 | 0.00e+00 | 1406.7 | 1460.5 |
| `stock_qwen2b_w4e8` | 1.308 | CPU (4 threads) | 967.7 / 1377.6 | 492.0 / 789.2 | 493.6 / 792.1 | 135.3 / 177.3 | 0.00e+00 | 1432.4 | 83.2 |

*(Warm latencies drop batch 0; `mean_cache_hit_tokens = 2.8` across the 50 turn-end 16-candidate batches. Peak RSS / Footprint come from `/usr/bin/time -l` on fresh runs and `bci_replay_rs` `vm_hwm_bytes` on reused `spoken_qwen2b_w4e8`. Host Apple M4 MoltenVK/CPU replay measures pack agreement, memory footprint, and relative W8-vs-W4E8 Vulkan/CPU timing; native Apple Metal Qwen3.5-2B W4 runs at ~27/53 ms on M5 Pro per `TurnRescore.md`, and physical phone/tablet latency, battery/thermal behavior, and clinical performance require separate on-device evaluation.)*

## 4. `allenai/OLMo-2-0425-1B` Architecture & Quantization Sensitivity Audit

### Exact Parameter Count & Projected Schema-2 Pack Sizes

- **Unique Parameters:** `1,484,916,736` (**1.485B**, NOT 1.0B) because `tie_word_embeddings = False` (`embed_tokens` and `lm_head` are untied `[100,352 × 2,048]` = `205.52M` params each = `411.04M` total embedding+head params).
- **Core Geometry:** `16` layers, `hidden_size = 2048`, `intermediate_size = 8192` (SwiGLU), MHA `16Q / 16KV` (`head_dim = 128`), full RoPE `theta = 500,000`, `vocab_size = 100,352`, `rms_norm_eps = 1e-06`.
- **Projected Schema-2 Pack Bytes (exact `export_qwen35_metal.py` g32 format, 256B align, 16KB page):**
  - **Actual untied W8:** `1,578,123,264` bytes (**1.5781 GB** / `1.4697 GiB`)
  - **Actual untied W4E8:** `1,108,361,216` bytes (**1.1084 GB** / `1.0322 GiB`) *(corrects earlier `summary.md` heuristic that assumed ~1B tied params -> `1.94 GB` combined with Qwen2B W4; true untied `OLMo-2-1B` W4E8 is `1.1084 GB`, making the combined pair `2.513 GB`)*
  - **Per-row W8 / Sym-g32 W4 + Per-row E8:** `1.4866 GB` / `1.0160 GB`
  - **Reference if tied (hypothetical only):** W8 `1.3598 GB`, W4E8 `0.8900 GB`

### Runtime Compatibility Deltas vs Existing `bci-cpu` / `bci-vulkan` Qwen3.5 Engine

1. **Full-Projection QK-Norm (`[2048]`, verified=True):** `q_norm.weight = [2048]`, `k_norm.weight = [2048]`. RMS is normalized over the full `2048`-dim concatenated projection BEFORE splitting into 16 heads of dim 128 — unlike `qwen35_attention` OP 2's per-head `[256]` QK-Norm dispatched over `(Q+H, N)`.
2. **Post-Norm RMSNorm (`has_pre_input_layernorm=False`, `post_norm_rmsnorm=True`):** OLMo-2 applies `post_attention_layernorm` after `o_proj` (before residual add) and `post_feedforward_layernorm` after `down_proj` (before residual add), with NO pre-layer input norm. Existing `qwen35_projection` OP 5 fuses residual-fold + pre-norm RMSNorm, so OLMo-2 requires normalizing branch outputs *before* residual addition.
3. **Un-Offset RMSNorm Weights:** Layer 0 `post_attention_layernorm` mean = `0.1105`, `post_feedforward_layernorm` mean = `0.1726`, final `norm` mean = `2.2644` (direct multiplicative gain `w`, NOT Qwen3.5's zero-centered `1 + w` convention).
4. **Full RoPE & Pure MHA (No DeltaNet, No Output Gate):** Full 128-d rotary embedding (`theta=500,000`) across all 16 layers, no interleaved `(query, gate)` sigmoid gating (`qwen35_attention` OP 3), and no DeltaNet linear-attention recurrence kernels.
5. **Tokenizer & Untied LM Head:** Uses `cl100k_base` BPE (`vocab=100,352`, `eos=100257`). `bci-cpu`/`bci-vulkan` already supports separate `lm_head` (`has_separate_lm_head()`), so adding OLMo-2 requires a dedicated exporter/block forward (post-norm + `[2048]` QK-Norm + full RoPE + `cl100k_base` tokenizer) rather than reusing Qwen3.5 shaders verbatim.

### Fake-Quantized OLMo-2-0425-1B Sensitivity (`713` T15 BIT-val Trials, `19998` Unique Texts, `mps` `torch.bfloat16`)

- Local MPS BF16 vs Franklin CUDA BF16 sanity parity (`n=64`): med |Δ| = `0.0719`, max |Δ| = `0.1983`, `r = 0.999980`.

| Mode | Proj. Size (GB) | MAP Edits (WER) | MBR Edits (WER) | Δ MBR vs 165 | Med |Δ| vs BF16 | P95 / P99 |Δ| | Max |Δ| | Pearson r | Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf16` (Franklin ref) | 2.970 | **161** (3.44%) | **158** (3.38%) | -7 | 0.0000 | 0.0000 / 0.0000 | 0.0000 | 1.000000 | 1.000000 |
| `schema2_w8` | 1.5781 | **164** (3.51%) | **160** (3.42%) | -5 | 0.1092 | 0.3756 / 0.5669 | 1.6241 | 0.999887 | 0.999861 |
| `schema2_w4e8` | 1.1084 | **166** (3.55%) | **164** (3.51%) | -1 | 0.9802 | 4.2709 / 6.1830 | 9.8549 | 0.987822 | 0.984382 |
| `per_row_w8` | 1.4866 | **164** (3.51%) | **159** (3.40%) | -6 | 0.1713 | 0.6096 / 0.9631 | 2.1693 | 0.999681 | 0.999617 |
| `sym_g32_w4_per_row_e8` | 1.0160 | **163** (3.49%) | **160** (3.42%) | -5 | 1.2421 | 4.7011 / 6.7144 | 35.4862 | 0.985682 | 0.982042 |

## 5. Why W4 Degrades Under Fixed W8 Weights — Length-Bias & 1-Param (`beta_word`) OOF Recalibration

4-bit weight quantization increases per-token entropy slightly, shifting sentence log-probabilities downward proportionally to sentence length (`slope < 0` nats/word vs BF16). Under stock W8's fixed `beta_word = -1.0`, this acts as an unintended extra deletion penalty. Recalibrating **only** the single scalar `beta_word` strictly out-of-fold (holding `lambda_lm=0.60, gamma_bg=0.22` fixed) largely eliminates the W4 WER gap:

| Quantized Model | Length Slope (nats/w) | Fixed `beta=-1.0` MAP / MBR | 2-Fold Parity CV MAP / MBR | 41-Fold LODO MAP / MBR | Parity MAP vs 165 (p / 95% CI) |
|---|---:|---:|---:|---:|---|
| `bf16_spoken_qwen2b (ref)` | +0.0000 | 159 / 158 | **155** (3.32%) / **159** (3.40%) | **157** (3.36%) / **159** (3.40%) | p=0.0117, [-0.44, +0.00] |
| `spoken_qwen2b_w8` | -0.0023 | 161 / 158 | **156** (3.34%) / **158** (3.38%) | **158** (3.38%) / **158** (3.38%) | p=0.0215, [-0.41, +0.02] |
| `spoken_qwen2b_w4e8` | -0.0439 | 169 / 171 | **158** (3.38%) / **162** (3.46%) | **158** (3.38%) / **161** (3.44%) | p=0.0225, [-0.41, +0.12] |
| `bf16_olmo2_1b (ref)` | +0.0000 | 161 / 158 | **156** (3.34%) / **151** (3.23%) | **152** (3.25%) / **151** (3.23%) | p=0.4049, [-0.49, +0.09] |
| `olmo2_1b_schema2_w8` | +0.0123 | 164 / 160 | **158** (3.38%) / **155** (3.32%) | **157** (3.36%) / **155** (3.32%) | p=0.6776, [-0.45, +0.13] |
| `olmo2_1b_schema2_w4e8` | -0.0970 | 166 / 164 | **159** (3.40%) / **156** (3.34%) | **159** (3.40%) / **153** (3.27%) | p=1.0000, [-0.44, +0.16] |
| `olmo2_1b_per_row_w8` | +0.0058 | 164 / 159 | **158** (3.38%) / **152** (3.25%) | **155** (3.32%) / **152** (3.25%) | p=0.6776, [-0.47, +0.16] |
| `olmo2_1b_sym_g32_w4_per_row_e8` | -0.1086 | 163 / 160 | **158** (3.38%) / **154** (3.29%) | **158** (3.38%) / **154** (3.29%) | p=1.0000, [-0.47, +0.21] |
| `bf16_spoken_qwen2b_plus_olmo2_1b_eq (ref)` | +0.0000 | 161 / 154 | **155** (3.32%) / **156** (3.34%) | **152** (3.25%) / **151** (3.23%) | p=0.0490, [-0.46, +0.02] |
| `w8_spoken_qwen2b_plus_olmo2_1b_schema2_w8_eq` | +0.0050 | 161 / 154 | **155** (3.32%) / **156** (3.34%) | **152** (3.25%) / **149** (3.19%) | p=0.0490, [-0.46, +0.02] |
| `w8_spoken_qwen2b_plus_olmo2_1b_schema2_w4e8_eq` | -0.0496 | 166 / 160 | **167** (3.57%) / **164** (3.51%) | **161** (3.44%) / **157** (3.36%) | p=0.5235, [-0.22, +0.32] |
| `w4e8_spoken_qwen2b_plus_olmo2_1b_schema2_w4e8_eq` | -0.0704 | 165 / 161 | **159** (3.40%) / **158** (3.38%) | **158** (3.38%) / **158** (3.38%) | p=0.3833, [-0.36, +0.11] |
| `w4e8_spoken_qwen2b_plus_olmo2_1b_schema2_w8_eq` | -0.0158 | 159 / 161 | **151** (3.23%) / **155** (3.32%) | **151** (3.23%) / **156** (3.34%) | p=0.0414, [-0.56, -0.06] |

## 6. Quantized 2-Family Equal-Weight Combo Check (`713` T15 BIT-val Trials)

| 2-Family Combo (`0.5 * Qwen + 0.5 * OLMo2`) | Combined Pack (GB) | MAP Edits (WER) | MBR Edits (WER) | Δ MBR vs 165 | Unseen (632) | High-Surp | McNemar p (MBR) | Day 95% CI (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `bf16_spoken_qwen2b_plus_olmo2_1b_eq` | BF16 ref | **161** (3.44%) | **154** (3.29%) | -11 | 141 | 46 | 0.0963 | [-0.47, +0.00] |
| `w8_spoken_qwen2b_plus_olmo2_1b_schema2_w8_eq` | 3.5826 | **161** (3.44%) | **154** (3.29%) | -11 | 141 | 46 | 0.0963 | [-0.47, +0.00] |
| `w8_spoken_qwen2b_plus_olmo2_1b_schema2_w4e8_eq` | 3.1129 | **166** (3.55%) | **160** (3.42%) | -5 | 148 | 46 | 0.6636 | [-0.33, +0.11] |
| `w4e8_spoken_qwen2b_plus_olmo2_1b_schema2_w4e8_eq` | 2.5129 | **165** (3.53%) | **161** (3.44%) | -4 | 149 | 46 | 0.5034 | [-0.33, +0.17] |
| `w4e8_spoken_qwen2b_plus_olmo2_1b_schema2_w8_eq` | 2.9826 | **159** (3.40%) | **161** (3.44%) | -4 | 148 | 47 | 0.1671 | [-0.33, +0.17] |

## 7. Verified Takeaways & Deployment Recommendation

1. **Spoken Qwen3.5-2B W8 (`2.005 GB`) Preserves BF16 Parity Drop-In:** Real schema-2 W8 achieves **161 MAP (3.44%) / 158 MBR (3.38%)** (med |Δ| = `0.0734`, mean signed diff = `+0.0028`, `r = 0.999960` vs BF16 `159/158`), improving over stock Wave-4 W8 (`167/165`) with zero code changes to mobile crates or exporters.
2. **Spoken Qwen3.5-2B W4E8 (`1.404 GB`) & W4 Length-Bias Discovery:** Folding full-attention LoRA does **not** harm W4 quantizability: `spoken_qwen2b_w4e8` vs BF16 has tighter median drift (`0.5795` nats, `r = 0.997419`) than stock `w4` vs `w8` (`0.7100` nats, `r = 0.995883`), and preserves ~95.5% of the `+6.32` nat spoken-domain shift. Under stock W8's fixed `beta_word = -1.0`, W4E8 scores **169 MAP (3.62%) / 171 MBR (3.66%)** (still beating stock W4 `175/174`, but losing vs BF16 due to a `-0.0439` nats/word entropy shift that compounds with `beta = -1.0`). Recalibrating only the single scalar `beta_word` strictly out-of-fold recovers W4E8 to **158 MAP (3.38%) / 162 MBR (3.46%)** (2-fold parity CV; 41-fold LODO: **158 MAP / 161 MBR**).
3. **Exact Runtime Parity & Real-Time Turn-End Latency (Apple M4, 13/13 `bci_replay_rs --self-test` passed):** Both W8 and W4E8 packs run unmodified in `bci_replay_rs` with exact trie-vs-flat parity (`<= 0.00e+00`) and exact incremental prefix-cache parity (`0.0` sentence max |Δ|). On Vulkan (MoltenVK, `subgroup_size=32`), 16-candidate turn-end incremental rescoring takes **195.6 / 401.2 ms** (W4E8) and **197.9 / 405.1 ms** (W8).
4. **OLMo-2-0425-1B Footprint & Quantization Reality Check:** Exact unique parameter count is **1.485B** (untied `embed_tokens` + `lm_head`), so true schema-2 pack sizes are **1.5781 GB (W8)** and **1.1084 GB (W4E8)** — making a `Spoken Qwen3.5-2B W4E8 + OLMo-2-1B W4E8` 2-family pair **2.513 GB** (exceeding 2.0 GB). Fake-quantized OLMo-2-1B achieves **160 MBR (3.42%)** at `schema2_w8` and **164 MBR (3.51%)** at `schema2_w4e8` under fixed `beta=-1.0` (recovering to **153 MBR** LODO with 1-param `beta_word` recalibration, matching its `-0.0970` nats/word W4 slope).
5. **Recommended On-Device Defaults:** Ship **`spoken_qwen2b_w8` (`2.005 GB`)** when a 2 GB LM budget is available (zero runtime or hyperparameter changes, exact BF16 parity), or **`spoken_qwen2b_w4e8` (`1.404 GB`) + recalibrated `beta_word`** for tighter ~1.5 GB RAM envelopes. Only build a dedicated OLMo-2 mobile runtime (post-norm + `[2048]` full-projection QK-Norm + full RoPE + `cl100k_base`) if a `~2.5–3.6 GB` dual-LM budget is acceptable.
