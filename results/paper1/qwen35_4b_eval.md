# Qwen3.5-4B-Base Validation Evaluation on T15 (713 Trials, `--val-only`)

Full-cohort evaluation of official `Qwen/Qwen3.5-4B-Base` (revision `1001bb4d826a52d1f399e183466143f4da7b741b`, 32 layers, `d = 2560`, `ff = 9216`, 16 DeltaNet key heads repeated `2×` across 32 value heads, 16Q/4KV GQA) exported via `scripts/export_qwen35_metal.py --val-only --layout linear` and scored on all **713 real T15 validation trials (4,675 words, 22,258 distinct candidate texts)** using the Rust Vulkan 1.3 engine (`bci-vulkan`) on Apple M4.

## Bottom Line

- **Our Rust Vulkan 1.3 `Qwen3.5-4B` implementation works end-to-end on real trained weights and matches official HuggingFace `transformers` BF16.**
- **For single-model T15 speech rescoring, `Qwen3.5-2B-Base` remains the clear sweet spot over `4B`.** Despite `4B W8` achieving **+1.34 nats higher mean log-probability** on the 667 reference sentences present in the beams (`-35.47` vs `-36.81`, winning on `69.3%` of sentences), `4B` did **not** beat `2B W8` on WER across any causal or padded-union beam width (`4B W4E8` tied `2B W4E8` at `4.02%` vs `4.04%`, `p = 0.8555`; `4B W8` scored `4.04%` vs `2B W8`'s `3.91%` on Beam-16, `p = 0.4421`, and `4.04%` vs `3.79%` on Beam-32, `p = 0.4583`).
- **On a Galaxy Tab S12 Ultra, stay with `Qwen3.5-2B` (`W4E8` for live low-flicker / memory efficiency, `W8` for turn-end accuracy).** `4B` costs ~2.1–2.2× the weight memory (`2.72 / 4.18 GiB`) and ~2× the GPU latency without lowering standalone WER.
- **Complementary errors:** `4B` fixed genuine semantic/proper-noun misses (`persian gulf`, `trudeau`, `paramedic`, `barbecues`, `garland`), while losing on colloquial/unusual prompts where its weaker penalty on offbeat phrases let overconfident acoustics win. An exploratory 75/25 `2B W8 + 4B W8` ensemble on Padded Union `16+8` reached **3.51% WER (164 edits)** vs `3.64%` (`170`) for `2B W8` alone (exploratory; not cross-fitted).

## Verification on Real Trained 4B Weights

1. **Pack export integrity:**
   - `Qwen35-4B-Base-W4E8-linear`: `2,923,233,280` bytes (`2,787.81 MiB`), SHA-256 `1824c4c1bf3cc6676584e9a70e94e1f9b2259c57776f1e8971725c7a3e3e42f6`.
   - `Qwen35-4B-Base-W8-linear`: `4,482,990,080` bytes (`4,275.31 MiB`), SHA-256 `ad50e0bc135de2e746afed6a3e21f88117a61dbb4b6f7fd37403d6171d15e326`.
2. **Rust Vulkan vs. Metal `2B W4E8` harness sanity check (20 trials, 625 scores):** `mean_abs = 0.00365 nats`, `max_abs = 0.01884 nats`.
3. **Rust Vulkan vs. Rust CPU on real `4B W4E8` (3 trials, 95 scores):** `mean_abs = 0.00988 nats`, `max_abs = 0.02734 nats`.
4. **Rust Vulkan `4B W8` vs. official HuggingFace `transformers` BF16 (`Qwen3_5ForCausalLM`, Trial 0, 5 candidates):**
   - `Streaming season is opening boys.`: HF BF16 `-53.3179`, Vulkan W8 `-53.7640` (`-0.446` nats quantization delta).
   - `Streaming season is opening toys.`: HF BF16 `-54.6793`, Vulkan W8 `-55.0942` (`-0.415`).
   - `Dreaming season is opening boys.`: HF BF16 `-47.7890`, Vulkan W8 `-47.7528` (`+0.036`).
   - `Screaming season is opening boys.`: HF BF16 `-47.7794`, Vulkan W8 `-48.3406` (`-0.561`).
   - `Streaming season is opening boy's.`: HF BF16 `-57.9586`, Vulkan W8 `-58.3106` (`-0.352`).
   - Confirmed in upstream `transformers/models/qwen3_5/modeling_qwen3_5.py` that `query` and `key` use `repeat_interleave(num_v_heads // num_k_heads, dim=2)`, matching our `h / 2` grouping in `bci-vulkan` and `bci-cpu`.

## 713-Trial Real T15 Validation Results (Matched `sentPeriod` Recipe)

All columns use the exact same candidate pools, acoustic/ILME scores, and `sentPeriod` MAP scoring recipe (`gamma = 0.22, lm_weight = 0.60, per_word = -1.0`) from [wave4_accuracy_ablations.md](wave4_accuracy_ablations.md). Union rows (`U8`, `U16`, `UF8`) are parity cross-fitted.

| Pool | Oracle | `0.8B W8` (period) | `2B W4E8` | `2B W8` | `4B W4E8` | `4B W8` |
|---|---:|---:|---:|---:|---:|---:|
| Causal Beam-3 (`C3`) | 3.68% (172) | — | 4.56% (213) | **4.47% (209)** | 4.66% (218) | 4.58% (214) |
| Causal Beam-8 (`C8`) | 2.65% (124) | — | 4.15% (194) | **4.04% (189)** | 4.24% (198) | 4.19% (196) |
| Causal Beam-16 (`C16`) | 2.12% (99) | 4.56% (213) | 4.04% (189) | **3.91% (183)** | 4.02% (188) | 4.04% (189) |
| Causal Beam-32 (`C32`) | 1.67% (78) | — | 4.00% (187) | **3.79% (177)** | 4.02% (188) | 4.04% (189) |
| Pass-2 Beam-8 (`P8`) | 2.27% (106) | — | **4.83% (226)** | 4.86% (227) | **4.83% (226)** | **4.83% (226)** |
| Padded Pass-2 (`F8`) | 2.27% (106) | — | 4.24% (198) | **4.13% (193)** | 4.17% (195) | 4.26% (199) |
| Unpadded Union `16+8` (`U8`) | 1.69% (79) | 4.92% (230) | 4.28% (200) | **3.87% (181)** | 4.00% (187) | 4.13% (193) |
| Unpadded Union `16+16` (`U16`) | 1.52% (71) | 5.43% (254) | 4.30% (201) | **3.96% (185)** | 4.02% (188) | 4.19% (196) |
| Padded Union `16+8` (`UF8`) | 1.69% (79) | 3.94% (184) | 4.00% (187) | **3.74% (175)** | 3.94% (184) | 4.21% (197) |

### Paired Contrasts (713 Trials, 41 Recording Days)

| Contrast | Pool | Edits | Δ pp | Day 95% CI | Fixed / Lost | McNemar `p` | Day `p` |
|---|---|---:|---:|---:|---:|---:|---:|
| `4B W4E8` vs `2B W4E8` | `C16` | 188 vs 189 | -0.021 | [-0.318, +0.258] | 14 / 16 | 0.8555 | 1.0000 |
| `4B W8` vs `2B W8` | `C16` | 189 vs 183 | +0.128 | [-0.184, +0.435] | 11 / 16 | 0.4421 | 0.5084 |
| `4B W8` vs `4B W4E8` | `C16` | 189 vs 188 | +0.021 | [-0.179, +0.222] | 9 / 6 | 0.6072 | 1.0000 |
| `4B W4E8` vs `2B W4E8` | `C32` | 188 vs 187 | +0.021 | [-0.299, +0.313] | 16 / 17 | 1.0000 | 1.0000 |
| `4B W8` vs `2B W8` | `C32` | 189 vs 177 | +0.257 | [-0.083, +0.586] | 12 / 17 | 0.4583 | 0.1861 |
| `4B W8` vs `2B W8` | `UF8` | 197 vs 175 | +0.471 | — | 13 / 27 | 0.0385 | 0.0572 |

### Controls Checked
- **Recipe / hyperparameter sensitivity:** Sweeping `(gamma ∈ {0.15, 0.22, 0.30}, lm_weight ∈ {0.45..0.80}, per_word ∈ {-2..+1})` did not improve held-out `4B W8` on `C16` (`197` held-out vs `189` default) or `C32` (`193` vs `189`).
- **Prompt format (`spokenPrompt` on first 100 trials, `C16`):** `4B W4E8 sentPeriod = 30` edits vs `2B W8 sentPeriod = 31` vs `4B W4E8 spokenPrompt = 32` (`0.15/0.6/+3`) or `34` (`0.22/0.6/-1`).
- **Word-edit MBR decoding:** `4B W8 C32` moved from `189` (MAP) to `184` (`3.94%`, `T=1`), still behind `2B W8 C32` (`177` MAP / `176` `MBR T=2`).
- **Measured Apple M4 Vulkan (MoltenVK) shared-trie timing (all ~31 union candidates/trial):**
  - `4B W4E8`: load `5.61 s`, mean `819.1 ms`, p50 `828.7 ms`, p95 `1,480.1 ms`.
  - `4B W8`: load `9.08 s`, mean `859.7 ms`, p50 `867.1 ms`, p95 `1,547.6 ms`.
  - (Full union batches contain ~2.3× more candidates than a standard Beam-16 turn-end call; physical Galaxy Tab S12 timing remains unmeasured.)

### Why Bigger Base LM Saturated Here (Error Anatomy on `C32`)
- **78 / 177** remaining `2B W8` errors (`1.67%` WER) are **acoustic beam misses** (not present in Beam-32 at all).
- Of the **99** recoverable edits inside Beam-32:
  - **22 edits:** Both `2B` and `4B` already ranked the oracle higher than the winner, but the acoustic decoder was overconfident.
  - **60 edits:** At least one base LM ranked a wrong candidate higher than the oracle (including unusual/synthetic B2T'25 prompts where a stronger web-text prior pushes away from the spoken prompt, and colloquial phrases where `4B` assigned narrower log-prob penalties to implausible alternatives than `2B`).
- **Implication for lowering WER below ~3.5%:** Scaling the general-purpose base LM beyond `2B` has hit diminishing returns on T15; the highest-leverage next accuracy wins are **better acoustic models / padded Pass-2**, **domain-calibrated / speech-adapted LM scoring**, or **combining diverse signals (e.g., padded Pass-2 + acoustic calibration)**.

BIT-test remained strictly locked throughout (`--val-only`).
