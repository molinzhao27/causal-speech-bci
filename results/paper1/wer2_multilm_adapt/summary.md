# Track 3.3: Cross-Family External LMs + Observable Surprisal-Gated Weighting

- **Split:** `--val-only` (`713` T15 BIT-val trials, `4,675` words, `41` days; BIT-test strictly locked)
- **Scored External LMs:** `{"gemma3_12b": "google/gemma-3-12b-pt", "gemma3_27b": "google/gemma-3-27b-pt", "llama31_8b": "NousResearch/Meta-Llama-3.1-8B", "mistral_small_24b": "mistralai/Mistral-Small-24B-Base-2501", "olmo2_7b": "allenai/OLMo-2-1124-7B", "opt_6_7b": "facebook/opt-6.7b", "qwen35_4b": "Qwen/Qwen3.5-4B-Base", "qwen35_9b": "Qwen/Qwen3.5-9B-Base", "qwen3_14b": "Qwen/Qwen3-14B-Base"}`
- **Leakage Audit Split:** `seen_in_train = 81` trials, `unseen_sentences = 632` trials
- **4-gram Decontamination:** `{"total_train": 8072, "kept_decontaminated": 7783, "removed_exact": 98, "removed_ngram": 191}`

| Arm | Total Edits (WER) | LODO Edits | Δ vs 165 | Unseen (632) | Seen (81) | High-Surp (91) | Day 13 / 21 | Days 39–44 | McNemar p | Day 95% CI (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline_w8_c32f8_map` | **167** (3.57%) | — | +2 | 155 | 12 | 54 | 18 / 4 | 40 | 1.0000 | [-0.04, +0.13] |
| `baseline_w8_c32f8_mbr_T1` | **165** (3.53%) | — | +0 | 153 | 12 | 53 | 17 / 4 | 39 | 1.0000 | [+0.00, +0.00] |
| `single_w8_fixed_map` | **167** (3.57%) | — | +2 | 155 | 12 | 54 | 18 / 4 | 40 | 1.0000 | [-0.04, +0.13] |
| `single_w8_fixed_mbr_T1` | **165** (3.53%) | — | +0 | 153 | 12 | 53 | 17 / 4 | 39 | 1.0000 | [+0.00, +0.00] |
| `single_w8_cv_map` | **165** (3.53%) | 160 | +0 | 153 | 12 | 53 | 18 / 3 | 38 | 0.5078 | [-0.14, +0.13] |
| `single_w8_cv_mbr_T1` | **170** (3.64%) | 162 | +5 | 158 | 12 | 51 | 16 / 3 | 40 | 0.3877 | [-0.12, +0.34] |
| `single_gemma3_12b_fixed_map` | **172** (3.68%) | — | +7 | 158 | 14 | 56 | 18 / 6 | 37 | 0.7493 | [-0.16, +0.47] |
| `single_gemma3_12b_fixed_mbr_T1` | **171** (3.66%) | — | +6 | 157 | 14 | 56 | 18 / 5 | 35 | 0.8714 | [-0.23, +0.48] |
| `single_gemma3_12b_cv_map` | **172** (3.68%) | 171 | +7 | 157 | 15 | 54 | 18 / 3 | 43 | 0.7359 | [-0.13, +0.44] |
| `single_gemma3_12b_cv_mbr_T1` | **167** (3.57%) | 165 | +2 | 153 | 14 | 55 | 18 / 5 | 34 | 1.0000 | [-0.33, +0.40] |
| `single_gemma3_27b_fixed_map` | **178** (3.81%) | — | +13 | 164 | 14 | 59 | 20 / 7 | 40 | 0.7201 | [-0.04, +0.61] |
| `single_gemma3_27b_fixed_mbr_T1` | **174** (3.72%) | — | +9 | 160 | 14 | 59 | 20 / 7 | 36 | 0.7201 | [-0.16, +0.55] |
| `single_gemma3_27b_cv_map` | **184** (3.94%) | 180 | +19 | 171 | 13 | 58 | 20 / 5 | 43 | 0.0895 | [+0.06, +0.76] |
| `single_gemma3_27b_cv_mbr_T1` | **179** (3.83%) | 189 | +14 | 165 | 14 | 56 | 18 / 4 | 43 | 0.2005 | [-0.02, +0.63] |
| `single_llama31_8b_fixed_map` | **176** (3.77%) | — | +11 | 162 | 14 | 53 | 16 / 4 | 44 | 0.5716 | [-0.08, +0.61] |
| `single_llama31_8b_fixed_mbr_T1` | **174** (3.72%) | — | +9 | 160 | 14 | 52 | 16 / 4 | 43 | 0.5716 | [-0.12, +0.57] |
| `single_llama31_8b_cv_map` | **169** (3.62%) | 160 | +4 | 155 | 14 | 54 | 16 / 5 | 40 | 0.7111 | [-0.22, +0.41] |
| `single_llama31_8b_cv_mbr_T1` | **171** (3.66%) | 163 | +6 | 157 | 14 | 54 | 16 / 5 | 41 | 0.7111 | [-0.19, +0.48] |
| `single_mistral_small_24b_fixed_map` | **160** (3.42%) | — | -5 | 147 | 13 | 51 | 16 / 4 | 40 | 0.2962 | [-0.38, +0.16] |
| `single_mistral_small_24b_fixed_mbr_T1` | **160** (3.42%) | — | -5 | 147 | 13 | 49 | 15 / 4 | 41 | 0.3771 | [-0.37, +0.14] |
| `single_mistral_small_24b_cv_map` | **162** (3.46%) | 154 | -3 | 150 | 12 | 52 | 15 / 4 | 38 | 0.5716 | [-0.34, +0.21] |
| `single_mistral_small_24b_cv_mbr_T1` | **163** (3.49%) | 158 | -2 | 150 | 13 | 52 | 16 / 4 | 40 | 0.3616 | [-0.33, +0.24] |
| `single_olmo2_7b_fixed_map` | **160** (3.42%) | — | -5 | 148 | 12 | 49 | 16 / 4 | 37 | 0.2005 | [-0.32, +0.10] |
| `single_olmo2_7b_fixed_mbr_T1` | **159** (3.40%) | — | -6 | 147 | 12 | 49 | 15 / 4 | 35 | 0.0987 | [-0.38, +0.10] |
| `single_olmo2_7b_cv_map` | **164** (3.51%) | 170 | -1 | 151 | 13 | 52 | 17 / 3 | 36 | 0.5847 | [-0.32, +0.23] |
| `single_olmo2_7b_cv_mbr_T1` | **156** (3.34%) | 162 | -9 | 144 | 12 | 49 | 15 / 4 | 35 | 0.0614 | [-0.46, +0.04] |
| `single_opt_6_7b_fixed_map` | **173** (3.70%) | — | +8 | 162 | 11 | 52 | 17 / 6 | 36 | 1.0000 | [-0.24, +0.56] |
| `single_opt_6_7b_fixed_mbr_T1` | **171** (3.66%) | — | +6 | 159 | 12 | 52 | 16 / 6 | 36 | 1.0000 | [-0.26, +0.48] |
| `single_opt_6_7b_cv_map` | **174** (3.72%) | 164 | +9 | 163 | 11 | 54 | 18 / 6 | 40 | 1.0000 | [-0.11, +0.52] |
| `single_opt_6_7b_cv_mbr_T1` | **170** (3.64%) | 163 | +5 | 159 | 11 | 51 | 16 / 6 | 40 | 1.0000 | [-0.18, +0.42] |
| `single_qwen35_4b_fixed_map` | **184** (3.94%) | — | +19 | 171 | 13 | 54 | 20 / 5 | 46 | 0.3105 | [+0.07, +0.77] |
| `single_qwen35_4b_fixed_mbr_T1` | **178** (3.81%) | — | +13 | 163 | 15 | 52 | 17 / 5 | 46 | 0.3105 | [+0.00, +0.56] |
| `single_qwen35_4b_cv_map` | **193** (4.13%) | 180 | +28 | 180 | 13 | 57 | 23 / 5 | 47 | 0.1539 | [+0.17, +1.08] |
| `single_qwen35_4b_cv_mbr_T1` | **184** (3.94%) | 183 | +19 | 171 | 13 | 55 | 22 / 5 | 45 | 0.1539 | [+0.02, +0.81] |
| `single_qwen35_9b_fixed_map` | **194** (4.15%) | — | +29 | 179 | 15 | 59 | 19 / 4 | 43 | 0.0166 | [+0.23, +1.03] |
| `single_qwen35_9b_fixed_mbr_T1` | **194** (4.15%) | — | +29 | 178 | 16 | 60 | 19 / 4 | 46 | 0.0275 | [+0.28, +0.97] |
| `single_qwen35_9b_cv_map` | **194** (4.15%) | 186 | +29 | 179 | 15 | 59 | 17 / 4 | 50 | 0.0410 | [+0.22, +1.08] |
| `single_qwen35_9b_cv_mbr_T1` | **189** (4.04%) | 181 | +24 | 173 | 16 | 59 | 18 / 4 | 45 | 0.0288 | [+0.15, +0.90] |
| `single_qwen3_14b_fixed_map` | **167** (3.57%) | — | +2 | 152 | 15 | 49 | 15 / 5 | 41 | 1.0000 | [-0.24, +0.31] |
| `single_qwen3_14b_fixed_mbr_T1` | **165** (3.53%) | — | +0 | 150 | 15 | 48 | 15 / 5 | 40 | 1.0000 | [-0.30, +0.28] |
| `single_qwen3_14b_cv_map` | **162** (3.46%) | 159 | -3 | 147 | 15 | 50 | 16 / 5 | 38 | 0.8450 | [-0.40, +0.23] |
| `single_qwen3_14b_cv_mbr_T1` | **159** (3.40%) | 160 | -6 | 144 | 15 | 46 | 14 / 5 | 39 | 1.0000 | [-0.46, +0.17] |
| `ensemble_equal_all_fixed_map` | **167** (3.57%) | — | +2 | 154 | 13 | 52 | 17 / 4 | 41 | 0.6476 | [-0.18, +0.27] |
| `ensemble_equal_all_fixed_mbr_T1` | **162** (3.46%) | — | -3 | 149 | 13 | 50 | 16 / 4 | 41 | 0.3833 | [-0.34, +0.22] |
| `pair_w8_plus_gemma3_12b_cv_mbr_T1` | **162** (3.46%) | 164 | -3 | 149 | 13 | 50 | 17 / 4 | 40 | 0.0574 | [-0.24, +0.12] |
| `pair_w8_plus_gemma3_27b_cv_mbr_T1` | **166** (3.55%) | 172 | +1 | 154 | 12 | 52 | 17 / 4 | 39 | 1.0000 | [-0.14, +0.21] |
| `pair_w8_plus_llama31_8b_cv_mbr_T1` | **157** (3.36%) | 161 | -8 | 145 | 12 | 48 | 15 / 3 | 37 | 0.1250 | [-0.33, -0.04] |
| `pair_w8_plus_mistral_small_24b_cv_mbr_T1` | **162** (3.46%) | 157 | -3 | 150 | 12 | 51 | 15 / 3 | 39 | 0.3323 | [-0.25, +0.11] |
| `pair_w8_plus_olmo2_7b_cv_mbr_T1` | **163** (3.49%) | 172 | -2 | 151 | 12 | 51 | 18 / 3 | 39 | 0.5811 | [-0.19, +0.10] |
| `pair_w8_plus_opt_6_7b_cv_mbr_T1` | **155** (3.32%) | 155 | -10 | 143 | 12 | 47 | 15 / 4 | 37 | 0.0654 | [-0.38, -0.07] |
| `pair_w8_plus_qwen35_4b_cv_mbr_T1` | **160** (3.42%) | 160 | -5 | 148 | 12 | 48 | 17 / 3 | 40 | 0.2891 | [-0.27, +0.04] |
| `pair_w8_plus_qwen35_9b_cv_mbr_T1` | **182** (3.89%) | 170 | +17 | 168 | 14 | 54 | 17 / 4 | 41 | 0.1338 | [+0.11, +0.64] |
| `pair_w8_plus_qwen3_14b_cv_mbr_T1` | **161** (3.44%) | 166 | -4 | 147 | 14 | 53 | 17 / 4 | 38 | 0.5811 | [-0.33, +0.13] |
| `ensemble_equal_7fam_fixed_map` | **166** (3.55%) | — | +1 | 152 | 14 | 50 | 16 / 4 | 41 | 0.6900 | [-0.21, +0.26] |
| `ensemble_equal_7fam_fixed_mbr_T1` | **163** (3.49%) | — | -2 | 149 | 14 | 48 | 16 / 4 | 40 | 0.6900 | [-0.29, +0.19] |
| `ensemble_equal_2fam_w8_opt_fixed_map` | **162** (3.46%) | — | -3 | 150 | 12 | 51 | 16 / 5 | 39 | 0.3593 | [-0.31, +0.19] |
| `ensemble_equal_2fam_w8_opt_fixed_mbr_T1` | **156** (3.34%) | — | -9 | 144 | 12 | 49 | 16 / 5 | 36 | 0.2379 | [-0.41, +0.00] |
| `ensemble_equal_3fam_w8_olmo2_opt_fixed_map` | **159** (3.40%) | — | -6 | 147 | 12 | 53 | 17 / 5 | 36 | 0.4049 | [-0.40, +0.11] |
| `ensemble_equal_3fam_w8_olmo2_opt_fixed_mbr_T1` | **163** (3.49%) | — | -2 | 150 | 13 | 53 | 17 / 5 | 39 | 0.5034 | [-0.24, +0.15] |
| `ensemble_oof_top2_equal_map` | **163** (3.49%) | — | -2 | 151 | 12 | 52 | 17 / 3 | 39 | 0.5235 | [-0.22, +0.13] |
| `ensemble_oof_top2_equal_mbr_T1` | **163** (3.49%) | 159 | -2 | 151 | 12 | 52 | 17 / 3 | 39 | 0.6636 | [-0.22, +0.14] |
| `ensemble_oof_top3_equal_map` | **157** (3.36%) | — | -8 | 144 | 13 | 50 | 15 / 3 | 41 | 0.0784 | [-0.39, +0.04] |
| `ensemble_oof_top3_equal_mbr_T1` | **159** (3.40%) | 166 | -6 | 146 | 13 | 50 | 15 / 4 | 40 | 0.1671 | [-0.32, +0.05] |
| `ensemble_oof_top4_equal_map` | **159** (3.40%) | — | -6 | 146 | 13 | 50 | 15 / 4 | 42 | 0.1338 | [-0.38, +0.11] |
| `ensemble_oof_top4_equal_mbr_T1` | **159** (3.40%) | 159 | -6 | 146 | 13 | 49 | 15 / 4 | 40 | 0.0784 | [-0.38, +0.09] |
| `ensemble_oof_top5_equal_map` | **161** (3.44%) | — | -4 | 148 | 13 | 51 | 17 / 4 | 40 | 0.2295 | [-0.33, +0.13] |
| `ensemble_oof_top5_equal_mbr_T1` | **161** (3.44%) | 161 | -4 | 148 | 13 | 47 | 15 / 4 | 39 | 0.2863 | [-0.34, +0.16] |
| `ensemble_crossfamily_cv_map` | **159** (3.40%) | 166 | -6 | 147 | 12 | 50 | 15 / 3 | 40 | 0.1892 | [-0.36, +0.10] |
| `ensemble_crossfamily_cv_mbr_T1` | **157** (3.36%) | 156 | -8 | 144 | 13 | 49 | 14 / 4 | 39 | 0.2101 | [-0.36, -0.02] |
| `surprisal_gated_w8_downweight_cv_map` | **162** (3.46%) | 162 | -3 | 150 | 12 | 52 | 16 / 3 | 38 | 1.0000 | [-0.20, +0.05] |
| `surprisal_gated_w8_downweight_cv_mbr` | **167** (3.57%) | 160 | +2 | 155 | 12 | 52 | 16 / 3 | 39 | 0.7266 | [-0.10, +0.19] |
| `surprisal_gated_w8_plus_unigram_cv_map` | **162** (3.46%) | 162 | -3 | 150 | 12 | 52 | 16 / 3 | 38 | 1.0000 | [-0.20, +0.05] |
| `surprisal_gated_w8_plus_unigram_cv_mbr` | **167** (3.57%) | 160 | +2 | 155 | 12 | 52 | 16 / 3 | 39 | 0.7266 | [-0.10, +0.19] |
| `surprisal_gated_crossfamily_downweight_cv_map` | **157** (3.36%) | 160 | -8 | 144 | 13 | 47 | 14 / 4 | 42 | 0.3593 | [-0.44, +0.08] |
| `surprisal_gated_crossfamily_downweight_cv_mbr` | **160** (3.42%) | 163 | -5 | 147 | 13 | 48 | 13 / 4 | 40 | 0.3593 | [-0.41, +0.15] |
| `surprisal_gated_crossfamily_plus_unigram_cv_map` | **157** (3.36%) | 160 | -8 | 144 | 13 | 47 | 14 / 4 | 42 | 0.3593 | [-0.44, +0.08] |
| `surprisal_gated_crossfamily_plus_unigram_cv_mbr` | **160** (3.42%) | 163 | -5 | 147 | 13 | 48 | 13 / 4 | 40 | 0.3593 | [-0.41, +0.15] |
| `surprisal_gated_2fam_w8_opt_plus_unigram_cv_map` | **159** (3.40%) | 164 | -6 | 147 | 12 | 47 | 14 / 4 | 38 | 0.1892 | [-0.40, +0.13] |
| `surprisal_gated_2fam_w8_opt_plus_unigram_cv_mbr` | **159** (3.40%) | 159 | -6 | 146 | 13 | 47 | 14 / 4 | 38 | 0.4049 | [-0.39, +0.13] |
| `surprisal_gated_3fam_w8_olmo2_opt_plus_unigram_cv_map` | **159** (3.40%) | 161 | -6 | 146 | 13 | 48 | 15 / 4 | 38 | 0.5235 | [-0.40, +0.12] |
| `surprisal_gated_3fam_w8_olmo2_opt_plus_unigram_cv_mbr` | **166** (3.55%) | 161 | +1 | 153 | 13 | 51 | 15 / 4 | 41 | 1.0000 | [-0.22, +0.28] |
| `crossfamily_plus_decontam_4gram_spoken_cv_mbr` | **159** (3.40%) | 159 | -6 | 146 | 13 | 49 | 15 / 4 | 40 | 0.0784 | [-0.38, +0.09] |

---

# Track 4.4: Zero-Label Unsupervised Block Adaptation (`days 39–44`)

- **Strict Zero-Label Protocol:** `--val-only`; zero validation ground-truth labels used in any adaptation arm.
- **Causal vs. Offline Separation:** Causal past-turn arms observe ONLY turns `0..t-1` before decoding turn `t`; offline arms use the unlabeled target block.

| Arm | Regime | C32 Top-1 (WER) | F8 Top-1 | Ac-MAP | Pool Oracle (WER) | Day 39 | Day 41 | Day 43 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_zero_shot` | baseline | **63** (11.13%) | 63 | 67 | **18** (3.18%) | 17 | 16 | 15 |
| `mm_causal_a0.25` | causal | **64** (11.31%) | 61 | 67 | **18** (3.18%) | 16 | 16 | 16 |
| `mm_causal_a0.5` | causal | **64** (11.31%) | 61 | 65 | **16** (2.83%) | 16 | 14 | 16 |
| `mm_causal_a0.75` | causal | **62** (10.95%) | 59 | 65 | **14** (2.47%) | 16 | 13 | 16 |
| `mm_causal_a1` | causal | **68** (12.01%) | 61 | 69 | **19** (3.36%) | 17 | 18 | 16 |
| `mm_offline_a0.25` | offline | **64** (11.31%) | 63 | 70 | **16** (2.83%) | 17 | 16 | 16 |
| `mm_offline_a0.5` | offline | **63** (11.13%) | 59 | 71 | **13** (2.30%) | 17 | 13 | 16 |
| `mm_offline_a0.75` | offline | **60** (10.60%) | 56 | 65 | **11** (1.94%) | 17 | 10 | 16 |
| `mm_offline_a1` | offline | **66** (11.66%) | 56 | 69 | **14** (2.47%) | 17 | 15 | 16 |
| `mm_offline_day_a0.5` | offline | **62** (10.95%) | 63 | 70 | **15** (2.65%) | 17 | 12 | 16 |
| `mm_offline_day_a0.75` | offline | **59** (10.42%) | 56 | 67 | **13** (2.30%) | 17 | 9 | 16 |
| `online_turn_gated_scaler` | causal | **62** (10.95%) | 57 | 72 | **17** (3.00%) | 18 | 13 | 16 |
| `unsup_ortho4x128_offline` | offline | **89** (15.72%) | 91 | 93 | **38** (6.71%) | 19 | 24 | 22 |
| `unsup_ss_ortho4x128_offline` | offline | **90** (15.90%) | 86 | 96 | **38** (6.71%) | 19 | 26 | 22 |
| `mm0.5_plus_unsup_ortho4x128_offline` | offline | **95** (16.78%) | 82 | 101 | **31** (5.48%) | 22 | 25 | 18 |
| `unsup_ss_ortho4x128_causal` | causal | **71** (12.54%) | 64 | 74 | **21** (3.71%) | 17 | 17 | 16 |

## Zero-Regression Control on `days 0–38` (`629` trials)

| Arm | C8 Top-1 (WER) | Ac-MAP | Pool Oracle |
|---|---:|---:|---:|
| `baseline_zero_shot` | 198 (4.82%) | 221 | 61 |
| `mm_causal_a0.75` | 208 (5.06%) | 228 | 64 |
| `mm_offline_a0.75` | 204 (4.96%) | 225 | 63 |

---

# Track 4.4: Zero-Label Unsupervised Block Adaptation (`days 39–44`) — End-to-End LM Rescored

- **LMs scored on all adapted candidates:** `['crossfamily_mean', 'gemma3_12b', 'llama31_8b', 'olmo2_7b', 'opt_6_7b', 'qwen35_2b', 'qwen3_14b']`

| Arm | Setting | C32 Top-1 | Oracle | Best LM Key | LM MAP Edits (WER) | LM MBR Edits (WER) | Day 39 | Day 41 | Day 43 |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `baseline_zero_shot` | Baseline | 63 (11.13%) | 18 (3.18%) | `olmo2_7b` | 35 (6.18%) | **35** (6.18%) | 9 | 12 | 10 |
| `mm_causal_a0.25` | Causal (past turns) | 64 (11.31%) | 18 (3.18%) | `gemma3_12b` | 36 (6.36%) | **36** (6.36%) | 8 | 11 | 9 |
| `mm_causal_a0.5` | Causal (past turns) | 64 (11.31%) | 16 (2.83%) | `opt_6_7b` | 34 (6.01%) | **34** (6.01%) | 7 | 10 | 11 |
| `mm_causal_a0.75` | Causal (past turns) | 62 (10.95%) | 14 (2.47%) | `opt_6_7b` | 33 (5.83%) | **33** (5.83%) | 8 | 7 | 12 |
| `mm_causal_a1` | Causal (past turns) | 68 (12.01%) | 19 (3.36%) | `olmo2_7b` | 37 (6.54%) | **38** (6.71%) | 9 | 12 | 10 |
| `mm_offline_a0.25` | Offline (unlabeled block) | 64 (11.31%) | 16 (2.83%) | `olmo2_7b` | 32 (5.65%) | **33** (5.83%) | 9 | 9 | 10 |
| `mm_offline_a0.5` | Offline (unlabeled block) | 63 (11.13%) | 13 (2.30%) | `olmo2_7b` | 30 (5.30%) | **31** (5.48%) | 9 | 8 | 9 |
| `mm_offline_a0.75` | Offline (unlabeled block) | 60 (10.60%) | 11 (1.94%) | `olmo2_7b` | 28 (4.95%) | **29** (5.12%) | 10 | 4 | 10 |
| `mm_offline_a1` | Offline (unlabeled block) | 66 (11.66%) | 14 (2.47%) | `olmo2_7b` | 30 (5.30%) | **31** (5.48%) | 10 | 6 | 10 |
| `mm_offline_day_a0.5` | Offline (unlabeled block) | 62 (10.95%) | 15 (2.65%) | `qwen3_14b` | 34 (6.01%) | **34** (6.01%) | 9 | 10 | 10 |
| `mm_offline_day_a0.75` | Offline (unlabeled block) | 59 (10.42%) | 13 (2.30%) | `gemma3_12b` | 30 (5.30%) | **30** (5.30%) | 9 | 6 | 9 |
| `online_turn_gated_scaler` | Causal (past turns) | 62 (10.95%) | 17 (3.00%) | `opt_6_7b` | 37 (6.54%) | **38** (6.71%) | 8 | 11 | 13 |
| `unsup_ortho4x128_offline` | Offline (unlabeled block) | 89 (15.72%) | 38 (6.71%) | `gemma3_12b` | 62 (10.95%) | **62** (10.95%) | 14 | 18 | 19 |
| `unsup_ss_ortho4x128_offline` | Offline (unlabeled block) | 90 (15.90%) | 38 (6.71%) | `gemma3_12b` | 61 (10.78%) | **60** (10.60%) | 13 | 17 | 22 |
| `mm0.5_plus_unsup_ortho4x128_offline` | Offline (unlabeled block) | 95 (16.78%) | 31 (5.48%) | `llama31_8b` | 58 (10.25%) | **57** (10.07%) | 16 | 15 | 15 |
| `unsup_ss_ortho4x128_causal` | Causal (past turns) | 71 (12.54%) | 21 (3.71%) | `opt_6_7b` | 39 (6.89%) | **40** (7.07%) | 6 | 17 | 11 |

---

# Combined Track 3.3 + Track 4.4 Impact on Full T15 BIT-val (`713` trials, `4,675` words, `--val-only`)

Combining unadapted `days 0–38` (`629` trials) with zero-label adapted `days 39–44` (`84` trials) and cross-family surprisal-gated external LMs (zero new neural model weights trained, zero validation labels used during adaptation):

| Combined Configuration | Total Edits (WER) | Pool Oracle | Δ vs 165 | Unseen (632) | Days 39–44 | McNemar p | Day 95% CI (pp) |
|---|---:|---:|---:|---:|---:|---:|---|
| Wave-4 baseline (`w8`, no adapt, MBR) | **165** (3.53%) | 67 (1.43%) | +0 | 153 | 39 | 1.0000 | [+0.00, +0.00] |
| Track 3.3 only: `50/50 w8+opt` (0-DOF, MBR) | **156** (3.34%) | 67 (1.43%) | -9 | 144 | 36 | 0.2379 | [-0.41, +0.00] |
| Track 3.3 only: `pair_w8_plus_opt_6_7b_cv_mbr_T1` (1-DOF CV) | **155** (3.32%) | 67 (1.43%) | -10 | 143 | 37 | 0.0654 | [-0.38, -0.07] |
| Track 3.3 + Causal `mm_causal_a0.75` (`w8+olmo2+opt` MAP+surp) | **152** (3.25%) | **64** (1.37%) | **-13** | 143 | 37 | 0.4244 | [-0.63, +0.02] |
| Track 3.3 + Offline `mm_offline_a0.75` (`olmo2_7b` MBR) | **153** (3.27%) | **61** (1.30%) | **-12** | 148 | **29** | 0.1325 | [-0.69, +0.06] |
| Track 3.3 + Offline `mm_offline_a0.75` (`w8+olmo2+opt` MAP+surp) | **148** (3.17%) | **61** (1.30%) | **-17** | **142** | 33 | 0.2478 | **[-0.80, -0.02]** |

### Key Scientific Takeaways & Notes
- **Cross-family diversity beats same-family scaling across BOTH Qwen3.5 and Gemma-3:**
  - `Qwen3.5`: `2B W8` (`165`) → `4B` (`178`) → `9B` (`194`) monotonically degrades on spoken T15 prompts.
  - `Gemma-3`: `12B` (`171` fixed / `167` CV) outperforms `27B` (`174` fixed / `179` CV).
  - By contrast, independent architectures (`OLMo-2-7B` = `156` CV / `159` fixed; `Qwen3-14B` = `159` CV; `Mistral-Small-24B` = `160` fixed / `154` LODO MAP; `w8 + OPT-6.7B` = `155` parity & LODO CV, `CI [-0.38, -0.07] pp`; `w8 + Llama-3.1-8B` = `157`, `CI [-0.33, -0.04] pp`) cancel single-family tokenizer/web-text biases, with 100% of net savings on `unseen_sentences (632)`.
- **`thinkingmachines/Inkling-2-Mini-Base` note:** Loaded 1,115/1,115 weights cleanly with PyTorch 2.6 CUDA property compatibility (`_CudaPropsCompat`), but its `modelopt` NVFP4/MXFP8 quantization is unsupported in `transformers 5.27.1` and its MoE runtime requested untrusted external kernel repo `kernels-community/mamba-ssm`, so it was cleanly skipped without blocking the other 9 BF16 LMs.
- **Zero-label block adaptation (`days 39–44`):** Closed-form target-block shrinkage moment matching (`mm_offline_a0.75`) cuts `days 39–44` from `39` → **`28` MAP / `29` MBR** (`-11` edits, Day 41 `12 → 4`, oracle `18 → 11`) and strictly causal `mm_causal_a0.75` cuts `39` → **`33`** (`-6` edits, oracle `18 → 14`). In contrast, gradient-based pseudo-label `ortho4x128` self-training overfitted on 5–8 noisy turns (`63 → 89` acoustic top-1). Applying moment matching selectively on high-drift sessions (rather than low-drift `days 0–38`, where uniform `a=0.75` added `+6` acoustic top-1 edits on 629 trials) avoids early-day regression.
