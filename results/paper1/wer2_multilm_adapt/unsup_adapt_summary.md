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
