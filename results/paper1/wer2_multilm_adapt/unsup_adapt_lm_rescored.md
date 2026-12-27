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
