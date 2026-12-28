# Track 4.4: Zero-Label Unsupervised Block Adaptation (`days 39–44`)

- **Strict Zero-Label Protocol:** `--val-only`; zero validation ground-truth labels used in any adaptation arm.
- **Causal vs. Offline Separation:** Causal past-turn arms observe ONLY turns `0..t-1` before decoding turn `t`; offline arms use the unlabeled target block.

| Arm | Regime | C32 Top-1 (WER) | F8 Top-1 | Ac-MAP | Pool Oracle (WER) | Day 39 | Day 41 | Day 43 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_zero_shot` | baseline | **62** (10.95%) | 63 | 69 | **18** (3.18%) | 16 | 16 | 15 |
| `mm_causal_a0.25` | causal | **63** (11.13%) | 61 | 68 | **15** (2.65%) | 17 | 14 | 16 |
| `mm_causal_a0.5` | causal | **62** (10.95%) | 61 | 65 | **19** (3.36%) | 18 | 11 | 16 |
| `mm_causal_a0.75` | causal | **67** (11.84%) | 62 | 66 | **20** (3.53%) | 19 | 14 | 16 |
| `mm_causal_a1` | causal | **75** (13.25%) | 62 | 79 | **22** (3.89%) | 21 | 18 | 17 |
| `mm_offline_a0.25` | offline | **65** (11.48%) | 63 | 70 | **15** (2.65%) | 17 | 16 | 16 |
| `mm_offline_a0.5` | offline | **63** (11.13%) | 60 | 69 | **13** (2.30%) | 17 | 13 | 16 |
| `mm_offline_a0.75` | offline | **61** (10.78%) | 56 | 65 | **11** (1.94%) | 17 | 11 | 16 |
| `mm_offline_a1` | offline | **66** (11.66%) | 57 | 68 | **13** (2.30%) | 17 | 15 | 16 |
| `mm_offline_day_a0.5` | offline | **62** (10.95%) | 63 | 67 | **15** (2.65%) | 17 | 12 | 16 |
| `mm_offline_day_a0.75` | offline | **59** (10.42%) | 56 | 67 | **13** (2.30%) | 17 | 9 | 16 |
| `online_turn_gated_scaler` | causal | **71** (12.54%) | 73 | 77 | **20** (3.53%) | 17 | 17 | 18 |
| `unsup_ortho4x128_offline` | offline | **95** (16.78%) | 90 | 101 | **36** (6.36%) | 20 | 21 | 23 |
| `unsup_ss_ortho4x128_offline` | offline | **92** (16.25%) | 88 | 97 | **37** (6.54%) | 20 | 22 | 22 |
| `mm0.5_plus_unsup_ortho4x128_offline` | offline | **91** (16.08%) | 75 | 97 | **31** (5.48%) | 19 | 25 | 18 |
| `unsup_ss_ortho4x128_causal` | causal | **72** (12.72%) | 68 | 78 | **25** (4.42%) | 17 | 20 | 16 |
