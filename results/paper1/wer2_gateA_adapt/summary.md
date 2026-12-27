# T15 validation-only end-of-turn ensemble

Training folds selected **integrated_scaled** on **C32+F8+T32**. The training-selected MBR rule made **116 edits (2.48% WER)** in 4,675 words across 713 cued trials. MAP with the same scores made 115 edits (2.46%). The lowest exploratory MBR count was 116 with `without.E.MBR` (2.48%). Choosing the lowest validation count would introduce selection bias.

Compared with the 165-edit baseline, the selected rule saved 66 edits and introduced 17. The paired change was -1.05 percentage points (95% day-bootstrap interval -1.48 to -0.66). Perfect selection from its pool would leave 39 edits. Selection accounts for the other 77.

The selected rule chose a text outside the original pool on 13 trials. Those decisions saved 27 edits and introduced 0. On the remaining 700 trials, choosing among texts already in the pool saved 39 edits and introduced 17.

The training-selected rule met the 140-edit Phase 0 target and missed the 93-edit final target. It passed the separate paired promotion rule requiring fewer edits than the 165-edit baseline on each parity and on unseen sentences.

The archived C16 + F8 MAP replay matched all 713 choices at 175 edits. C32 + F8 matched 167 MAP and 165 MBR edits with a 67-edit oracle over 20,022 trial-text pairs. All results use a known turn boundary. They give no estimate of autonomous or live performance.

## Paired comparisons

Each row uses one transcript per trial, including empty outputs. Intervals resample all 41 recording days 20,000 times with predictions fixed. Changes are percentage points relative to the named baseline, with negative values favoring the new row. The exact two-sided McNemar test counts sentences that switch between correct and incorrect.

| Arm | Edits | WER | S/D/I | Oracle | Regret | Missing words | Improved / worse vs 165 | Δ vs 165 [95% CI] | p | Δ vs 175 [95% CI] | p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `archive.C16_MAP` | 175 | 3.74% | 161/11/3 | 79 | 96 | 67 | 7 / 13 | +0.21 [-0.10, +0.61] | 0.7539 | +0.00 [+0.00, +0.00] | 1 |
| `A.MAP` | 167 | 3.57% | 147/18/2 | 67 | 100 | 54 | 1 / 3 | +0.04 [-0.04, +0.13] | 1 | -0.17 [-0.52, +0.12] | 1 |
| `A.MBR` | 165 | 3.53% | 146/17/2 | 67 | 98 | 54 | 0 / 0 | +0.00 [+0.00, +0.00] | 1 | -0.21 [-0.61, +0.10] | 0.7539 |
| `native.archive.MBR` | 165 | 3.53% | 148/15/2 | 67 | 98 | 54 | 2 / 3 | +0.00 [-0.07, +0.06] | 1 | -0.21 [-0.61, +0.09] | 0.7539 |
| `native.fresh.MBR` | 168 | 3.59% | 149/17/2 | 69 | 99 | 55 | 1 / 4 | +0.06 [+0.00, +0.14] | 1 | -0.15 [-0.52, +0.17] | 1 |
| `B.T.MBR` | 147 | 3.14% | 135/9/3 | 67 | 80 | 54 | 36 / 19 | -0.39 [-0.70, -0.11] | 0.1755 | -0.60 [-0.97, -0.26] | 0.06143 |
| `C.T.MBR` | 158 | 3.38% | 137/19/2 | 39 | 119 | 27 | 6 / 3 | -0.15 [-0.51, +0.19] | 0.6875 | -0.36 [-0.92, +0.12] | 0.424 |
| `D.T.MBR` | 129 | 2.76% | 120/6/3 | 39 | 90 | 27 | 43 / 19 | -0.77 [-1.22, -0.36] | 0.03154 | -0.98 [-1.51, -0.52] | 0.007632 |
| `E.T.MBR` | 133 | 2.84% | 123/7/3 | 43 | 90 | 33 | 42 / 20 | -0.68 [-1.09, -0.29] | 0.0357 | -0.90 [-1.38, -0.46] | 0.009475 |
| `B.R.MBR` | 174 | 3.72% | 163/9/2 | 67 | 107 | 54 | 17 / 25 | +0.19 [-0.19, +0.59] | 0.1849 | -0.02 [-0.37, +0.33] | 0.3075 |
| `C.R.MBR` | 162 | 3.47% | 139/21/2 | 48 | 114 | 34 | 4 / 2 | -0.06 [-0.33, +0.20] | 1 | -0.28 [-0.74, +0.16] | 0.5811 |
| `D.R.MBR` | 169 | 3.61% | 159/9/1 | 48 | 121 | 34 | 20 / 27 | +0.09 [-0.32, +0.50] | 0.3616 | -0.13 [-0.47, +0.20] | 0.5572 |
| `E.R.MBR` | 172 | 3.68% | 163/8/1 | 58 | 114 | 45 | 19 / 29 | +0.15 [-0.30, +0.62] | 0.2005 | -0.06 [-0.46, +0.33] | 0.3269 |
| `B.M.MBR` | 177 | 3.79% | 164/8/5 | 67 | 110 | 54 | 21 / 29 | +0.26 [-0.02, +0.57] | 0.1325 | +0.04 [-0.29, +0.38] | 0.2295 |
| `C.M.MBR` | 157 | 3.36% | 141/14/2 | 49 | 108 | 38 | 6 / 1 | -0.17 [-0.41, +0.00] | 0.375 | -0.39 [-0.84, -0.02] | 0.2668 |
| `D.M.MBR` | 169 | 3.61% | 157/7/5 | 49 | 120 | 38 | 27 / 30 | +0.09 [-0.25, +0.42] | 0.5327 | -0.13 [-0.54, +0.26] | 0.7493 |
| `E.M.MBR` | 174 | 3.72% | 161/8/5 | 60 | 114 | 48 | 28 / 32 | +0.19 [-0.17, +0.58] | 0.3489 | -0.02 [-0.43, +0.41] | 0.5224 |
| `B.TRM.MBR` | 153 | 3.27% | 141/9/3 | 67 | 86 | 54 | 32 / 21 | -0.26 [-0.54, +0.02] | 0.4869 | -0.47 [-0.77, -0.19] | 0.2649 |
| `C.TRM.MBR` | 158 | 3.38% | 133/23/2 | 31 | 127 | 20 | 9 / 4 | -0.15 [-0.59, +0.27] | 0.5078 | -0.36 [-0.98, +0.21] | 0.3323 |
| `D.TRM.MBR` | 136 | 2.91% | 127/6/3 | 31 | 105 | 20 | 39 / 21 | -0.62 [-0.98, -0.27] | 0.1173 | -0.83 [-1.22, -0.47] | 0.04703 |
| `E.TRM.MBR` | 145 | 3.10% | 131/11/3 | 44 | 101 | 32 | 38 / 22 | -0.43 [-0.77, -0.06] | 0.1539 | -0.64 [-1.02, -0.28] | 0.06525 |
| `A+F32.MBR` | 165 | 3.53% | 148/15/2 | 59 | 106 | 43 | 4 / 4 | +0.00 [-0.16, +0.15] | 1 | -0.21 [-0.70, +0.14] | 1 |
| `wide.C64.MBR` | 169 | 3.61% | 150/17/2 | 61 | 108 | 45 | 3 / 4 | +0.09 [-0.14, +0.40] | 1 | -0.13 [-0.53, +0.28] | 1 |
| `wide.C128.MBR` | 163 | 3.49% | 142/20/1 | 48 | 115 | 34 | 7 / 5 | -0.04 [-0.35, +0.28] | 0.625 | -0.26 [-0.66, +0.14] | 0.424 |
| `B.L12.MBR` | 173 | 3.70% | 158/14/1 | 67 | 106 | 54 | 8 / 15 | +0.17 [-0.10, +0.43] | 0.3877 | -0.04 [-0.42, +0.29] | 0.8145 |
| `B.L6.MBR` | 166 | 3.55% | 146/19/1 | 67 | 99 | 54 | 1 / 2 | +0.02 [-0.05, +0.10] | 1 | -0.19 [-0.55, +0.10] | 0.7539 |
| `B.aux.MBR` | 165 | 3.53% | 146/17/2 | 67 | 98 | 54 | 0 / 0 | +0.00 [+0.00, +0.00] | 1 | -0.21 [-0.61, +0.10] | 0.7539 |
| `B.ctc.MBR` | 171 | 3.66% | 151/19/1 | 67 | 104 | 54 | 1 / 6 | +0.13 [-0.04, +0.30] | 0.5 | -0.09 [-0.47, +0.26] | 1 |
| `B.gate.MBR` | 165 | 3.53% | 146/17/2 | 67 | 98 | 54 | 0 / 0 | +0.00 [+0.00, +0.00] | 1 | -0.21 [-0.61, +0.10] | 0.7539 |
| `B.span.MBR` | 165 | 3.53% | 146/17/2 | 67 | 98 | 54 | 0 / 0 | +0.00 [+0.00, +0.00] | 1 | -0.21 [-0.61, +0.10] | 0.7539 |
| `B.TRMctc.MBR` | 153 | 3.27% | 141/9/3 | 67 | 86 | 54 | 32 / 21 | -0.26 [-0.54, +0.02] | 0.4869 | -0.47 [-0.77, -0.19] | 0.2649 |
| `B.TRMgate.MBR` | 153 | 3.27% | 141/9/3 | 67 | 86 | 54 | 32 / 21 | -0.26 [-0.54, +0.02] | 0.4869 | -0.47 [-0.77, -0.19] | 0.2649 |
| `B.calibrated.MBR` | 152 | 3.25% | 141/8/3 | 67 | 85 | 54 | 31 / 18 | -0.28 [-0.54, -0.02] | 0.2649 | -0.49 [-0.83, -0.19] | 0.1221 |
| `B.close.MBR` | 152 | 3.25% | 141/8/3 | 67 | 85 | 54 | 32 / 18 | -0.28 [-0.55, -0.02] | 0.281 | -0.49 [-0.81, -0.20] | 0.1496 |
| `B.mixture.MBR` | 154 | 3.29% | 143/8/3 | 67 | 87 | 54 | 31 / 20 | -0.24 [-0.54, +0.07] | 0.5966 | -0.45 [-0.75, -0.17] | 0.3449 |
| `B.agreement.MBR` | 162 | 3.47% | 147/12/3 | 67 | 95 | 54 | 14 / 10 | -0.06 [-0.24, +0.12] | 0.8238 | -0.28 [-0.69, +0.10] | 0.5235 |
| `B.consensus.MBR` | 159 | 3.40% | 148/8/3 | 67 | 92 | 54 | 33 / 28 | -0.13 [-0.47, +0.18] | 1 | -0.34 [-0.73, +0.02] | 1 |
| `B.extra_ctc.MBR` | 176 | 3.76% | 156/19/1 | 67 | 109 | 54 | 9 / 17 | +0.24 [-0.06, +0.54] | 0.4545 | +0.02 [-0.38, +0.41] | 0.8318 |
| `B.integrated.MBR` | 141 | 3.02% | 131/7/3 | 67 | 74 | 54 | 37 / 16 | -0.51 [-0.78, -0.28] | 0.02945 | -0.73 [-1.10, -0.39] | 0.01067 |
| `B.integrated_scaled.MBR` | 138 | 2.95% | 128/7/3 | 67 | 71 | 54 | 39 / 15 | -0.58 [-0.85, -0.34] | 0.01067 | -0.79 [-1.20, -0.43] | 0.004551 |
| `B.family.MBR` | 157 | 3.36% | 138/17/2 | 67 | 90 | 54 | 22 / 14 | -0.17 [-0.45, +0.11] | 0.1516 | -0.39 [-0.68, -0.10] | 0.1102 |
| `B.xgate.MBR` | 177 | 3.79% | 162/14/1 | 67 | 110 | 54 | 13 / 24 | +0.26 [-0.02, +0.53] | 0.3075 | +0.04 [-0.28, +0.35] | 0.5716 |
| `B.TRMfamily.MBR` | 145 | 3.10% | 134/8/3 | 67 | 78 | 54 | 36 / 19 | -0.43 [-0.74, -0.13] | 0.1628 | -0.64 [-0.99, -0.32] | 0.07076 |
| `B.family_scaled.MBR` | 137 | 2.93% | 127/7/3 | 67 | 70 | 54 | 38 / 13 | -0.60 [-0.85, -0.36] | 0.00813 | -0.81 [-1.28, -0.42] | 0.004551 |
| `B.TRMxgate.MBR` | 159 | 3.40% | 147/9/3 | 67 | 92 | 54 | 31 / 25 | -0.13 [-0.44, +0.17] | 1 | -0.34 [-0.67, -0.04] | 0.7283 |
| `B.mixgate.MBR` | 159 | 3.40% | 147/9/3 | 67 | 92 | 54 | 30 / 24 | -0.13 [-0.41, +0.16] | 1 | -0.34 [-0.64, -0.06] | 0.8555 |
| `D.TRMxgate.MBR` | 144 | 3.08% | 134/7/3 | 31 | 113 | 20 | 38 / 25 | -0.45 [-0.84, -0.06] | 0.302 | -0.66 [-1.07, -0.28] | 0.1641 |
| `E.TRMxgate.MBR` | 149 | 3.19% | 134/12/3 | 44 | 105 | 32 | 37 / 26 | -0.34 [-0.70, +0.04] | 0.4514 | -0.56 [-0.95, -0.18] | 0.2682 |
| `primary.MBR` | 138 | 2.95% | 128/7/3 | 67 | 71 | 54 | 39 / 15 | -0.58 [-0.85, -0.34] | 0.01067 | -0.79 [-1.20, -0.43] | 0.004551 |
| `primary.E.MBR` | 123 | 2.63% | 110/10/3 | 44 | 79 | 32 | 47 / 16 | -0.90 [-1.24, -0.57] | 0.001065 | -1.11 [-1.64, -0.65] | 0.0002941 |
| `primary.A+E.MBR` | 121 | 2.59% | 108/10/3 | 41 | 80 | 30 | 47 / 14 | -0.94 [-1.28, -0.62] | 0.000472 | -1.16 [-1.67, -0.69] | 0.0001822 |
| `union.family_scaled.MBR` | 117 | 2.50% | 103/11/3 | 29 | 88 | 19 | 47 / 13 | -1.03 [-1.42, -0.65] | 0.0001162 | -1.24 [-1.81, -0.73] | 6.877e-05 |
| `union.integrated.MBR` | 123 | 2.63% | 109/11/3 | 29 | 94 | 19 | 45 / 15 | -0.90 [-1.29, -0.53] | 0.001065 | -1.11 [-1.62, -0.64] | 0.0002941 |
| `union.integrated_scaled.MBR` | 118 | 2.52% | 105/10/3 | 29 | 89 | 19 | 48 / 14 | -1.01 [-1.39, -0.64] | 0.0001822 | -1.22 [-1.75, -0.75] | 6.877e-05 |
| `union.MBR` | 118 | 2.52% | 105/10/3 | 29 | 89 | 19 | 48 / 14 | -1.01 [-1.39, -0.64] | 0.0001822 | -1.22 [-1.75, -0.75] | 6.877e-05 |
| `selected.MAP` | 115 | 2.46% | 107/5/3 | 39 | 76 | 27 | 47 / 13 | -1.07 [-1.49, -0.69] | 0.0002941 | -1.28 [-1.85, -0.77] | 0.0001122 |
| `selected.MBR` | 116 | 2.48% | 108/5/3 | 39 | 77 | 27 | 48 / 15 | -1.05 [-1.48, -0.66] | 0.0002941 | -1.26 [-1.82, -0.76] | 0.0001122 |
| `native.selected.MBR` | 116 | 2.48% | 108/5/3 | 39 | 77 | 27 | 47 / 14 | -1.05 [-1.47, -0.66] | 0.0001162 | -1.26 [-1.83, -0.75] | 4.228e-05 |
| `adapt.mm_causal_a0.75.A.MBR` | 163 | 3.49% | 149/12/2 | 64 | 99 | 50 | 3 / 6 | -0.04 [-0.24, +0.12] | 0.4531 | -0.26 [-0.65, +0.05] | 1 |
| `adapt.mm_causal_a0.75.family.MBR` | 154 | 3.29% | 138/15/1 | 64 | 90 | 50 | 25 / 18 | -0.24 [-0.55, +0.06] | 0.3449 | -0.45 [-0.82, -0.11] | 0.2295 |
| `adapt.mm_offline_a0.75.A.MBR` | 161 | 3.44% | 147/12/2 | 61 | 100 | 49 | 4 / 6 | -0.09 [-0.37, +0.12] | 0.7266 | -0.30 [-0.76, +0.04] | 1 |
| `adapt.mm_offline_a0.75.family.MBR` | 151 | 3.23% | 136/14/1 | 61 | 90 | 49 | 26 / 18 | -0.30 [-0.71, +0.04] | 0.2153 | -0.51 [-0.96, -0.14] | 0.1325 |
| `without.E.MBR` | 116 | 2.48% | 109/4/3 | 29 | 87 | 19 | 48 / 13 | -1.05 [-1.44, -0.68] | 0.0001822 | -1.26 [-1.80, -0.78] | 6.877e-05 |

## Where the errors fall

Counts are word edits. The last two columns split the change from 165 by whether the winning text was absent from, or already in, the original C32 + F8 pool.

| Arm | Even | Odd | Seen (81) | Unseen (632) | Days 0–33 | 34–38 | 39–44 | >1,500 bins | NLL/w >8.5 | Novel Δ | Existing Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `archive.C16_MAP` | 82 | 93 | 15 | 160 | 121 | 10 | 44 | 12 | 53 | +0 | +10 |
| `A.MAP` | 76 | 91 | 12 | 155 | 116 | 11 | 40 | 10 | 54 | +0 | +2 |
| `A.MBR` | 75 | 90 | 12 | 153 | 115 | 11 | 39 | 10 | 53 | +0 | +0 |
| `native.archive.MBR` | 77 | 88 | 12 | 153 | 116 | 11 | 38 | 10 | 53 | +0 | +0 |
| `native.fresh.MBR` | 77 | 91 | 12 | 156 | 117 | 11 | 40 | 10 | 53 | +0 | +3 |
| `B.T.MBR` | 66 | 81 | 11 | 136 | 99 | 9 | 39 | 12 | 41 | +0 | -18 |
| `C.T.MBR` | 69 | 89 | 12 | 146 | 113 | 11 | 34 | 12 | 56 | -9 | +2 |
| `D.T.MBR` | 52 | 77 | 6 | 123 | 88 | 8 | 33 | 12 | 38 | -25 | -11 |
| `E.T.MBR` | 55 | 78 | 10 | 123 | 89 | 8 | 36 | 12 | 39 | -23 | -9 |
| `B.R.MBR` | 80 | 94 | 16 | 158 | 113 | 14 | 47 | 11 | 47 | +0 | +9 |
| `C.R.MBR` | 73 | 89 | 12 | 150 | 115 | 9 | 38 | 11 | 51 | -4 | +1 |
| `D.R.MBR` | 77 | 92 | 16 | 153 | 111 | 12 | 46 | 11 | 46 | -6 | +10 |
| `E.R.MBR` | 77 | 95 | 16 | 156 | 111 | 14 | 47 | 12 | 49 | -3 | +10 |
| `B.M.MBR` | 79 | 98 | 13 | 164 | 121 | 13 | 43 | 14 | 49 | +0 | +12 |
| `C.M.MBR` | 71 | 86 | 12 | 145 | 114 | 7 | 36 | 11 | 48 | -7 | -1 |
| `D.M.MBR` | 72 | 97 | 13 | 156 | 117 | 9 | 43 | 14 | 45 | -9 | +13 |
| `E.M.MBR` | 75 | 99 | 13 | 161 | 122 | 9 | 43 | 16 | 46 | -3 | +12 |
| `B.TRM.MBR` | 68 | 85 | 11 | 142 | 103 | 10 | 40 | 11 | 40 | +0 | -12 |
| `C.TRM.MBR` | 71 | 87 | 12 | 146 | 116 | 9 | 33 | 12 | 54 | -9 | +2 |
| `D.TRM.MBR` | 53 | 83 | 8 | 128 | 93 | 8 | 35 | 12 | 37 | -24 | -5 |
| `E.TRM.MBR` | 58 | 87 | 13 | 132 | 93 | 8 | 44 | 12 | 37 | -14 | -6 |
| `A+F32.MBR` | 76 | 89 | 12 | 153 | 117 | 11 | 37 | 12 | 54 | -1 | +1 |
| `wide.C64.MBR` | 76 | 93 | 12 | 157 | 121 | 10 | 38 | 16 | 52 | +6 | -2 |
| `wide.C128.MBR` | 72 | 91 | 12 | 151 | 118 | 8 | 37 | 15 | 50 | +1 | -3 |
| `B.L12.MBR` | 80 | 93 | 15 | 158 | 120 | 12 | 41 | 13 | 51 | +0 | +8 |
| `B.L6.MBR` | 75 | 91 | 13 | 153 | 115 | 11 | 40 | 10 | 53 | +0 | +1 |
| `B.aux.MBR` | 75 | 90 | 12 | 153 | 115 | 11 | 39 | 10 | 53 | +0 | +0 |
| `B.ctc.MBR` | 75 | 96 | 13 | 158 | 118 | 11 | 42 | 13 | 52 | +0 | +6 |
| `B.gate.MBR` | 75 | 90 | 12 | 153 | 115 | 11 | 39 | 10 | 53 | +0 | +0 |
| `B.span.MBR` | 75 | 90 | 12 | 153 | 115 | 11 | 39 | 10 | 53 | +0 | +0 |
| `B.TRMctc.MBR` | 68 | 85 | 11 | 142 | 103 | 10 | 40 | 11 | 40 | +0 | -12 |
| `B.TRMgate.MBR` | 68 | 85 | 11 | 142 | 103 | 10 | 40 | 11 | 40 | +0 | -12 |
| `B.calibrated.MBR` | 70 | 82 | 11 | 141 | 101 | 10 | 41 | 11 | 40 | +0 | -13 |
| `B.close.MBR` | 72 | 80 | 11 | 141 | 102 | 10 | 40 | 13 | 41 | +0 | -13 |
| `B.mixture.MBR` | 70 | 84 | 11 | 143 | 103 | 10 | 41 | 11 | 41 | +0 | -11 |
| `B.agreement.MBR` | 70 | 92 | 11 | 151 | 109 | 12 | 41 | 10 | 50 | +0 | -3 |
| `B.consensus.MBR` | 74 | 85 | 11 | 148 | 107 | 12 | 40 | 11 | 47 | +0 | -6 |
| `B.extra_ctc.MBR` | 78 | 98 | 14 | 162 | 121 | 14 | 41 | 16 | 52 | +0 | +11 |
| `B.integrated.MBR` | 64 | 77 | 11 | 130 | 95 | 10 | 36 | 10 | 39 | +0 | -24 |
| `B.integrated_scaled.MBR` | 63 | 75 | 12 | 126 | 92 | 9 | 37 | 9 | 37 | +0 | -27 |
| `B.family.MBR` | 72 | 85 | 12 | 145 | 107 | 11 | 39 | 9 | 45 | +0 | -8 |
| `B.xgate.MBR` | 79 | 98 | 15 | 162 | 123 | 12 | 42 | 12 | 58 | +0 | +12 |
| `B.TRMfamily.MBR` | 66 | 79 | 11 | 134 | 100 | 10 | 35 | 11 | 38 | +0 | -20 |
| `B.family_scaled.MBR` | 62 | 75 | 11 | 126 | 92 | 9 | 36 | 8 | 38 | +0 | -28 |
| `B.TRMxgate.MBR` | 72 | 87 | 11 | 148 | 106 | 11 | 42 | 11 | 45 | +0 | -6 |
| `B.mixgate.MBR` | 72 | 87 | 11 | 148 | 106 | 11 | 42 | 11 | 46 | +0 | -6 |
| `D.TRMxgate.MBR` | 59 | 85 | 11 | 133 | 95 | 9 | 40 | 12 | 42 | -22 | +1 |
| `E.TRMxgate.MBR` | 62 | 87 | 13 | 136 | 96 | 9 | 44 | 12 | 42 | -14 | -2 |
| `primary.MBR` | 63 | 75 | 12 | 126 | 92 | 9 | 37 | 9 | 37 | +0 | -27 |
| `primary.E.MBR` | 52 | 71 | 12 | 111 | 80 | 7 | 36 | 9 | 33 | -17 | -25 |
| `primary.A+E.MBR` | 52 | 69 | 12 | 109 | 78 | 7 | 36 | 8 | 32 | -17 | -27 |
| `union.family_scaled.MBR` | 50 | 67 | 12 | 105 | 78 | 5 | 34 | 8 | 31 | -25 | -23 |
| `union.integrated.MBR` | 52 | 71 | 13 | 110 | 80 | 8 | 35 | 9 | 34 | -21 | -21 |
| `union.integrated_scaled.MBR` | 51 | 67 | 12 | 106 | 77 | 7 | 34 | 8 | 32 | -23 | -24 |
| `union.MBR` | 51 | 67 | 12 | 106 | 77 | 7 | 34 | 8 | 32 | -23 | -24 |
| `selected.MAP` | 46 | 69 | 7 | 108 | 78 | 7 | 30 | 8 | 34 | -27 | -23 |
| `selected.MBR` | 47 | 69 | 7 | 109 | 79 | 7 | 30 | 9 | 33 | -27 | -22 |
| `native.selected.MBR` | 47 | 69 | 6 | 110 | 80 | 8 | 28 | 9 | 34 | -27 | -22 |
| `adapt.mm_causal_a0.75.A.MBR` | 72 | 91 | 11 | 152 | 115 | 11 | 37 | 10 | 54 | -6 | +4 |
| `adapt.mm_causal_a0.75.family.MBR` | 69 | 85 | 11 | 143 | 107 | 11 | 36 | 9 | 46 | -8 | -3 |
| `adapt.mm_offline_a0.75.A.MBR` | 73 | 88 | 9 | 152 | 115 | 11 | 35 | 10 | 53 | -5 | +1 |
| `adapt.mm_offline_a0.75.family.MBR` | 66 | 85 | 6 | 145 | 107 | 11 | 33 | 9 | 45 | -8 | -6 |
| `without.E.MBR` | 49 | 67 | 10 | 106 | 77 | 7 | 32 | 8 | 32 | -25 | -24 |

Step-synchronous E generated 19,304 distinct trial-text pairs, compared with 20,022 for A. E added 5,239 new pairs on 711 trials and omitted 5,957 pairs from A. The E.TRM MBR decision used a new text on 13 trials, saving 16 edits and adding 2 on those trials.

### Training-selected MBR by stratum

Within each subset, paired intervals resample just the days represented in that subset. These strata overlap. Comparisons use the C32 + F8 MBR baseline on the same recordings.

| Subset | Days | Trials | Words | Edits | WER | Oracle | Regret | Δ [95% CI] | p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| even | 41 | 357 | 2298 | 47 | 2.05% | 14 | 33 | -1.22 [-1.97, -0.54] | 0.002577 |
| odd | 41 | 356 | 2377 | 69 | 2.90% | 25 | 44 | -0.88 [-1.37, -0.45] | 0.06357 |
| seen in train | 7 | 81 | 539 | 7 | 1.30% | 0 | 7 | -0.93 [-3.29, +0.00] | 1 |
| unseen sentences | 39 | 632 | 4136 | 109 | 2.64% | 39 | 70 | -1.06 [-1.51, -0.67] | 0.0001951 |
| days 0–33 | 30 | 535 | 3486 | 79 | 2.27% | 29 | 50 | -1.03 [-1.46, -0.62] | 4.923e-05 |
| days 34–38 | 5 | 94 | 623 | 7 | 1.12% | 2 | 5 | -0.64 [-1.57, +0.00] | 1 |
| days 39–44 | 6 | 84 | 566 | 30 | 5.30% | 8 | 22 | -1.59 [-4.02, -0.15] | 0.7539 |
| days 0–38 | 35 | 629 | 4109 | 86 | 2.09% | 31 | 55 | -0.97 [-1.37, -0.60] | 0.0001037 |
| long | 18 | 34 | 328 | 9 | 2.74% | 4 | 5 | -0.30 [-1.85, +1.30] | 0.5 |
| high surprisal | 29 | 91 | 413 | 33 | 7.99% | 14 | 19 | -4.84 [-7.46, -2.23] | 0.003418 |
| ordinary surprisal | 41 | 622 | 4262 | 83 | 1.95% | 25 | 58 | -0.68 [-1.07, -0.34] | 0.02896 |

## Word frequency and generator contributions

Each frequency cell gives substitutions plus deletions divided by reference words. Insertions have no reference frequency and count toward the overall WER.

| Arm | Unseen words | 1–4 training occurrences | 5+ occurrences | Insertions |
|---|---:|---:|---:|---:|
| `A.MBR` | 77/311 (24.76%) | 29/357 (8.12%) | 57/4007 (1.42%) | 2 |
| `primary.MBR` | 58/311 (18.65%) | 27/357 (7.56%) | 50/4007 (1.25%) | 3 |
| `E.TRM.MBR` | 63/311 (20.26%) | 32/357 (8.96%) | 47/4007 (1.17%) | 3 |
| `union.MBR` | 52/311 (16.72%) | 22/357 (6.16%) | 41/4007 (1.02%) | 3 |
| `selected.MBR` | 54/311 (17.36%) | 23/357 (6.44%) | 36/4007 (0.90%) | 3 |
| `without.E.MBR` | 52/311 (16.72%) | 22/357 (6.16%) | 39/4007 (0.97%) | 3 |

Each removal keeps the union scorer fixed. Positive changes mean that removing the generator increased the error count.

| Removed generator | Edit change | Unseen sentence change | Oracle change |
|---|---:|---:|---:|
| F32 | +0 | +0 | +1 |
| T32 | +3 | +3 | +6 |
| R32 | +0 | +0 | +2 |
| M32 | +0 | +0 | +1 |
| E | -2 | +0 | +0 |

## Calibration and provenance

- The primary learned scorer was integrated_scaled. Held-out training decisions used the corresponding fold's weights. On 7,495 training words the selected rule made 59 edits compared with 162 for the unmodified Wave 4 rule. These are selection diagnostics.
- 6,861 training examples supplied the word prior. 1,211 separate train examples supplied the calibration lists, grouped by normalized prompt across 45 days. Validation prompts were excluded from calibration. The archived neural checkpoints already saw the whole training set. One reproducible noisy rollout per calibration recording supplies the final lists.
- The median top-two acoustic margin was 3.567 nats on noisy calibration and 3.898 on validation. The noise pilot matches archived acoustic margin quantiles without accessing validation errors. The learned ranker uses only the training lists.
- A uses the archived C32 and padded F8 paths and scores. B adds forced teacher scores on A. C adds each teacher's Beam-32 proposals to A with A's rule. D uses the expanded pool and B's rule. E generates a fresh Beam-32 with step-synchronous token pooling. A+E unions those proposals with A.
- T is the offline Small.en teacher. R is CORAL. M is the archived causal v3.1 Medium.en checkpoint. Each has a separately fitted silence term. Native controls rescore the archived or freshly generated C32 and F8 paths in floating point. Other arms keep archived scores on shared paths.
- Every path uses the allowed token distribution through EOS. The ranker combines forced scores before pooling tokenizations. Fixed Qwen3.5-2B W8 period scores are extended with the same Metal pack. Blank-subtracted CTC uses L12 characters, L6 phonemes and the unflushed teacher adapter. The paired candidate-only mask probe covered 288 trials.
- The offline teacher compressed 34 validation recordings to 1,500 bins. All recordings remain in the denominator.
- The ranker minimizes posterior expected excess edits with L2 and posterior KL shrinkage. Three prompt-hash folds on training lists supply out-of-fold choices for temperature, K and the primary scorer. Only the two archived reproduction checks use validation parity fitting. Confidence intervals and p-values are descriptive across multiple correlated arms.
- Across 24,682 shared token paths, the median absolute native score change was 0.077 nats for C and 0.077 for F. The top token paths matched on 700/713 causal and 704/713 bidirectional trials.
- The pinned W8 pack matched all 21,123 shared trial-text scores within 5e-09 nats. Each recording has one 24-bin causal and padded Pass-2 flush subject to encoder capacity. The offline teacher sees the unflushed signal.
- The family feature averages 5 cross-family LM sentence log probabilities: olmo2_1b (allenai/OLMo-2-0425-1B), spoken_qwen2b_lora (Qwen/Qwen3.5-2B-Base+spoken_lora_step500), olmo2_7b (allenai/OLMo-2-1124-7B), opt_6_7b (facebook/opt-6.7b), mistral_small_24b (mistralai/Mistral-Small-24B-Base-2501). The xgate feature shifts that average toward isolated word scores as top-candidate Qwen surprisal rises. Training folds set the strength and threshold.
- The selected sentence weights are -0.1030 for Qwen and 0.1600 each for olmo2_1b, spoken_qwen2b_lora, olmo2_7b, opt_6_7b, mistral_small_24b (total LM weight 0.6970). The family scores come from the same full-candidate run for training and validation.

### Days 39–44 adaptation (zero cross-day leakage)

Adapted rows replace only target days 39–44 with the corresponding adapted pool while leaving days 0–38 untouched relative to their paired unadapted baseline.

| Arm | Days 0–38 edits | Days 39–44 edits | Days 39–44 WER | Days 39–44 oracle | Days 39–44 regret | All edits |
|---|---:|---:|---:|---:|---:|---:|
| `A.MBR` | 126 | 39 | 6.89% | 17 | 22 | 165 |
| `selected.MBR` | 86 | 30 | 5.30% | 8 | 22 | 116 |
| `adapt.mm_causal_a0.75.A.MBR` | 126 | 37 | 6.54% | 14 | 23 | 163 |
| `adapt.mm_causal_a0.75.family.MBR` | 118 | 36 | 6.36% | 14 | 22 | 154 |
| `adapt.mm_offline_a0.75.A.MBR` | 126 | 35 | 6.18% | 11 | 24 | 161 |
| `adapt.mm_offline_a0.75.family.MBR` | 118 | 33 | 5.83% | 11 | 22 | 151 |

### Out-of-fold training fits

The close-pair ablation doubles the training weight of disagreements within three nats. The mixture ablation can adjust the original C and F weights. Teacher agreement sums the reciprocal ranks of each text's first appearance in T32, R32 and M32. The consensus ablation adds this signal and separate word and BPE length terms. Fitted coefficients and diagnostics for every arm are in the ledger.

| Scorer | Parameters | MAP edits | MBR edits | Temperature | Top K |
|---|---:|---:|---:|---:|---:|
| `T` | 4 | 97 | 98 | 2.0 | all |
| `R` | 4 | 147 | 144 | 1.3 | all |
| `M` | 4 | 136 | 138 | 0.7 | 8 |
| `TM` | 6 | 100 | 94 | 2.0 | all |
| `TR` | 6 | 102 | 99 | 1.6 | all |
| `RM` | 6 | 128 | 127 | 0.7 | all |
| `TRM` | 8 | 99 | 96 | 1.6 | all |
| `L12` | 3 | 166 | 161 | 2.0 | all |
| `L6` | 3 | 166 | 166 | 1.0 | 8 |
| `aux` | 3 | 163 | 161 | 0.7 | all |
| `ctc` | 5 | 167 | 165 | 1.3 | 8 |
| `gate` | 4 | 163 | 161 | 0.7 | all |
| `span` | 3 | 163 | 161 | 0.7 | all |
| `TRMctc` | 11 | 99 | 96 | 1.6 | all |
| `TRMspan` | 11 | 100 | 97 | 0.7 | all |
| `TRMgate` | 12 | 98 | 96 | 1.6 | all |
| `calibrated` | 12 | 97 | 96 | 1.6 | 8 |
| `mixture` | 12 | 96 | 97 | 1.0 | 8 |
| `agreement` | 3 | 129 | 132 | 0.7 | all |
| `consensus` | 12 | 94 | 94 | 1.0 | all |
| `family` | 3 | 138 | 130 | 1.0 | all |
| `xgate` | 4 | 156 | 154 | 2.0 | all |
| `TRMfamily` | 11 | 94 | 92 | 1.6 | all |
| `TRMxgate` | 12 | 99 | 96 | 1.3 | all |
| `mixgate` | 12 | 94 | 93 | 0.7 | all |
| `family_scaled` | 13 | 92 | 94 | 1.0 | all |
| `extra_ctc` | 3 | 160 | 153 | 2.0 | all |
| `integrated` | 8 | 93 | 92 | 1.0 | all |
| `integrated_scaled` | 10 | 91 | 89 | 1.6 | all |
| `close` | 12 | 95 | 94 | 2.0 | 8 |

## Measured decoder time

GPU wall time covers the individual beam search after encoding, excluding forced scoring and Qwen.

| Search | p50 ms | p95 ms |
|---|---:|---:|
| nativeC32 | 107.2 | 175.3 |
| nativeF8 | 90.6 | 132.4 |
| C64 | 160.5 | 303.4 |
| C128 | 329.5 | 626.1 |
| F32 | 104.8 | 160.4 |
| T32 | 109.1 | 159.3 |
| ET | 294.0 | 461.4 |
| R32 | 102.6 | 154.0 |
| ER | 299.6 | 457.0 |
| M32 | 220.9 | 404.2 |
| EM | 419.5 | 706.4 |
| ETM | 514.6 | 853.4 |
| E | 612.0 | 1007.1 |

The [machine-readable ledger](phase0_ledger.json) contains every MAP and MBR arm, word-frequency strata, leave-one-out checks, masked controls, calibration weights and per-trial decisions.
