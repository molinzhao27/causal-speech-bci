# T15 validation-only end-of-turn ensemble

Training folds selected **TRMfamily** on **C32+F8+T32**. The training-selected MBR rule made **122 edits (2.61% WER)** in 4,675 words across 713 cued trials. MAP with the same scores made 120 edits (2.57%). The lowest exploratory MBR count was 121 with `native.selected.MBR` (2.59%). Choosing the lowest validation count would introduce selection bias.

Compared with the 165-edit baseline, the selected rule saved 63 edits and introduced 20. The paired change was -0.92 percentage points (95% day-bootstrap interval -1.36 to -0.53). Perfect selection from its pool would leave 39 edits. Selection accounts for the other 83.

The selected rule chose a text outside the original pool on 12 trials. Those decisions saved 27 edits and introduced 0. On the remaining 701 trials, choosing among texts already in the pool saved 36 edits and introduced 20.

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
| `B.consensus.MBR` | 160 | 3.42% | 149/8/3 | 67 | 93 | 54 | 32 / 29 | -0.11 [-0.43, +0.23] | 1 | -0.32 [-0.68, +0.00] | 1 |
| `B.family.MBR` | 165 | 3.53% | 147/17/1 | 67 | 98 | 54 | 19 / 20 | +0.00 [-0.32, +0.32] | 1 | -0.21 [-0.47, +0.02] | 0.8601 |
| `B.xgate.MBR` | 175 | 3.74% | 151/23/1 | 67 | 108 | 54 | 9 / 16 | +0.21 [-0.02, +0.45] | 0.3593 | +0.00 [-0.40, +0.38] | 0.69 |
| `B.TRMfamily.MBR` | 144 | 3.08% | 133/8/3 | 67 | 77 | 54 | 37 / 19 | -0.45 [-0.74, -0.18] | 0.09874 | -0.66 [-1.02, -0.33] | 0.04277 |
| `B.TRMxgate.MBR` | 157 | 3.36% | 145/9/3 | 67 | 90 | 54 | 32 / 25 | -0.17 [-0.47, +0.11] | 1 | -0.39 [-0.72, -0.07] | 0.7283 |
| `B.mixgate.MBR` | 162 | 3.47% | 150/9/3 | 67 | 95 | 54 | 30 / 27 | -0.06 [-0.35, +0.23] | 0.8679 | -0.28 [-0.59, +0.02] | 1 |
| `D.TRMxgate.MBR` | 143 | 3.06% | 132/8/3 | 31 | 112 | 20 | 38 / 24 | -0.47 [-0.87, -0.09] | 0.2912 | -0.68 [-1.12, -0.28] | 0.1539 |
| `E.TRMxgate.MBR` | 148 | 3.17% | 132/13/3 | 44 | 104 | 32 | 37 / 25 | -0.36 [-0.73, +0.00] | 0.4408 | -0.58 [-1.00, -0.18] | 0.2559 |
| `primary.MBR` | 144 | 3.08% | 133/8/3 | 67 | 77 | 54 | 37 / 19 | -0.45 [-0.74, -0.18] | 0.09874 | -0.66 [-1.02, -0.33] | 0.04277 |
| `primary.E.MBR` | 130 | 2.78% | 117/10/3 | 44 | 86 | 32 | 44 / 20 | -0.75 [-1.09, -0.43] | 0.01385 | -0.96 [-1.41, -0.55] | 0.003933 |
| `primary.A+E.MBR` | 129 | 2.76% | 116/10/3 | 41 | 88 | 30 | 44 / 19 | -0.77 [-1.11, -0.45] | 0.007632 | -0.98 [-1.43, -0.56] | 0.002563 |
| `union.MBR` | 126 | 2.70% | 113/10/3 | 29 | 97 | 19 | 45 / 19 | -0.83 [-1.23, -0.48] | 0.003378 | -1.05 [-1.51, -0.61] | 0.001065 |
| `selected.MAP` | 120 | 2.57% | 112/5/3 | 39 | 81 | 27 | 45 / 16 | -0.96 [-1.39, -0.58] | 0.005098 | -1.18 [-1.71, -0.69] | 0.001658 |
| `selected.MBR` | 122 | 2.61% | 114/5/3 | 39 | 83 | 27 | 45 / 18 | -0.92 [-1.36, -0.53] | 0.005098 | -1.13 [-1.65, -0.66] | 0.001658 |
| `native.selected.MBR` | 121 | 2.59% | 113/5/3 | 39 | 82 | 27 | 46 / 18 | -0.94 [-1.38, -0.55] | 0.005098 | -1.16 [-1.68, -0.67] | 0.001658 |
| `sidecar.lm.A.MBR` | 149 | 3.19% | 139/7/3 | 67 | 82 | 54 | 37 / 24 | -0.34 [-0.66, -0.02] | 0.2295 | -0.56 [-0.89, -0.25] | 0.1214 |
| `sidecar.lm.baseline.MBR` | 158 | 3.38% | 139/18/1 | 67 | 91 | 54 | 10 / 4 | -0.15 [-0.31, +0.00] | 0.07031 | -0.36 [-0.75, -0.02] | 0.07681 |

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
| `B.consensus.MBR` | 75 | 85 | 11 | 149 | 109 | 12 | 39 | 11 | 49 | +0 | -5 |
| `B.family.MBR` | 74 | 91 | 13 | 152 | 114 | 12 | 39 | 10 | 48 | +0 | +0 |
| `B.xgate.MBR` | 78 | 97 | 15 | 160 | 122 | 11 | 42 | 13 | 54 | +0 | +10 |
| `B.TRMfamily.MBR` | 66 | 78 | 11 | 133 | 98 | 10 | 36 | 9 | 40 | +0 | -21 |
| `B.TRMxgate.MBR` | 72 | 85 | 11 | 146 | 105 | 11 | 41 | 11 | 45 | +0 | -8 |
| `B.mixgate.MBR` | 74 | 88 | 11 | 151 | 109 | 11 | 42 | 11 | 49 | +0 | -3 |
| `D.TRMxgate.MBR` | 61 | 82 | 11 | 132 | 93 | 11 | 39 | 11 | 44 | -20 | -2 |
| `E.TRMxgate.MBR` | 64 | 84 | 13 | 135 | 94 | 11 | 43 | 11 | 44 | -12 | -5 |
| `primary.MBR` | 66 | 78 | 11 | 133 | 98 | 10 | 36 | 9 | 40 | +0 | -21 |
| `primary.E.MBR` | 55 | 75 | 11 | 119 | 87 | 8 | 35 | 10 | 36 | -17 | -18 |
| `primary.A+E.MBR` | 55 | 74 | 11 | 118 | 86 | 8 | 35 | 9 | 36 | -17 | -19 |
| `union.MBR` | 54 | 72 | 11 | 115 | 85 | 8 | 33 | 9 | 36 | -23 | -16 |
| `selected.MAP` | 49 | 71 | 6 | 114 | 83 | 8 | 29 | 8 | 35 | -27 | -18 |
| `selected.MBR` | 50 | 72 | 6 | 116 | 85 | 8 | 29 | 9 | 36 | -27 | -16 |
| `native.selected.MBR` | 50 | 71 | 6 | 115 | 84 | 8 | 29 | 9 | 35 | -27 | -17 |
| `sidecar.lm.A.MBR` | 68 | 81 | 11 | 138 | 103 | 10 | 36 | 9 | 41 | +0 | -16 |
| `sidecar.lm.baseline.MBR` | 71 | 87 | 12 | 146 | 107 | 11 | 40 | 10 | 47 | +0 | -7 |

Step-synchronous E generated 19,304 distinct trial-text pairs, compared with 20,022 for A. E added 5,239 new pairs on 711 trials and omitted 5,957 pairs from A. The E.TRM MBR decision used a new text on 13 trials, saving 16 edits and adding 2 on those trials.

### Training-selected MBR by stratum

Within each subset, paired intervals resample just the days represented in that subset. These strata overlap. Comparisons use the C32 + F8 MBR baseline on the same recordings.

| Subset | Days | Trials | Words | Edits | WER | Oracle | Regret | Δ [95% CI] | p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| even | 41 | 357 | 2298 | 50 | 2.18% | 14 | 36 | -1.09 [-1.87, -0.38] | 0.01921 |
| odd | 41 | 356 | 2377 | 72 | 3.03% | 25 | 47 | -0.76 [-1.22, -0.37] | 0.1671 |
| seen in train | 7 | 81 | 539 | 6 | 1.11% | 0 | 6 | -1.11 [-3.41, +0.00] | 0.625 |
| unseen sentences | 39 | 632 | 4136 | 116 | 2.80% | 39 | 77 | -0.89 [-1.36, -0.49] | 0.009041 |
| days 0–33 | 30 | 535 | 3486 | 85 | 2.44% | 29 | 56 | -0.86 [-1.30, -0.45] | 0.005925 |
| days 34–38 | 5 | 94 | 623 | 8 | 1.28% | 2 | 6 | -0.48 [-1.57, +0.31] | 1 |
| days 39–44 | 6 | 84 | 566 | 29 | 5.12% | 8 | 21 | -1.77 [-4.02, -0.38] | 0.2891 |
| days 0–38 | 35 | 629 | 4109 | 93 | 2.26% | 31 | 62 | -0.80 [-1.22, -0.43] | 0.01612 |
| long | 18 | 34 | 328 | 9 | 2.74% | 4 | 5 | -0.30 [-1.85, +1.30] | 0.5 |
| high surprisal | 29 | 91 | 413 | 36 | 8.72% | 14 | 22 | -4.12 [-6.70, -1.74] | 0.01172 |
| ordinary surprisal | 41 | 622 | 4262 | 86 | 2.02% | 25 | 61 | -0.61 [-1.04, -0.22] | 0.1221 |

## Word frequency and generator contributions

Each frequency cell gives substitutions plus deletions divided by reference words. Insertions have no reference frequency and count toward the overall WER.

| Arm | Unseen words | 1–4 training occurrences | 5+ occurrences | Insertions |
|---|---:|---:|---:|---:|
| `A.MBR` | 77/311 (24.76%) | 29/357 (8.12%) | 57/4007 (1.42%) | 2 |
| `primary.MBR` | 60/311 (19.29%) | 28/357 (7.84%) | 53/4007 (1.32%) | 3 |
| `E.TRM.MBR` | 63/311 (20.26%) | 32/357 (8.96%) | 47/4007 (1.17%) | 3 |
| `union.MBR` | 55/311 (17.68%) | 24/357 (6.72%) | 44/4007 (1.10%) | 3 |
| `selected.MBR` | 56/311 (18.01%) | 24/357 (6.72%) | 39/4007 (0.97%) | 3 |
| `native.selected.MBR` | 55/311 (17.68%) | 24/357 (6.72%) | 39/4007 (0.97%) | 3 |

Each removal keeps the union scorer fixed. Positive changes mean that removing the generator increased the error count.

| Removed generator | Edit change | Unseen sentence change | Oracle change |
|---|---:|---:|---:|
| F32 | +0 | +0 | +1 |
| T32 | +4 | +4 | +6 |
| R32 | +0 | +0 | +2 |
| M32 | +0 | +0 | +1 |
| E | -2 | +0 | +0 |

## Calibration and provenance

- The primary learned scorer was TRMfamily. Held-out training decisions used the corresponding fold's weights. On 7,495 training words the selected rule made 59 edits compared with 162 for the unmodified Wave 4 rule. These are selection diagnostics.
- 6,861 training examples supplied the word prior. 1,211 separate train examples supplied the calibration lists, grouped by normalized prompt across 45 days. Validation prompts were excluded from calibration. The archived neural checkpoints already saw the whole training set. One reproducible noisy rollout per calibration recording supplies the final lists.
- The median top-two acoustic margin was 3.567 nats on noisy calibration and 3.898 on validation. The noise pilot matches archived acoustic margin quantiles without accessing validation errors. The learned ranker uses only the training lists.
- A uses the archived C32 and padded F8 paths and scores. B adds forced teacher scores on A. C adds each teacher's Beam-32 proposals to A with A's rule. D uses the expanded pool and B's rule. E generates a fresh Beam-32 with step-synchronous token pooling. A+E unions those proposals with A.
- T is the offline Small.en teacher. R is CORAL. M is the archived causal v3.1 Medium.en checkpoint. Each has a separately fitted silence term. Native controls rescore the archived or freshly generated C32 and F8 paths in floating point. Other arms keep archived scores on shared paths.
- Every path uses the allowed token distribution through EOS. The ranker combines forced scores before pooling tokenizations. Fixed Qwen3.5-2B W8 period scores are extended with the same Metal pack. Blank-subtracted CTC uses L12 characters, L6 phonemes and the unflushed teacher adapter. The paired candidate-only mask probe covered 288 trials.
- The offline teacher compressed 34 validation recordings to 1,500 bins. All recordings remain in the denominator.
- The ranker minimizes posterior expected excess edits with L2 and posterior KL shrinkage. Three prompt-hash folds on training lists supply out-of-fold choices for temperature, K and the primary scorer. Only the two archived reproduction checks use validation parity fitting. Confidence intervals and p-values are descriptive across multiple correlated arms.
- Across 24,682 shared token paths, the median absolute native score change was 0.077 nats for C and 0.077 for F. The top token paths matched on 700/713 causal and 704/713 bidirectional trials.
- The pinned W8 pack matched all 21,123 shared trial-text scores within 5e-09 nats. Each recording has one 24-bin causal and padded Pass-2 flush subject to encoder capacity. The offline teacher sees the unflushed signal.
- The family feature averages Llama 3.1 8B and OPT 6.7B sentence log probabilities. The xgate feature shifts that average toward isolated word scores as top-candidate Qwen surprisal rises. Training folds set the strength and threshold.
- The selected sentence weights are 0.0000 for Qwen and 0.3000 each for Llama and OPT. The family scores come from the same full-candidate run for training and validation.
- On 21,151 trial-text pairs shared with the external table, the absolute NousResearch/Meta-Llama-3.1-8B score difference was 0.00005 nats at the 95th percentile and 0.4232 at maximum.
- On 21,151 trial-text pairs shared with the external table, the absolute facebook/opt-6.7b score difference was 0.00005 nats at the 95th percentile and 0.3257 at maximum.
- Sidecar controls use fixed weights on completely scored pools only. The external LM term replaces 0.20 of the 0.60 Qwen coefficient with the mean sidecar score. The external phoneme term adds 0.10 times the normalized blank-subtracted score.
  - `A.extra_lm` scored 20,022/20,022 pairs and was included.
  - `union.extra_lm` scored 20,978/48,151 pairs and was skipped.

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
| `consensus` | 12 | 96 | 95 | 1.6 | all |
| `family` | 3 | 137 | 132 | 1.0 | all |
| `xgate` | 4 | 148 | 146 | 0.7 | all |
| `TRMfamily` | 11 | 88 | 87 | 1.0 | all |
| `TRMxgate` | 12 | 92 | 94 | 1.0 | 8 |
| `mixgate` | 12 | 92 | 91 | 1.0 | all |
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
