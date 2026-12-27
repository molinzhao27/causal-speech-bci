# T15 validation-only end-of-turn ensemble

Training folds selected **integrated_unpinned** on **C32+F8+T32+X032**. The training-selected MBR rule made **108 edits (2.31% WER)** in 4,675 words across 713 cued trials. MAP with the same scores made 106 edits (2.27%). The lowest exploratory MBR count was 94 with `matched.family_unpinned.MBR` (2.01%). Choosing the lowest validation count would introduce selection bias.

Compared with the 165-edit baseline, the selected rule saved 75 edits and introduced 18. The paired change was -1.22 percentage points (95% day-bootstrap interval -1.68 to -0.78). Perfect selection from its pool would leave 24 edits. Selection accounts for the other 84.

The selected rule chose a text outside the original pool on 17 trials. Those decisions saved 32 edits and introduced 0. On the remaining 696 trials, choosing among texts already in the pool saved 43 edits and introduced 18.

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
| `B.extra_ctc.MBR` | 185 | 3.96% | 163/21/1 | 67 | 118 | 54 | 11 / 27 | +0.43 [+0.06, +0.82] | 0.0357 | +0.21 [-0.26, +0.69] | 0.1102 |
| `B.integrated.MBR` | 138 | 2.95% | 128/8/2 | 67 | 71 | 54 | 41 / 16 | -0.58 [-0.89, -0.31] | 0.04096 | -0.79 [-1.28, -0.36] | 0.01353 |
| `B.integrated_scaled.MBR` | 134 | 2.87% | 125/7/2 | 67 | 67 | 54 | 43 / 14 | -0.66 [-0.99, -0.37] | 0.02431 | -0.88 [-1.40, -0.44] | 0.009041 |
| `B.family.MBR` | 157 | 3.36% | 138/17/2 | 67 | 90 | 54 | 22 / 14 | -0.17 [-0.45, +0.11] | 0.1516 | -0.39 [-0.68, -0.10] | 0.1102 |
| `B.xgate.MBR` | 177 | 3.79% | 162/14/1 | 67 | 110 | 54 | 13 / 24 | +0.26 [-0.02, +0.53] | 0.3075 | +0.04 [-0.28, +0.35] | 0.5716 |
| `B.TRMfamily.MBR` | 145 | 3.10% | 134/8/3 | 67 | 78 | 54 | 36 / 19 | -0.43 [-0.74, -0.13] | 0.1628 | -0.64 [-0.99, -0.32] | 0.07076 |
| `B.family_scaled.MBR` | 137 | 2.93% | 127/7/3 | 67 | 70 | 54 | 38 / 13 | -0.60 [-0.85, -0.36] | 0.00813 | -0.81 [-1.28, -0.42] | 0.004551 |
| `B.TRMxgate.MBR` | 159 | 3.40% | 147/9/3 | 67 | 92 | 54 | 31 / 25 | -0.13 [-0.44, +0.17] | 1 | -0.34 [-0.67, -0.04] | 0.7283 |
| `B.mixgate.MBR` | 159 | 3.40% | 147/9/3 | 67 | 92 | 54 | 30 / 24 | -0.13 [-0.41, +0.16] | 1 | -0.34 [-0.64, -0.06] | 0.8555 |
| `B.extra_nom.MBR` | 144 | 3.08% | 133/8/3 | 67 | 77 | 54 | 40 / 20 | -0.45 [-0.84, -0.13] | 0.3368 | -0.66 [-1.17, -0.23] | 0.1755 |
| `B.extra_gate.MBR` | 147 | 3.14% | 136/7/4 | 67 | 80 | 54 | 39 / 23 | -0.39 [-0.78, -0.06] | 0.6358 | -0.60 [-1.10, -0.16] | 0.405 |
| `B.extra_family.MBR` | 137 | 2.93% | 126/8/3 | 67 | 70 | 54 | 42 / 16 | -0.60 [-0.93, -0.31] | 0.04096 | -0.81 [-1.28, -0.41] | 0.01353 |
| `B.extra_scaled.MBR` | 135 | 2.89% | 124/8/3 | 67 | 68 | 54 | 43 / 15 | -0.64 [-0.99, -0.34] | 0.04096 | -0.86 [-1.33, -0.44] | 0.01353 |
| `D.TRMxgate.MBR` | 144 | 3.08% | 134/7/3 | 31 | 113 | 20 | 38 / 25 | -0.45 [-0.84, -0.06] | 0.302 | -0.66 [-1.07, -0.28] | 0.1641 |
| `E.TRMxgate.MBR` | 149 | 3.19% | 134/12/3 | 44 | 105 | 32 | 37 / 26 | -0.34 [-0.70, +0.04] | 0.4514 | -0.56 [-0.95, -0.18] | 0.2682 |
| `primary.MBR` | 135 | 2.89% | 126/7/2 | 67 | 68 | 54 | 43 / 15 | -0.64 [-0.96, -0.36] | 0.04096 | -0.86 [-1.34, -0.44] | 0.01353 |
| `primary.E.MBR` | 122 | 2.61% | 109/11/2 | 44 | 78 | 32 | 48 / 16 | -0.92 [-1.31, -0.55] | 0.007916 | -1.13 [-1.70, -0.64] | 0.001658 |
| `primary.A+E.MBR` | 119 | 2.55% | 106/11/2 | 41 | 78 | 30 | 50 / 15 | -0.98 [-1.40, -0.60] | 0.004324 | -1.20 [-1.77, -0.69] | 0.001065 |
| `B.X0.MBR` | 149 | 3.19% | 140/7/2 | 67 | 82 | 54 | 38 / 25 | -0.34 [-0.67, -0.05] | 1 | -0.56 [-1.10, -0.09] | 0.8746 |
| `C.X0.MBR` | 147 | 3.14% | 131/14/2 | 30 | 117 | 20 | 10 / 0 | -0.39 [-0.71, -0.11] | 0.03125 | -0.60 [-1.16, -0.15] | 0.07681 |
| `D.X0.MBR` | 125 | 2.67% | 116/7/2 | 30 | 95 | 20 | 48 / 22 | -0.86 [-1.27, -0.47] | 0.3916 | -1.07 [-1.65, -0.55] | 0.243 |
| `E.X0.MBR` | 129 | 2.76% | 117/9/3 | 35 | 94 | 30 | 49 / 23 | -0.77 [-1.17, -0.40] | 0.3916 | -0.98 [-1.52, -0.50] | 0.243 |
| `A+E.X0.MBR` | 129 | 2.76% | 117/9/3 | 31 | 98 | 25 | 49 / 23 | -0.77 [-1.17, -0.40] | 0.3916 | -0.98 [-1.52, -0.50] | 0.243 |
| `without.X032.MBR` | 116 | 2.48% | 103/11/2 | 29 | 87 | 19 | 52 / 15 | -1.05 [-1.49, -0.63] | 0.00126 | -1.26 [-1.87, -0.72] | 0.0002715 |
| `union.family_scaled.MBR` | 115 | 2.46% | 101/11/3 | 19 | 96 | 15 | 48 / 13 | -1.07 [-1.47, -0.68] | 7.025e-05 | -1.28 [-1.85, -0.77] | 4.193e-05 |
| `union.extra.MBR` | 127 | 2.72% | 112/11/4 | 19 | 108 | 15 | 48 / 21 | -0.81 [-1.25, -0.40] | 0.04438 | -1.03 [-1.65, -0.50] | 0.01609 |
| `union.extra_nom.MBR` | 126 | 2.70% | 112/11/3 | 19 | 107 | 15 | 48 / 20 | -0.83 [-1.26, -0.43] | 0.0293 | -1.05 [-1.66, -0.53] | 0.00956 |
| `union.extra_gate.MBR` | 128 | 2.74% | 113/11/4 | 19 | 109 | 15 | 47 / 22 | -0.79 [-1.24, -0.36] | 0.08543 | -1.01 [-1.65, -0.45] | 0.0357 |
| `union.extra_family.MBR` | 113 | 2.42% | 99/11/3 | 19 | 94 | 15 | 53 / 14 | -1.11 [-1.57, -0.68] | 0.0008241 | -1.33 [-1.98, -0.76] | 0.0001702 |
| `union.extra_scaled.MBR` | 110 | 2.35% | 96/11/3 | 19 | 91 | 15 | 56 / 14 | -1.18 [-1.67, -0.71] | 0.0005356 | -1.39 [-2.06, -0.80] | 0.000106 |
| `union.integrated.MBR` | 117 | 2.50% | 105/11/1 | 19 | 98 | 15 | 51 / 16 | -1.03 [-1.47, -0.61] | 0.002459 | -1.24 [-1.90, -0.68] | 0.0004309 |
| `union.integrated_scaled.MBR` | 115 | 2.46% | 103/10/2 | 19 | 96 | 15 | 53 / 15 | -1.07 [-1.54, -0.62] | 0.0008241 | -1.28 [-1.96, -0.71] | 0.0001702 |
| `union.MBR` | 113 | 2.42% | 100/11/2 | 19 | 94 | 15 | 55 / 16 | -1.11 [-1.57, -0.67] | 0.001089 | -1.33 [-1.98, -0.76] | 0.0001702 |
| `selected.MAP` | 106 | 2.27% | 99/5/2 | 24 | 82 | 16 | 55 / 15 | -1.26 [-1.76, -0.80] | 0.0007173 | -1.48 [-2.16, -0.87] | 0.000106 |
| `selected.MBR` | 108 | 2.31% | 101/5/2 | 24 | 84 | 16 | 55 / 15 | -1.22 [-1.68, -0.78] | 0.001641 | -1.43 [-2.11, -0.85] | 0.0002715 |
| `native.selected.MBR` | 106 | 2.27% | 99/5/2 | 24 | 82 | 16 | 55 / 14 | -1.26 [-1.73, -0.82] | 0.000346 | -1.48 [-2.15, -0.88] | 6.575e-05 |
| `matched.family_unpinned.MBR` | 94 | 2.01% | 86/6/2 | 24 | 70 | 16 | 59 / 9 | -1.52 [-2.11, -0.98] | 1.071e-06 | -1.73 [-2.50, -1.05] | 3.625e-07 |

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
| `B.extra_ctc.MBR` | 85 | 100 | 16 | 169 | 125 | 15 | 45 | 15 | 54 | +0 | +20 |
| `B.integrated.MBR` | 64 | 74 | 11 | 127 | 91 | 10 | 37 | 7 | 38 | +0 | -27 |
| `B.integrated_scaled.MBR` | 64 | 70 | 11 | 123 | 89 | 10 | 35 | 7 | 39 | +0 | -31 |
| `B.family.MBR` | 72 | 85 | 12 | 145 | 107 | 11 | 39 | 9 | 45 | +0 | -8 |
| `B.xgate.MBR` | 79 | 98 | 15 | 162 | 123 | 12 | 42 | 12 | 58 | +0 | +12 |
| `B.TRMfamily.MBR` | 66 | 79 | 11 | 134 | 100 | 10 | 35 | 11 | 38 | +0 | -20 |
| `B.family_scaled.MBR` | 62 | 75 | 11 | 126 | 92 | 9 | 36 | 8 | 38 | +0 | -28 |
| `B.TRMxgate.MBR` | 72 | 87 | 11 | 148 | 106 | 11 | 42 | 11 | 45 | +0 | -6 |
| `B.mixgate.MBR` | 72 | 87 | 11 | 148 | 106 | 11 | 42 | 11 | 46 | +0 | -6 |
| `B.extra_nom.MBR` | 67 | 77 | 12 | 132 | 96 | 9 | 39 | 10 | 37 | +0 | -21 |
| `B.extra_gate.MBR` | 69 | 78 | 11 | 136 | 99 | 9 | 39 | 10 | 40 | +0 | -18 |
| `B.extra_family.MBR` | 66 | 71 | 11 | 126 | 91 | 10 | 36 | 8 | 36 | +0 | -28 |
| `B.extra_scaled.MBR` | 65 | 70 | 11 | 124 | 90 | 10 | 35 | 8 | 37 | +0 | -30 |
| `D.TRMxgate.MBR` | 59 | 85 | 11 | 133 | 95 | 9 | 40 | 12 | 42 | -22 | +1 |
| `E.TRMxgate.MBR` | 62 | 87 | 13 | 136 | 96 | 9 | 44 | 12 | 42 | -14 | -2 |
| `primary.MBR` | 64 | 71 | 11 | 124 | 90 | 10 | 35 | 7 | 39 | +0 | -30 |
| `primary.E.MBR` | 53 | 69 | 13 | 109 | 79 | 7 | 36 | 8 | 33 | -20 | -23 |
| `primary.A+E.MBR` | 53 | 66 | 13 | 106 | 76 | 7 | 36 | 7 | 32 | -20 | -26 |
| `B.X0.MBR` | 69 | 80 | 13 | 136 | 104 | 9 | 36 | 10 | 42 | +0 | -16 |
| `C.X0.MBR` | 67 | 80 | 12 | 135 | 104 | 9 | 34 | 9 | 49 | -18 | +0 |
| `D.X0.MBR` | 54 | 71 | 9 | 116 | 91 | 6 | 28 | 9 | 36 | -29 | -11 |
| `E.X0.MBR` | 57 | 72 | 12 | 117 | 89 | 7 | 33 | 9 | 36 | -26 | -10 |
| `A+E.X0.MBR` | 57 | 72 | 12 | 117 | 89 | 7 | 33 | 9 | 36 | -26 | -10 |
| `without.X032.MBR` | 52 | 64 | 13 | 103 | 74 | 7 | 35 | 6 | 32 | -23 | -26 |
| `union.family_scaled.MBR` | 50 | 65 | 12 | 103 | 76 | 5 | 34 | 8 | 29 | -27 | -23 |
| `union.extra.MBR` | 56 | 71 | 14 | 113 | 82 | 7 | 38 | 8 | 32 | -24 | -14 |
| `union.extra_nom.MBR` | 55 | 71 | 14 | 112 | 81 | 7 | 38 | 8 | 32 | -24 | -15 |
| `union.extra_gate.MBR` | 57 | 71 | 13 | 115 | 83 | 7 | 38 | 7 | 35 | -24 | -13 |
| `union.extra_family.MBR` | 54 | 59 | 11 | 102 | 72 | 7 | 34 | 5 | 29 | -26 | -26 |
| `union.extra_scaled.MBR` | 52 | 58 | 11 | 99 | 71 | 7 | 32 | 5 | 29 | -27 | -28 |
| `union.integrated.MBR` | 51 | 66 | 13 | 104 | 75 | 8 | 34 | 6 | 31 | -23 | -25 |
| `union.integrated_scaled.MBR` | 51 | 64 | 13 | 102 | 73 | 8 | 34 | 6 | 33 | -25 | -25 |
| `union.MBR` | 51 | 62 | 13 | 100 | 71 | 7 | 35 | 6 | 30 | -26 | -26 |
| `selected.MAP` | 46 | 60 | 5 | 101 | 73 | 6 | 27 | 6 | 30 | -35 | -24 |
| `selected.MBR` | 46 | 62 | 6 | 102 | 72 | 7 | 29 | 6 | 31 | -32 | -25 |
| `native.selected.MBR` | 46 | 60 | 7 | 99 | 68 | 8 | 30 | 4 | 30 | -31 | -28 |
| `matched.family_unpinned.MBR` | 45 | 49 | 4 | 90 | 65 | 5 | 24 | 4 | 23 | -36 | -35 |

Step-synchronous E generated 19,304 distinct trial-text pairs, compared with 20,022 for A. E added 5,239 new pairs on 711 trials and omitted 5,957 pairs from A. The E.TRM MBR decision used a new text on 13 trials, saving 16 edits and adding 2 on those trials.

### Training-selected MBR by stratum

Within each subset, paired intervals resample just the days represented in that subset. These strata overlap. Comparisons use the C32 + F8 MBR baseline on the same recordings.

| Subset | Days | Trials | Words | Edits | WER | Oracle | Regret | Δ [95% CI] | p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| even | 41 | 357 | 2298 | 46 | 2.00% | 11 | 35 | -1.26 [-2.09, -0.53] | 0.01062 |
| odd | 41 | 356 | 2377 | 62 | 2.61% | 13 | 49 | -1.18 [-1.78, -0.65] | 0.09314 |
| seen in train | 7 | 81 | 539 | 6 | 1.11% | 0 | 6 | -1.11 [-3.41, +0.00] | 1 |
| unseen sentences | 39 | 632 | 4136 | 102 | 2.47% | 24 | 78 | -1.23 [-1.74, -0.77] | 0.001914 |
| days 0–33 | 30 | 535 | 3486 | 72 | 2.07% | 17 | 55 | -1.23 [-1.74, -0.75] | 0.0005083 |
| days 34–38 | 5 | 94 | 623 | 7 | 1.12% | 1 | 6 | -0.64 [-1.57, +0.00] | 1 |
| days 39–44 | 6 | 84 | 566 | 29 | 5.12% | 6 | 23 | -1.77 [-4.02, -0.38] | 0.7266 |
| days 0–38 | 35 | 629 | 4109 | 79 | 1.92% | 18 | 61 | -1.14 [-1.61, -0.70] | 0.001658 |
| long | 18 | 34 | 328 | 6 | 1.83% | 2 | 4 | -1.22 [-2.53, +0.00] | 0.375 |
| high surprisal | 29 | 91 | 413 | 31 | 7.51% | 7 | 24 | -5.33 [-7.97, -2.56] | 0.09625 |
| ordinary surprisal | 41 | 622 | 4262 | 77 | 1.81% | 17 | 60 | -0.82 [-1.22, -0.46] | 0.01254 |

## Word frequency and generator contributions

Each frequency cell gives substitutions plus deletions divided by reference words. Insertions have no reference frequency and count toward the overall WER.

| Arm | Unseen words | 1–4 training occurrences | 5+ occurrences | Insertions |
|---|---:|---:|---:|---:|
| `A.MBR` | 77/311 (24.76%) | 29/357 (8.12%) | 57/4007 (1.42%) | 2 |
| `primary.MBR` | 60/311 (19.29%) | 25/357 (7.00%) | 48/4007 (1.20%) | 2 |
| `E.TRM.MBR` | 63/311 (20.26%) | 32/357 (8.96%) | 47/4007 (1.17%) | 3 |
| `union.MBR` | 50/311 (16.08%) | 21/357 (5.88%) | 40/4007 (1.00%) | 2 |
| `selected.MBR` | 52/311 (16.72%) | 21/357 (5.88%) | 33/4007 (0.82%) | 2 |
| `matched.family_unpinned.MBR` | 43/311 (13.83%) | 19/357 (5.32%) | 30/4007 (0.75%) | 2 |

Each removal keeps the union scorer fixed. Positive changes mean that removing the generator increased the error count.

| Removed generator | Edit change | Unseen sentence change | Oracle change |
|---|---:|---:|---:|
| F32 | +0 | +0 | +0 |
| T32 | +0 | +0 | +0 |
| R32 | +0 | +0 | +2 |
| M32 | +0 | +0 | +0 |
| E | -5 | +0 | +0 |
| X032 | +3 | +3 | +10 |

## Calibration and provenance

- The primary learned scorer was integrated_unpinned. Held-out training decisions used the corresponding fold's weights. On 7,495 training words the selected rule made 46 edits compared with 162 for the unmodified Wave 4 rule. These are selection diagnostics.
- 6,861 training examples supplied the word prior. 1,211 separate train examples supplied the calibration lists, grouped by normalized prompt across 45 days. Validation prompts were excluded from calibration. The archived neural checkpoints already saw the whole training set. One reproducible noisy rollout per calibration recording supplies the final lists.
- The median top-two acoustic margin was 3.567 nats on noisy calibration and 3.898 on validation. The noise pilot matches archived acoustic margin quantiles without accessing validation errors. The learned ranker uses only the training lists.
- A uses the archived C32 and padded F8 paths and scores. B adds forced teacher scores on A. C adds each teacher's Beam-32 proposals to A with A's rule. D uses the expanded pool and B's rule. E generates a fresh Beam-32 with step-synchronous token pooling. A+E unions those proposals with A.
- T is the offline Small.en teacher. R is CORAL. M is the archived causal v3.1 Medium.en checkpoint. Each has a separately fitted silence term. Native controls rescore the archived or freshly generated C32 and F8 paths in floating point. Other arms keep archived scores on shared paths.
- Every path uses the allowed token distribution through EOS. The ranker combines forced scores before pooling tokenizations. Fixed Qwen3.5-2B W8 period scores are extended with the same Metal pack. Blank-subtracted CTC uses L12 characters, L6 phonemes and the unflushed teacher adapter. The paired candidate-only mask probe covered 288 trials.
- The offline teacher compressed 34 validation recordings to 1,500 bins. All recordings remain in the denominator.
- The ranker minimizes posterior expected excess edits with L2 and posterior KL shrinkage. Three prompt-hash folds on training lists supply out-of-fold choices for temperature, K and the primary scorer. Only the two archived reproduction checks use validation parity fitting. Confidence intervals and p-values are descriptive across multiple correlated arms.
- Across 24,715 shared token paths, the median absolute native score change was 0.077 nats for C and 0.077 for F. The top token paths matched on 700/713 causal and 704/713 bidirectional trials.
- The pinned W8 pack matched all 21,154 shared trial-text scores within 5e-09 nats. Each recording has one 24-bin causal and padded Pass-2 flush subject to encoder capacity. The offline teacher sees the unflushed signal.
- The family feature averages 5 cross-family LM sentence log probabilities: olmo2_1b (allenai/OLMo-2-0425-1B), spoken_qwen2b_lora (Qwen/Qwen3.5-2B-Base+spoken_lora_step500), olmo2_7b (allenai/OLMo-2-1124-7B), opt_6_7b (facebook/opt-6.7b), mistral_small_24b (mistralai/Mistral-Small-24B-Base-2501). The xgate feature shifts that average toward isolated word scores as top-candidate Qwen surprisal rises. Training folds set the strength and threshold.
- The selected sentence weights are -0.0186 for Qwen and 0.1443 each for olmo2_1b, spoken_qwen2b_lora, olmo2_7b, opt_6_7b, mistral_small_24b (total LM weight 0.7030). The family scores come from the same full-candidate run for training and validation.

### Out-of-fold training fits

The close-pair ablation doubles the training weight of disagreements within three nats. The mixture ablation can adjust the original C and F weights. Teacher agreement sums the reciprocal ranks of each text's first appearance in T32, R32 and M32. The consensus ablation adds this signal and separate word and BPE length terms. Fitted coefficients and diagnostics for every arm are in the ledger.

| Scorer | Parameters | MAP edits | MBR edits | Temperature | Top K |
|---|---:|---:|---:|---:|---:|
| `T` | 4 | 97 | 98 | 2.0 | all |
| `R` | 4 | 147 | 144 | 1.3 | all |
| `M` | 4 | 136 | 138 | 0.7 | 8 |
| `X0` | 4 | 96 | 94 | 1.6 | 8 |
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
| `extra` | 12 | 90 | 90 | 1.3 | 8 |
| `extra_nom` | 10 | 89 | 88 | 0.7 | all |
| `extra_gate` | 12 | 95 | 91 | 1.3 | 8 |
| `extra_family` | 10 | 82 | 81 | 1.3 | all |
| `extra_scaled` | 12 | 82 | 80 | 1.6 | 8 |
| `extra_ctc` | 6 | 152 | 148 | 2.0 | all |
| `integrated` | 13 | 87 | 86 | 1.0 | all |
| `integrated_scaled` | 15 | 82 | 79 | 1.0 | 8 |
| `close` | 12 | 95 | 94 | 2.0 | 8 |
| `family_unpinned` | 18 | 57 | 53 | 2.0 | all |
| `integrated_unpinned` | 17 | 51 | 46 | 2.0 | 8 |
| `integrated_unpinned_ws` | 18 | 48 | 46 | 2.0 | 8 |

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
| X032 | 926.9 | 1193.5 |
| EX0 | 1044.7 | 1565.3 |

The [machine-readable ledger](phase0_ledger.json) contains every MAP and MBR arm, word-frequency strata, leave-one-out checks, masked controls, calibration weights and per-trial decisions.
