# SIRLOIN Small on 713 T15 validation recordings

**Calibrated W4 recovered all 16 extra errors from naive W4.** It made 260 word edits in 4,675 words (5.56%), tying W8. The packed weights shrank from 252.77 MB to 157.61 MB. The frozen 4.75-bit mix made 258 edits (5.52%) at 181.14 MB. W4 saved 37.65% of W8 weight bytes. The 4.75-bit mix saved 28.34%.

Equal total errors can hide different outputs. Calibrated W4 matched all final token IDs on 662/713 recordings. It improved 17 recordings and worsened 17. The paired 95% day-bootstrap interval for its WER difference was [-0.257, +0.254] percentage points. The 4.75-bit interval was [-0.256, +0.174]. Against naive W4, calibration improved 27 recordings and worsened 15. That 16-edit improvement had a 95% interval of [-0.694, +0.000] percentage points. These descriptive validation intervals do not establish clinical equivalence.

For the smallest measured memory footprint, calibrated W4 with INT8 caches used 248.85 MB versus 429.72 MB for W8 with FP16 caches. It also made 260 edits. It preserved the per-recording error count of calibrated W4 on all 713 recordings, with one change in the final tokens. The combined 4.75-bit, INT8-cache and CTC-gated run used 272.38 MB and made 259 edits. It saved 40.49% of per-query reads, or 33.64% with context reuse.

For an iPhone trial, start with calibrated W4 and INT8 caches. This combination reduced total logical reads by 43.21% when each query reads its own context, or 38.79% when queries share context. Test the CTC gate separately on this pack. The gate preserved every final token sequence on W8 and on the 4.75-bit mix with INT8 caches. The adaptive search needed extra reads to recover exact CPU results.

The [aggregate benchmark](quant_calib_benchmarks.json) includes all 23 Metal arms, complete training-only bit maps, per-module measurements, unrounded work counts, uncertainty intervals and CPU policy sweeps. MB and GB are decimal throughout.

## Paired Metal results

The trained checkpoint was T15 stationary Small, seed 42, rehearsal stage 2 without KD, `BEST.pt` from `sirloin_v3_stationary_rehearsal_s2_nokd_t15aug_small_s42`. It uses double GELU and the stationary frame-normalized frontend. Each arm used the recorded day of every trial, 16-bin (320 ms) arrivals, a 24-bin end flush, a 48-token budget, beam 3 and `confla3_075_hyst015`. Lookahead on prepared features was 0.000 ms. Acquisition, commitment and endpoint latency still apply. No external language model was used.

Δ is the paired edit difference from W8. The FP16 reference made 261 errors, one more than W8. The JSON also includes every paired comparison against FP16. The ID column counts identical final token sequences out of 713. W + KV adds the packed weight blob to the Metal encoder, cross and decoder self-cache allocations reported on this run. It excludes the app, scratch, tokenizer and sidecars. Full on-disk package sizes and sidecar digests are in `package_files` in the JSON. The final two columns show median and p95 milliseconds for a full nonfinal arrival and elapsed seconds summed over trial replay intervals.

| Weights and policy | Edits | Δ | WER | IDs | W MB | W + KV MB | p50 / p95 ms | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP16 | 261 | +1 | 5.58% | 699 | 502.63 | 679.58 | 7.43 / 18.46 | 353.3 |
| W8 | 260 | 0 | 5.56% | 713 | 252.77 | 429.72 | 6.08 / 14.58 | 285.6 |
| W6 | 260 | 0 | 5.56% | 695 | 220.35 | 397.30 | 5.81 / 14.08 | 275.1 |
| Naive W4 | 276 | +16 | 5.90% | 649 | 157.61 | 334.56 | 5.64 / 13.81 | 268.8 |
| Calibrated W4 | 260 | 0 | 5.56% | 662 | 157.61 | 334.56 | 5.70 / 13.88 | 270.8 |
| Mixed 4.75 | 258 | -2 | 5.52% | 681 | 181.14 | 358.09 | 5.78 / 13.87 | 273.3 |
| Mixed 4.50 | 259 | -1 | 5.54% | 675 | 173.29 | 350.24 | 5.72 / 13.72 | 270.5 |
| Mixed 4.20 | 258 | -2 | 5.52% | 669 | 163.89 | 340.84 | 5.69 / 13.77 | 269.1 |
| Mixed 4.80 | 263 | +3 | 5.63% | 680 | 182.71 | 359.66 | 5.77 / 13.81 | 272.8 |
| Mixed 5.00 | 265 | +5 | 5.67% | 682 | 188.99 | 365.94 | 5.73 / 13.87 | 272.0 |
| 35% smaller mix | 258 | -2 | 5.52% | 669 | 164.30 | 341.25 | 5.70 / 13.94 | 270.9 |
| 35% smaller mix + Q8 | 256 | -4 | 5.48% | 668 | 164.30 | 255.54 | 5.81 / 14.23 | 276.5 |
| W8 cross control | 260 | 0 | 5.56% | 713 | 252.77 | 429.72 | 6.13 / 14.80 | 289.1 |
| W8 + cross-only Q8 | 259 | -1 | 5.54% | 711 | 252.77 | 388.58 | 6.08 / 14.64 | 287.3 |
| W4 scales + clipping | 263 | +3 | 5.63% | 668 | 157.61 | 334.56 | 5.64 / 13.71 | 267.7 |
| W4 + basic feedback | 266 | +6 | 5.69% | 661 | 157.61 | 334.56 | 5.63 / 13.81 | 268.3 |
| W4 power-of-two scales | 262 | +2 | 5.60% | 658 | 157.61 | 334.56 | 5.68 / 13.95 | 268.6 |
| W8 + CTC gate | 260 | 0 | 5.56% | 713 | 252.77 | 429.72 | 5.91 / 14.24 | 268.6 |
| W8 + Q8 KV | 259 | -1 | 5.54% | 712 | 252.77 | 344.01 | 6.10 / 14.57 | 287.2 |
| W8 + decoder Q8 | 258 | -2 | 5.52% | 711 | 252.77 | 385.15 | 5.89 / 14.32 | 281.0 |
| Mixed 4.75 + Q8 + gate | 259 | -1 | 5.54% | 679 | 181.14 | 272.38 | 5.85 / 13.96 | 265.5 |
| Calibrated W4 + Q8 | 260 | 0 | 5.56% | 663 | 157.61 | 248.85 | 5.72 / 13.97 | 271.4 |
| Mixed 4.75 + Q8 | 259 | -1 | 5.54% | 679 | 181.14 | 272.38 | 5.95 / 14.03 | 280.0 |

Each unpaced GPU replay used a separate `gq submit --on mac --gpu --project bit` job on an Apple M5 Pro. Timing covers 39,975 full nonfinal arrivals per run. Work totals include all 40,688 arrivals, with 713 final calls and 41,747 encoder appends. The 25 GPU jobs started after the training calibration was frozen. They ran one at a time and took 280–366 seconds each, including initialization and output. The JSON includes the queue IDs, whole-job wall seconds and separate counts for the full nonfinal chunks. Thermal state, scheduling, GPU utilization and cache residency affect these times. There is no physical iPhone timing measurement here.

The uninstrumented and traced W8 and calibrated W4 runs each matched on all 713 complete output rows and incremental step counts. W4 + Q8, mixed + Q8 and the 35% smaller mix + Q8 are supplemental evaluations of the same frozen packs. The last pairing was added after the individual runs. No settings were refitted. Two more runs used a newer, cross-only-capable build. The cross-only pair has its own matched W8 control. The mixed + Q8 + gate combination was specified before replay.

## Which targets held

- The primary W4 result met the +3 edit target. The primary 4.75-bit result met the +1 edit target. The 35% smaller mix produced 258 edits (-2).
- All-cache INT8 met the +1 edit target at 259 errors (-1). Cross-only simulation and numerical parity appear below.
- The held-out adaptive policy used width one on 87.40% of incremental steps, with +3 net edits versus CPU beam 3. It missed the joint 60% and zero-extra-edit target.
- An exploratory fallback matched the CPU search on all 40,688 arrivals. Width one covered 63.82% of attempted steps including retries. Total MACs fell 2.74%, but logical reads increased 8.94%.
- The supplementary run that paired the 35% smaller mix with INT8 cache made 256 edits (5.48%). It used 255.54 MB on this replay and saved 41.95% of per-query reads or 36.74% with context reuse. Its paired interval was [-0.327, +0.137] percentage points, which includes zero.
- The current group format stores two FP16 numbers per 32 W4 or W6 coefficients. This adds one bit per weight. A nominal 4.75-bit map cannot deliver 35–42% fewer bytes at these shapes. The size-constrained optimizer achieved 35.00% savings at 4.2132 nominal bits. The 4.75-bit budget used 4.7499 nominal bits and 5.7754 bits including scales, offsets, biases and padding.

### How the bit budget affected accuracy

The allocation objective fell as more bits became available. Validation errors increased at 4.8 and 5.0 bits. The objective sums single-matrix interventions on 12 training recordings. It does not model interactions between layers, peak probabilities near a search cutoff or the discontinuity of word edits. The primary operating point remained fixed at 4.75 bits.

Nominal bits weight each matrix by its parameter count. Packed bits divide all file bits, including the fixed tensors, metadata and alignment, by that same count. The last column uses W8 as the baseline.

| Profile | Nominal bits | Packed bits | W6 matrices | Sum of training KL × 10⁶ | Weight saving | Δ edits |
| --- | --- | --- | --- | --- | --- | --- |
| Calibrated W4 | 4.0000 | 5.0253 | 0 | 1463.0 | 37.65% | 0 |
| Mixed 4.20 | 4.2000 | 5.2253 | 15 | 1232.0 | 35.16% | -2 |
| 35% smaller mix | 4.2132 | 5.2384 | 16 | 1217.6 | 35.00% | -2 |
| Mixed 4.50 | 4.5000 | 5.5252 | 15 | 375.8 | 31.44% | -1 |
| Mixed 4.75 | 4.7499 | 5.7754 | 41 | 219.9 | 28.34% | -2 |
| Mixed 4.80 | 4.8000 | 5.8255 | 40 | 200.8 | 27.72% | +3 |
| Mixed 5.00 | 4.9999 | 6.0256 | 55 | 143.8 | 25.23% | +5 |

## What changes the work per arrival

The host recorded the visible source length, prompt length, number of incremental steps and both forced tail lengths at every arrival. Trace totals match the Metal prefill, incremental, gate and submission counters. The work calculator uses each arm’s own trajectory. Forced passes rescore the old and proposed tails before changing the display. The byte model counts one weight payload per matrix invocation and one K/V payload per visible query–key pair. Decoder-step averages exclude prompts and forced scoring. Arrival averages include encoder, prompt, incremental and forced work, including skipped searches and flushes.

| Small | Steps | Forced | GMAC / arrival | GMAC / step | W MB / arrival | KV MB / arrival | W + KV MB / step | Bytes saved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| W8 | 61,781 | 1,398 | 3.2341 | 0.4575 | 473.22 | 551.21 | 221.53 | 0.00% |
| W6 | 61,271 | 1,554 | 3.2354 | 0.4574 | 411.46 | 552.29 | 203.23 | 5.92% |
| Naive W4 | 62,553 | 1,612 | 3.2473 | 0.4577 | 297.30 | 553.99 | 169.15 | 16.90% |
| Calibrated W4 | 62,795 | 1,348 | 3.2388 | 0.4578 | 297.18 | 552.04 | 169.28 | 17.10% |
| Mixed 4.75 | 61,612 | 1,356 | 3.2303 | 0.4576 | 345.39 | 550.25 | 186.35 | 12.57% |
| 35% smaller mix | 62,386 | 1,698 | 3.2483 | 0.4577 | 308.52 | 555.02 | 172.09 | 15.71% |
| W8 + Q8 KV | 61,745 | 1,394 | 3.2336 | 0.4576 | 473.08 | 284.17 | 182.02 | 26.08% |
| Calibrated W4 + Q8 | 62,811 | 1,320 | 3.2385 | 0.4578 | 297.15 | 284.63 | 129.54 | 43.21% |
| Mixed 4.75 + Q8 | 61,631 | 1,386 | 3.2314 | 0.4576 | 345.52 | 283.84 | 146.81 | 38.57% |
| 35% smaller mix + Q8 | 62,405 | 1,694 | 3.2484 | 0.4577 | 308.54 | 286.19 | 132.42 | 41.95% |
| W8 + CTC gate | 61,702 | 1,398 | 3.1902 | 0.4576 | 448.21 | 549.27 | 221.60 | 2.63% |
| Mixed 4.75 + Q8 + gate | 61,549 | 1,386 | 3.1875 | 0.4576 | 326.78 | 282.84 | 146.85 | 40.49% |

Using a second model that shares source rows within each batched pass and shares self-cache reads within prompts, W4 saves 31.53% of combined logical bytes, the 4.75-bit mix saves 23.03%, and calibrated W4 + Q8 saves 38.79%. These models isolate the cost of repeatedly accessing context. For W4 + Q8 the implied ratio of W8 bytes to compressed bytes is 1.76× with per-query reads or 1.63× with context reuse on Small. The analogous estimates for Medium are 1.75× and 1.63×. These ratios assume a purely bandwidth-limited device. Actual DRAM traffic and elapsed speedup require device counters and timing.

### Average reads at the recorded speech rate

The following calculation divides the total bytes read by 12,911.24 seconds of neural input. Medium reuses the same Small search lengths for each arm. This isolates precision and geometry from changes in a larger model’s text. Step times are medians on the Mac for Small. The JSON separates MACs, FLOPs, weight and KV bytes for every phase and includes both reuse assumptions.

| Mode | Step ms | Small GB/s | Medium GB/s | Medium GMAC / arrival | Medium GMAC / step | Medium MB / step | Medium bytes saved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| W8 | 1.701 | 3.228 | 9.131 | 10.3599 | 1.3250 | 625.18 | 0.00% |
| W6 | 1.646 | 3.037 | 8.557 | 10.3649 | 1.3246 | 572.35 | 6.29% |
| Naive W4 | 1.594 | 2.683 | 7.482 | 10.3970 | 1.3255 | 472.74 | 18.05% |
| Calibrated W4 | 1.593 | 2.676 | 7.465 | 10.3714 | 1.3257 | 473.08 | 18.24% |
| Mixed 4.75 | 1.636 | 2.822 | 7.905 | 10.3483 | 1.3251 | 522.49 | 13.42% |
| 35% smaller mix | 1.601 | 2.721 | 7.652 | 10.4013 | 1.3255 | 492.54 | 16.19% |
| W8 + Q8 KV | 1.700 | 2.386 | 6.885 | 10.3585 | 1.3251 | 519.83 | 24.59% |
| Calibrated W4 + Q8 | 1.596 | 1.833 | 5.218 | 10.3703 | 1.3256 | 367.11 | 42.86% |
| Mixed 4.75 + Q8 | 1.651 | 1.983 | 5.668 | 10.3517 | 1.3251 | 417.07 | 37.92% |
| 35% smaller mix + Q8 | 1.600 | 1.874 | 5.393 | 10.4013 | 1.3255 | 386.76 | 40.93% |
| W8 + CTC gate | 1.675 | 3.143 | 8.885 | 10.2210 | 1.3251 | 625.37 | 2.69% |
| Mixed 4.75 + Q8 + gate | 1.640 | 1.921 | 5.488 | 10.2127 | 1.3252 | 417.17 | 39.90% |

## Small and Medium at the same context length

For direct comparison, the encoder processes 16 new bins ending at 1,024 neural bins. Four sink positions bring the source length to 1,028. The next decoder step has three live beams with 16 self-attention positions each. The footprint columns use full capacity, 2,560 source positions and 128 decoder positions per beam. These are useful payloads, excluding page tables, scratch and host buffers. The Small validation replay peaked at a reserved capacity of 2,304 source positions and 64 self positions per beam. All four read columns show MB.

Medium uses 24 encoder and 24 decoder layers of width 1,024. Its uniform W4 and W8 file sizes were checked by exporting a full-size synthetic model. Mixed storage projects Small training KL per parameter to the corresponding relative depth. Medium has no measured accuracy in this experiment.

| Model | Mode | W MB | KV MB | W + KV MB | W / chunk | KV / chunk | W / step | KV / step |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Small | W8 | 252.77 | 202.90 | 455.67 | 112.96 | 601.92 | 139.96 | 115.46 |
| Small | W6 | 220.35 | 202.90 | 423.25 | 98.52 | 601.92 | 121.98 | 115.46 |
| Small | Calibrated W4 | 157.61 | 202.90 | 360.51 | 70.52 | 601.92 | 87.25 | 115.46 |
| Small | Mixed 4.75 | 181.14 | 202.90 | 384.04 | 76.56 | 601.92 | 104.73 | 115.46 |
| Small | 35% smaller mix | 164.30 | 202.90 | 367.20 | 74.26 | 601.92 | 90.20 | 115.46 |
| Small | W8 + Q8 KV | 252.77 | 104.62 | 357.39 | 112.96 | 310.36 | 139.96 | 59.53 |
| Small | Calibrated W4 + Q8 | 157.61 | 104.62 | 262.23 | 70.52 | 310.36 | 87.25 | 59.53 |
| Small | Mixed 4.75 + Q8 | 181.14 | 104.62 | 285.76 | 76.56 | 310.36 | 104.73 | 59.53 |
| Small | 35% smaller mix + Q8 | 164.30 | 104.62 | 268.92 | 74.26 | 310.36 | 90.20 | 59.53 |
| Medium | W8 | 784.38 | 541.07 | 1,325.45 | 376.88 | 1,605.11 | 407.67 | 307.89 |
| Medium | W6 | 684.46 | 541.07 | 1,225.52 | 328.92 | 1,605.11 | 355.70 | 307.89 |
| Medium | Calibrated W4 | 489.41 | 541.07 | 1,030.47 | 235.23 | 1,605.11 | 254.35 | 307.89 |
| Medium | Mixed 4.75 | 562.54 | 541.07 | 1,103.61 | 257.87 | 1,605.11 | 304.85 | 307.89 |
| Medium | 35% smaller mix | 509.84 | 541.07 | 1,050.90 | 235.83 | 1,605.11 | 274.18 | 307.89 |
| Medium | W8 + Q8 KV | 784.38 | 278.99 | 1,063.37 | 376.88 | 827.63 | 407.67 | 158.75 |
| Medium | Calibrated W4 + Q8 | 489.41 | 278.99 | 768.39 | 235.23 | 827.63 | 254.35 | 158.75 |
| Medium | Mixed 4.75 + Q8 | 562.54 | 278.99 | 841.53 | 257.87 | 827.63 | 304.85 | 158.75 |
| Medium | 35% smaller mix + Q8 | 509.84 | 278.99 | 788.82 | 235.83 | 827.63 | 274.18 | 158.75 |

| Model | Encoder MACs | Encoder FLOPs | Beam-3 step MACs | Beam-3 step FLOPs | Beam-1 step MACs |
| --- | --- | --- | --- | --- | --- |
| Small | 2,094,301,184 | 4,188,602,368 | 474,494,976 | 948,989,952 | 158,164,992 |
| Medium | 6,799,884,288 | 13,599,768,576 | 1,370,234,880 | 2,740,469,760 | 456,744,960 |

Weight precision alone leaves the dense math unchanged at fixed dimensions. Each head-frame holds a 64-element key and a 64-element value. Q8 uses 128 signed bytes and two FP16 scales, down from 256 bytes in FP16. The 48.4375% reduction applies to K/V payloads. Grouping beams reuses weights, so a threefold drop in step MACs need not give a threefold bandwidth gain.

The calculation counts one MAC per dot-product term, with two FLOPs per MAC. It includes the seven-tap filter, the centering update, 128-channel day transform, adapter convolutions, encoder and decoder projections, CTC, vocabulary and visible QK and AV products. A partial terminal append still computes 16 rows. Scalar normalization, nonlinear functions, softmax, indexes, dequantization instructions and hardware tile padding are outside this MAC convention. Weight reads include biases, scales, offsets, active norms, day maps, token embeddings and positions. The model counts one read per batched use, including a separate projection per eight forced logits.

The Small W8, W6 and W4 weight files contain 252,772,352, 220,348,416 and 157,614,080 bytes. Their Medium equivalents contain 784,384,000, 684,457,984 and 489,406,464 bytes. W4 saves 95,158,272 bytes on Small and 294,977,536 on Medium. Group metadata puts even pure W4 above the proposed 400–460 MB Medium weight range. At the replay’s speech rate the Medium estimate falls from 9.131 GB/s with W8 to 5.218 GB/s with W4 + Q8. The projected 4.75-bit mix saves 221,839,360 Medium weight bytes.

## CTC gating and entropy-adaptive search

On the cued validation replay, a wake latches after at least two of the last 32 arrived frames reach 0.35 nonblank probability. The final arrival always decodes. An idle arrival skips the prompt, beam steps and any tail scoring. The CTC head still runs on every encoder append. The wake rule is deterministic. The before-and-after replay measures whether it preserved the decoder output.

The native gate skipped 7,192 of 40,688 arrivals (17.68%). Of those, 7,111 would have finished at the prompt. The other 81 would have used one expansion each. On retained arrivals two expansions were added, giving 79 fewer incremental steps overall. The gate avoided 1,784,323,878,912 MACs, or 3.55% of decoder MACs and 1.36% of end-to-end MACs. It made the same 260 edits in aggregate and matched 713/713 output ID sequences. The CPU reference matched 712/713 W8 Metal sequences. Its beam-3 result was 259 edits. With the frozen 4.75-bit weights and INT8 caches, gating skipped 7,196 arrivals and matched 713/713 ungated token sequences.

The adaptive policy uses the winning live lexical token’s probability from the full softmax as a confidence proxy. At or above the cutoff, the next incremental step retains one child. At lower confidence it can branch back to three. Each candidate keeps its own committed text and revision state from the first chunk. The sweep tested 14 cutoffs from 0.35 to 0.99 and an unchanged beam-3 fallback. Within the fitting parity, it minimized transformer rows subject to no increase in pooled word edits. Only the opposite parity contributed to each reported held-out score.

| Fit | Scored | Cutoff | Trials | Words | Beam-3 edits | Adaptive edits | Width 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Even | Odd | 0.35 | 356 | 2377 | 142 | 144 | 91.97% |
| Odd | Even | 0.55 | 357 | 2298 | 117 | 118 | 82.60% |

Pooling the two held-out halves gives 262 edits (5.60%, Δ +3), with 702 unchanged token sequences. Of 61,237 incremental steps, 53,524 used one beam (87.40%). This denominator excludes prompts, which start at one hypothesis in either policy. Adaptive search saved 58.58% of incremental MACs, 33.30% of decoder MACs, and 12.72% of total MACs including all encoder work. The combined logical read reduction was 7.34%. These are CPU counterfactuals on the exact W8 pack. There is no measured adaptive Metal latency.

| CPU policy | Edits | Steps | Decoder rows | GMAC / step | GMAC / arrival | W + KV MB / arrival | MACs saved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Beam 3 | 259 | 61,778 | 365,885 | 0.4575 | 3.2341 | 1,024.41 | 0.00% |
| CTC gate | 259 | 61,699 | 351,262 | 0.4576 | 3.1902 | 997.47 | 1.36% |
| Adaptive | 262 | 61,237 | 255,883 | 0.1912 | 2.8226 | 949.18 | 12.72% |
| Static vocab | 259 | 61,715 | 365,757 | 0.4537 | 3.2261 | 1,020.78 | 0.25% |

No fixed threshold in the sweep used width one on at least 60% of steps and preserved the CPU edit count. At 0.90, width one covered 60.84% of steps at +1 edit. At 0.95, all token sequences matched and the share fell to 16.05%. The CPU beam-3 reference differed from native W8 by one edit and three incremental steps, so policy deltas are computed within the CPU replay. The held-out adaptive result improved one recording and worsened four.

<details>
<summary>All fixed probability thresholds on the same CPU trajectories</summary>

These pooled settings describe the sweep. Only the two opposite-parity evaluations above assess the selection rule.

| Threshold | Edits | Δ | Width 1 | Decoder rows | Step MACs saved | Total MACs saved |
| --- | --- | --- | --- | --- | --- | --- |
| 0.35 | 260 | +1 | 92.08% | 249,969 | 61.76% | 13.41% |
| 0.40 | 261 | +2 | 90.20% | 252,255 | 60.47% | 13.14% |
| 0.45 | 261 | +2 | 88.22% | 254,586 | 59.13% | 12.87% |
| 0.50 | 261 | +2 | 85.79% | 258,623 | 57.48% | 12.41% |
| 0.55 | 260 | +1 | 83.64% | 260,567 | 56.06% | 12.18% |
| 0.60 | 260 | +1 | 81.28% | 263,654 | 54.52% | 11.82% |
| 0.65 | 260 | +1 | 78.82% | 266,522 | 52.90% | 11.49% |
| 0.70 | 260 | +1 | 76.29% | 269,512 | 51.24% | 11.14% |
| 0.75 | 260 | +1 | 73.98% | 272,375 | 49.71% | 10.81% |
| 0.80 | 260 | +1 | 71.29% | 275,707 | 47.93% | 10.43% |
| 0.85 | 260 | +1 | 67.43% | 280,477 | 45.38% | 9.88% |
| 0.90 | 260 | +1 | 60.84% | 288,528 | 40.96% | 8.94% |
| 0.95 | 259 | 0 | 16.05% | 344,583 | 11.17% | 2.48% |
| 0.99 | 259 | 0 | 0.49% | 365,110 | 0.44% | 0.09% |

</details>

### Can a confidence decision be checked before displaying it?

This exploratory analysis was added after the original sweep. It reuses the same 0.35 and 0.55 cutoffs on their original held-out halves. At a narrowing decision, let S be the cumulative log probability of the best omitted live child and N the remaining token budget at the start of the search. Every continuation has nonpositive log probability and length at most N. Its final score is therefore at most `S / N^0.2`. A winner above every such bound also cannot have been displaced by an omitted prefix. A tie or failed check triggers a complete beam-3 restart, including the prompt.

Of 40,688 arrivals, 31,519 tried at least one narrow step. The bound certified 26,937 of them. The other 4,582 required a restart, changing 332 tentative hypotheses or probability sequences. All 40,688 returned token and probability sequences, committed prefixes and displayed sequences matched their CPU beam-3 counterparts. The result was 259 edits across 713 trials.

Counting every attempted narrow step and all 22,625 replayed beam-3 steps gives 53,525/83,863 width-one steps (63.82%). Of those, 16,685 belong to rejected attempts. There were 36,840 successful narrow steps, or 59.63% of baseline beam-3 steps. Against the full-width baseline, incremental MACs fell by 21.17%, decoder MACs fell by 7.18% and total MACs fell by 2.74%. Combined logical reads rose by 8.94%.

If the runtime retained the prompt cache and its top three continuations, it could avoid 4,582 duplicate prefills. This separate projection charges every speculative and replayed incremental step. Total MACs would change by -4.55% and combined reads by +5.89%. The proof assumes identical scores for identical token prefixes. The CPU study shares these scores in a tree, charges full restart costs and omits scalar control overhead. A separate width-dependent native implementation could round differently. Device latency and worst-case restart time remain unmeasured.

### Archived conversational controls

These event logs use a separate 14-epoch stationary Conv-FT checkpoint, `FINAL_EMA` with digest `c412401b5385`. The training-calibrated thresholds were 0.0012844205 on single-turn and silence sessions, and 0.0027503967 on multi-turn sessions. The archived runs used a four-second tail and eight quiet quanta. Wake arrivals decode immediately. Overlap replay at a rollover adds a decoder invocation without adding another arrival.

| Session type | Clips | Arrivals | Skipped | Skip rate | Overlap calls | Decoder calls |
| --- | --- | --- | --- | --- | --- | --- |
| Pure silence | 41 | 7,667 | 5,393 | 70.34% | 0 | 2,274 |
| Uncued single | 713 | 48,924 | 13,297 | 27.18% | 9 | 35,636 |
| Five-turn chains | 12 | 3,597 | 662 | 18.40% | 3 | 2,938 |
| Mid-sentence pause | 240 | 19,919 | 4,873 | 24.46% | 4 | 15,050 |

Within the inserted gaps alone, skipped chunks were 0.5 s (0/18), 2 s (0/76), 5 s (21/186), 15 s (286/562), 60 s (1,319/2,250). On pure silence, subtracting 529 wake arrivals from 5,922 idle observations gives the same count as reconstructing each session from state transitions. These archives lack per-token distributions for changing the beam or reconstructing a hypothetical decoder path on skipped chunks.

## Cache and vocabulary parity

Q8 stores a separate binary16 scale for each head, frame and K or V vector. The scale is the largest absolute component divided by 127. Codes round to nearest even and saturate at ±127. The all-cache CPU simulation made 259 edits and matched 713/713 native Q8 outputs. The CPU path took 61,787 steps and the native path took 61,745. Equal final output therefore did not imply identical search. The native decoder-only Q8 arm covers decoder self and cross attention.

On the cross-only-capable Metal build, the W8 control made 260 edits. Changing only the cross K/V cache to INT8 made 259 edits (-1). It preserved 711/713 token sequences and matched the cross-only CPU simulation on 711/713. The two independent work counters reconciled on all 39,975 nonfinal chunks of both runs, including prompts, incremental and forced passes. The Swift counter shares visible cache rows and omits the centering update and position tables. Its MAC and byte totals agree after those adjustments.

Cross-only CPU simulation made 258 edits (-1 against CPU W8) and matched 710/713 CPU W8 sequences and 711/713 W8 Metal sequences. Dequantizing cross K/V changed 11,836,028,447 of 12,266,975,232 FP16 components (96.49%) and 191,671,488 of 191,671,488 head-frame vectors, with RMSE 0.00633057 and maximum absolute difference 0.0419922. Cache values therefore fail bit parity even if a transcript is unchanged.

The static vocabulary arm retained 50,174 of 51,864 output rows. It kept WAIT, EOS and beginning-only exclusions. Removing the other rows before normalization changed at least one retained log probability on 242,270 of 242,270 distinct search nodes evaluated across the shared policy tree, with maximum change 0.0737247. It made 259 edits with 713/713 final token sequences unchanged from CPU beam 3. Removing probability mass changes the normalizer. Keeping the full denominator still requires computing those scores. The projected MAC saving assumes a sliced output projection, with the tied input table retained. The altered probabilities cut 63 incremental steps, and total MACs fell only 0.25%.

## Train-only calibration and layer removal

All channel statistics, Hessians, sensitivity measurements, pruning ranks and bit allocations came solely from the T15 training group. Only the decoding-policy sweep used opposite validation halves. The seed-42 sample drew four trials from each of 45 training days, 180 in total. Two independent captures agreed exactly on the 145 packed inputs. They included 4,320 neural observations and 1,921 decoder positions per applicable matrix. Twelve separate training recordings supplied 114 prediction positions for the end-to-end KL interventions. Another 24 training recordings supplied 213 positions for a recipe check. The frozen calibration digest is `b7c1c102b2763792eb857fe3850d828dc103f5f1e3491be3f3cbbc4d30a638e3`. Validation was opened only after freezing. Every evaluated neural sample matched the validation cache byte for byte, and all references and recording days matched. The locked test split was never opened or hashed.

The fit compared identity, mean-absolute-activation AWQ and the SmoothQuant ratio `max(abs(X))^α / max(abs(W))^(1−α)`. Scales were normalized to unit geometric mean and limited to 0.01–100. The grid minimized W4 output MSE on 256 training observations per shared input. AWQ won 94 fold sites and SmoothQuant won two. The affine LayerNorm parameters or V rows and bias are divided by each positive scale. All consuming columns are multiplied by the same scale. Self-attention Q, K and V share a transform. Value scaling commutes with attention aggregation. No scaling crosses a GELU or residual, or changes the tied vocabulary lookup. These adjustments require no new inference operators.

For W4 and W6, 11 clipping ratios from 1.00 down to 0.80 in steps of 0.02 compete separately for each output row and 32-input group. The loss uses its empirical input Gram matrix and the decoded FP16 coefficients. Out of 7,841,088 groups, the grid clipped 5,738,784 for W4 and 2,767,145 for W6. The primary recipe then uses damped Hessian error feedback, refits group offsets and checks integer-code adjustments against row error. The clipping-only and basic feedback controls isolate these stages.

On the separate training check, mean full-vocabulary KL fell from 0.0071184 for naive W4 to 0.0036120 after scaling and clipping, 0.0016039 with basic feedback, and 0.0013353 after refinement. The bit allocator minimizes the sum of per-matrix end-to-end KL values by dynamic programming. Each intervention score averaged the prediction KL from three four-recording batches with equal batch weights. The largest W4 perturbations came from the tied vocabulary and the fused cross-KV matrix. The 4.75-bit profile selected W6 for 41 matrices and W4 for 104. Allowing W8 yielded a byte-identical pack. The nominal 4.75-bit budget was fixed before validation.

The two-prefix fold check on the trained model had maximum absolute error 2.52e-13 in FP64. Continuous scaling accumulated 0.000139 maximum FP32 error. The optional power-of-two grid gave identical FP32 encoder states, decoder states and logits on those prefixes. The continuous FP32 result exceeded 1e-5, so use the power-of-two option for that tolerance. Folding all 192 sites in the synthetic single-GELU Medium model with power-of-two scales also preserved its tested FP32 outputs. Eight sampled FP64 gradients on two calibrated W4 training prefixes had zero future dependence and nonzero current-bin response.

Per-module output MSE and KL cover all 216 individual projections. The channel KL compares the softmax over a projection’s output channels and is a vocabulary divergence only for `proj_out`. Allocation uses a separate end-to-end measurement. Each of 145 physical weight matrices was changed independently in a teacher-forced pass, including both uses of the tied vocabulary. The table shows the largest W4 divergence in each family. W8 uses one affine grid per row. Its coarser grouping can lose to W6 on an individual matrix.

| Family | Matrix | W4 KL × 10⁶ | W6 KL × 10⁶ | W8 KL × 10⁶ | 4.75 bits | 35% smaller |
| --- | --- | --- | --- | --- | --- | --- |
| Vocabulary | vocab | 910.047 | 34.566 | 585.467 | W6 | W4 |
| Cross K/V | cross_kv | 100.999 | 5.676 | 3.806 | W6 | W6 |
| Encoder | enc.11.fc1 | 10.503 | 0.786 | 0.644 | W6 | W4 |
| Decoder | dec.11.fc1 | 50.163 | 2.774 | 44.858 | W6 | W6 |
| Adapter | down.0.0 | 4.742 | 0.369 | 0.302 | W6 | W4 |

### Decoder-depth preview

Ranking individual Small layers by training KL put zero-based layer 6 first for removal. Dropping that layer changed 3 of 213 top predictions on separate training examples. Dropping the three least sensitive layers changed 42. The following Medium estimates hold the Small W8 CPU search path fixed while changing decoder depth. They include the change to the encoder’s cross-KV projection. No pruned model was evaluated on validation.

| Layers | W8 MB | W4 MB | W4 + KV MB | GMAC / step | GMAC / arrival |
| --- | --- | --- | --- | --- | --- |
| 24 | 784.38 | 489.41 | 1,030.47 | 1.3250 | 10.3598 |
| 23 | 767.52 | 478.89 | 1,007.89 | 1.2765 | 10.1803 |
| 20 | 716.91 | 447.32 | 940.15 | 1.1308 | 9.6420 |
| 18 | 683.18 | 426.26 | 894.98 | 1.0336 | 9.2831 |
| 12 | 581.96 | 363.12 | 759.48 | 0.7422 | 8.2065 |
| 6 | 480.74 | 299.97 | 623.98 | 0.4508 | 7.1298 |

## Reproduction

Run the [calibration CLI](../../scripts/calibrate_sirloin_quant.py) from the repository root. The reference environment used PyTorch 2.7.1 and Transformers 4.48.2. Set `CK` to the checkpoint directory above, `CACHE` to `data/processed/t15_b2t25_cache.h5` and `CORPUS` to `results/paper1/coreml_v2g_small_convft_w8/corpora/713val/iphone_benchmark_bundle.json`. Set `RUN` to a new private scratch directory. CPU calibration and the decoder-depth preview read only training trials.

```sh
tool=scripts/calibrate_sirloin_quant.py
python "$tool" fit --val-only --checkpoint-dir "$CK" --data "$CACHE" \
    --out "$RUN/fit" --controls --save-percent 35 --medium-preview
python "$tool" prune --val-only --checkpoint-dir "$CK" --data "$CACHE" \
    --out "$RUN/prune.json"
```

To reproduce the three supplementary W4 recipes, repeat `fit` in separate directories with `--clip-only`, `--rounding basic` or `--dyadic` before validation. Use each run’s `pure_w4_awq` pack. The resulting training calibration files can be supplied to `summarize` as `--ablation clip_w4 CALIBRATION`, `--ablation feedback_w4 CALIBRATION` and `--ablation dyadic_w4 CALIBRATION`. Keep each file frozen throughout the paired replay.

The following commands extract a complete `--quant-profile` from the checked-in aggregate and calculate bytes without fitting or using neural data. A generic exporter reads the bit allocation. Reproducing the measured weights also requires the folded parameters and fitted affine grids in `fit/packs`. The CLI writes both. The projected Medium allocation is for sizing only.

```sh
python "$tool" profile --val-only --source results/paper1/quant_calib_benchmarks.json \
    --name budget_4.75bit --out "$RUN/mixed.json"
python "$tool" sizes --val-only --size small --quant-profile "$RUN/mixed.json" \
    --source-bins 1024 --token-count 16 --beam 3 --kv-cache q8_0
python "$tool" sizes --val-only --size medium --source-bins 1024 --token-count 16
```

After freezing, verify all recordings with the trained W8 control. Set `KIT` to a built v2 Metal kit with `Verification/build/Sirloin.metallib` and compatible Swift sources under `Verification/build/MetalApp` or `App`. The counter builder creates an instrumented copy of the host benchmark outside the source tree. Each `replay` invocation submits one GPU job through `gq`. Wait for completion before aggregation.

```sh
packs="$RUN/fit/packs"
python "$tool" verify --val-only --data "$CACHE" --calibration "$RUN/fit/calibration.json" \
    --corpus "$CORPUS" --pack "$packs/w8" --out "$RUN/verified.json"
python "$tool" build-trace --val-only --kit "$KIT" --out "$RUN/tracer"
for arm in fp16 w8 w6 w4 pure_w4_awq budget_4.75bit save_35pct
do
    python "$tool" replay --val-only --replay "$RUN/tracer/Replay" --corpus "$CORPUS" \
        --pack "$packs/$arm" --trace "$RUN/traces/$arm.json" --out "$RUN/reports/$arm.json"
done
```

Use the same command for the other budget names. For `q8_0` and `q8_decoder` use the W8 pack and `--kv-cache` with the matching name. For `gate` use W8 with `--ctc-gated`. The newer v2 kit supports `--kv-cache q8_cross`. Use that kit with W8 twice, once without the flag as `w8_cross_control` and once with it as `q8_cross`. For `w4_q8`, `mixed_q8` and `mixed_q8_gated` use the calibrated W4 or 4.75-bit pack with `--kv-cache q8_0`, adding `--ctc-gated` to the last one. For `save_35pct_q8` use the `save_35pct` pack with `--kv-cache q8_0`. Use the arm name for both JSON files.

CPU replay reads the exact packed coefficients and sink states. Independent reconstruction changed 387 binary16 sink values by at most 0.000977, so the aggregate requires the matching packed weight digest. Run the CPU jobs separately on the Mac CPU queue, with the same Python environment as calibration.

```sh
for arm in adaptive cross all
do
    if [ "$arm" = adaptive ]
    then
        set -- --adaptive
    else
        set -- --kv "$arm"
    fi
    gq submit --on mac --cpu --project bit --cwd "$PWD" --name "sirloin-$arm" \
        --est 90m --env OMP_NUM_THREADS=3 --env VECLIB_MAXIMUM_THREADS=1 \
        -- "$(command -v python)" "$tool" analyze --val-only --checkpoint-dir "$CK" \
        --corpus "$CORPUS" --pack "$packs/w8" --out "$RUN/$arm" "$@"
done
```

After the full adaptive sweep completes, submit the supplementary CPU check. Its cutoffs come from the opposite halves of that sweep.

```sh
gq submit --on mac --cpu --project bit --cwd "$PWD" --name sirloin-certified --est 75m \
    --env OMP_NUM_THREADS=3 --env VECLIB_MAXIMUM_THREADS=1 -- "$(command -v python)" \
    "$tool" analyze --val-only --checkpoint-dir "$CK" --pack "$packs/w8" \
    --corpus "$CORPUS" --certificate-from "$RUN/adaptive" --out "$RUN/certified"
```

Once the jobs complete, aggregate their paired reports, traces and CPU counterfactuals. To include the archived conversational checks, add a separate `--conversation SUMMARY TRIALS` pair for each of `conv_single.jsonl` and `conv_multi.jsonl`. The corresponding summaries come from the 14-epoch checkpoint’s `final_ema_conv_single` and `final_ema_conv_multi` results.

```sh
python "$tool" summarize --val-only --corpus "$CORPUS" --calibration "$RUN/fit/calibration.json" \
    --verified "$RUN/verified.json" --reports "$RUN/reports" --traces "$RUN/traces" \
    --tokenizer-meta "$packs/w8/tokenizer_meta.json" --adaptive "$RUN/adaptive" --certified-run "$RUN/certified" \
    --cache-run "$RUN/cross" --cache-run "$RUN/all" --pruning "$RUN/prune.json" \
    --medium-costs "$RUN/fit/costs_only.json" --out "$RUN/summary.json"
python -m pytest -q tests/test_sirloin_quant_calib.py
```

The 76 focused CPU tests passed with Transformers 4.48.2 and 5.20.1. With both adjacent Metal suites included, 151 tests passed in the reference environment. A separate run with the v2 exporter loaded accepted all eight frozen profiles and passed the 76 focused tests. The checked-in aggregate also records the pre-evaluation freeze digests, the independent uninstrumented replays, and the training-only numerical checks. No neural arrays, transcripts, per-trial token sequences or trained weights are included.
