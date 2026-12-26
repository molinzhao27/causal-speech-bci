# Live Qwen3.5 on T15 validation speech

**Low flicker for iPhone Studio and Galaxy Tab S12.** Try 2B W4E8 with λ 0.30, hysteresis 2.00 and a 1.5-nat margin. Wait for the first nonempty acoustic winner each turn, then keep Qwen eligible. Leave word gating off. This gave 4.98% WER and 0.0385 NE. Erasures fell from 1,894 to 180, below speech-only’s 411.

**Lower power.** Keep that guard and use λ 0.60, hysteresis 1.25 and a 1.0-nat margin with either 2B pack. W4E8 used 85.7% fewer GPU runs than its reference. W8 matched the low-flicker setting’s WER with 1,132 fewer runs but 48 more erasures. For tighter memory limits, 0.8B W8 uses 765 MiB of weights.

## Selected operating points and controls

Accuracy and counts cover 713 trials, 4,675 words and 40,688 arrivals across 41 recording days. Latencies are warm end-to-end milliseconds per arrival on an M4 Mac mini, measured on the same 41 clips and 2,274 arrivals per setting.

| Policy | λ / hysteresis / margin | Edits · WER | NE ↓ | Commit | Requests / GPU | GPU saved | Est. GPU time | p50/p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Speech only | — | 261 · 5.58% | 0.0879 | 4.44 | 0 / 0 | — | 1.00× | 8.3/21.6 |
| 0.8B W8 reference | 0.60 / 0.15 / all | 234 · 5.01% | 0.4120 | 5.31 | 31,347 / 17,120 | 0.0% | 1.87× | 18.4/36.7 |
| 2B W4E8 reference | 0.60 / 0.15 / all | 227 · 4.86% | 0.4051 | 5.37 | 31,251 / 17,188 | 0.0% | 2.28× | 20.7/54.8 |
| 2B W8 reference | 0.60 / 0.15 / all | 230 · 4.92% | 0.4056 | 5.37 | 31,264 / 17,180 | 0.0% | 2.53× | 16.7/46.4 |
| 2B W4E8 margin only | 0.30 / 2.00 / 1.5 | 234 · 5.01% | 0.0873 | 5.29 | 5,727 / 3,895 | 77.3% | 1.53× | 13.3/39.4 |
| 0.8B W8 guarded | 0.45 / 0.40 / 1.5 | 236 · 5.05% | 0.0582 | 5.33 | 5,029 / 3,509 | 79.5% | 1.42× | 12.5/32.5 |
| 0.8B W8 guarded, low power | 0.60 / 0.75 / 1.0 | 241 · 5.16% | 0.0599 | 5.30 | 3,564 / 2,448 | 85.7% | 1.38× | 12.4/31.9 |
| **2B W4E8 guarded** | 0.30 / 2.00 / 1.5 | 233 · 4.98% | 0.0385 | 5.29 | 5,355 / 3,569 | 79.2% | 1.51× | 13.7/38.8 |
| 2B W4E8 guarded, low power | 0.60 / 1.25 / 1.0 | 235 · 5.03% | 0.0537 | 5.27 | 3,613 / 2,456 | 85.7% | 1.45× | 13.6/36.4 |
| 2B W8 guarded, low calls | 0.60 / 1.25 / 1.0 | 233 · 4.98% | 0.0488 | 5.29 | 3,570 / 2,437 | 85.8% | 1.48× | 12.7/35.4 |
| 2B W8 guarded, accuracy | 0.60 / 2.00 / 2.5 | 223 · 4.77% | 0.0402 | 5.30 | 7,767 / 5,420 | 68.5% | 1.69× | 13.0/43.4 |
| 2B W8 guarded, no margin | 0.45 / 1.25 / all | 216 · 4.62% | 0.0468 | 5.33 | 29,523 / 15,662 | 8.8% | 2.41× | 15.3/46.8 |

NE is erased visible words per reference word, including final changes. Commit is mean words committed before the final arrival. GPU runs exclude cached requests. Savings use each pack’s unguarded reference. Estimated GPU time is a battery proxy relative to speech-only.

## What changed

- **Waiting reduced flicker.** Empty paths drop out of rescoring. On all 713 unguarded 0.8B reference trials a lower-ranked word appeared before the acoustic winner contained text. By then 1,576 of 1,926 erasures had occurred. Raising hysteresis alone to 2.00 left NE at 0.3758. Waiting alone lowered it to 0.0747. Median first display / first stable word was 0.32 / 3.20 s for the reference and 3.52 / 3.52 s for guarded W4E8, measured from clip start including lead-in. Guarded W4E8 and speech-only shared a 5.76 s median first commit.
- **Use the acoustic gap.** Pool equivalent terminals and require two distinct nonempty texts within the margin. Otherwise keep acoustic decoding. At λ 0.60 and hysteresis 2.00, unguarded 2B W8 gave 5.09% WER with a 1-nat margin. The word gate alone and combined with that margin both gave 5.52%.
- **W4E8 saved 572.25 MiB** (29.9%, 1,911.7 to 1,339.4 MiB). Replaying the same 979 fresh calls in both pack orders gave 20.8/24.1 ms p50/p95 for W4E8 versus 24.7/35.6 for W8. At the low-flicker settings the packs tied on 710/713 trials, with 233 versus 234 edits. The paired WER difference was -0.02 percentage points (95% interval -0.10 to +0.05), resampling recording days. At the W8 accuracy settings W4E8 made 231 errors versus 223 for W8.
- **Candidate collection still costs time.** Collecting three terminals with the LM off used 1.31× speech-only GPU time. Low-flicker W4E8 saved 79.2% of Qwen runs and an estimated 33.9% of total GPU time. Its measured ratio varied from 1.44× to 1.74×. In the paired pass, delaying collection until the first nonempty winner and repeating only that decoder search reduced 1.44× to 1.36×. Edits, erasures, commits and calls matched on all 41 clips.

**Device limits.** These are proposed settings. The Mac had intermittent build and Vulkan traffic. Simulating Android’s pre-pooling margin in Swift matched the W4E8 default’s 14 edits and 12 erasures on 41 clips, with 204 versus 202 GPU runs. Phone and tablet latency and energy remain unmeasured.

**Validation only.** Retrospective Beam-3 replay used prepared inputs, known boundaries, a 24-bin flush and no turn-end LM. With a 15% cap on reference GPU calls, each pack selected its low-power or low-call setting in all 41 leave-one-day-out folds. Settings are exploratory. The [full results](mobile_qwen_pareto.json) include both 750-setting grids, the 123/590 screen, recording-day comparisons and 11 full incremental replays. Other settings share text scores with near-threshold decisions rechecked incrementally.
