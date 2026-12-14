# Speech BCI Studio validation replay

For the live demo use **Greedy · Fixed 0.35 · Long pause hold**. The four presets are selected examples. Both searches released all five turns with 0 edits in 25 words and no listening or quiet wakes. The isolated April 7 task is much harder. Across all seven attempted words on their own, both searches made five displayed edits, left five drafts and gave no text on two trials.

For the long-sentence example, search for **val-231**, choose **Solo**, then play. Both widths kept the entire 1,947-bin trial together. The last word was “depletion”. Both substituted “also” for “ozone”, giving one error in 12 words. On **val-7** and **val-81** the draft was correct. On **val-485** it had one error. All three ended without a release. **Replay + 10 s recorded rest** produced one release per trial in Greedy, with the same error counts and all 391 complete original arrivals unchanged.

## What was measured

The December 14, 2026 review used the embedded Small W8/Q8 Metal 3 V2 model (`de1ec049`) and the local all-days T15 validation pack. Its 771 clips include 713 sentences from 41 sessions, 7 April 7 attempted words, 9 passive listening clips and 42 pauses. The 36 sentences over 1,488 bins are a subset of the 713. The longest has 2,169 bins. The recording archive is 686,712,832 bytes with SHA-256 `979c89fac1cfabf7c4bde10021520d41184239d0ffe6a2241646a2c25cc35785`.

Only prepared neural frames and recording day enter the live decoder. The 0 ms lookahead starts at those inputs. The editor uses alignments to make cuts. The observer uses them to score completed arrivals. Each take starts with empty state, uses no external language model and ends at the last real frame. End of file never triggers an extra decode, release or flush.

- **Displayed WER** includes the visible draft. **Released WER** counts unreleased reference words as deletions. Each rate is total edits divided by total reference words. Errors in isolated attempts are separate from sentence WER.
- **Early** counts takes with a release before the aligned final word ends, including the gap inside a split sentence. The multi-sentence check uses each sentence's interval. A pending draft at the end is reported separately.
- **Wake** means the idle gate opened. New words displayed during a pause are also counted. A retrospective alignment separates correct words that arrived after their reference end, early matches, surviving errors and retractions. Listening additions are separated by where the turn woke.
- **p50 / p95** pool individual arrivals in milliseconds after warmup on a Mac M5 Pro, macOS 27.3, Xcode 27.2. Timing includes encoder, CTC, search, display selection and window recovery inside the decoder. It excludes clip I/O, playback pacing and the SwiftUI renderer. The phone needs its own timing run.

## Search choice

Both widths held all 713 validation sentences together. Greedy displayed 299 errors in 4,675 words (6.40%). Beam-3 made 291 (6.22%). Beam-3 improved 11 sentences, worsened 4 and tied on 698. By recording day the split was 8 better, 3 worse and 30 tied. Both gave 21 error-free long sentences. Beam-3 saved one edit on `val-142`, for 20 versus 21 errors in the long subset's 347 words. Peak proposal length on the 713 sentences was 16 of 48 tokens. Only `val-10` and `val-556` refreshed context. Neither released in the middle of speech.

Across all 771 Studio clips there were 42,286 arrivals per width. Including the seven attempted words, Greedy made 304 errors in 4,682 words (6.49%) and Beam-3 made 296 (6.32%). Their pooled p50 / p95 times were **5.046 / 17.293 ms** and **5.165 / 17.424 ms**. Beam-3 was slower at the median on 647 clips. Its median paired difference over clip medians was +0.116 ms. Both searches fit every 1× deadline. At 1.5× each exceeded three 13.33 ms deadlines on one-frame final arrivals. The maxima over all arrivals were 30.845 and 29.312 ms. These timing and accuracy tradeoffs favor keeping Greedy as the default under the requested no-slowdown criterion. Beam-3 is available between takes.

The next table reports displayed edits and WER over 4,675 words, with a separate column for the 347 long-trial words. Early and pending count validation sentences. Control wakes list quiet first, then listening. Cal. denotes the model’s training threshold of 0.0013289451599121096. All eight configurations kept the 48-token budget and the same 2,544-bin context.

| Setting | 713 sentences | 36 long | Early (long) | Pending | Control wakes | Pack p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy · 0.35 · long | 299 (6.40%) | 21 (6.05%) | 0 (0) | 672 | 0 / 0 | 5.046 / 17.293 |
| Beam-3 · 0.35 · long | 291 (6.22%) | 20 (5.76%) | 0 (0) | 672 | 0 / 0 | 5.165 / 17.424 |
| Greedy · 0.35 · short | 310 (6.63%) | 22 (6.34%) | 39 (6) | 439 | 0 / 0 | 5.045 / 17.489 |
| Beam-3 · 0.35 · short | 298 (6.37%) | 20 (5.76%) | 38 (6) | 440 | 0 / 0 | 5.151 / 17.496 |
| Greedy · Cal. · long | 291 (6.22%) | 21 (6.05%) | 1 (0) | 677 | 6 / 0 | 5.040 / 17.160 |
| Beam-3 · Cal. · long | 284 (6.07%) | 20 (5.76%) | 1 (0) | 677 | 6 / 0 | 5.154 / 17.230 |
| Greedy · Cal. · short | 298 (6.37%) | 21 (6.05%) | 25 (4) | 470 | 6 / 0 | 5.007 / 17.437 |
| Beam-3 · Cal. · short | 288 (6.16%) | 20 (5.76%) | 25 (4) | 468 | 6 / 0 | 5.119 / 17.461 |

<details>

<summary>Pack totals, original controls and recording deadlines</summary>

The pack includes the seven attempted words. Released edits, release count and multiple turns count the 713 sentences. Original wake and addition counts use untrimmed control inputs. The last columns count arrivals over budget at 1× and 1.5×, including partial arrivals.

| Setting | Pack edits | Released edits | Releases | Multiple turns | Raw wakes | Raw additions | Over 1× | Over 1.5× |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy · 0.35 · long | 304 (6.49%) | 4408 | 41 | 0 | 17 | 3 | 0 | 3 |
| Beam-3 · 0.35 · long | 296 (6.32%) | 4407 | 41 | 0 | 17 | 3 | 0 | 3 |
| Greedy · 0.35 · short | 315 (6.73%) | 2917 | 309 | 34 | 19 | 4 | 0 | 20 |
| Beam-3 · 0.35 · short | 303 (6.47%) | 2907 | 307 | 33 | 19 | 4 | 0 | 20 |
| Greedy · Cal. · long | 296 (6.32%) | 4434 | 37 | 1 | 41 | 4 | 0 | 2 |
| Beam-3 · Cal. · long | 289 (6.17%) | 4433 | 37 | 1 | 41 | 4 | 0 | 3 |
| Greedy · Cal. · short | 303 (6.47%) | 3075 | 268 | 25 | 41 | 4 | 0 | 18 |
| Beam-3 · Cal. · short | 293 (6.26%) | 3062 | 270 | 25 | 41 | 4 | 0 | 19 |

</details>

<details>

<summary>All 36 long validation trials at the fixed gate and long hold</summary>

Each row uses the complete recording. Edits include the visible draft. The release column gives the endpoint type and arrival bin shared by both widths. A draft remained visible at EOF. Neither width hit a token or frame limit on any of these trials.

| Trial | Bins | Words | Edits, Greedy / Beam-3 | Release | Greedy p50 / p95 ms | Beam-3 p50 / p95 ms |
|---|---:|---:|---:|---|---:|---:|
| val-7 | 2169 | 14 | 0 / 0 | Draft | 15.095 / 18.057 | 15.601 / 19.092 |
| val-10 | 1880 | 12 | 1 / 1 | Draft | 5.540 / 12.444 | 5.307 / 10.904 |
| val-13 | 1794 | 8 | 1 / 1 | Draft | 5.883 / 17.570 | 5.938 / 18.518 |
| val-45 | 1686 | 11 | 2 / 2 | Draft | 7.421 / 16.600 | 7.803 / 17.812 |
| val-81 | 2042 | 11 | 0 / 0 | Draft | 9.900 / 17.527 | 10.254 / 17.695 |
| val-84 | 1493 | 9 | 0 / 0 | Draft | 5.275 / 6.200 | 5.341 / 6.545 |
| val-96 | 2101 | 7 | 2 / 2 | Quiet tail at 1312 | 8.671 / 17.669 | 10.210 / 17.542 |
| val-98 | 1755 | 10 | 0 / 0 | EOS at 1568 | 5.468 / 8.644 | 5.608 / 9.424 |
| val-104 | 1624 | 7 | 0 / 0 | Quiet tail at 1344 | 5.069 / 17.442 | 5.222 / 17.654 |
| val-125 | 1868 | 10 | 2 / 2 | Quiet tail at 1408 | 11.132 / 17.619 | 11.498 / 17.590 |
| val-142 | 1532 | 8 | 3 / 2 | Quiet tail at 1232 | 9.811 / 17.885 | 10.220 / 19.346 |
| val-143 | 1665 | 6 | 1 / 1 | Draft | 5.700 / 17.219 | 5.597 / 17.973 |
| val-209 | 1984 | 9 | 0 / 0 | Draft | 15.553 / 17.698 | 15.614 / 17.654 |
| val-214 | 1556 | 11 | 2 / 2 | Draft | 14.303 / 20.399 | 14.703 / 21.838 |
| val-223 | 1591 | 8 | 0 / 0 | Quiet tail at 1136 | 9.586 / 17.622 | 10.242 / 17.615 |
| val-231 | 1947 | 12 | 1 / 1 | Quiet tail at 1947 | 6.365 / 14.179 | 6.646 / 15.444 |
| val-243 | 1582 | 12 | 0 / 0 | Draft | 5.091 / 6.331 | 5.315 / 6.695 |
| val-265 | 1503 | 9 | 0 / 0 | Draft | 5.089 / 6.262 | 5.349 / 6.561 |
| val-285 | 1562 | 11 | 1 / 1 | EOS at 1360 | 5.680 / 15.119 | 5.899 / 15.676 |
| val-329 | 1506 | 11 | 0 / 0 | Quiet tail at 1456 | 5.261 / 7.034 | 5.315 / 7.001 |
| val-354 | 1634 | 9 | 0 / 0 | Quiet tail at 1344 | 5.222 / 18.011 | 5.395 / 17.573 |
| val-374 | 1521 | 10 | 0 / 0 | Draft | 5.357 / 17.622 | 5.329 / 17.642 |
| val-412 | 1502 | 9 | 1 / 1 | Draft | 5.283 / 17.570 | 5.186 / 17.547 |
| val-429 | 1573 | 11 | 0 / 0 | Draft | 5.104 / 7.125 | 5.266 / 7.626 |
| val-443 | 1649 | 6 | 0 / 0 | Draft | 7.068 / 18.011 | 7.674 / 17.589 |
| val-459 | 1845 | 10 | 1 / 1 | Draft | 5.580 / 17.607 | 5.813 / 19.326 |
| val-460 | 1595 | 10 | 0 / 0 | Draft | 5.955 / 13.658 | 6.168 / 14.047 |
| val-461 | 1700 | 9 | 0 / 0 | Draft | 7.827 / 18.771 | 7.902 / 17.557 |
| val-485 | 2073 | 7 | 1 / 1 | Draft | 16.739 / 18.863 | 16.626 / 18.031 |
| val-489 | 1605 | 11 | 1 / 1 | Draft | 14.199 / 20.401 | 15.158 / 22.254 |
| val-505 | 1661 | 12 | 0 / 0 | Draft | 5.164 / 7.417 | 5.227 / 7.563 |
| val-525 | 1564 | 9 | 1 / 1 | Quiet tail at 1472 | 9.938 / 16.905 | 10.834 / 16.966 |
| val-556 | 1835 | 14 | 0 / 0 | Draft | 5.178 / 17.103 | 5.278 / 17.202 |
| val-561 | 1565 | 7 | 0 / 0 | Draft | 5.114 / 19.510 | 5.273 / 17.587 |
| val-590 | 1618 | 7 | 0 / 0 | Draft | 16.510 / 18.576 | 16.605 / 17.677 |
| val-634 | 1490 | 10 | 0 / 0 | Draft | 5.398 / 9.277 | 5.180 / 9.907 |

</details>

### What the alternative settings cost

At the fixed 0.35 gate, the short hold released early on 39 Greedy and 38 Beam-3 sentences. Of these, 34 and 33 produced multiple visible turns. Each early event was a quiet release. Both widths released early on trials 10, 209, 429, 459, 461 and 556 from the long subset. Trial 429 released early twice, at bins 672 and 880. The four selected presets still scored perfectly, which is why preset accuracy alone is insufficient.

The calibrated short hold released early on 25 sentences at both widths, including four long sentences. The calibrated long hold improved visible word accuracy but triggered six wakes across five Studio silence controls at both widths. Two occurred in the edited day-16 pause. None produced words. In the seeded conversations, a quiet score of 0.003271 opened the gate on `random-51` in the initial pacing comparison. On both searches the calibrated long hold split `val-292` at bin 640 and left the Mid-Sentence Pause preset with five correct words still pending.

### Separate cued benchmark

The benchmark corpus and Studio pack shared all 713 references, recording days and lengths. All 645,562 neural frames matched the Studio file after converting the benchmark inputs to FP16. The benchmark resets at each known sentence boundary, runs from the start, signals the last update and flushes 24 bins. Those differences affect when and how the decoder can finish its hypothesis.

| Cued replay | Edits / 4,675 | Long edits / 347 | Exact sentences | Mac full-chunk p50 / p95 ms |
|---|---:|---:|---:|---:|
| Greedy | 267 (5.71%) | 19 | 542 | 4.963 / 10.831 |
| Beam-3 | 261 (5.58%) | 17 | 545 | 5.069 / 11.462 |

The timing sample included 39,975 full chunks at each width. The maximum thermal state in this benchmark was nominal. No chunk exceeded 320 ms. Neither width used more than 16 lexical tokens in a final result. Both made the same one-word substitution on `val-231` as in Studio.

## What the end of a recording means

Greedy and Beam-3 each released 41 sentences during the 713 original recordings. Five finished by EOS and 36 by quiet hold. The other 672 still had a visible draft at the last real frame. That includes 25 of the 36 long sentences. Scoring only releases at this cut counts pending words as missed, giving 4,408 Greedy edits (94.29%) and 4,407 Beam-3 edits (94.27%). Displayed WER scores the words the presenter sees.

For a separate replay before the final one-word hold and post-release context changes, the editor added 500 bins of recorded rest from the same day to **every** sentence, including the 41 already released. A new take keeps a continuous 16-bin grid through the edit. The last partial arrival of an unedited sentence can therefore differ from the corresponding arrival in this longer take.

| Fixed gate, long hold | Released edits / 4,675 | One release | EOS / quiet | Extra seconds to release, p50 / p95 / max | Mac ms, p50 / p95 |
|---|---:|---:|---:|---:|---:|
| Greedy | 280 (5.99%) | 713 / 713 | 27 / 686 | 5.68 / 7.46 / 9.06 | 5.153 / 17.562 |
| Beam-3 | 273 (5.84%) | 713 / 713 | 27 / 686 | 5.68 / 7.46 / 7.98 | 5.272 / 17.591 |

Extra time is measured from the original recording end on the 672 previously pending sentences. Greedy needed more than eight seconds once, on trial 194. At both widths, 18 sentences improved, 695 were unchanged and none got worse. Long-sentence edits remained 21 and 20. No early release, new pause wake, token cap or rollover occurred. Of 39 Greedy word additions during rest, 36 matched earlier speech and three were errors. The corresponding Beam-3 counts were 34 correct out of 37. These are additions to an open turn and are counted even when the number of edits on the full sentence stayed the same.

The seven isolated April 7 attempts are a separate task. With recorded rest, six released and one gave no text. Both searches still made five edits. The recording extension improves endpoint coverage and cannot guarantee a correct word.

## Random and joined conversations

The editor chooses from 703 multiword validation recordings without consulting recognition results. It samples different prompts and different partner source trials. It avoids the previous take's prompts and partner source trials when alternatives exist. A thinking pause can split a natural gap with at least two words on each side. The next turn reserves space for the quiet hold using the existing lead-in, listening and recorded rest.

### Final generator

With seed 42, 100 takes used 179 distinct recordings from 40 days, 25 inserted hesitations, 135 partner cues and 1,338 attempted words. With the fixed gate and long hold, both widths delivered **200 of 200 turns** after the aligned final word and before any following sentence. There were no early releases, unfinished drafts, new listening or pause wakes, or additions while listening. Greedy made 55 edits (4.11%), Beam-3 made 54 (4.04%). Both made one retraction and two early word matches during pauses. Greedy also added 10 late matches and Beam-3 added nine.

The median delay from the aligned word end to release was 7.85 s (p95 8.18). The median delay to a partner cue was 3.00 s (range 2.00–3.42). The revised gap to the next attempted sentence grew from 10.75 to 12.92 s. A median take now lasts 52.51 s versus 47.89 s before the final spacing change. These are recorded times. At 1.5×, a 52.51 s sequence plays in about 35 s.

The calibrated long hold saved one edit per width on these conversations but woke six times in five takes, twice on draw 51. The fixed gate with a short hold released early on 18 Greedy and 17 Beam-3 takes.

The table pairs identical timelines across all eight configurations. Wake counts list quiet first, then listening. The four presets have 25 words, the 100 random conversations 1,338, and the 29 joined streams 953. Each early count gives the number of takes with a release inside a sentence. The short-hold sweeps used the final generator. After the spacing edit, both long-hold settings replayed the same 100 changed conversations at both widths. Unchanged recordings retain their original measurements.

| Setting | Preset released edits | Preset wakes | Random displayed | Random released edits | Turns | Random early | Random wakes | Joined displayed | Joined early |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy · 0.35 · long | 0 | 0 / 0 | 55 (4.11%) | 55 | 200 | 0 | 0 / 0 | 28 (2.94%) | 0 |
| Beam-3 · 0.35 · long | 0 | 0 / 0 | 54 (4.04%) | 54 | 200 | 0 | 0 / 0 | 29 (3.04%) | 0 |
| Greedy · 0.35 · short | 0 | 0 / 0 | 58 (4.33%) | 71 | 212 | 18 | 0 / 0 | 30 (3.15%) | 9 |
| Beam-3 · 0.35 · short | 0 | 0 / 0 | 57 (4.26%) | 62 | 213 | 17 | 0 / 0 | 27 (2.83%) | 9 |
| Greedy · Cal. · long | 5 | 0 / 0 | 54 (4.04%) | 54 | 200 | 0 | 6 / 0 | 27 (2.83%) | 0 |
| Beam-3 · Cal. · long | 5 | 0 / 0 | 53 (3.96%) | 53 | 200 | 0 | 6 / 0 | 27 (2.83%) | 0 |
| Greedy · Cal. · short | 0 | 1 / 0 | 54 (4.04%) | 62 | 203 | 7 | 8 / 10 | 27 (2.83%) | 5 |
| Beam-3 · Cal. · short | 0 | 1 / 0 | 53 (3.96%) | 53 | 205 | 7 | 8 / 11 | 25 (2.62%) | 5 |

<details>

<summary>Word additions, context changes and p50 / p95 compute time in ms</summary>

The first four counts describe random conversations. A listening addition names a word from a turn opened on that listening clip. A carryover addition came from an earlier turn. The last four counts describe joined recordings.

| Setting | Pause additions | Listening additions | Carryover | Random pending | Rollovers | Refreshes | Released edits | Joined pending |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy · 0.35 · long | 13 | 0 | 0 | 0 | 0 | 63 | 922 | 29 |
| Beam-3 · 0.35 · long | 12 | 0 | 0 | 0 | 0 | 63 | 922 | 29 |
| Greedy · 0.35 · short | 13 | 0 | 0 | 2 | 0 | 4 | 206 | 27 |
| Beam-3 · 0.35 · short | 12 | 0 | 0 | 1 | 0 | 3 | 204 | 27 |
| Greedy · Cal. · long | 12 | 0 | 0 | 0 | 1 | 58 | 922 | 29 |
| Beam-3 · Cal. · long | 11 | 0 | 0 | 0 | 1 | 58 | 922 | 29 |
| Greedy · Cal. · short | 12 | 0 | 0 | 1 | 0 | 3 | 236 | 29 |
| Beam-3 · Cal. · short | 11 | 0 | 0 | 0 | 0 | 3 | 233 | 29 |

| Setting | Sentences | Long | Presets | Random | Joined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy · 0.35 · long | 5.035 / 17.048 | 5.966 / 17.679 | 5.051 / 17.568 | 5.176 / 17.497 | 5.325 / 13.324 |
| Beam-3 · 0.35 · long | 5.153 / 17.133 | 6.117 / 17.717 | 5.294 / 17.745 | 5.300 / 17.501 | 5.446 / 14.316 |
| Greedy · 0.35 · short | 5.034 / 17.456 | 6.222 / 17.642 | 5.251 / 17.643 | 5.301 / 17.613 | 5.064 / 16.884 |
| Beam-3 · 0.35 · short | 5.138 / 17.469 | 6.399 / 17.604 | 5.588 / 17.663 | 5.447 / 17.602 | 5.187 / 16.902 |
| Greedy · Cal. · long | 5.031 / 16.946 | 5.984 / 17.689 | 5.077 / 17.573 | 5.156 / 17.472 | 5.327 / 13.158 |
| Beam-3 · Cal. · long | 5.145 / 16.979 | 6.061 / 17.797 | 5.196 / 17.591 | 5.281 / 17.463 | 5.447 / 14.045 |
| Greedy · Cal. · short | 4.997 / 17.360 | 6.199 / 17.588 | 5.499 / 17.584 | 5.290 / 17.614 | 5.060 / 13.304 |
| Beam-3 · Cal. · short | 5.108 / 17.406 | 6.306 / 17.798 | 5.432 / 17.638 | 5.426 / 17.607 | 5.173 / 14.388 |

</details>

### Pacing checks

An earlier pacing comparison on 100 identical speech pairs shortened the median wait for a partner cue from 7.21 to 2.76 s. Both searches preserved all 200 releases and zero quiet or listening wakes. Greedy stayed at 58 errors in 1,339 words and Beam-3 improved from 56 to 55. These draws preceded the rule against consecutive repeats.

The broader generator check used seed 20261214. It retained the first draw covering any previously unseen recording, for 524 conversations containing all 703 eligible recordings and 1,048 attempted sentences. Both searches released after the corresponding final word on 1,046 of those sentences, with no new listening or pause wake. Greedy had 438 displayed and 442 released edits. Beam-3 had 422 and 426 in the same 6,868 words. In both cases, `val-358` ran into the following sentence in draw 70 and ended pending in draw 86. Draw 1087 inserted a thinking pause near a natural pause on `val-215`, producing an extra release at bin 784 despite a correct transcript.

These three cases motivated the final spacing adjustment. The generator aims for 34 quanta of separation, allowing 24 quiet arrivals, two for the CTC statistic and eight for late words. It credits at most 96 bins from the following lead-in. A single added pause tops out at 500 bins. A sentence that already includes a 1.5-second or longer inter-word gap receives no extra hesitation. No recording is filtered by recognition results. The extension button now also supports a pending attempt followed by a partner or a short closing pause.

The three exceptional draws were replayed directly after the spacing change at both widths. All six replays released two turns, with no quiet or listening wake and no pending text. Release bins were 1,040 and 1,776 for draw 70, 1,088 and 2,112 for draw 86, and 1,328 and 2,400 for draw 1087. The edits remained 3, 4 and 0 in 12 words each. Extending only the final pauses of the old draw 1087 left its extra release intact. Avoiding the additional hesitation corrected it. The 524-draw coverage figures above describe the initial pacing. The full 524 were not rerun after this change.

### Streams without extra rest

The deliberately tight set grouped 18 same-day and 10 mixed-day runs of four sentences, plus a 14-sentence run of 15,367 bins. The fixed long setting made 63 context refreshes per width and no capacity rollovers. Most adjacent recordings lacked enough quiet for a release. There were two releases and 29 pending final turns across the 29 takes. Displayed edits were 28 Greedy and 29 Beam-3 in 953 words. Released edits were 922 each. The 14-sentence example had 3 displayed edits in 109 words, no release and nine refreshes at either width.

## What failed and how it was isolated

### Long pauses inside a sentence

At `e1054e8` the fixed gate with 12 EOS and 12 quiet updates released before the aligned end on 11 of 713 sentences at both widths. Nine produced a second visible turn. The affected long sentences were 10, 429 and 556. The new long setting requires 12 stable EOS votes or 24 inactive arrivals with stable text and a verified WAIT or EOS on the last 12. If confidence hysteresis kept a different display, only an immediate stop after that exact visible prefix can support quiet. It cannot supply an EOS vote. The short setting uses 5 EOS or 8 quiet updates.

A shift of the arrival grid exposed another case. In a joined replay of `val-292`, the first word “we” followed one CTC hit. A 24-update quiet hold could end inside the next word. The split appeared on 8 of 16 alignments. A single visible word supported by only one active arrival now needs 48 inactive updates for quiet. A second active arrival or word restores 24. The EOS path stays at 12. This reduces premature releases at the cost of potentially waiting up to 15.36 seconds on an isolated word.

An eight-second inserted pause on day 14 exposed a different risk. On `val-7` a quiet release at bin 1,712 left the next window with only 32 rows at bin 1,744. Its gate score reached 0.351909. Keeping eight already observed inactive arrivals after a quiet release reduced that score to 0.003392 with the same fixed 0.35 gate. A background resume restores this quiet context. An EOS release cannot guarantee such a context and clears it.

### A splice woke the gate after speech had ended

The original Mid-Sentence Pause released at bin 896. Both searches woke again at **bin 960**, 224 bins into the final `pause-16`, without emitting a word. The first donor join was at offset 206. At zero-based timeline rows 946–949 the FP32 nonblank values were 0.995779, 0.523489, 0.952641 and 0.571339. The second-highest value in the trailing 32 rows was **0.9526408314704895** against the fixed 0.35 threshold.

The older alignment placed the onset of trial 9 at bin 204. The all-days alignment placed it at 216. The longest available pre-onset pieces changed order. The former cut used trials 545, 9 and 181 for 198, 194 and 108 bins. The current one uses 9, 545 and 181 for 206, 202 and 92. Swapping just the donor switched the failure on and off with either speech cut. The unedited pause by itself woke at bins 224 and 416. Leaving more room at just one of the two joins preserved the other wake.

For joined T15 pre-onset donors the editor now leaves an additional 40 bins (800 ms) at each cut, skips pieces shorter than one quantum and loops the remaining recorded ranges to the requested duration. It labels repeats. Continuous controls and April 7 inter-trial rest are unchanged. The edited day-16 peak was 0.00410485. Both the unedited positive control and the edited take use the same gate. The original pack stays intact.

The former standalone test covered only 14 controls (323 arrivals). The expanded test covers all 51 (1,507 arrivals). The initial implementation had 18 wakes and 4 word additions on the original controls. With the revised decoder and the original recordings there were still 17 wakes across 14 clips and 3 word additions. With the editor's pause cuts the fixed long setting had zero of each. This result applies specifically to Studio playback.

For a separate alignment check, trimming 0 through 15 frames from the start of each Studio control produced 816 replays. All 22,250 silence and 1,375 listening arrivals stayed idle. The highest trailing scores were 0.015178 on `pause-40` and 0.000724 on `heard-0-1`. Width selection starts only after wake, so the idle path is shared.

### A context change could discard the next word

The old 1,488-bin limit forced a restart on `val-231`. Four empty proposals in the new window discarded the open turn at bin 1,552, even though the gate score was 0.987928. The model has 2,560 positions, four reserved bins and room for 159 complete quanta (2,544 neural bins). The four-empty rule now applies only when the whole visible turn is empty.

At a rollover, the decoder carries the visible prefix, replays up to 192 contiguous observed bins from the current day and suppresses duplicate overlap. During established quiet it replays only the quiet portion. A capped search cannot overwrite the display or vote for a stop. Renewed activity after a stable gap can also refresh a half-full window or change the day transform without ending the turn.

On a 3,111-bin splice, both searches rolled once during active speech at 2,544, retained the final word and made 2 edits in 21 words. Replacing the entire future preserved all 159 earlier arrivals. A separate quiet rollover preserved the word and the hold. In a four-sentence day-16 replay, Beam-3 previously accepted stale EOS votes 20 bins into trial 470. A fresh CTC onset now resets the EOS count even if the display has yet to change.

The first complete arrival from a new session now uses that session’s frozen calibration. A mixed arrival keeps the preceding transform. This preserves attention and visible text while avoiding a stale calibration. On eight artificially tight cross-session splices, holding the initial transform gave 58 Greedy and 51 Beam-3 edits in 234 words. Switching reduced them to 35 and 29, respectively. Both retained all eight final words. Ten joined four-sentence takes improved from 12 and 13 edits to 9 each in 302 words. The same probe preserved the four preset results.

### Additional paired stress cases

The following measurements preceded the quiet-context, isolated-onset and session-calibration fixes. They locate the failures behind those changes. The 356 uncut timelines contain all 713 validation recordings exactly once. The five hesitation sets use the same 41 sentences and cuts, one per recording day. Eight and ten seconds exceed the normal quiet hold, so a release during those pauses is expected. The single extra release on the uncut timelines was in `val-292`. The repeated pause wake was on day 14. The fixes were checked directly on these cases. The 36 tight splices surround a portion of each long sentence with cuts from `val-231`. One Greedy proposal reached the 48-token cap. It triggered a window change, retained the final word and supplied no endpoint vote.

<details>

<summary>Pre-fix stress measurements at the fixed gate and long hold</summary>

| Case | Search | Takes | Displayed edits | Released edits | Early | Releases | Drafts | Quiet / listening wakes | Rolls | Peak tokens | p50 / p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Uncut sentences | Greedy | 356 | 275 / 4675 (5.88%) | 275 | 1 | 714 | 0 | 0 / 0 | 0 | 16 | 5.058 / 17.054 |
| Uncut sentences | Beam-3 | 356 | 264 / 4675 (5.65%) | 264 | 1 | 714 | 0 | 0 / 0 | 0 | 16 | 5.176 / 17.084 |
| 1.5 s | Greedy | 41 | 20 / 285 (7.02%) | 20 | 0 | 41 | 0 | 0 / 0 | 0 | 16 | 5.155 / 17.264 |
| 1.5 s | Beam-3 | 41 | 20 / 285 (7.02%) | 20 | 0 | 41 | 0 | 0 / 0 | 0 | 16 | 5.286 / 17.320 |
| 3 s | Greedy | 41 | 24 / 285 (8.42%) | 24 | 0 | 41 | 0 | 0 / 0 | 0 | 16 | 5.181 / 17.310 |
| 3 s | Beam-3 | 41 | 23 / 285 (8.07%) | 23 | 0 | 41 | 0 | 0 / 0 | 0 | 16 | 5.244 / 17.329 |
| 5 s | Greedy | 41 | 22 / 285 (7.72%) | 22 | 0 | 41 | 0 | 0 / 0 | 0 | 16 | 5.120 / 17.333 |
| 5 s | Beam-3 | 41 | 22 / 285 (7.72%) | 22 | 0 | 41 | 0 | 0 / 0 | 0 | 16 | 5.267 / 17.324 |
| 8 s | Greedy | 41 | 28 / 285 (9.82%) | 28 | 41 | 82 | 0 | 1 / 0 | 0 | 9 | 4.710 / 17.035 |
| 8 s | Beam-3 | 41 | 27 / 285 (9.47%) | 27 | 41 | 82 | 0 | 1 / 0 | 0 | 9 | 4.829 / 17.048 |
| 10 s | Greedy | 41 | 29 / 285 (10.18%) | 29 | 41 | 82 | 0 | 1 / 0 | 0 | 9 | 4.695 / 17.151 |
| 10 s | Beam-3 | 41 | 28 / 285 (9.82%) | 28 | 41 | 82 | 0 | 1 / 0 | 0 | 9 | 4.820 / 17.153 |
| Tight splices | Greedy | 36 | 272 / 1031 (26.38%) | 272 | 0 | 36 | 0 | 0 / 0 | 18 | 48 | 9.631 / 27.347 |
| Tight splices | Beam-3 | 36 | 264 / 1031 (25.61%) | 264 | 0 | 36 | 0 | 0 / 0 | 20 | 23 | 10.051 / 32.543 |

</details>

### Deliberate token-budget stress

A separate dense-input test packed ten repeating and seven mixed same-day fragment loops into 3,220–3,420 bins each, then added 500 bins of rest. The fragments were chosen for high tokenizer density per bin. This forced 30 capped proposals and 30 rollovers in Greedy. Beam-3 reached 19 caps and 22 rollovers. All 52 rollover outputs retained the previous prefix through at least the next-to-last word. The check allowed the newest word to change. Greedy released all 17, while two Beam-3 turns remained drafts. These cut-up inputs produced 646 and 678 displayed edits in 1,222 reference words, respectively. A window change protects a carried prefix but cannot recover every word from repeated fragments. None of these edits enter the pack WER.

## Verification

- After the final pacing edit, 2,234 composer checks passed on the local resources. The editor replayed 5,000 edits, checked 88,592 source bounds and exercised 180 arrivals spanning multiple source ranges. The trained-model run passed 2,235 checks including prefix parity through 460 frames.
- The 1,832 Metal checks included 248 independent stop checks per width on the presets (228 WAIT and 20 EOS each). Perturbing future input preserved all 28 arrivals through bin 448. A simulated interruption and memory warning across a rollover reproduced 195 Beam-3 arrivals. At both widths `val-292` released exactly once, after speech, at each of the 16 alignments.
- An earlier 1,822-check run also passed with the CLI CTC-gate flag present. Studio still owns wake decisions. The replay binary passed 141 model-free checks. The public API scan passed for all three Mac executables.
- All 8 Release UI tests passed on an iPhone 17 Pro Max simulator running iOS 26.4. They covered blind search, date filters, solo and random selection, drag alternatives, step, speed, resume, diagnostics, setting changes, background cancellation of both benchmarks, auto-scroll and landscape playback. The final result bundle reported zero test failures and zero runtime warnings.
- All 266 tests passed across the conversation-pack, Metal verification and Core ML / Metal suites. In a separate CPU stress check using a synthetic transcript of 4,675 reference words, each new word took 0.016 ms at p50 and 0.052 ms at p95. The final 21,691,964-cell alignment took 70.2 ms. Peak process footprint was 27.0 MB for that CPU fixture.
- The signed arm64 Release at `9a70bca` passed the embedded verifier for 9 model resources and 12 benchmark recordings, the public API scan and strict deep signature verification. Both Studio conversation files matched the originals byte for byte. The embedded pack passed all 2,234 composer checks. The executable SHA-256 was `a30bcc704d90b692a5a2c5328350add6fe7116d720544f53c3b6c7252c031253`.
- Installation and the application listing confirmed Speech BCI 1.0 (1) on iPhone19,3 before the last pacing edit. The paired phone was unavailable at the next installation check. The signed build at `9a70bca` still needs installation and physical-device latency and thermal measurements.

## Reproduce the audit

Run from the iPhone kit with the matching validation JSON, binary and model. The paired run alternates which width goes first on each identical timeline. Each settings file contains both widths. The summarizer checks the checkpoint, split, cases, cuts, timing counts and ordering before pooling results. The recorded-rest replay has a different timeline and is summarized separately.

On the shared Mac, put the following workload in a local script under `Verification/build/` and run it in the GPU queue. The installed CLI prints a receipt beginning with `submitted mac:<number>`. Use the returned job ID for both `gq wait` and `gq log`. The measurement runs here were queued separately so other jobs could run between settings.

```bash
receipt=$(gq submit --on mac --project bit --name bci-studio --gpu --cwd "$PWD" -- bash Verification/build/studio-review.sh)
job=$(printf '%s\n' "$receipt" | awk 'NR == 1 {print $1 == "submitted" ? $2 : $1}')
gq wait "$job"
gq log "$job"
```

The script contains the build, tests and measurements.

```bash
set -euo pipefail
Verification/build.sh
Verification/build/ConversationComposerTests --val-only Resources
Verification/build/ConversationMetalTests --val-only
runner=Verification/build/ConversationMetalTests
out=Verification/build/studio-results
mkdir -p "$out"
for setting in fixed-long calibrated-long fixed-short calibrated-short; do
  options=(--val-only --audit --paired-search)
  case "$setting" in calibrated-*) options+=(--calibrated) ;; esac
  case "$setting" in *-short) options+=(--short-hold) ;; esac
  "$runner" "${options[@]}" > "$out/$setting.jsonl"
done
python3 Verification/summarize_studio.py --val-only --paired-search \
  "$out"/*-long.jsonl "$out"/*-short.jsonl > "$out/settings.json"
"$runner" --val-only --audit --paired-search --with-rest > "$out/rest.jsonl"
python3 Verification/summarize_studio.py --val-only --paired-search \
  "$out/rest.jsonl" > "$out/rest.json"
"$runner" --val-only --audit --paired-search --stress > "$out/stress.jsonl"
python3 Verification/summarize_studio.py --val-only --paired-search \
  "$out/stress.jsonl" > "$out/stress.json"
"$runner" --val-only --audit --paired-search --cover-random > "$out/coverage.jsonl"
python3 Verification/summarize_studio.py --val-only --paired-search \
  "$out/coverage.jsonl" > "$out/coverage.json"
Verification/check_studio_ui.sh --val-only
# Optional cued comparison with exactly the same validation sentences.
Verification/build/Replay --val-only --v2d .inputs/CausalV2d \
  --corpus ../../results/paper1/coreml_v2g_small_convft_w8/corpora/713val/iphone_benchmark_bundle.json \
  --skip-plans --modes greedy,beam3 --kv-cache q8_0 --gpu-search --max-tokens 48 \
  --out "$out/cued.json"
```

Omit `--paired-search` from both commands for a single width and add `--beam-3` to the runner to select Beam-3. Use `--scenes-only` on both commands to skip the 713 standalone sentences. See [the kit guide](../README.md) for signing and installation.
