# Wave 4D · What improves T15 validation decoding?

**713 cued trials · 4,675 words · 41 recording days · 40,688 live arrivals.** The study used the local CausalV2d soup3 W8/Q8 checkpoint and Qwen3.5 Base language model (LM) packs on Apple M4 with `--val-only`. Word error rate (WER) is total word edits divided by 4,675. WER entries give edits in parentheses. Lower is better.

**Adaptive Beam-3 preserved all 713 final sentences from the always-on guard at 4.98% WER and 0.0385 normalized erasure (NE).** It reduced measured mean GPU time by 17.1% on 41 clips across two runs. The full-cohort estimate was 22.3%. The 95th percentile increased in both runs.

**At turn end, adding padded Pass-2 proposals reached 3.74% WER (175 edits) with 2B W8.** Its eight-edit advantage over causal Beam-16 remains uncertain (p = 0.424). The unpadded union made 20 additional edits reachable but realized a net gain of two.

| Decision | Measured result | Recommendation |
| --- | --- | --- |
| Turn-end search | 2B W8 made 183 errors at Beam-16 and 177 at Beam-32. | Keep 16 as the default. Offer 32 when the extra latency is acceptable. |
| Pass-2 | The unpadded union cost 11 edits with 2B W4E8 and 29 with 0.8B W8. | Skip the unpadded union. Validate the padded version on fresh sessions before rollout. |
| Case and punctuation | With 2B W8, case saved zero net edits and question endings saved one. | Keep the current period prompt. |
| Live search | The fitted policy escalated 21.77% of arrivals and matched all 233 edits and 180 erasures. | Test the 0.75 trigger on device, including tail latency. Keep the guard as a fallback. |
| Wider live beams | The held-out choice used Beam-8 and saved five edits at a cost of 36 more erasures. | Skip wider beams by default. Test Beam-8 as an accuracy option. |
| Prior turns | One preceding sentence hurt every pack. Up to two consecutive turns cost 2B W8 two edits. | Reset across independent trials. Evaluate real dialogue separately. |
| Model size | With the period recipe fixed, 0.8B W8 made 213 edits and 2B W8 made 183. | Use 2B W8 for accuracy where memory allows. Defer 4B pending weights and device evidence. |

The final cued arrival includes a 24-bin zero flush. Turn-end search restarts from the prompt. Live WER uses the final display without a second turn-end search. Both use prepared neural features and known boundaries. Autonomous endpoints, closed-loop use and device performance remain open. The test split stayed locked.

## 1 · How much does each beam make reachable?

| Search | Texts¹ | Rows¹ | Oracle | Native top 1 | 0.8B W8 | 2B W4E8 | 2B W8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Causal 3 | 2.7 | 0.17× | 3.68% (172) | 5.58% (261) | 4.75% (222) | 4.56% (213) | 4.47% (209) |
| Causal 8 | 6.8 | 0.47× | 2.65% (124) | 5.56% (260) | 4.32% (202) | 4.15% (194) | 4.04% (189) |
| Causal 16 | 13.4 | 1.00× | 2.12% (99) | 5.56% (260) | 4.30% (201) | 4.04% (189) | 3.91% (183) |
| Causal 32 | 27.5 | 2.16× | 1.67% (78) | 5.56% (260) | 4.32% (202) | 4.00% (187) | 3.79% (177) |
| Pass-2 8 | 6.6 | 0.67× | 2.27% (106) | 5.75% (269) | 5.13% (240) | 4.83% (226) | 4.86% (227) |
| Pass-2 16 | 13.1 | 1.52× | 1.84% (86) | 5.75% (269) | 6.63% (310) | 5.03% (235) | 5.24% (245) |
| Padded Pass-2 8 | 6.7 | 0.48× | 2.27% (106) | 5.54% (259) | 4.30% (201) | 4.24% (198) | 4.13% (193) |
| Union 16 + 8 | 15.2 | 1.67× | 1.69% (79) | — | 4.92% (230) | 4.28% (200) | 3.87% (181) |
| Union 16 + 16 | 18.6 | 2.52× | 1.52% (71) | — | 5.43% (254) | 4.30% (201) | 3.96% (185) |
| Padded union 16 + 8 | 14.5 | 1.48× | 1.69% (79) | — | 3.94% (184) | 4.00% (187) | 3.74% (175) |

¹ Mean distinct nonempty normalized texts per trial and relative lexical decoder rows. Row counts exclude the encoder, forced scoring and language model. A union also needs a second encoder pass. The oracle chooses the best available text using the reference. Every width was searched independently. Union entries use held-out blends.

The 16 + 8 union added **1,256 texts** across 558 trials. It made **20 additional edits** removable on 16 trials, including 10 newly exact sentences (exact McNemar p = 0.002). Widening causal search from 16 to 32 made 21 more edits removable overall. Beam-32 dropped at least one Beam-16 text on 6 trials.

| Qwen pack | Width even / odd | Held-out WER | Day-held-out WER | 8 vs 16 p | 32 vs 16 p |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B W8 | 32 / 8 | 4.45% (208) | 4.56% (213) | 0.6875 | 0.6875 |
| 2B W4E8 | 32 / 32 | 4.00% (187) | 4.15% (194) | 0.7539 | 0.7266 |
| 2B W8 | 32 / 32 | 3.79% (177) | 3.79% (177) | 0.7266 | 0.2891 |

**Beam-16 is the practical default for 2B.** W8 gained 20 edits from 3 to 8, six from 8 to 16, and six more from 16 to 32. The last step consumed 2.16× the search rows and corrected six entire sentences while spoiling two. The oracle still improved at 32, so this sweep has not established saturation. For 0.8B, widths 8 through 32 stayed within one edit.

| GPU ms, p50 / p95 | Speech search | 0.8B W8 | 2B W4E8 | 2B W8 |
| --- | ---: | ---: | ---: | ---: |
| Causal 3 | 19.9 / 32.8 | 13.5 / 16.4 | 26.1 / 34.1 | 25.6 / 32.9 |
| Causal 8 | 23.1 / 36.8 | 19.3 / 36.1 | 46.3 / 85.4 | 44.3 / 80.7 |
| Causal 16 | 30.3 / 48.4 | 32.0 / 60.1 | 69.4 / 135.3 | 66.9 / 129.2 |
| Causal 32 | 58.4 / 90.6 | 60.7 / 106.6 | 135.3 / 244.5 | 130.3 / 238.8 |
| Pass-2 8 | 32.1 / 53.8 | 16.3 / 35.7 | 33.8 / 83.2 | 32.7 / 81.2 |
| Union 16 + 8 | Two searches | 32.1 / 65.6 | 78.5 / 151.9 | 73.9 / 144.9 |
| Union 16 + 16 | Two searches | 37.9 / 81.8 | 85.7 / 187.9 | 82.9 / 186.1 |

Each timing column covers a separate stage across all 713 replays on the shared M4. The three Qwen columns use each pack’s usual prompt with a period suffix. Speech search excludes the encoder and forced scores. Pass-2 also needed a second encoder pass (88.7 / 167.0 ms). These quantiles cannot be added to estimate end-to-end latency. Different stages and packs ran at different times.

## 2 · Does Pass-2 improve the selected sentence?

The main union combines causal Beam-16 with unpadded, full-clip bidirectional Beam-8 from the same checkpoint. The padded control adds the causal 24 zero bins to Pass-2. Every proposed token path in the union is scored in both views. Its acoustic score is `(1 − w) × causal log P + w × Pass-2 log P`. Even at zero weight, extra texts compete. Identical token paths count once. Distinct tokenizations of one text combine by log-sum-exp, with the strongest path providing the 64-bin silent-background score.

We subtract the weighted background term and add Qwen log probability times 0.60 plus a per-word adjustment. The 0.8B model uses the spoken prompt, background weight 0.15 and +3 per word. Both 2B packs use a sentence with a period, 0.22 and −1. The model-size table also compares packs under identical scoring settings.

| Pack | Union | 0 | 0.25 | 0.50 | 0.75 | 1 | w even / odd | Held-out WER | Day-held-out WER |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8B W8 | 16 + 8 | 216 | 218 | 223 | 228 | 238 | 0.75 / 0.00 | 4.92% (230) | 4.71% (220) |
| 2B W4E8 | 16 + 8 | 196 | 197 | 192 | 206 | 226 | 0.50 / 0.00 | 4.28% (200) | 4.30% (201) |
| 2B W8 | 16 + 8 | 186 | 181 | 192 | 203 | 227 | 0.25 / 0.25 | 3.87% (181) | 3.87% (181) |
| 0.8B W8 | 16 + 16 | 254 | 257 | 273 | 292 | 312 | 0.00 / 0.00 | 5.43% (254) | 5.52% (258) |
| 2B W4E8 | 16 + 16 | 198 | 200 | 198 | 213 | 235 | 0.50 / 0.00 | 4.30% (201) | 4.66% (218) |
| 2B W8 | 16 + 16 | 185 | 183 | 199 | 208 | 246 | 0.00 / 0.25 | 3.96% (185) | 4.09% (191) |
| 0.8B W8 | Padded 16 + 8 | 199 | 198 | 184 | 185 | 199 | 0.50 / 0.50 | 3.94% (184) | 4.02% (188) |
| 2B W4E8 | Padded 16 + 8 | 184 | 179 | 173 | 178 | 192 | 0.50 / 0.00 | 4.00% (187) | 3.70% (173) |
| 2B W8 | Padded 16 + 8 | 174 | 170 | 173 | 178 | 184 | 0.50 / 0.25 | 3.74% (175) | 3.72% (174) |

The five grid columns show full-cohort **edit counts** for fixed weights. Each held-out choice minimizes edits on the opposite validation-ID parity, with lower weights winning ties. The even fold has 357 trials and 2,298 words. The odd fold has 356 and 2,377. The day check leaves out each recording day in turn. Each p-value compares paired sentence correctness using a two-sided exact McNemar test unless otherwise specified.

| Pack | Union | Causal 16 | Union WER | Δ edits | Help/hurt¹ | New winners² | Converted² | p |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8B W8 | 16 + 8 | 4.30% (201) | 4.92% (230) | +29 | 16/17 | 20 | 5 | 1 |
| 2B W4E8 | 16 + 8 | 4.04% (189) | 4.28% (200) | +11 | 11/11 | 15 | 6 | 0.7744 |
| 2B W8 | 16 + 8 | 3.91% (183) | 3.87% (181) | -2 | 14/10 | 12 | 7 | 0.7905 |
| 0.8B W8 | Padded 16 + 8 | 4.30% (201) | 3.94% (184) | -17 | 26/11 | 17 | 10 | 0.0106 |
| 2B W4E8 | Padded 16 + 8 | 4.04% (189) | 4.00% (187) | -2 | 12/7 | 10 | 6 | 0.5488 |
| 2B W8 | Padded 16 + 8 | 3.91% (183) | 3.74% (175) | -8 | 17/12 | 12 | 8 | 0.424 |

¹ Trials with fewer or more edits. ² New winners were absent from the original causal beam. Converted counts the edits by which the selected union texts beat the old per-trial oracle, before subtracting any regressions.

**Skip the unpadded union as a default.** More coverage did little for 2B W8 and hurt both smaller packs. Padding added only 769 texts to Beam-16, yet its oracle also reached 79 edits. When the training fold could choose causal-only or any of 15 union settings, both folds picked padding for every pack.

| Attribution · edits | Union | Causal 16 | Union at w = 0 | Rescore 16 only¹ | Rescore 16 at union w | Full union | p² |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8B W8 | 16 + 8 | 201 | 216 | 202 | 199 | 230 | 0.3877 |
| 2B W4E8 | 16 + 8 | 189 | 196 | 190 | 190 | 200 | 1 |
| 2B W8 | 16 + 8 | 183 | 186 | 182 | 181 | 181 | 1 |
| 0.8B W8 | Padded 16 + 8 | 201 | 199 | 201 | 195 | 184 | 0.0312 |
| 2B W4E8 | Padded 16 + 8 | 189 | 184 | 190 | 190 | 187 | 0.625 |
| 2B W8 | Padded 16 + 8 | 183 | 174 | 182 | 182 | 175 | 0.125 |

¹ Score just the causal 16 paths in both acoustic views and fit their blend independently. ² Compare the last two edit columns at the same held-out union weight. This holds the acoustic blend and shared LM scores fixed while admitting Pass-2 paths. At zero weight only the causal view scores the enlarged pool. The padded decomposition was added after seeing the initial 2B W8 results.

At matching weights, the extra unpadded paths saved zero net edits for 2B W8. Admitting padded paths saved seven. Against the original Beam-16, the padded 2B W8 union corrected nine sentences and spoiled five (p = 0.424). Its WER difference was −0.171 percentage points, with a 95% interval of [−0.539, +0.157] across recording days. Against Beam-32 it corrected eight and spoiled eight (p = 1). The 0.8B padded union corrected 18 and spoiled five versus its own Beam-16 (p = 0.0106), though its day-bootstrap WER difference still included zero [−0.749, +0.021] pp.

On **val-45**, both W8 unions recovered “everything trump wants to do threatens everything trudeau wants to do” exactly, fixing four edits. The original 16 lacked that sentence. On **val-694**, the unpadded W8 union reduced the correct “a restaurant that employs minorities” to “a”, costing four deletions.

Grouping alternative tokenizations separately in each native beam, as in the Android code, changed 2B W8 from 181 to 183 edits for the main union and from 175 to 177 for the padded one. These are scoring-rule checks against the same Metal outputs. Vulkan accuracy remains unmeasured.

**Failure mode on 0.8B.** Six selected sentences doubled in the main union. For example, val-54 repeated “so i made my own version” in full. Dropping extra proposals with a repeated four-word span cut 230 edits to 201 at the same weights, or 199 after refitting. The padded Pass-2 beam proposed zero such texts. This filter followed a pilot error and could suppress genuine repetition. Keep it diagnostic.

## 3 · Do case and question endings change rankings?

Both stock prompts already capitalize the first character and standalone “I”. The added dictionary covers calendar terms, countries, languages and acronyms such as TV and OK. The question variant keeps the larger of the full period and question log probabilities for each unchanged candidate, including the closing quote for the spoken prompt. The combined variant uses both changes. WER stays lowercase and punctuation-free.

| Causal 16 | Variant | WER | Δ pp | Any rank¹ | Winner¹ | Help/hurt | Edits −/+ | p |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8B W8 | Case | 4.26% (199) | -0.043 | 29 | 3 | 2/1 | 3/1 | 1 |
| 0.8B W8 | Question | 4.32% (202) | +0.021 | 73 | 1 | 0/1 | 0/1 | 1 |
| 0.8B W8 | Both | 4.28% (200) | -0.021 | 100 | 4 | 2/2 | 3/2 | 1 |
| 2B W4E8 | Case | 4.09% (191) | +0.043 | 32 | 4 | 1/3 | 1/3 | 0.625 |
| 2B W4E8 | Question | 4.00% (187) | -0.043 | 81 | 2 | 1/0 | 2/0 | 1 |
| 2B W4E8 | Both | 4.04% (189) | 0.000 | 111 | 6 | 2/3 | 3/3 | 1 |
| 2B W8 | Case | 3.91% (183) | 0.000 | 31 | 5 | 2/3 | 3/3 | 1 |
| 2B W8 | Question | 3.89% (182) | -0.021 | 80 | 1 | 1/0 | 1/0 | 1 |
| 2B W8 | Both | 3.89% (182) | -0.021 | 109 | 6 | 3/3 | 4/3 | 1 |

¹ Number of trials where any joint rank changed or the winning text changed. Help/hurt compares trial edit counts. Edits −/+ counts the individual edits removed and added.

| Qwen pack | Pool | Period | Case | Question | Both |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.8B W8 | Causal 8 | 4.32% (202) | 4.28% (200) | 4.34% (203) | 4.30% (201) |
| 0.8B W8 | Union 16 + 8 | 4.92% (230) | 4.88% (228) | 4.90% (229) | 4.86% (227) |
| 0.8B W8 | Padded union 16 + 8 | 3.94% (184) | 3.85% (180) | 3.96% (185) | 3.87% (181) |
| 2B W4E8 | Union 16 + 8 | 4.28% (200) | 4.30% (201) | 4.24% (198) | 4.26% (199) |
| 2B W4E8 | Padded union 16 + 8 | 4.00% (187) | 4.02% (188) | 3.96% (185) | 3.98% (186) |
| 2B W8 | Union 16 + 8 | 3.87% (181) | 3.91% (183) | 3.87% (181) | 3.91% (183) |
| 2B W8 | Padded union 16 + 8 | 3.74% (175) | 3.79% (177) | 3.74% (175) | 3.79% (177) |

All formatting variants use the original candidate set and, on unions, the same fold-specific blend. The first row checks the 0.8B application default.

The dictionary changed the actual input tokens on only 34 Beam-16 trials. Choosing the higher-scoring ending changed many lower ranks and at most two winners per pack. Skip both as general accuracy settings.

**Case.** On val-70, capitalizing “Persian” raised the 2B W8 “persian gulf” candidate from second to first (+2.89 LM nats), replacing “person call”. On val-401, “Bermuda” moved the correct 0.8B answer from 12th to first over “the perimeter triangle”. On val-591, all packs replaced the correct “indiana” with “india” when the dictionary capitalized only the latter.

**Questions.** On val-613, the 2B W4E8 question score lifted “where’d you get the car” from second to first (+4.60 LM nats) over “we’ll get the car”, removing two edits. On val-260, 0.8B replaced the correct “inside the jail there” with “isn’t the jail there”. The only 2B W8 winner change was val-334, where “a pleased with decision” rose from fourth to first but still missed three words by edit distance. The correct question was “are you pleased with this decision”.

Using the Android dictionary on these same Beam-16 scores yielded 203, 193 and 186 edits in pack order for case alone. It lost accuracy on all three. The dictionary choice matters.

| Joint choice¹ | Padded union choice, even / odd | Parity WER | Day-held-out WER | p vs causal 16 |
| --- | ---: | ---: | ---: | ---: |
| 0.8B W8 | 0.50 + case / 0.50 + case | 3.85% (180) | 3.94% (184) | 0.0015 |
| 2B W4E8 | 0.50 / 0.00 | 4.00% (187) | 3.83% (179) | 0.5488 |
| 2B W8 | 0.50 / 0.25 | 3.74% (175) | 3.72% (174) | 0.424 |
| All packs | 2B W4E8 at 0.50 / 2B W8 at 0.25 | 3.74% (175) | 3.79% (177) | 0.6291 |

¹ Every selection used the padded 16 + 8 union. The values give the Pass-2 weight. This exploratory comparison included 76 fixed settings per pack. Each training fold chooses among the four causal widths or the three unions at five weights each, with four formatting choices per setting. The final row also chooses the pack from the full 228 settings and compares with 2B W8 Beam-16. The JSON records the tie order and all training-fold scores.

Both 0.8B folds selected the padded union with equal acoustic weights and the research case dictionary, giving 180 edits. The Android dictionary gave 184 at that setting. The padded 2B W8 union’s best full-cohort weight of 0.25 gave 170 edits, five fewer than its held-out fit. Replicate both on fresh data before changing any default.

## 4 · When should a live draft escalate?

Each policy controls its own commitments, rewrites and Qwen cache. Every 16 bins (320 ms), drafted Greedy verifies up to seven prior uncommitted tokens against current speech. A trigger repeats the search with the specified beam. It fires when the lowest top-1 probability among uncommitted lexical decisions and WAIT/EOS falls below the threshold. Already committed tokens cannot trigger a rerun.

The guard waits for a nonempty attempt and requires two distinct nonempty completions within 1.5 acoustic nats. It uses incremental 2B W4E8 without punctuation, LM weight 0.30, zero word bonus and a 2.0-nat rewrite margin per uncommitted token including the stop. Normalized erasure (NE) counts previously displayed words removed beyond the unchanged prefix, including final rewrites, per reference word.

| Policy | Live WER | NE | Erasures | Beam use¹ | Fresh LM | Est. GPU | p vs guard 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy | 5.71% (267) | 0.0935 | 437 | 0.00% | 0 | 0.94× | 0.0003 |
| Drafted Greedy | 5.71% (267) | 0.0941 | 440 | 0.00% | 0 | 0.74× | 0.0003 |
| Speech Beam-3 | 5.58% (261) | 0.0879 | 411 | 100.00% | 0 | 1.00× | 0.0005 |
| Guarded Beam-3 | 4.98% (233) | 0.0385 | 180 | 100.00% | 3,569 | 1.51× | — |
| Guarded Beam-8 | 4.79% (224) | 0.0436 | 204 | 100.00% | 4,549 | 2.19× | 0.1094 |
| To 3 at 0.223 | 5.33% (249) | 0.0680 | 318 | 2.96% | 463 | 0.81× | 0.0004 |
| To 3 at 0.50 | 5.07% (237) | 0.0413 | 193 | 9.79% | 1,638 | 0.94× | 0.1094 |
| To 3 at 0.65 | 5.05% (236) | 0.0387 | 181 | 16.45% | 2,786 | 1.08× | 0.5 |
| To 3 at 0.75 | 4.98% (233) | 0.0385 | 180 | 21.77% | 3,498 | 1.17× | 1 |
| To 3 at 0.90 | 4.98% (233) | 0.0385 | 180 | 37.61% | 3,569 | 1.34× | 1 |
| To 3 at 0.75, words only | 4.98% (233) | 0.0381 | 178 | 17.37% | 2,653 | 1.08× | 1 |
| To 3 at 0.75, no LM | 5.58% (261) | 0.0879 | 411 | 27.40% | 0 | 1.06× | 0.0005 |
| To 8 at 0.75 | 4.79% (224) | 0.0436 | 204 | 22.60% | 4,474 | 1.43× | 0.1094 |
| To 8 at 0.607, words only | 4.81% (225) | 0.0458 | 214 | 13.49% | 2,905 | 1.17× | 0.424 |

¹ Beam use is the percentage of arrivals running a beam, including always-on baselines. For adaptive policies it equals the escalation rate. A fresh LM call excludes memo hits. Each adaptive estimate charges both the original draft and triggered search.

| Held-out policy | Threshold even / odd | Live WER | NE | Escalated | Est. GPU | Day-held-out WER | p vs guard 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Beam-3, 25% cap | 0.75 / 0.75 | 4.98% (233) | 0.0385 | 21.77% | 1.17× | 4.98% (233) | 1 |
| Beam-3, uncapped | 0.75 / 0.75 | 4.98% (233) | 0.0385 | 21.77% | 1.17× | 4.98% (233) | 1 |
| Matched 3 | 0.75 / 0.75 | 4.98% (233) | 0.0385 | 21.77% | 1.17× | 4.98% (233) | 1 |
| Matched 5 | 0.75 / 0.75 | 4.92% (230) | 0.0419 | 22.28% | 1.32× | 4.92% (230) | 0.2188 |
| Matched 8 | 0.5 / 0.75 | 4.88% (228) | 0.0462 | 17.47% | 1.28× | 4.79% (224) | 0.7905 |
| Choose width¹ | 8 at 0.5 / 8 at 0.75 | 4.88% (228) | 0.0462 | 17.47% | 1.28× | 4.79% (224) | 0.7905 |

The cap is a 25% **training-fold** escalation budget. It need not hold on the opposite fold. The first two fits choose among draft-only and thresholds 0.223, 0.50, 0.65, 0.75, 0.90, 0.975 and 0.995. The matched width comparison uses draft-only and the first four thresholds for all widths. Ties on edits favor fewer erasures, then fewer escalations. For the lexical-only controls, 1.5 and 0.5 nats of negative log probability correspond to thresholds of 0.223 and 0.607. The separate 0.75 lexical trigger uses that probability directly.

¹ After the 41-clip pilot, we added a check that lets the training fold choose both beam width and threshold. It compares the 12 combinations above with draft-only under the same cap. This accounts for choosing a width on these data. It remains exploratory.

**For Beam-3, both parity folds and all 41 day-held-out fits selected 0.75.** This policy made 8,859 beam searches and 3,498 fresh LM calls. Compared with the guard, it preserved every final sentence and every trial’s erasure total. Every trial displayed the same words in the same order. Of 4,681 changes, 4,657 appeared on the same arrival and 24 appeared one arrival earlier. For example, on val-209 the provisional “to” changed to “two” at bin 1,696 instead of 1,712. That 320 ms difference measures input time. The adaptive policy avoided 78.2% of beam searches but only 2.0% of fresh LM calls. Most of the estimated saving came from the speech search.

**Keep Beam-3 for the steadier display.** Beam-5 saved three edits but added 16 erasures. Both folds picked Beam-8 when allowed to choose a width. This saved five edits relative to adaptive Beam-3 (−0.107 percentage points, day interval [−0.358, +0.137], p = 0.7905). It added 36 erasures (ΔNE +0.0077, day interval [+0.0014, +0.0151]). All 41 day-held-out width fits chose Beam-8 at 0.75. At this fixed threshold it matched every final guarded Beam-8 sentence and cut estimated work from 2.19× to 1.43×. Evaluate that option separately if final accuracy matters more than interim rewrites.

The 0.50 threshold cut calls to 1,638 but added four edits and 13 erasures. A lexical-only 0.75 trigger preserved the guard’s final sentences with 916 fewer fresh LM calls. It saved two erasures, both on one trial. This fixed variant was outside the main selection grid. Treat it as a candidate for replication. Removing the LM at 0.75 returned to 261 edits and 411 erasures.

Drafted and plain Greedy ended with the same 713 predictions. On val-45, two displayed updates differed and drafting erased three additional words. Both updates left the committed prefix intact. Fresh runs of each policy separately reproduced the discrepancy. Adaptive 0.75 escalated on both arrivals. The guard and speech-only Beam-3 reproduced all nine published aggregate counters, including forced rescoring calls.

Changing the timing cap from the median to uncapped put the adaptive estimate between 1.17× and 1.23× speech Beam-3. The uncapped, instrumented full-cohort ratios were 1.14× for adaptive and 1.40× for the guard. Those measurements reuse identical searches across policies while charging the measured duration to each policy.

| Separate 41-clip replay | Mean ms | p50 ms | p95 ms | Measured vs 3 | Paired 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy | 8.78 | 8.06 | 17.18 | 0.98× | [0.97, 0.99] |
| Drafted Greedy | 7.06 | 6.39 | 11.46 | 0.78× | [0.73, 0.84] |
| Speech Beam-3 | 8.99 | 8.19 | 18.92 | 1.00× | [1.00, 1.00] |
| Guarded Beam-3 | 13.22 | 10.85 | 32.83 | 1.47× | [1.40, 1.54] |
| Adaptive 3, 0.50 | 8.70 | 6.58 | 20.65 | 0.97× | [0.91, 1.04] |
| Adaptive 3, lexical 0.75 | 10.11 | 6.59 | 37.53 | 1.12× | [1.03, 1.23] |
| Adaptive 3, capped | 10.92 | 6.73 | 38.20 | 1.21× | [1.12, 1.32] |
| Matched 5 | 12.52 | 6.91 | 44.34 | 1.39× | [1.26, 1.53] |
| Matched 8 | 12.09 | 6.53 | 46.26 | 1.34× | [1.15, 1.54] |
| Adaptive 8, fixed 0.75 | 13.09 | 6.68 | 47.13 | 1.46× | [1.28, 1.63] |
| Guarded Beam-8 | 19.04 | 15.81 | 40.57 | 2.12× | [1.99, 2.24] |

Each fixed policy ran alone on the same 2,274 arrivals, one clip per recording day, in a fresh process. For adaptive fits we used the policy picked for each held-out trial. These are uncapped sums of Metal command times per arrival. They exclude CPU work and loading. The ratio intervals resample clips and omit host variability across repetitions. All 11 separately executed policies matched their full-cohort traces on every non-timing field.

We repeated five policies in reverse order. Every output and all non-timing data matched the first separate run. Relative to the always-on guard, adaptive 3 used 82.6% of the GPU time on the first run and 83.2% on the second. Pooled across the two, the saving was **17.1%** (paired 95% interval 9.4% to 24.0%).

**Mean GPU time fell while the 95th percentile rose.** An escalation pays for the draft before running the beam. The 95th percentile rose from 32.83 to 38.20 ms in the first run and from 32.07 to 37.74 ms on the repeat. The lexical-only 0.75 control saved 23.3% on average across both runs, with a similar increase in the 95th percentile.

Estimates use the Wave 3C Mac GPU-time anchors in [the earlier study](mobile_qwen_pareto.md). We scaled paired stage timings after capping at the 95th percentile, charged forced tails and fresh LM calls, and normalized to 8.929 ms per speech-only Beam-3 arrival. Wider searches use their measured fresh-call cost ratios. The two baseline costs are largely fixed by calibration. After a system restart, we reran the study’s model workloads serially. Shared-host replay cannot establish isolated latency, energy consumption, or tablet performance.

## 5 · Do preceding turns carry useful context?

Trials were ordered by recording day, block and physical trial number. The previous retained validation sentence can be separated by omitted trials. Strict pairs require the same block and consecutive physical numbers. This diagnostic uses reference texts. The LM sees only its own earlier decoded winners.

| Pairs | Shared item | Count | Observed | Day shuffle (p) | Block shuffle (p) |
| --- | --- | ---: | ---: | ---: | ---: |
| Retained | Word | 228/672 | 33.93% | 30.36% (0.0097) | 31.96% (0.0994) |
| Retained | After stoplist | 19/672 | 2.83% | 2.23% (0.1581) | 2.41% (0.2539) |
| Retained | Bigram | 11/672 | 1.64% | 1.03% (0.078) | 0.96% (0.0446) |
| Strict | Word | 114/342 | 33.33% | 30.02% (0.0811) | 32.35% (0.3516) |
| Strict | After stoplist | 8/342 | 2.34% | 2.05% (0.4038) | 2.15% (0.4537) |
| Strict | Bigram | 6/342 | 1.75% | 0.96% (0.1067) | 0.90% (0.0809) |

Shuffle columns give mean overlap under 10,000 within-group permutations and one-sided enrichment p-values. A shared item counts once per pair. Only 8 of 342 strict pairs shared a word after the stoplist. Across retained pairs, bigram overlap looks unusual under the block shuffle alone. The six bigrams on strict pairs were “do you”, “i don’t”, “i think”, “in the”, “on the” and “think of”.

| Causal 16 | No history | Prior 1 | Prior ≤2 | Strict 1 | Strict ≤2 | Prior 1 / 2 p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8B W8 | 4.30% (201) | 4.49% (210) | 4.21% (197) | 4.47% (209) | 4.28% (200) | 0.4244 / 0.5235 |
| 2B W4E8 | 4.04% (189) | 4.09% (191) | 4.06% (190) | 4.06% (190) | 4.06% (190) | 1 / 0.6291 |
| 2B W8 | 3.91% (183) | 4.00% (187) | 3.81% (178) | 4.00% (187) | 3.96% (185) | 0.6476 / 1 |

Each policy resets daily. Strict history also resets at gaps and block changes. All columns include all 713 trials, including resets.

**Reset between cued trials.** All three models worsened with one previous turn. With 2B W8, carrying up to two earlier validation sentences saved five edits. Requiring consecutive physical trials turned that into a two-edit loss. On the 342 trials with a direct predecessor (2,217 words), 2B W8 made 96 errors after a reset, 100 with one prior turn and 98 with up to two. On the 161 trials with two consecutive predecessors, two-turn context reduced 45 edits to 43 (p = 0.375). The direction is sensitive to which trials qualify.

With two prior retained turns, 2B W8 recovered “persian gulf” on val-70 after unrelated decoded turns about a mailbox and insecticides. On val-19 it changed the correct “grand canyon” to “great canyon” after turns about painting and crime. These changes provide little evidence of topical carryover.

These cued prompts do not evaluate natural dialogue. Repeated names and genuine follow-ups could benefit from context. Incorrect previous words could also bias later turns. The effect needs a separate evaluation on continuous conversations with session resets and no reference history.

## Model size, precision and the Galaxy Tab S12 budget

| Scoring control | 0.8B W8 | 2B W4E8 | 2B W8 | Δ edits W8¹ | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Application defaults | 4.32% (202) | 4.04% (189) | 3.91% (183) | -19 | 0.0076 |
| Causal 16, spoken recipe | 4.30% (201) | 4.39% (205) | 4.53% (212) | +11 | 0.3593 |
| Causal 16, period recipe | 4.56% (213) | 4.04% (189) | 3.91% (183) | -30 | 0.0001 |
| Union 16 + 8, period recipe | 4.92% (230) | 4.28% (200) | 3.87% (181) | -49 | 0.0022 |

¹ 2B W8 minus 0.8B W8. Only the first row changes both beam and recipe. The spoken recipe uses `spokenPrompt`, background weight 0.15 and +3 per word. The period recipe uses `sentPeriod`, 0.22 and −1. Both use 0.60 LM weight. The matched causal rows hold the candidate pool and all scoring settings fixed. The union row fits weights separately per pack.

**The size effect depends on the scoring recipe.** At fixed Beam-16, 2B W8 saved 30 edits with the period recipe and added 11 with the spoken recipe. At 2B, W4E8 saved 572.3 MiB of weights at a cost of six edits versus W8 on Beam-16 (p = 0.1094). Prefer W8 for turn-end accuracy when it fits and W4E8 for tighter memory budgets. At Beam-16, median Qwen GPU time was 69.4 ms with W4E8 and 66.9 ms with W8 on this Mac.

**No usable local 4B weights were found.** The accessible Hugging Face cache held only a version file. The local rclone data caches were empty. macOS denied listing the Google Drive WebDAV mount, so remote contents remain unknown. No weights were downloaded and no 4B WER was inferred.

| Pack | LM MiB | State¹ MiB | Combined¹ MiB | 20 GB/s | 40 GB/s | 60 GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8B W8 | 765.4 | 21.3 | 1,027.8 | 40.1 | 20.1 | 13.4 |
| 2B W4E8 | 1,339.4 | 21.3 | 1,601.8 | 70.2 | 35.1 | 23.4 |
| 2B W8 | 1,911.7 | 21.3 | 2,174.0 | 100.2 | 50.1 | 33.4 |
| 4B W4E8, projected | 2,787.8 | 55.3 | 3,084.1 | 146.2 | 73.1 | 48.7 |
| 4B W8, projected | 4,275.3 | 55.3 | 4,571.6 | 224.1 | 112.1 | 74.7 |

¹ Compact 64-position prefix state. Combined adds the 241.1 MiB speech weights. Omitted costs include speech caches, workspaces, staging, driver and app memory. The last three columns are **milliseconds for one sequential read of LM weights**, assuming the indicated effective bandwidth. They are scenarios for Tab S12 planning. Arithmetic, reuse, repeated reads and launch overhead affect service time. The local Android contract supplies the 4B geometry of 32 layers, 2,560 hidden units and 9,216 feed-forward units. Its W4E8 and W8 weights require 2.08× and 2.24× the corresponding 2B bytes. Physical-device timing remains open.

## How certain are these differences?

| Paired contrast | Δ pp | Day 95% CI | Fixed/lost¹ | p | Holm p | Day p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Union 16 + 8 vs causal 16 | -0.043 | [-0.456, +0.417] | 6/8 | 0.7905 | 1 | 0.9251 |
| Causal 32 vs 16 | -0.128 | [-0.424, +0.146] | 6/2 | 0.2891 | 1 | 0.4893 |
| Case vs period | +0.000 | [-0.124, +0.117] | 2/3 | 1 | 1 | 1 |
| Question vs period | -0.021 | [-0.070, +0.000] | 0/0 | 1 | 1 | 1 |
| Both vs period | -0.021 | [-0.151, +0.103] | 2/3 | 1 | 1 | 1 |
| Adaptive 3 vs guard 3 | +0.000 | [+0.000, +0.000] | 0/0 | 1 | 1 | 1 |
| Adaptive 3 vs speech 3 | -0.599 | [-1.012, -0.193] | 20/3 | 0.0005 | 0.0049 | 0.0045 |
| Prior 1 vs reset | +0.086 | [-0.131, +0.298] | 8/11 | 0.6476 | 1 | 0.564 |
| Prior ≤2 vs reset | -0.107 | [-0.344, +0.128] | 10/10 | 1 | 1 | 0.4977 |
| 2B vs 0.8B, period recipe | -0.642 | [-1.064, -0.252] | 31/7 | 0.0001 | 0.0013 | 0.0053 |
| W8 vs W4E8, 2B | -0.128 | [-0.370, +0.085] | 8/2 | 0.1094 | 0.9844 | 0.4028 |

¹ Inexact to exact sentences versus the reverse. All p-values for decoding comparisons are two-sided exact McNemar tests on sentence success unless specified. They do not test word counts directly. The day p-value flips signs of paired edit deltas within whole recording days. Intervals resample those days 20,000 times with fixed predictions and a word denominator computed for each draw. Holm correction covers the 11 displayed McNemar comparisons. Other comparisons are exploratory.

In this table, turn-end contrasts use 2B W8 and causal Beam-16 unless indicated. The adaptive contrast uses the capped seven-threshold Beam-3 fit with 2B W4E8. Positive differences mean more errors. Cross-fitting keeps each trial out of the fit that selected its setting. It cannot undo earlier validation tuning or the choice to inspect multiple families. Leaving out days checks sensitivity to the split. Prospective performance is unknown.

## Verification and data access

The stock Metal control matched all 17,112 ordered Beam-8/16 paths. Rebuilding the other five searches on CPU from the Metal projection logits matched 47,765/47,771 ordered paths and 3,565/3,565 stopping steps. The largest native versus forced speech score difference was 4.17e-05 nats. The original Swift MAP code independently reproduced 47,058 fixed-arm decisions.

All 47,771 candidate sequences agreed. Three lower-rank pairs changed order in the independent CPU reconstruction. On val-422 and val-607, nearly tied intermediate prefixes exchanged order, causing subsequent score rows to be assigned to the wrong prefixes in the CPU check. Using the recorded parent and token indices to align rows reduced the largest allowed-score discrepancy to 2.25e-06 nats. The remaining Beam-32 swap at val-336 involved ranks 26 and 27 separated by 3.05 × 10⁻⁷ in normalized score. Sorting the recorded Metal terminal scores recovered 47,771/47,771 ranks. All reported decisions use the original Metal proposals and scores.

All 36 local input files matched their original SHA-256 digests after inference. The eight-trial repeat reproduced all 16,836 fixed-prompt score values exactly. An independent check reconstructed the word errors for 702 result series and the exact tests for 1,199 pairs. It verified all 89 fitted series. Replaying rounded scores from the JSON reproduced 406,410 candidate choices with zero disagreements.

Seven common live policies matched on all 284,816 repeated arrivals after excluding timings. The top path agreed with plain search on every one of the 540 Beam-5 and 2,312 Beam-8 checks on the timing sample. All 28 fixed policies replayed from the JSON, covering 1,139,264 policy-arrivals, 132,172 visible changes, 117,043 changes in committed word count and 935,824 threshold decisions.

All 267,438 period scores from 21,390 independent single-ending batches agreed exactly with the period branch of the paired punctuation pass. This includes texts that occur in more than one pool.

The [machine-readable results](wave4_accuracy_ablations.json) contain the normalized N-best texts, original token paths, acoustic and LM scores, fold choices, trial outputs, live event masks, complete contrasts and input digests. In `ledger.trials`, text index 0 is the reference. `ledger.outputs` maps each arm to one text per validation ID. `nbest.instructions` explains how to replay the scores. The `stream.replay` section provides each policy’s display, committed word counts and greedy confidence changes, including the values needed to reconstruct every escalation and erasure. All 36 recordings longer than 1,488 bins were retained. No trial was dropped on an error.
