# Track 2B + 4.2: Standalone 41-Phoneme CTC Ensemble & Phoneme-Anchored Span Repair

Strictly `--val-only` on T15 BIT-val (`713` trials, `4,675` words; `BIT-test` locked).

## 1. Standalone 41-Phoneme CTC Greedy PER

| Model | All PER | Days 0-33 | Days 34-38 | Days 39-44 | Day 13 | Day 21 | Bins > 1500 | Unseen Sent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gru_d768_s42` | 7.48% | 6.70% | 7.18% | 12.70% | 10.06% | 0.90% | 8.02% | 7.54% |
| `gru_d1024_s43` | 7.28% | 6.48% | 6.62% | 13.03% | 11.66% | 1.04% | 8.29% | 7.46% |
| `conf_k15_s42` | 6.48% | 5.79% | 6.62% | 10.69% | 8.31% | 1.34% | 7.20% | 6.66% |
| `conf_k31_s43` | 6.55% | 5.81% | 6.54% | 11.18% | 9.59% | 1.04% | 7.88% | 6.74% |
| `ensemble_sequence` | 5.47% | 4.93% | 5.02% | 9.38% | 7.03% | 0.45% | 6.03% | 5.68% |

## 2. Exact Blank-Subtracted Phoneme-CTC Scoring on Wave-4 `C32 + F8`

- Baseline `C32 + F8`: **167** MAP edits / **165** MBR edits (`3.53%` WER).
- + Standalone Phoneme-CTC (parity cross-fit): **156** MAP edits / **156** MBR edits (`3.34%` WER; LODO MBR **159**).
- Paired MBR delta vs baseline: **-9** edits (saved 20, added 11, improved 16 / worsened 11 trials, 95% day-boot CI `[-0.402, 0.0]` pp).

| Stratum (MBR parity) | Trials | Words | Base Edits | +Phoneme-CTC Edits | Delta | WER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `all` | 713 | 4675 | 165 | 156 | -9 | 3.34% |
| `days_0_33` | 535 | 3486 | 115 | 108 | -7 | 3.10% |
| `days_34_38` | 94 | 623 | 11 | 9 | -2 | 1.45% |
| `days_39_44` | 84 | 566 | 39 | 39 | +0 | 6.89% |
| `day_13` | 22 | 123 | 17 | 15 | -2 | 12.20% |
| `day_21` | 21 | 141 | 4 | 3 | -1 | 2.13% |
| `high_surprisal` | 91 | 413 | 53 | 48 | -5 | 11.62% |
| `seen_in_train` | 81 | 539 | 12 | 13 | +1 | 2.41% |
| `unseen_sentences` | 632 | 4136 | 153 | 143 | -10 | 3.46% |

- `unseen_0` reference word recall: `234/311` -> **`238/311`** (`+4` words).

## 3. Reference-Free 41-Phoneme Prefix/Lexicon Decoder & Phoneme-Anchored Span Repair

- Flagged trials (zero reference access): **359 / 713** (avg `16.3` proposals/trial, `10533` total novel sentences).
- **`C32 + F8` Pool Oracle Edits:** `67` -> **`54`** (**`-13`** oracle edits; span-repair only: `57`, lexicon-beam only: `62`).
- **Missing Reference Words:** `54` across `41` trials -> **`39`** across `32` trials (**`15`** missing words recovered!).

### Example Missing-Word / Oracle Recoveries (Reference-Free Proposals)

- Trial `532` (Day `41`): oracle `5 -> 1` | base=`a easy case out there` -> prop=`i hope everything wickes out up there` (source=`lexicon_beam`, recovered=`['i', 'hope', 'everything']`)
- Trial `118` (Day `13`): oracle `1 -> 0` | base=`bonsai meeting goes mainly` -> prop=`bonsai meeting ghost mainly` (source=`span_2_3_ctc_mismatch`, recovered=`['ghost']`)
- Trial `125` (Day `17`): oracle `1 -> 0` | base=`the set of children hit the floor with a crash` -> prop=`the set of china hit the floor with a crash` (source=`span_3_4_ctc_mismatch`, recovered=`[]`)
- Trial `142` (Day `17`): oracle `1 -> 0` | base=`the clock struck to be the third period` -> prop=`the clock struck to mark the third period` (source=`gru_d1024_s43:span_4_5_both`, recovered=`['mark']`)
- Trial `242` (Day `31`): oracle `3 -> 2` | base=`i call that i go just get a job there` -> prop=`a guy that a know just got a type there` (source=`gru_d1024_s43:lexicon_beam`, recovered=`['guy', 'got']`)
- Trial `318` (Day `10`): oracle `1 -> 0` | base=`wisconsin had no regrets about her decision` -> prop=`wilkinson had no regrets about her decision` (source=`span_0_1_both`, recovered=`['wilkinson']`)
- Trial `371` (Day `12`): oracle `2 -> 1` | base=`there are no more vehicle tokens straight at the map` -> prop=`there are no more vehicle tokens spread at the map` (source=`span_6_8_adjacent_pair`, recovered=`['spread']`)
- Trial `378` (Day `14`): oracle `1 -> 0` | base=`modified vision able to see at night` -> prop=`magnified vision able to see at night` (source=`span_0_1_both`, recovered=`['magnified']`)
- Trial `427` (Day `16`): oracle `2 -> 1` | base=`the cold reared and through the tall rider` -> prop=`the colt reared and through the tall rider` (source=`span_1_2_ctc_mismatch`, recovered=`[]`)
- Trial `546` (Day `7`): oracle `1 -> 0` | base=`urology department` -> prop=`zoology department` (source=`span_0_1_nbest_disagreement`, recovered=`['zoology']`)

## Models Evaluated

- `gru_d768_s42`: `/group/dastarrgrp/molinz/bit-experiments/checkpoints/wer2_phoneme_ctc/gru_d768_s42/val_logprobs.npz`
- `gru_d1024_s43`: `/group/dastarrgrp/molinz/bit-experiments/checkpoints/wer2_phoneme_ctc/gru_d1024_s43/val_logprobs.npz`
- `conf_k15_s42`: `/group/dastarrgrp/molinz/bit-experiments/checkpoints/wer2_phoneme_ctc/conformer_d512_k15_s42/val_logprobs.npz`
- `conf_k31_s43`: `/group/dastarrgrp/molinz/bit-experiments/checkpoints/wer2_phoneme_ctc/conformer_d512_k31_s43/val_logprobs.npz`
