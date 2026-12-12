# Adversarial consult: a ≤ 5.0% strictly causal, conversational, on-device SIRLOIN flagship in one week

Fable 5.2, 2026-12-12. Read-only consult for the Paper 1 thread.

**What I did.** I read code, launchers, result JSONs, training logs on Drive and `gq` queue state. I ran no GPU or CPU jobs, changed no code, script or data file, and wrote only this memo. In `data/processed/t15_b2t25_cache.h5` I opened the `train` and `val` groups only, never `test`. All numbers are BIT-val (713 trials, 4,675 words). "Edits" means word errors out of 4,675, so ≤ 5.0% means **≤ 233 edits** (234 is 5.005%).

**Two terms used throughout.** `BEST.pt` is the checkpoint with the lowest validation WER among a run's periodic evaluations, so it is picked on the data it is then reported on. `FINAL_EMA.pt` is the weight average at the fixed last epoch, with no pick. I call a number "selection-free" only if it comes from `FINAL_EMA.pt` with decode settings that were not tuned on the trials being scored.

---

## 0. Verdict

The target will very probably not be met this week, and the brief measures the gap from the wrong starting line.

- **The 29-edit gap is really 44 to 54.** The 262-edit model (5.60%) is a `BEST.pt` pick, the lowest of 15 evaluations and about 2 SD below its own plateau. It is also not the conversational model. The only checkpoint that meets the silence and listening constraints, `S2-Conv FINAL_EMA`, has 287 edits (6.14%), which is 54 from 233. My pre-registered expectation for the T15-aug Conv-FT now running (vast3:606) is about 277 edits (5.93%), which leaves about 44.
- **No decode-side lever closes it.** Rerankers, CTC fusion, encoder rescoring and MWER have all been measured in this repo, and each moved the result by between +5 and −4 edits. The "139 edits inside the beam" figure is an oracle, and less than 3% of it has ever been recovered.
- **One lever has replicated:** a same-weights bidirectional second pass at the end of the turn, worth −10 to −27 edits (median −17) on six checkpoints from two independent lineages. It revises the final transcript after the turn ends, so whether the result still counts as "strictly causal, L = 0" is a claims decision for the user.
- **My probabilities for a selection-free, conversational, on-device ≤ 233 edits by the end of the week:** about 1 in 20 for a single causal pass, almost all of it through a Medium backbone that has not passed a device check; about 1 in 8 if the end-of-turn second pass is allowed. They follow from the ranges in section 3 (baseline 277 ± 8, soup −5 ± 3, second pass −15 ± 7, Medium −10 ± 18 with about a 40% chance that it passes its gates and finishes in time), widened a little in case my selection estimate is too pessimistic. The chance that the same checkpoint then also scores ≤ 5.0% on BIT-test is about half of each.
- **What I expect can be shipped honestly:** 5.7–6.1% single pass, or 5.4–5.8% with the end-of-turn revision, both selection-free and conversational on the Small model. The second is within about one standard error of the offline, non-causal FETTUCCINE Small (5.29% on its val).

The week's risk is not failing to reach 5.0%. It is reaching it by forking paths: `BEST.pt` plus the second pass is already at 241 edits, and a picked reranker, a picked soup and a picked epoch would get to 233 without any real gain. Section 4 is the protocol that prevents that.

---

## 1. Corrections to the brief

| Brief says | What the files show |
|---|---|
| "Surgical 14 ep T15-Aug Conv-FT (`pc:793`) is already queued" | `pc:793` is `paper1-wave0-ctc-nbest-sweep`, a CTC joint-beam sweep on S2 T15-aug `BEST.pt` with eight arms. Only its weight-0 baseline arm has finished (260 edits, 5.56%, streaming at 320 ms, beam 3); no arm with a CTC weight has. The 14-epoch Conv-FT is **`vast3:606`**, which started running at about 10:30 UTC today. |
| Best strictly causal 5.58–5.60% | True for `BEST.pt`, epoch 11 of 30. That run's 15 greedy evaluations: mean 5.917%, SD 0.096, lowest 5.711% (the pick), last 5.925%. Its `FINAL_EMA.pt` is on Drive and has never been evaluated in streaming. |
| "139 edits sit inside the top-8 causal beam" | An oracle that chooses with the reference in hand. On the 6.14% model, encoder rescoring had a candidate oracle of 130 edits and recovered +1 (worse). About half of the unseen-word errors (57 of 113) have no correct candidate in the pool at all. |
| Contrast rerank 5.52% (258) | The best of eight rerankers, chosen after seeing all eight. The cross-fitted choice (pick on one parity fold, score the other) gives 267, worse than the 262 baseline. |
| "v3-Stat S2-Conv … < 0.10 silence FWPM, 0 leaks" meets the conversational bar | It passes those two gates: 3 false words in 40.9 minutes. On the same model, uncued single turns miss 39 of 713 turns (5.5%) and add 21, and a 3-second mid-sentence pause splits the turn in 40 of 60 cases. The earlier Opus consult set ≤ 2% missed turns and ≤ 5% fragmentation as targets; neither is met. |
| T15-aug rehearsal "proved" better than clean | Not isolated. `BEST` to `BEST` it is 262 vs 270 edits. The two runs' plateaus do differ by more than within-run noise (5.92% vs 6.22% greedy), but the launchers also differ in `--dual-mask-bidir-prob` (0.10 vs 0.01), rehearsal probability and weight (0.25 / 0.65 vs 0.28 / 0.70), epochs (30 vs 28), micro-batch (8 vs 4) and machine, with one seed each. Unseen-word errors are identical (114 and 114). No S2 run without audio rehearsal exists. |
| vast3 is available | `AGENTS.md` ("vast3 is OFF LIMITS") and `CLAUDE.md` (off limits since 2026-11-22, rack power) still say otherwise, while jobs 590, 591 and 606 ran or are running there. The user should confirm the ban is lifted and the notes should be fixed. Everything below assumes it is lifted. |

---

## 2. Where the starting line is

Endpoint decode `b3_lp0.2`, from each run's `ood_breakdown/summary.json`:

| Checkpoint | Conversational? | beam 3 | beam 8 | same-weights second pass | top-8 oracle | unseen words (of 311) | day 41 (of 66) | cross-fitted rerank |
|---|---|---|---|---|---|---|---|---|
| S2 T15-aug `BEST` | no | **262** (5.60%) | 259 | 241 | 123 | 114 | 17 | 267 |
| S2 clean `BEST` (pc:782) | no | 270 (5.78%) | 266 | 260 | 126 | 114 | 15 | 269 |
| S2-Conv `FINAL_EMA` (vast3:590) | **yes** | **287** (6.14%) | 284 | 260 | 128 | 113 | 17 | 283 |
| S2-Conv `BEST` | yes | 280 (5.99%) | 277 | 257 | 126 | 114 | 19 | 281 |
| pc:772 cooldown (`frame_ln`) | no (5.7 FWPM) | 259 (5.54%) | 253 | 270 (worse) | 120 | 106 | 25 | 258 |
| S1 `BEST` | no | 275 (5.88%) | 275 | 262 | 136 | 112 | 15 | 278 |

From 262 to an honest flagship:

1. **Remove the pick: about +10.** `BEST` sits 0.21 pp below its run's plateau. Carrying the plateau through the same greedy-to-beam-3 offset gives a selection-free value of about 272 (5.82%).
2. **Add the conversational stage: about +5.** Compared like for like, this stage costs less than the table suggests. The clean S2 run plateaued at 6.22% greedy, which implies about 280–284 edits at the endpoint decode, and the conversational S2 from the same parent landed at 287 on `FINAL_EMA`. Most of the 270-to-287 difference in the table is `BEST` against `FINAL_EMA`, not the conversational training.
3. **My pre-registered expectation for vast3:606 `FINAL_EMA`:** 277 edits (5.93%), 80% interval 268–288. The interval is wide because the child starts from a picked parent, and because its recipe (learning rate 3e-5, bucket multiplier 4) is the one whose two earlier runs drifted up by 0.2–0.3 pp after epoch 5. The gap to 233 is then about 44 edits, range 35–55.

Where the errors are, on the 262-edit model: 164 are on words seen fewer than five times in training (668 tokens), and 114 of those 164 are on words never seen at all (311 tokens). So **63% of the errors come from 14% of the tokens**, the ones with almost no neural training examples. Words seen at least 100 times are at 1.42% (35 of 2,458). The remaining error is a coverage problem, and a lever that adds no new neural examples of new words cannot reach most of it. Unseen-word errors have stayed at 106–114 of 311 under every recipe tried, including MWER (112–123).

---

## 3. Reality check, lever by lever

Expected gains are in edits against a selection-free conversational baseline. Ranges marked "measured" come from this repo's JSONs; the others are my estimates.

| Lever | Verdict | Expected edits | Basis |
|---|---|---|---|
| Rerankers (ILME, contrast, MBR, phase, echo) | Mirage | 0 (measured: +5, −1, −4, +1, −1, +3 across six checkpoints) | Cross-fitted results in the table above |
| CTC / inter-CTC joint beam scoring | Mirage | 0 to +3 worse (measured on v2g; pc:793 pending) | 3b |
| On-policy MWER + SimPO | Mirage, and a silence risk | 0 (measured: +1 to +2 at beam 3, +8 at beam 1) | 3b |
| Beam 8 on device | Not worth it | −3 (measured mean), for more decoder work; not in the bundle | Table |
| Same-weights end-of-turn second pass | **Real**, with a claims cost | −10 to −27, median −17 (measured) | 3d |
| Weight soup of same-parent fine-tunes | Plausible, untested | −2 to −8 | 3e |
| Whisper Medium.en | Real chance, unproven, device-gated | median −12, 80% interval −33 to +14 | 3a |
| Whisper Large-v3-Turbo | Not a one-week port | not estimated | 3a |
| LibriSpeech-360/960 rehearsal | Mirage for this error profile | 0 ± 5 | 3c |
| Wairagkar extra T15 trials | Real in principle, not this week, changes the benchmark | not estimable yet | 3c |
| Day-41 / drift fixes | Mirage | 0 (measured: every attempt was neutral or worse) | 3d |

### 3a. Medium.en and Large-v3-Turbo

**Speed is not the constraint; memory is.** The comparison table's Core ML bench of the Small package (row "Causal-v2d Small": Apple Neural Engine on an M5 Pro, so neither the phone nor the v3-Stat weights) gives 6.6–6.8 ms per encoder step and 3.9–5.2 ms per decoder step for each 320 ms chunk. By layer count and width, Medium's encoder is about 3.6× Small's and Turbo's about 7.4×, so all three stay far inside real time. Turbo's 4-layer decoder therefore saves nothing that is needed. What grows is the package, the peak RAM and the end-of-turn second pass (133.57 ms for Small, so roughly 0.5 s for Medium and 1 s for Turbo by the same ratios).

**Turbo is out for this week.** Three things in the code block it, and none is a flag:

- The audio-rehearsal cache guard requires `n_mels == 80` (`scripts/train_causal_fettuccine.py`, near line 952). Turbo takes 128 mels, so the LibriSpeech cache and the causal audio stem need rebuilding.
- `WHISPER_WAIT_ID = 50361` is hard-coded at `src/bit_experiments/causal_fettuccine_whisper.py:45`. That is `<|nocaptions|>` in the English-only vocabulary. In the large-v3 vocabulary (51,866 tokens, EOS 50257) the same id is a different special token (`<|startoflm|>` by my reading of the layout; check before relying on it). The WAIT mechanism, and with it the whole silence behaviour, would silently use the wrong token.
- The Small teacher's logits are over a different vocabulary, so the distillation that S1 depends on is unavailable.

**Medium.en plumbs on paper.** It has the same tokenizer (51,864), 80 mels and the same WAIT id; `d_model` is read from the backbone config; `--adapter-widths` is a flag. `load_teacher` loads the teacher from the teacher's own `backbone/` folder, so a Small teacher beside a Medium student is not ruled out by the loader. None of this has been run. Four costs stand against it:

1. **No matched teacher or starting backbone.** Small's S1 starts from the frontier teacher's backbone, copies its day maps and CTC head (`--init-from-teacher day_ctc`), and distils hidden states, decoder states and logits. A Medium student starts from stock weights. The CTC head and both hidden-state losses are width-specific (768 vs 1024), so only the day maps and logit distillation can carry over. Doing it properly means training a Medium offline teacher first, which is a second long serial run.
2. **Device memory.** In the bench above, Small W8 is 256.36 MB with 453.7 MB peak RAM, against the project's own 450 MB ceiling. By the same bytes-per-parameter ratio Medium is about 810 MB at W8 and about 400 MB at W4, and I estimate peak RAM at 650–750 MB with W4. The ceiling would have to rise, and the paper's RAM comparison with FETTUCCINE gets worse. W4 accuracy has not been measured on any model here.
3. **Training time.** Small trains at about 225 s per epoch on the 5090. I estimate Medium at 13–18 minutes per epoch, depending on whether micro-batch 8 still fits in 32 GB. The 180-epoch S1 alone is then 39–54 hours, and the full chain with evaluations is 60–70 hours on a GPU shared with `scg`. It is a single shot with no seed and no retry.
4. **Size has not been monotonic here.** Offline teachers, All-45: Base 6.50% to Small 4.56%, a large gain. FETTUCCINE on T12: Base 14.76%, Small 15.00%. Our strict days-0–33 reproduction: Base 6.57%, Small 7.14%. That is one clear win and two nulls. From memory of the Whisper paper, Medium.en and Small.en also tie on clean read speech and differ only on harder audio; treat that as unverified.

My estimate for Medium: median −0.25 pp (about −12 edits), 80% interval −0.7 to +0.3 pp, before any W4 loss. It is the only lever with a real chance of 20 or more single-pass edits, and also the likeliest to be wasted. It also breaks the "exact recipe on T12" requirement unless a T12 Medium chain is trained too.

**Starting recipe if it runs.** These are my choices and none has been tested; the smoke in section 5 is the first check. Take stage 1 of `ops/paper1/run_vast3_v3_stationary_rehearsal_2stage.sh` and change only:

- `--hf-model openai/whisper-medium.en` and `--adapter-widths 1024,512,256,128`;
- `--init-from-teacher day_only` in place of `day_ctc`. The modes are `none`, `day_only`, `day_ctc` and `all`; `day_only` keeps `--day-anchor-l2 1.0e-3` and `--freeze-day-stage1` valid, since the anchor requires teacher-initialised day maps, and avoids copying a 768-wide head;
- `--lora-rank 16 --lora-ffn-rank 8 --lora-dropout 0.25`, because 48 layers at rank 24 / 16 would give about 2.7× Small's trainable LoRA parameters on the same 8,072 trials;
- `--lr-lora 1.2e-4` (from 1.8e-4), with `--lr-max 3.6e-4` and `--lr-day 2.0e-5` unchanged;
- `--encoder-dropout 0.15 --encoder-layerdrop 0.10 --inter-ctc-layer 12`;
- `--kd-hidden-weight 0 --kd-dec-hidden-weight 0`, keeping `--kd-logit-weight 0.55 --kd-temp 2.0` from the Small frontier teacher.

### 3b. MWER + SimPO and CTC joint scoring

Can they capture 20–35 of the 139 oracle edits? My answer: expect 0–5, with under a 5% chance of 20 or more.

- **CTC fusion, measured on v2g Conv-FT** (`diag_small_v2g_convft/summary.json`): across beam {1, 3, 5, 8} × length penalty {0, 0.2, 0.6} × CTC weight {0, 0.1, 0.2, 0.35} × two normalisations, a CTC weight above zero never beat zero at any beam (beam 3: 284 vs 281; beam 8: 283 vs 280). The cross-validated choice scored 283 against 281. The reason is visible in the heads: the character CTC head has 13.6% CER against roughly 3.5% for the decoder, so it adds noise, not information.
- **Encoder rescoring** on the 6.14% model: 286 to 287.
- **Gentle MWER** (lr 6e-6, MWER 0.5, SimPO 0.05, 8 epochs, from v2g Conv-FT): `BEST` at beam 3 is 282 against the parent's 280–281, and beam 1 is 304 against 296. The two aggressive variants left only a `backbone/` folder on Drive, with no summary.
- **Silence risk.** `scripts/train_sirloin_mwer.py` has no conversational or silence mixture; the WAIT token appears only as plumbing. That is the shape of pc:772, the post-hoc fine-tune that took silence from under 0.2 to 5.7 false words per minute. If any sequence-level objective is ever run, the conversational stage must come last and the gain counts only after it, on `FINAL_EMA`.
- **Why oracle headroom misleads.** Every checkpoint has a top-8 oracle of 120–136 edits whatever its WER, so the oracle measures beam diversity, not recoverable error.

**Reading rule for pc:793, fixed now before any CTC arm has finished.** Each arm writes per-trial output (`chunk_320_confla3_075_hyst015.jsonl`), so the fold split is possible. Choose the weight on val-A and score it on val-B, then the reverse. Adopt a weight only if the pooled cross-fitted total at beam 3 is at least 8 edits below the weight-0 arm's 260, with the same sign on both folds. Otherwise close the CTC fusion line. I expect a null.

### 3c. Richer audio rehearsal and extra neural data

**More LibriSpeech is aimed at the wrong error.** Rehearsal keeps the decoder and audio stem healthy. It adds no neural example of a new word. Unseen-word errors were 112 with 12% rehearsal and distillation (S1), 114 with clean rehearsal, 114 with T15-matched augmentation and 113–114 with the conversational stage. A larger mel cache also costs disk and build time (LS-960 at 80 mels is roughly 55 GB in fp16, by my arithmetic). Don't.

**Wairagkar is the only lever aimed at coverage**, since it adds T15 neural trials (about 2,778 beyond the 5,617 that overlap B2T '25). It should not be on this week's critical path:

- The files are not on disk. `AGENTS.md` records that the real extra HDF5 files were unavailable locally, so the leak guard has only been exercised on hashes.
- Its targets were built for speech synthesis with decoder-derived timing. S1 needs word alignments, so there is ingestion and alignment work before any training.
- T15 sentences repeat across sessions. 81 of the 713 BIT-val sentences already occur verbatim in training (all 11 on day 41, all 11 on day 42, 25 of 27 on day 31). Extra trials may raise that overlap and lower val WER by memorised sentences, which would not transfer to new sentences. Any run with extra data must report the not-seen-sentence stratum (632 trials).
- It changes the benchmark from "B2T '25 training set" to "plus external data", so it needs its own table row, and T12 has no equivalent, which breaks the exact-recipe port.

### 3d. Day 41, chronic drift, and the causal-to-bidirectional gap

**Day 41 is a small, unstable prize.** It contributes 15–25 edits on 66 words depending on the checkpoint, so the most a fix could return is about 10. From the cache (train and val groups only):

- Day 41 has 59 training trials, the fewest of any day (median 163).
- Its 11 val trials come from blocks that never appear in training, and they are faster than the training blocks (2.09–2.15 s per word against 2.45–3.11).
- All 11 val sentences occur verbatim in training on days 36 and 38, with no unseen words. Day 42 has the same property and about 6% WER, so day 41's errors are not about vocabulary.
- Every fix tried made it neutral or worse: teacher day-input graft 302 vs 280 (all days) and 282 (days 39/41/43 only); causal running centring 426–576; phase shifts 285–297; time stretch on short-word days 65 to 64 or 69.

Tuning anything on 11 trials is overfitting BIT-val by construction. Leave it.

**The second pass is the real lever in this group.** Re-encoding the finished turn with the same weights and a bidirectional mask improved six of seven checkpoints: T15-aug `BEST` −21, clean −10, S2-Conv `FINAL_EMA` −27, S2-Conv `BEST` −23, S1 −13, v2g Conv-FT −10. It hurt only pc:772 (+11), the `frame_ln` cooldown lineage. Four points before relying on it:

- **Independence.** Five of the six positives descend from the same seed-42 S1, and two of them are one run. So the evidence is two independent positive lineages (the v3-Stat S1 family and v2g) and one negative. The seeds in section 5 are what turns this into a replicated result.
- It worked on S2-Conv even though that run trained with `--dual-mask-bidir-prob 0.01`, the value vast3:606 also uses.
- These numbers use the true end of each trial. In the uncued stream the model picks its own turn ends and currently cuts 3-second pauses early in 40 of 60 cases. The gain has to be re-measured with self-detected turn ends. The conversational evaluator has a reviser path (`--reviser-min-lead-bins`); I did not read how it is enabled.
- On device, the comparison table lists a "0 MB shared Pass-2 turn reviser" at 133.57 ms and 453.7 MB peak RAM for the Small package, which is 3.7 MB over the 450 MB ceiling. I take that reviser to be this re-encode, and it was benched on an M5 Pro with the v2d weights; confirm both before quoting it for the flagship.

Beyond that, the offline teacher is at 213 edits. The earlier audit found that roughly 38% of the teacher's wins need future context, so a single causal pass cannot be expected to close that gap by training tricks in a week.

### 3e. Levers the brief did not list

- **Seeds.** Every number in this lineage is seed 42. The seed-to-seed spread is unknown, and it sets how large a difference must be before it means anything. A seed of the 14-epoch stage costs under an hour of training.
- **Weight soup.** Averaging the `FINAL_EMA` weights of same-parent, low-learning-rate fine-tunes costs no bytes and no latency on device. I expect −2 to −8 edits. No soup script exists in `scripts/` or `ops/paper1/`. Merge each LoRA into dense weights before averaging, because the average of low-rank factors is not the average of their products.
- **Triage evaluation.** vast3:590 trained for about 1.8 hours and evaluated for about 16. The single-turn conversational suite took 57 minutes, the multi-turn suite 46, and the 2024.04.07 listening and splice suite the remaining 12 or so. Evaluation is the week's real budget. `eval_conversational_streaming.py --suites pure_silence,uncued_single` gives a triage tier, and the listening suite should run only on finalists.

---

## 4. Validation hygiene and BIT-test discipline

### 4.1 The noise that every decision has to clear

- **Checkpoint noise.** Consecutive evaluations within one run have SD 0.096 pp (S2 T15-aug and pc:782) to 0.154 pp (S2-Conv), which is 4.5–7 edits. The difference between two checkpoints therefore has an SD of 6–10 edits from this alone. Seed noise is unmeasured and is at least that large.
- **Picking.** The lowest of 15 evaluations is expected to be 1.7 SD below the mean; the observed pick was 2.1 SD (0.21 pp). The best of 8 arms is optimistic by about 1.4 SD.
- **Sampling.** At 5%, the word-level standard error on 4,675 words is 0.32 pp. Allowing for errors clustering within sentences I estimate about 0.43 pp, so a val reading of 5.0% has a 95% interval of roughly 4.15–5.85%. On one model the two parity folds read 6.26% and 5.79%. FETTUCCINE Small reads 5.29 / 4.39 / 5.05% on val / public / private. Compute the trial-bootstrap standard error from per-trial edits before quoting mine.
- **What "≤ 5.0%" needs.** BIT-test minus BIT-val has an SD of about 0.6 pp. A selection-free 5.0% on val gives about even odds of ≤ 5.0% on test. For 80% confidence the selection-free val number must be about 4.5–4.6%, which is 210–216 edits. The offline bidirectional teacher is at 213. A confident "≤ 5%" claim needs the causal student to match its own teacher.

### 4.2 Protocol

1. **Report `FINAL_EMA.pt` only**, at an epoch count fixed before launch. `BEST.pt` may be logged, never quoted or deployed. If `best_from_parent_fallback` fires, `BEST` is the non-conversational parent; ignore it.
2. **Root the flagship on an unpicked parent.** vast3:606 starts from a `BEST.pt` that was picked on all of BIT-val, so its child inherits an unknown part of that pick. The flagship family in step 2 of the queue starts from S2 `FINAL_EMA.pt`, and vast3:606 stays as the `BEST`-rooted contrast that shows how much of the pick survives 14 epochs.
3. **Cross-fit every decode setting.** Length penalty, beam, CTC weight, reranker weights and commit thresholds are chosen on val-A (364 trials) and scored on val-B (349), then the reverse; the reported number is the pooled cross-fitted total. A setting is adopted only if it wins in both directions.
4. **Pre-register each arm before launch**: its hypothesis, the single number to be read, and the promotion rule. Default rule until seed SD is known: promote a separately trained arm over the incumbent only if `FINAL_EMA` endpoint beam 3 improves by **at least 13 edits** on all 713 (twice the SD of a difference at the measured checkpoint noise), with the same sign on val-A and val-B, no loss on the not-seen-sentence stratum, and both conversational gates intact. Once three seeds exist, replace 13 with twice the seed SD of a difference.
5. **Cap the looks.** At most 8 trained arms scored on BIT-val this week. When reporting the best of K arms, state K and the expected optimism (about 0.10 pp for K = 4, 0.14 pp for K = 8 at the measured checkpoint SD).
6. **Report strata every time**: unseen and rare words; sentences seen verbatim in training (81) against not (632); days 0–33, 34–38, 39–44; the two parity folds. A gain that sits only in the 81 seen sentences or only on days 39–44 is not promoted.
7. **Gate silence on counts.** "< 0.10 false words per minute" on 40.9 minutes means ≤ 4 false words. The current pass is 3 words, whose exact 95% interval is 0.015–0.21 per minute. A model whose true rate equals what was observed would fail the gate about 18% of the time on equivalent data, and one at twice the limit would pass about 9% of the time. Require the gate on every seed, and report the count and interval, not just the rate.
8. **Report the listening test with its denominator.** Zero leaks in N listening turns bounds the leak rate at 3/N with 95% confidence. State N.
9. **Report the conversational costs beside the gates**: missed turns (now 39 of 713), extra turns (21), and mid-pause splits (40 of 60 at 3 s). A flagship that is quiet in silence because it wakes less is trading one error for another.
10. **T12 is a replication, not a tuning set.** One run, T15's frozen hyperparameters, `FINAL_EMA`, reported whatever it shows.
11. **BIT-test is opened once.** Before it, commit the checkpoint hash, decode configuration and an empty results table. Open it after the T12 replication, and publish the result regardless of outcome. Expect BIT-test within about ±1.2 pp of the selection-free BIT-val number.

---

## 5. Ranked queue

Throughput used below, measured: Small is about 225–231 s per epoch on the vast3 5090 (micro-batch 8) and 569 s on the pc 4070 (micro-batch 4). "Tier-0" is the triage evaluation on `FINAL_EMA`: `eval_ood_rerank_ilme_mbr.py --val-only` (beam 3, beam 8, second pass, oracle, strata), `eval_causal_streaming.py` at 320 ms beam 3 with `confla3_075_hyst015`, and `eval_conversational_streaming.py --suites pure_silence,uncued_single`. I estimate about 1.5 h on the 5090 and about 3 h on the 4070; the conversational part was 57 minutes on vast3 with more suites than this. "Tier-1" adds the multi-turn and listening suites, about 13 h on the 5090, for finalists only.

**Already in flight (no new GPU time).**

- pc:793, CTC sweep: read by the rule in 3b. Expected null. With CTC scoring on, each arm is taking well over the 10 minutes of the baseline arm, so the job will overrun its 25-minute estimate.
- vast3:606, 14-epoch T15-aug Conv-FT from `BEST`: pre-registered expectation for its `FINAL_EMA` is 277 edits (268–288) and ≤ 4 silence words. If its launcher runs the full listening suite, vast3 is blocked for about half a day; moving that suite behind step 2 is worth the parent's attention.

**1. Selection-free reference (pc, about 0.6 GPU-h, evaluation only, as soon as pc:793 ends).**
Score S2 T15-aug `FINAL_EMA.pt` (on Drive at `gdrive:BIT/paper1/checkpoints/sirloin_v3_stationary_rehearsal_s2_nokd_t15aug_small_s42/`) with the breakdown and the 320 ms beam 3 streaming evaluator.
- Reading: this is R0, the honest non-conversational reference. I expect about 272.
- Whatever R0 is, stop quoting 5.58–5.60% as the causal number and quote R0.
- If R0 ≤ 265, my selection estimate is too pessimistic: lower every expectation in this memo by the difference. It does not change which runs are launched.

**2. Flagship seeds and soup (vast3, about 9 GPU-h).**
Three runs of the exact vast3:606 launcher, seeds 42, 43 and 44, changing only the seed, the output name and the parent, which is S2 T15-aug `FINAL_EMA.pt` for all three. Every other flag stays as in `ops/paper1/run_vast3_v3_stationary_s2conv_t15aug_14ep.sh`: 14 epochs, `--eval-every 2 --ema-decay 0.998`, learning rates 3e-5 / 1.5e-5 (LoRA) / 3e-6 (day) / 1e-6 (floor), 2 warm-up epochs, `--length-bucket-mult 4 --bucket-token-norm mega --bucket-ctc-norm batch`, `--dual-mask-bidir-prob 0.01`, conversational mix 0.15 / 0.10 / 0.05 (mid-pause, two-turn, long silence), `--silence-ctc-weight 0.20`, audio rehearsal probability 0.25, weight 0.65, CTC weight 0.0, stretch 1.3–2.3, SpecAugment 10 / 25, noise 0.12, no pads, `--conv-max-wer-regression 0.002 --save-eval-snapshots`.
- Cost: 0.9 h training plus 1.5 h tier-0 per run, then one soup (uniform average of the three merged `FINAL_EMA` weights; needs a short new script) with tier-0.
- The seeds have no kill gate. They measure the seed SD of the last stage, the silence count on three models, and the second-pass gain on three models.
- The flagship is the soup if the paired trial bootstrap of (soup − mean of its three members) has a 95% interval below zero, the soup is not worse on either fold, and it has ≤ 4 silence words. Otherwise the flagship is seed 42. The soup is compared with its own members on the same trials, so seed noise cancels and the 13-edit rule for separately trained arms does not apply.
- vast3:606 is not a candidate. If it beats the mean of the three by 13 edits or more, record that the picked parent carries something real; the protocol still keeps the unpicked family.
- Expected: seed SD 4–8 edits; soup −2 to −8.

**2b. Full-chain seed on colab2 (A100, 20–28 GPU-h by my estimate; 0 h if the balance does not cover it).**
`ops/paper1/run_colab_v3_stationary_rehearsal_2stage.sh` with seed 43 and new run names, then the step-2 stage on its S2 `FINAL_EMA`. Training is 13.1 h at the 5090's speed (180 + 30 epochs at 225 s); the A100 figure is unmeasured.
- Why: step 2's seeds share one S1 and one S2, so they understate the spread. A full-chain seed is the only measurement of the noise that the BIT-test transfer and every cross-run comparison depend on.
- Before launch: make the launcher copy `LAST.pt` to Drive periodically. It currently excludes `LAST.pt`, so a session cap would lose the run.
- I could not see the compute-unit balance; the last recorded figure is 2.41 CU on 2026-10-23. If it does not cover about 30 A100-hours, colab2 trains nothing, and its G4 runtime is used only for overflow tier-0 evaluations, which are short and restartable.

**3. T12 All-24 chain (pc, about 20–35 GPU-h; start as soon as step 1 frees the pc).**
The mission requires the port, and it is the longest serial item, so it starts on day 0.
- S1: the stage-1 command of `run_vast3_v3_stationary_rehearsal_2stage.sh` with `--dataset-preset t12`, the T12 cache and alignments, teacher `t12_all24_small_frontier_s42` (on Drive), `--day-identity-dropout 0.10`, `--word-splice-prob 0.25`, `--micro-batch-size 4`, and no T15-only listening material. 180 epochs. These T12 changes are the ones the Opus consult listed; I did not re-derive them.
- Then the S2 and conversational stages with T15's frozen flags, `FINAL_EMA` only, tier-0 once.
- Time is unmeasured for T12. At T15's 569 s per epoch S1 would be 28 h; T12 trials are shorter, so I expect 17–24 h for S1 and 4–8 h for the later stages.
- Kill gate, plumbing only: if S1's last three greedy evaluations are all above 15.4% (the upper edge of the existing T12 Small causal v2g plateau; its lowest was 14.79%), report "v3-Stat does not transfer" as the result. Do not tune on T12 val.
- What it can show: with 440 trials the standard error is near 0.9 pp, so the port can replicate behaviour (silence count, second-pass gain, gap to the teacher) but cannot resolve a WER change under about 1.5 pp. Whether T12 has real silence recordings for the silence gate I did not verify.

**4. End-of-turn second pass as a product decision (about 1 GPU-h plus device time).**
The offline numbers come free with steps 1 and 2. Still needed:
- the gain re-measured in `uncued_single` with the model's own turn ends, on the three seeds;
- the user's decision on the 450 MB ceiling and on the wording, for example "L = 0 live text, one revision about 134 ms after the turn ends".
- Adopt only if the gain is at least 10 edits on all three seeds and extra turns do not rise.
- Expected: −10 to −25 offline, less with self-detected turn ends.

**5. Medium.en, one gated shot (vast3, 60–70 GPU-h if it runs to the end).**
Gates in order; stop at the first failure.
- **Device gate, no GPU.** With the new Metal kernels: (a) quantise the existing Small flagship to W4 and score BIT-val; continue only if the loss is ≤ 0.15 pp. (b) Load Medium-shaped weights at W4 and measure peak RAM and the second-pass time; continue only if the user accepts both.
- **Smoke, about 0.3 GPU-h.** One epoch with the recipe in 3a. Continue only if memory fits, the Small teacher loads beside the Medium student, and the epoch takes ≤ 16 minutes (otherwise S1 alone exceeds 48 h). If 32 GB is the only failure, the A100 is the fallback host, subject to the balance in 2b.
- **Matched-epoch gates against Small's S1 curve** (greedy, same evaluator; Small read 8.79% at epoch 49, 7.74% at 59, 6.59% at 89, best 6.18% at 109, last 6.70%). Kill if Medium is more than 0.45 pp worse than Small at both epoch 49 and epoch 59 (above 9.24% and 8.19%), or if it is not at or below 6.59% at epoch 89.
- If it survives: S2 and the conversational stage with the Small flags, `FINAL_EMA`, tier-0, and it must beat the Small flagship by the 13-edit rule to replace it. A Medium flagship then also needs a T12 Medium chain, which does not fit the week.

**Machine timeline.**

| Day | vast3 (5090, shared with `scg`) | pc (4070) | colab2 | Phone / CPU |
|---|---|---|---|---|
| 0 (Sat) | 606 trains and evaluates | 793 finishes; step 1 (0.6 h); T12 S1 starts | check balance; if enough, 2b starts on the A100 | Small W4 loss; Medium W4 RAM |
| 1 | step 2: seeds 42, 43, 44, then soup | T12 S1 | 2b S1 (resumed across sessions) | soup script; second-pass RAM decision |
| 2 | Medium smoke; if gates pass, Medium S1 starts | T12 S1 ends; T12 later stages + tier-0 | 2b S1 ends; S2 + last stage | |
| 3–4 | Medium S1 (gates at epochs 49, 59, 89), or idle if killed | step 4 stream evaluation | 2b tier-0 on the G4 | |
| 5 | Medium S2 + conversational stage + tier-0 | optional: the T15-aug S2 command with rehearsal off (4.8 h training), the missing control for the rehearsal claim | G4: overflow tier-0 | |
| 6 | tier-1 listening suite on the chosen flagship (13 h) | T12 tier-1 if needed | | freeze hash and decode config |

Totals if everything runs: vast3 about 95 h, pc about 45 h, colab2 20–28 A100-hours or none.

**Do not run this week:** any MWER or SimPO variant; CTC fusion beyond pc:793; more rerankers or phase averaging; beam 8 for the device; LS-360/960; Turbo; anything aimed at day 41.

---

## 6. What I would ask the user to decide

1. **Is an end-of-turn revision inside the "strictly causal" claim?** It is the only replicated gain and it decides whether 5.4–5.8% or 5.7–6.1% is the realistic headline.
2. **Is 5.0% the claim, or is "causal, on-device, conversational, level with offline Small" the claim?** The second is supportable now. The first needs a val number near the teacher's to be safe on BIT-test.
3. **May the RAM ceiling rise?** The second pass needs about 4 MB more; Medium needs several hundred.
4. **Is vast3's ban lifted, and what is the Colab balance?** Without vast3 the week does not fit. Without the balance, colab2 gets no training.

---

## 7. Not verified

- pc:793's CTC arms (only the weight-0 arm had finished) and vast3:606's results (training had just started).
- Any streaming number for S2 T15-aug `FINAL_EMA`; "about 272" is inferred from the run's greedy plateau.
- Whether the in-training evaluations use EMA or raw weights.
- Medium.en in this codebase: nothing was run. Memory fit, time per epoch and cross-size teacher loading are read from code or estimated.
- Device figures: the Small numbers come from the comparison table's M5 Pro bench of the v2d package, not from the phone or the v3-Stat flagship. All Medium and Turbo figures are arithmetic from parameter counts and layer ratios. That the table's "Pass-2 turn reviser" is the same operation as the evaluator's same-weights second pass is my reading.
- The large-v3 token at id 50361, and the Whisper-paper size comparison on LibriSpeech, are from memory.
- Trial-clustered standard errors are my estimate (design effect about 1.8), not computed from per-trial edits.
- T12 epoch time, T12 silence material, A100 throughput and the Colab compute balance.
- Wairagkar's extra trials: the count comes from project notes; the files are not on disk and I did not look for them.
- WER on the 81 verbatim-seen sentences against the other 632 was not computed; I only counted the sentences.
- How the conversational evaluator's reviser is enabled, and whether it matches the offline second pass.
