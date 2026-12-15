# OOD ideas for strictly-causal T15 decoding below 5.0% (SIRLOIN, All-45)

9 December 2026. Research report, read-only on code. No model was run, nothing was queued, no file other than this one was written. Every proposed experiment is `--val-only`; BIT-test stays locked.

Tags used throughout:

- **[L]** a number read from a local artifact in this session (file named).
- **[S]** a citation I found by web search in this session (link in Sources). Numbers from abstracts or search summaries are marked as such; I did not open full PDFs.
- **[R]** a citation from memory, not re-verified today. Treat any number attached to it as approximate.
- **[H]** my hypothesis or estimate. Not measured.

One edit is 0.021 pp (4,675 words). Student 6.10% = 285 edits; teacher 4.56% = 213; 5.0% = 234 edits, so the target is **−51 edits**.

---

## 0. Bottom line

1. **The road below 5.0% runs through the rare-word tail, not the causal mask.** The mask gap is 72 edits in total. Words seen fewer than 5 times in training hold about 180 of the student's 306 edits (pre-Conv-FT greedy decode, not the 285-edit headline) [L]. No backbone swap touches that.
2. **"98.5% ranking errors" is not the same as "easy to re-rank".** On the trials the model gets wrong, the reference is a median 2.7 nats behind the top hypothesis (15× less likely), and 3.8 nats (46×) when an unseen word is involved. Only a quarter of wrong trials are within 1.3 nats [L]. Re-weighting existing scores will flip a minority. Moving the rest needs new evidence or new lexical knowledge.
3. **Every N-best number in the brief comes from the frozen offline Base checkpoint** (6.44%), not the causal Small student [L]. The student's beam-3 gain is only −0.06 to −0.34 pp. Re-measuring the oracle and margins on the student is the first experiment, before any ranking work.
4. **The two ideas I would bet on teach the model words it has never decoded:** synthetic latents for unseen text with discriminative training on held-out confusions (ideas 5 + 1), and an interleaved phoneme scratchpad whose phoneme-to-word step is trained on text alone (idea 6). Both are high-variance. Each has a one-day test that can kill it.
5. **The third bet buys the teacher's context with the causal weights:** an "echo" re-read at the endpoint (idea 7). It has zero input lookahead, but it is not single-pass, and it is a variant of the same-weights replay the project has already instrumented.
6. **Do first, because it is nearly free:** zero-training rerankers on the student's own N-best, led by multi-view self-ensembling with MBR consensus (idea 8).
7. **Four seed directions are mostly mirages for BIT-val:** audio-manifold alignment as a regression target, gradient-based test-time training, backbone swaps (Moonshine, TDT, DSM, Mamba), and NAR/diffusion refinement. Reasons and salvageable parts are below.
8. **Honest ceiling.** Illustrative arithmetic, not a forecast:
   - Single-pass: one lexical bet at mid-range (−30 edits) plus a day-41 fix (−5) gives 250 edits, 5.35%.
   - Endpoint-finalised: adding both endpoint methods at mid-range (echo −20, rerankers −14, which overlap) gives at best 216 edits, 4.6%.

   Every term has a probability well under one, and the measured noise floor is about 9 edits per evaluation [L]. Single-pass below 5.0% needs a lexical bet to land at the top of its range, or both to land together.

---

## 1. Facts that constrain every idea

| Fact | Value | Source and caveat |
|---|---|---|
| Student errors by training frequency | unseen ≈ 126 edits, 1–4 ≈ 54, 5–19 ≈ 51, 20–99 ≈ 38, ≥ 100 ≈ 37 (of 306) | [L] earlier Fable consult §1.3; pre-Conv-FT greedy, not the headline decode |
| N-best oracle | beam 8: 2.52%; beam 20: 1.80% | [L] `stage1_ab_decoding.md`; **offline Base**, whole-sentence oracle |
| Unseen-word tokens in N-best | top-1 67.9% → beam 8 87.8% [83.6, 91.5] | [L] same file; offline Base |
| Teacher-forced margin on wrong trials | median −2.73 nats, p75 −1.28; unseen: median −3.82, p75 −2.22 | [L] same file |
| Phoneme probe on `z_adapter` | PER 13.3% common vs 44.1% unseen; true phoneme in top 2 at a substitution: 56% vs 35% | [L] same file; a linear head, so a lower bound on the information present |
| Clean linear latents, oracle timing | 5.13% overall; unseen 34.7% → 23.2% (108 → 72 errors of 311) | [L] `stage1_cd_latent_raw.md` |
| Same generator, sampled durations | 14.70% overall, unseen 41.5% | [L] same file |
| Generator fit | R² 0.20 pooled; 0.28 common, 0.165 held-out words | [L] same file |
| Real minus the linear-phoneme mean (raw space) | still decodes at 27.4%; the linear part alone gives 19.8% | [L] same file |
| Already tried: phoneme-CTC N-best rescoring with the aux head | beam 5 alone −0.49 pp; adding the CTC score gave no further overall gain | [L] SpeechCortexGen notes (`aux_ctc_rescore.md`) |
| Already tried: adapter-frozen decoder LoRA on raw-space synthetic trials (offline Base) | 6.46 → 6.14%, replicated on a second machine (6.16% vs 6.40% real-only); unseen 34.7 → 34.4% | [L] SpeechCortexGen notes |
| Noise floor | SD 0.19 pp (9 edits) across consecutive evals; best-of-N selected on the reported set | [L] earlier Fable consult §1.2 |
| Day 41 | teacher 5 edits, student 21, on 66 words and 11 trials | brief (D0) |

Three readings of this table matter later.

- **The 23% unseen-word error on clean latents is a bound, not an isolation.** The generator is worse on rare contexts (R² 0.165 vs 0.28), so those 72 remaining errors mix generator degradation with decoder-side failure. What the row supports: at most about two thirds of the offline Base model's unseen-word errors are downstream of the latent, and at least one third come from the evidence itself.
- **The generator leaves decodable information unmodelled.** In raw space, real minus the linear mean still decodes at 27.4% (the linear part alone gives 19.8%). In latent space the fit explains R² 0.20 of the variance. A decoder trained on generated trials sees only the modelled part of the real code.
- **Decoder self-attention and feed-forward weights are frozen Whisper** (LoRA sits on encoder self-attention and decoder cross-attention K/V; brief §2). The decoder's language model is therefore native English. The bias toward training words lives in the encoder and the cross-attention read-out, not in a fine-tuned internal LM.

---

## 2. The ideas

### Idea 1. Sequence-level discriminative training on the model's own N-best (MWER, sequence-DPO, GRPO)

**Mechanism and citations.**
- MWER minimises expected word errors over an N-best list, interpolated with cross-entropy [S: Prabhavalkar et al. 2018, arXiv 1712.01818].
- GRPO with rule-based WER rewards on LLM-based ASR reports up to 18.4% relative WER reduction [S: arXiv 2509.01939, abstract], and a second group reports the same family of rewards [S: arXiv 2509.18569].
- Sequence-DPO is the natural fit here. For each trial it takes the pair (reference, top wrong hypothesis) and pushes the teacher-forced margin up, relative to a frozen copy of the model. That margin is exactly the quantity `diag_stage1_decoding.py` already measures.

**Honest upside.** Published MWER gains over a converged CE model are single-digit percent relative [R]. At 6.10% that is 0.2–0.5 pp before the data problem below. My estimate: **0 to −8 edits** with training-set N-best, **−8 to −20 edits** (0.15–0.4 pp) with held-out confusions [H]. It beats hyperparameter tuning because it optimises the measured failure (ranking) directly, at zero inference cost.

**Critique.**
- **Memorisation trap.** The model has seen 8,072 sentences for 400+ epochs. In eval mode its training-set N-best is nearly error-free, so MWER, DPO and GRPO get almost no gradient there. GRPO is worst: most sampled groups have zero reward variance.
- **Where held-out confusions can come from**, cheapest first:
  1. Train trials decoded under heavy augmentation. Cheap, but the confusions are augmentation artefacts.
  2. Synthetic latents of unseen text (idea 5). Unlimited, but carries the generator's domain gap.
  3. The Wairagkar trials, which the model never trained on. These are real, but CE on them helps too, so the control must be CE-only on the same trials. The recorded 5,617-trial overlap with B2T '25 must be excluded by feature hash first.
  4. K-fold cross-fitting. Cleanest, and costs K extra trainings.
- **Margins are large.** A median 2.7-nat deficit will not move with a light fine-tune. Expect gains only in the quarter of wrong trials within about 1.3 nats.
- **Label noise.** References are the cued sentences. A discriminative loss punishes the model hard on trials where the participant deviated from the cue [R].
- **The oracle may not exist in the student.** Its beams look narrow (beam-3 gain −0.06 pp before Conv-FT).

**`L = 0` and ANE.** Training-only. Zero bytes, zero ops, single-pass. No constraint is touched.

**One-day experiment.**
1. Measure the N-best headroom on the **causal Small Conv-FT** checkpoint. `scripts/diag_sirloin_v3.py --suites d1_decode` already records the student's top-8 finished hypotheses, top-8 oracle edits and the reference NLL per trial. The teacher-forced margin, the frequency bins and beam 20 need a small extension or a post-hoc join on its per-trial output. (`diag_stage1_decoding.py` loads the offline model; I did not confirm it loads the causal one.) Gate: beam-8 oracle at least 100 edits below top-1 and at least 85% model errors. If the oracle gap is under 50 edits, stop all ranking work.
2. Dump beam-8 N-best on the training trials in eval mode and under training augmentation. Record the share of trials with a wrong top-1 (the confusion yield). Under 3% in eval mode confirms the trap.
3. If the gate passes: a 10-epoch sequence-DPO continuation of the causal Small student (cross-attention LoRA plus the top two encoder layers) on the best available held-out confusions, against a CE-only continuation of the same length and data. Read out the median wrong-trial margin and paired word-level discordance on val-A, then val-B. **Keep only if net ≥ 10 edits on each half** (McNemar on discordant words) and the common-word bin does not regress by more than 5 edits.

**Verdict.** Real, capped, and dead on arrival if fed training-set N-best. SpeechCortexGen's stated next step already lists confuser-margin fine-tuning; what this section adds is where the confusions have to come from. It becomes a bet only inside idea 5.

---

### Idea 2. TTS-grounded audio-manifold alignment

**Mechanism and citations.** Synthesise audio for the training sentences, warp it to the neural phoneme boundaries, and pull the causal neural encoder toward Whisper's audio representations so the decoder's native open-vocabulary spelling transfers.
- The best precedent is MONA: cross-modal contrastive losses (crossCon, supTcon) build a shared latent space for silent EMG and audio, which lets audio-only LibriSpeech train the shared model. Silent-EMG WER went from 28.8% to 12.2% with LLM rescoring on top [S: Benster et al. 2024, arXiv 2403.05583, abstract].
- Whisper embeddings linearly predict cortical activity during speech production, with motor regions best matched by the encoder's speech embeddings [S: Goldstein et al. 2025, *Nat Hum Behav*].
- BrainWhisperer and the brief's FETTUCCINE already feed neural features into Whisper's encoder blocks [S: arXiv 2603.13321; FETTUCCINE is from the brief, I found no paper under that name].

**Honest upside.** As a regression or contrastive **target**: −5 to +10 edits, meaning it can hurt [H]. As **conditioning for the generator** in idea 5: indirect, through a better generator.

**Critique.**
- **The lexicon is already there.** The decoder's language model is frozen Whisper. What fails on unseen words is the evidence and its read-out, and audio alignment does not add neural evidence.
- **Whisper encoder states are a non-causal target.** They are bidirectional over 30 s. Regressing a causal frame onto them repeats the lag-0 hidden-KD problem the project already suspects.
- **Wrong physical variable.** Speech motor cortex encodes articulator kinematics more strongly than acoustics [S: Chartier et al. 2018, *Neuron*; a companion study is summarised that way in search results]. T15's timing is slow and dysarthric (median phoneme 300 ms, about 0.9 s of silence between words [L: project notes]). TTS timing has to be thrown away and replaced by forced-alignment boundaries from an aligner whose PER is 0.25–0.78 on the late days [L].
- **MONA had real parallel audio** for part of its data. T15 has none.
- **Modality gap.** Contrastive alignment typically leaves the two modalities in separate cones [R], so "interchangeable for the upper stack" is the exact property that tends not to hold.

**What survives.**
- **TTS as generator conditioning.** Replace the one-hot phoneme regressors in `LatentLinearGenerator` with warped TTS features from Whisper's static (conv-stem) layer. They carry coarticulation and stress that one-hot phonemes lack, and Goldstein et al. show that this family of features predicts motor-area activity.
- **supTcon needs no pairing.** It only needs frame-level phoneme labels in each modality, which exist. That makes a MONA-style co-training run feasible later if the probe below is encouraging.

**`L = 0` and ANE.** Training-only in every variant. Zero bytes. The audio stem is not shipped.

**One-day experiment.** Refit the latent generator with warped TTS features as regressors, on the same folds, with the same held-out 96 words. Compare held-out-word R² (now 0.165) and the frozen-model read-out in the `timed` and `sampled` conditions, paired by trial. Add one `TTS-timed` condition: durations taken from TTS, scaled to T15's rate, with the fitted pause model. **Keep if held-out R² rises by ≥ 0.03 and the sampled read-out falls by ≥ 1 pp overall with a CI excluding 0.** Otherwise the audio manifold has nothing to add here.

**Verdict.** Kill as an alignment target. Keep as a one-day generator ablation.

---

### Idea 3. Preparatory motor dynamics, fast weights and test-time training

**Mechanism and citations.**
- TTT layers make the hidden state a small model updated by a self-supervised step per token [S: Sun et al. 2024, arXiv 2407.04620]. Titans adds a learned long-term memory written at test time [S: arXiv 2501.00663]. Gated DeltaNet combines gating with a delta-rule state update [S: arXiv 2412.06464].
- In speech BCI, a one-gradient-step-per-trial adaptation over time-masked views improved a CTC decoder on Brain-to-Text '24 [S: Feghhi et al. 2025, arXiv 2507.02800]. Adversarial session alignment improves unseen-session error [S: ALIGN, arXiv 2603.18299]. Unsupervised recalibration with Procrustes alignment held for a month in cursor control [S: Wilson et al. 2025, *Nat BME*].
- Planning signals exist: middle precentral gyrus shows sustained sequence-planning activity before articulation [S: Liu et al. 2025, *Nat Hum Behav*], and the project's own analysis found 55b carrying phoneme information about 150 ms before ventral 6v [L: project notes].

**Honest upside on BIT-val.** Day 41 is the whole prize: at most 16 edits (0.34 pp), on 11 trials. Realistic: **0 to −10 edits** [H].

**Critique.**
- **Zero-label adaptation is dominated on known days.** Every val trial comes from a day with its own supervised input map. An unsupervised fast-weight update cannot beat a map fitted with that day's labels. TTT pays off on future, unseen days. That matters for an always-on device, but BIT-val does not measure it.
- **First and second moments are already pinned.** The released features are z-scored over the trial and the previous nine [L]. Running normalisation has nothing left to fix.
- **Day 41 is not shown to be drift.** The teacher reads the same inputs with 5 edits. Day 41 has the shortest words of any 2025 session (520 ms) [L], which points to speaking rate interacting with the causal front-end. Day 39 also has short words and its errors are mostly shared with the teacher, so rate is a hypothesis, not a finding. Two tests discriminate:
  - time-stretch day 41's input by 1.25× and 1.5×, which separates rate from everything else;
  - graft the teacher's day-41 map into the student, which separates map drift.

  Both exist in `scripts/diag_sirloin_v3.py` (`d3_phase_stretch`, `d2_bidir_day41`).
- **The pre-acoustic lead is not free lookahead.** `L = 0` is defined in neural time, and the model already sees all four arrays. A causal convolution already uses 55b's earlier information when it reads 6v. I could not verify the brief's "100–350 ms" figure by search.
- **No backward pass on the ANE.** Gradient TTT through a 244M model is a CPU job and far outside a 320 ms chunk. Forward-only delta-rule states are expressible as stateful Core ML ops [R], but they would replace pretrained Whisper blocks with layers trained from scratch on 8,072 sentences.

**Constructive alternative: causal rate normalisation ("neural VTLN").**
- If the stretch test helps, estimate one rate factor per session from earlier trials (the model's own emitted word durations), and resample the input by zero-order hold or linear interpolation. Upsampling needs no future frames.
- Pair it with the wider training warp range (0.55–1.25) the earlier consult proposed.
- For future days, a closed-form covariance alignment per array (Procrustes on the 128-channel blocks) gives a forward-only, CPU-only initial day map.

**`L = 0` and ANE.** Rate normalisation is strictly causal and single-pass. Encoder cost scales with the factor (1.5× on fast days). The 2,560-position cap then covers 34 s of raw input. Closed-form alignment is four 128 × 128 eigendecompositions on CPU.

**One-day experiment.** Run the two existing suites on days 36, 39, 41, 43 and on 37, 38, 40 as controls. Decision table:
- Stretch recovers ≥ 8 of the 16 day-41 edits and does not break the control days: build rate normalisation.
- The map graft recovers ≥ 8: anchor day maps to the teacher.
- Neither: day 41 is a mask or capacity effect, and idea 7 is the only lever.

With 66 words, treat anything under 8 edits as noise.

**Verdict.** Kill gradient TTT and backbone-level fast weights for this paper. Keep rate normalisation behind its gate, and keep closed-form alignment for the deployment story.

---

### Idea 4. Next-generation streaming ASR backbones

**Mechanism and citations.**
- CarelessWhisper turns Whisper causal with LoRA on encoder and decoder using weakly aligned data [S: arXiv 2508.12301]. U2 Whisper adds a CTC head for streaming partials and lets the Whisper decoder rescore at endpoints [S: arXiv 2506.12154]. SIRLOIN is already this family.
- Moonshine v2 uses sliding-window self-attention for bounded time-to-first-token [S: arXiv 2602.12241]; its window includes lookahead frames.
- Delayed Streams Modeling is a decoder-only model over time-aligned streams; the released STT models are about 1B parameters at 0.5 s delay and 2.6B at 2.5 s [S: arXiv 2509.08753 and the Kyutai repository, via a fork listing].
- Mamba encoders beat a causal Transformer by about 5% relative in one self-supervised speech study [S: arXiv 2506.12606, 15.77 vs 16.66 WER].

**Honest upside.** About zero edits from any swap [H]. These architectures solve time-to-first-token, long-form memory and compute. SIRLOIN's errors are 96.9% substitutions concentrated in rare words, with one deletion in 306 edits [L].

**Critique.**
- **The pretrained decoder is the asset.** A transducer (FastConformer-TDT) has a small prediction network and a weak internal LM by design [R]. With no external LM allowed, that is a step backwards.
- **Size.** Whisper-large-v3-turbo is about 809M parameters and Parakeet-TDT about 600M [R]. At W8 both exceed 450 MB. DSM is larger still.
- **Built-in delay is lookahead.** DSM's text stream trails the input by 0.5 s or more. Moonshine's window looks ahead.
- **DSM needs word timestamps** to pre-align streams. T15 has forced alignments of uneven quality.
- **Cost of a swap.** Each discards the teacher warm start and the entire Core ML pipeline, and none can be falsified in a day.
- **R2L rescoring** needs a right-to-left decoder. Whisper has none, and 8,072 sentences will not train one.
- **NAR or block-diffusion refinement** repairs alignment and derailment. Nothing derails here (maximum 5 edits per trial). The project's own diffusion work found decoding order worth about 0 and one revision round worth −1.1 pp at 22–25% WER [L: project notes].

**What survives.**
- **An offline teacher has no size limit.** Whisper-Medium or the turbo encoder can be used as teacher only.
- **Ensembles are large in this field.** BIT's end-to-end model goes from 11.06% to 7.76% with an ensemble [S: arXiv 2511.21740]. A 2026 preprint reports closed-loop WER falling from 33.7% to 26.0% with deep ensembles, and proposes test-time-augmentation pseudo-ensembles with one decoder [S: bioRxiv 2026.06.02.729705, abstract]. Distilling an ensemble of teachers into the causal student is not OOD, but it raises the ceiling the student is chasing. The earlier consult already lists it.

**`L = 0` and ANE.** Covered above: the swaps fail on size, delay or both.

**One-day experiment.** None worth a day. If one is wanted: decode the existing teacher seeds as a logit ensemble on BIT-val to learn what a better teacher is worth. **If a three-seed ensemble is not at least 15 edits better than the single teacher, skip ensemble distillation.**

**Verdict.** Kill every on-device swap. Keep a bigger or ensembled offline teacher.

---

### Idea 5. Closed-loop hard-negative latent synthesis (with idea 1 inside it)

**Mechanism and citations.**
- Generate `z_adapter`-space trials for text the participant never attempted (the 60,000-sentence corpus with 24,966 train-rare words).
- Decode them with the current model and mine the confusions.
- Fine-tune with CE plus a sequence-DPO or MWER term on those confusions, then regenerate around the words still failing.
- Because the text is unseen, the N-best lists contain real ranking errors, which removes the memorisation trap of idea 1.
- Precedents:
  - TTS-generated audio for rare words is established in ASR. One Whisper study reports test-set WER falling from about 31% to about 12% after fine-tuning on 10 hours of TTS audio built around the target rare words; two versions of the paper give slightly different figures [S: arXiv 2509.09196, 2509.09197].
  - Willett et al. 2021 trained their handwriting decoder largely on synthetic sentences built by rearranging recorded character snippets [S for the paper; the snippet method is R].
  - A 2026 survey says speech BCI augmentation is still mostly noise and windowing [S: arXiv 2603.12296]. I found no published phoneme-conditioned intracortical generator, so this is open ground.

**Honest upside.** This is the only idea that can add lexical coverage at the scale of the tail. The bound from §1: at most about two thirds of unseen-word errors are downstream of the latent. If half of that share transfers to real data, the result is **−15 to −45 edits (0.3–1.0 pp)**. I put the probability of ≥ 15 edits near 30% [H]. It applies to the teacher too, which is how the 4.56% ceiling itself could move.

**Critique.**
- **It contradicts the project's own gate, and that has to be faced.**
  - Stage 1a fixed a rule before measuring: if linear phoneme error at `z_adapter` differs by less than 15 pp between unseen and common words, z-space synthesis is viable. The measured gap was +30.8 pp, so the gate returned NO-GO [L].
  - That gate measured where the evidence fails (upstream of the latent).
  - Stage 1d measured a different thing: how the frozen model responds to clean latents.
  - Both can be true. Part of the unseen-word failure is upstream and z-space synthesis cannot touch it. Part is downstream and it can.
  - Pursuing z-space after a NO-GO needs a new rule fixed in advance (below), not a reinterpretation of 1a.
- **The generator leaves part of the code unmodelled.** The residual it ignores still decodes at 27.4% in raw space, and latent R² is 0.20. The decoder may learn a separate pathway for clean synthetic input that never fires on real trials.
- **Transfer to unseen words has not been seen once.** The adapter-frozen pilot's −0.32 pp replicated on a second machine, but it came from common and 1–4-count words. Unseen-word error moved from 34.7% to 34.4%.
- **Durations dominate.** The read-out is 5.1% with oracle timing and 14.7% with sampled durations.
- **Realistic noise destroys the read-out.** At `a = 1.0` the sampled read-out is 36%.
- **Encoder drift.** The unfrozen adapter drifted after one epoch in the raw-space pilots.
- **Zero-external-LM grey zone.** Training on 60,000 generic sentences puts lexical and some language-model knowledge into the weights. That is training data, not an external LM at inference, but the paper should say so in plain words.

**`L = 0` and ANE.** Training-only. Zero bytes. Single-pass.

**One-day experiment: the oracle-lexicon upper bound.** Fix this rule before running.
1. From the 60k corpus, take only sentences that contain word types which are unseen in training and occur in val-A references. The carrier sentences are new; no val sentence is used.
2. Synthesise latents with the current `LatentLinearGenerator`, sampled durations, `a = 0.25`.
3. Fine-tune with the adapter frozen and decoder cross-attention LoRA, 6 epochs, synthetic share ≤ 15%, KD on real trials only. The control is the same run without synthetic trials.
4. Read out real val-A unseen-word errors (paired), with val-B as the untargeted control.

This is a diagnostic with deliberate vocabulary leakage. It is never a reportable number, and its checkpoints must be discarded: the locked split shares sessions and probably vocabulary with val. **Rule: if targeting the exact missing words recovers fewer than 12 of the roughly 55 unseen-word errors on val-A, generic synthesis cannot work and the z-space line stops.** If it recovers 12 or more with common words within +3 edits, run the generic version and report on val-B. Run the same test once in DayInput-canonical raw space, and go on with whichever space passes.

The test runs on the offline Base harness, where the generator and the pilots live. A pass there does not establish the effect on the causal Small student. The student run is the step after it.

**Verdict.** Top bet, on the condition that the upper bound passes. The discriminative term is an add-on to it, not a separate project.

---

### Idea 6. Interleaved phoneme scratchpad with a text-trained phoneme-to-word step

**Mechanism and citations.**
- Change the decoder's output format so each word is preceded by its phonemes, written as ordinary text tokens: `K AH N G R AE CH AH L EY SH AH N Z → congratulations`.
- The neural-to-phoneme step is compositional: every phoneme occurs thousands of times in the 8,072 sentences.
- The phoneme-to-word step runs in the decoder's self-attention over its own phoneme tokens. That makes it learnable from text alone (any corpus plus a pronunciation dictionary), with no neural data and no generator.
- Train that step with noisy phonemes drawn from the model's own confusion matrix.
- Cross-attention stays on, so neural evidence still arbitrates.
- Precedents:
  - LLM-P2G splits ASR into speech-to-phoneme and an LLM phoneme-to-grapheme step. It trains with noisy-phoneme augmentation (DANP) and marginalises over the top-K phoneme hypotheses (TKM) [S: Ma et al. 2025, arXiv 2506.04711]. Sampling-based follow-ups exist [S: arXiv 2512.18371, 2604.09332].
  - MAS-BIT reports 3.6% on the Brain-to-Text '25 public test set without ensembling or external LM rescoring, using a neural agent, a phonetic agent on soft phoneme posteriors, and an arbitration agent with direct neural access [S: arXiv 2611.29457; abstract-level, numbers unverified]. That is the same factorisation at audio-LLM scale.
  - The project's own history: the phoneme-supervised arm recovered 26.8% of novel words against 5–8% for phoneme-free arms [L: project notes].

**Honest upside.** It targets the error type the model is worst at. In the student's decode, 31% of wrong output words are outside the training vocabulary and 11% are not English words ("contagulations", "ualogy") [L]. Those are spellings whose sound is roughly right and whose lexical identity is lost. Estimate: **−15 to −45 edits (0.3–1.0 pp)**, probability of ≥ 15 edits near 25% [H]. It differs from tuning because it changes what is supervised (phoneme tokens through cross-attention, far stronger than a 0.10-weight CTC head) and where lexical knowledge comes from (text).

**Critique.**
- **The encoder is lexicalised.** The linear probe reads unseen-word phonemes at 44% PER. If autoregressive phoneme decoding is no better on unseen words, the scratchpad passes garbage to a good speller.
- **Most unseen-word errors come out as other real training words.** For those there is nothing to snap. The gain has to come from the phoneme step being right more often than the word step, which is unproven.
- **Copy shortcut.** With teacher-forced true phonemes the word step is trivial. Unless the prefix is corrupted during training, the model learns to copy and falls apart on its own phoneme errors.
- **The decoder must change.** Self-attention is frozen today. LoRA there adds overfitting risk on 8,072 sentences. The text-only data is what regularises it.
- **KD mismatch.** The teacher emits no phonemes. Either KD applies only to word tokens, or the teacher is retrained in the same format.
- **Streaming.** A phoneme-plus-word group must commit as a unit, which changes Conf-LA3.
- **Zero-external-LM grey zones.** CMUdict or a G2P model is an external lexical resource at training time. Text-only training teaches some language-model statistics. Neither is an LM at inference. Both should be declared to the PI and in the paper.

**`L = 0` and ANE.**
- Single-pass and strictly causal.
- Zero new parameters once LoRA is folded. ARPAbet symbols are existing BPE tokens.
- Decoder steps rise about 4× per word. At T15's rate this is one to three extra tokens per 320 ms chunk [H].
- `--max-tokens` rises from 48 to about 200. Whisper's 448-token limit holds for sentences up to roughly 60 words.
- The decoder self-attention cache grows by a few MB per beam.
- Latency per decoder step on the ANE is the number to measure before committing.

**One-day experiment (CPU first, no training).**
1. On the student's existing val decode, take every wrong unseen-word and rare-word output. Convert hypothesis and reference to phonemes. Measure (a) normalised phoneme edit distance, and (b) whether the reference is the nearest, or among the five nearest, entries of a large lexicon to the hypothesis.
2. Compute the student's phoneme error by frequency bin. `d1_decode` records phoneme-CTC edits per trial only, so this needs a small extension that charges each phoneme error to its word, as Stage 1a does for the offline Base. The diagnostic reads the phoneme head on the adapter output (line 299), while the brief places the phoneme CTC on the final encoder layer. Check which the checkpoint has, and read the deepest one available.

**Rule: go only if the reference is among the five nearest lexicon entries for ≥ 30% of unseen-word errors, or the student's phoneme error on unseen words is at most 34% (10 pp below the offline Base probe's 44%).** If neither holds, the phonetic evidence is too degraded for any phoneme route. That also retires phoneme-CTC rescoring for good.

If the rule passes, the second day is a decoder-only text P2G fine-tune, scored by feeding it the student's own greedy phoneme strings.

**Verdict.** Moonshot. Cheapest to test of the three, and independent of the generator.

---

### Idea 7. Echo re-read: bidirectional context through a strictly causal mask

**Mechanism and citations.**
- Echo embeddings feed a causal language model its input twice and read only the second copy, whose tokens can attend to the whole first copy. This recovers bidirectional context with no weight or mask change, and nearly matches bidirectionally converted models [S: Springer et al., ICLR 2025, arXiv 2402.15449].
- Transfer to SIRLOIN: at the endpoint, append the utterance's own frames a second time. The decoder cross-attends to the second copy for the final hypothesis. Streaming partials are unchanged.
- Hidden KD becomes well-posed. A second-copy frame has the same information as the bidirectional teacher's frame, so lag-0 hidden KD can be applied there and removed from first-copy frames, where the project suspects it does harm.

**Honest upside.** It attacks the 72-edit mask gap directly, including whatever share needs future context (the earlier consult's rough figure was 38% of teacher-only wins). Estimate: **−10 to −30 edits (0.2–0.6 pp) on final transcripts**, probability of ≥ 15 edits near 40% [H].

**Relation to existing work.** This is a variant of the same-weights bidirectional replay the earlier consult called U1a and `d2_bidir_day41` already measures. The difference is practical: no mask switch, no bidirectional mode embedding, and no 5%-share dual-mask training that competes with the causal objective. If the existing replay already recovers most of the gap, echo is unnecessary.

**Critique.**
- **It is not single-pass.** Zero input lookahead, final text revised once after the endpoint. The paper must report the streaming number and the endpoint number separately. Calling the endpoint number "`L = 0`" without that qualifier would be the same overstatement a reviewer would catch.
- **Zero-shot will fail.** The model has never seen a repeat. It needs fine-tuning on the echo layout.
- **Position cap.** 4 sinks + 2T + 24 flush bins ≤ 2,560 gives T ≤ 1,266 bins (25.3 s). Longer trials need a decimated second copy, or shared positions plus a learned pass embedding.
- **Memory.** Each cached frame costs about 37 kB across 12 layers at fp16 [H]. A 10 s utterance doubles from 18 to 37 MB, a 25 s one from 47 to 94 MB. The RAM budget for long utterances must be measured, not assumed.
- **Endpoint latency.** At 20.7 ms per 16-frame chunk, a 6 s utterance adds about 0.4 s [H].
- **Always-on use** needs a reliable endpoint. A false endpoint wastes a pass; it does not corrupt output.
- **It cannot fix the rare-word tail** the teacher also has.

**`L = 0` and ANE.** Zero input lookahead, multi-pass final. Zero new weights (one optional embedding). Same graph and ops as streaming. One extra encoder traversal per utterance.

**One-day experiment.**
1. Run the `d2_bidir_day41` same-weights replay on the current checkpoint (its full-cohort scores are still pending). If it already helps by ≥ 20 net words, use it and skip echo.
2. Otherwise: a 20-epoch echo fine-tune from the Conv-FT checkpoint (echo layout on 50% of batches, hidden KD on second-copy frames only), against a same-length plain continuation. Paired word discordance on val-A, then val-B. **Keep if net ≥ 10 edits on each half**, and report the streaming (first-copy) number alongside to show it did not regress by more than 5 edits.

**Verdict.** Moonshot for final-transcript quality and the cleanest route to teacher-level context from causal weights. Subordinate to the result of the existing replay test.

---

### Idea 8. Zero-training rerankers: evidence diversity instead of score re-weighting

**Mechanism and citations.** Four features, all computed at the endpoint on the student's own N-best.
- **Multi-view self-ensemble with MBR consensus.** Decode K augmented views of the same trial (time masks, channel dropout) and pick the hypothesis with the lowest expected word error against the pooled list. Sample-based MBR beats beam search for Whisper with as few as 4–8 samples [S: Jinnai 2025, arXiv 2510.19471]. Test-time-augmentation pseudo-ensembles are proposed for speech BCI [S: bioRxiv 2026.06.02.729705].
- **Lexicon trie.** Forbid word completions that are not in a large word list. This removes non-word outputs.
- **Long-tail logit adjustment.** Subtract a fraction τ of the log training-token frequency from the logits [R: Menon et al. 2021]. Internal-LM subtraction [S: Meng et al. 2021, arXiv 2011.01991] is the wrong tool here: the decoder LM is frozen Whisper, so there is no fine-tuned internal LM to remove.
- **kNN episodic memory** over (decoder state → next token) pairs from training, for words seen one to four times. kNN-CTC is the ASR precedent [S: arXiv 2312.13560].

**Honest upside.** **−8 to −20 edits (0.15–0.45 pp)**, probability of ≥ 8 edits near 60% [H]. Views differ in their noise, so consensus adds evidence diversity that re-weighting one pass cannot. The margin table says not to expect more: three quarters of wrong trials are more than 1.3 nats down.

**Critique.**
- **MBR picks the majority.** For an unseen word the right answer is often a minority candidate across views. Expect the gain on common and mid-frequency words.
- **The trie touches a small share.** About 11% of wrong outputs are non-words, and removing one does not guarantee the right word replaces it.
- **Logit adjustment is a blunt prior.** Val has the same frequency distribution as train, so large τ will cost common words.
- **kNN keys come from memorised training states**, which sit closer together than val states. Use keys computed under augmentation.
- **Grey zone.** A word list is an external lexical resource, lighter than an LM but outside the weights. Declare it.
- **The already-measured null stands.** Phoneme-CTC rescoring with the aux head gave no overall gain and is not in this set.

**`L = 0` and ANE.** Endpoint methods: zero input lookahead, not single-pass. K views cost K encoder passes run sequentially (no extra peak RAM), about 0.4 s each for a 6 s utterance [H]. MBR, trie and kNN run on CPU. The trie is 1–2 MB. A product-quantised datastore of about 250k keys is about 16 MB [H]. The logit bias is one vector.

**One-day experiment.** On the student's beam-8 and beam-20 lists, fit a log-linear reranker with these features plus the decoder score, length, and the character-CTC score from `d1_decode`. Fit on val-A, apply to val-B, then swap. Also score the plain MBR consensus alone at K = 4 and 8. **Keep a feature only if it wins on both folds. Keep the package if net ≥ 8 edits on each half.** This is also the honest upper bound on what ranking without training can do, which makes it the right opener for the week.

**Verdict.** Not a moonshot. High probability, small size, first in the queue.

---

## 3. What I could not verify, and grey zones for the PI

- **No model was run.** Every upside figure is an estimate. The estimates overlap and must not be added.
- **Student N-best statistics do not exist yet.** The oracle, recall and margin numbers are from the offline Base checkpoint.
- **Student frequency-bin counts** are from the pre-Conv-FT greedy decode (306 edits), not the 285-edit headline.
- **Citations tagged [S]** were found by search today; numbers come from abstracts or search summaries, not full texts. Flagged in the text where sources disagreed (the TTS rare-word paper's two versions) or were secondary (MAS-BIT, the Kyutai fork listing, Moonshine sizes). **[R]** items are from memory.
- **I found no paper named FETTUCCINE** and took its description from the brief. I could not verify the "100–350 ms pre-acoustic lead" figure.
- **Memory and latency figures** for echo, multi-view decoding and the scratchpad are arithmetic from the brief's 20.7 ms per chunk and standard tensor sizes. They need measurement on the device.
- **Zero-external-LM grey zones** that need a PI decision before any of this is reported:
  1. text-only P2G training and synthetic sentences from a generic corpus (lexical knowledge enters the weights);
  2. CMUdict or a G2P model at training time;
  3. a word-list trie at inference;
  4. a kNN datastore of training states at inference.

  None is an n-gram or LLM rescoring pass. All are outside "weights trained on the paired data only".
- **Any use of the Wairagkar trials** carries the recorded 5,617-trial overlap with B2T '25. Exclude by feature hash against official val and test first.
- **The oracle-lexicon upper bound leaks val vocabulary by design.** It is a go/no-go diagnostic and must never be reported as a result.
- **Endpoint methods** (ideas 7 and 8) have zero input lookahead but are not single-pass. Paper 1 should carry two columns: streaming single-pass, and endpoint-finalised.

---

## 4. Sources

Search-verified this session [S]:

- Prabhavalkar et al., Minimum Word Error Rate Training for Attention-based Sequence-to-Sequence Models: https://arxiv.org/abs/1712.01818
- Group Relative Policy Optimization for Speech Recognition: https://arxiv.org/abs/2509.01939
- Explore the Reinforcement Learning for the LLM based ASR and TTS system: https://arxiv.org/abs/2509.18569
- Jinnai, Re-evaluating Minimum Bayes Risk Decoding for Automatic Speech Recognition: https://arxiv.org/abs/2510.19471
- Benster et al., A Cross-Modal Approach to Silent Speech with LLM-Enhanced Recognition (MONA): https://arxiv.org/abs/2403.05583
- Goldstein et al., A unified acoustic-to-speech-to-language embedding space…, *Nat Hum Behav* 2025: https://doi.org/10.1038/s41562-025-02105-9
- Chartier et al., Encoding of Articulatory Kinematic Trajectories in Human Speech Sensorimotor Cortex, *Neuron* 2018: https://pubmed.ncbi.nlm.nih.gov/29779940/
- Liu et al., Speech sequencing in the human precentral gyrus, *Nat Hum Behav* 2025: https://doi.org/10.1038/s41562-025-02250-1
- Wairagkar et al., An instantaneous voice-synthesis neuroprosthesis, *Nature* 2025: https://pubmed.ncbi.nlm.nih.gov/40506548/
- Sun et al., Learning to (Learn at Test Time): https://arxiv.org/abs/2407.04620
- Behrouz et al., Titans: Learning to Memorize at Test Time: https://arxiv.org/abs/2501.00663
- Yang et al., Gated Delta Networks: https://arxiv.org/abs/2412.06464
- Feghhi et al., Time-Masked Transformers with Lightweight Test-Time Adaptation for Neural Speech Decoding: https://arxiv.org/abs/2507.02800
- Zhang et al., ALIGN: Adversarial Learning for Generalizable Speech Neuroprosthesis: https://arxiv.org/abs/2603.18299
- Wilson et al., Long-term unsupervised recalibration of cursor-based intracortical BCIs, *Nat BME* 2025: https://www.nature.com/articles/s41551-025-01536-z
- CarelessWhisper: Turning Whisper into a Causal Streaming Model: https://arxiv.org/abs/2508.12301
- U2 Whisper (two-pass streaming Whisper): https://arxiv.org/abs/2506.12154
- Moonshine v2: Ergodic Streaming Encoder ASR: https://arxiv.org/abs/2602.12241
- Zeghidour et al., Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling: https://arxiv.org/abs/2509.08753
- An Exploration of Mamba for Speech Self-Supervised Models: https://arxiv.org/abs/2506.12606
- Zhang et al., BIT (cross-species neural foundation model for end-to-end speech decoding): https://arxiv.org/abs/2511.21740
- MAS-BIT: A Multi-Agent System for End-to-End Brain-to-Text Decoding: https://arxiv.org/abs/2611.29457
- BrainWhisperer: https://arxiv.org/abs/2603.13321
- Neural decoding of speech using deep neural ensembles (bioRxiv 2026): https://sciety.org/articles/activity/10.64898/2026.06.02.729705
- Synthetic Data Generation for Brain-Computer Interfaces (survey): https://arxiv.org/abs/2603.12296
- Whisper rare-word adaptation with TTS data: https://arxiv.org/abs/2509.09196 and https://arxiv.org/abs/2509.09197
- Ma et al., LLM-based phoneme-to-grapheme for phoneme-based speech recognition: https://arxiv.org/abs/2506.04711
- Phoneme-based speech recognition driven by LLMs and sampling marginalization: https://arxiv.org/abs/2512.18371
- Phonemes vs. Projectors: https://arxiv.org/abs/2604.09332
- Springer et al., Repetition Improves Language Model Embeddings (echo embeddings): https://arxiv.org/abs/2402.15449
- Meng et al., Internal Language Model Estimation: https://arxiv.org/abs/2011.01991
- kNN-CTC: https://arxiv.org/abs/2312.13560
- Willett et al., High-performance brain-to-text communication via handwriting, *Nature* 2021: https://pmc.ncbi.nlm.nih.gov/articles/PMC8163299/

From memory, not re-verified [R]: Menon et al. 2021 (logit adjustment for long-tail learning); parameter counts for Whisper-large-v3-turbo and Parakeet-TDT; the size of published MWER gains; the modality-gap literature; the snippet-rearrangement detail of Willett et al. 2021; Core ML stateful ops.

Local artifacts [L]: `results/paper1/sota_causal_brief_20261209.md`, `results/paper1/consult_fable52_xhigh_sota_causal_20261209.md`, `SpeechCortexGen/results/stage1_diagnostics/stage1_ab_decoding.md`, `stage1_cd_latent_raw.md` and `.json`, `SpeechCortexGen/CLAUDE.md`, `scripts/diag_sirloin_v3.py`, and the BIT project notes.

---

## 5. Top 3 moonshots to bet on

| # | Bet | Size if it works | P(≥ 15 edits) [H] | Deciding experiment | Passes `L = 0` single-pass? |
|---|---|---|---|---|---|
| 1 | **Synthetic-latent lexicon expansion with discriminative training on held-out confusions** (ideas 5 + 1) | −15 to −45 edits; also lifts the teacher | 0.30 | Oracle-lexicon upper bound, ≥ 12 of ~55 unseen-word errors on val-A | Yes, training-only |
| 2 | **Phoneme scratchpad with a text-trained phoneme-to-word step** (idea 6) | −15 to −45 edits | 0.25 | CPU lexical-snap analysis plus the student's phoneme error by frequency bin | Yes; about 4× decoder steps per word |
| 3 | **Echo re-read at the endpoint** (idea 7) | −10 to −30 edits on finals | 0.40 | Existing same-weights replay, then a 20-epoch echo fine-tune | No: zero lookahead, endpoint second pass |

How they combine:
- Bets 1 and 2 attack the same errors from opposite sides (encoder-side inputs for new words vs decoder-side lexicon), so their gains will overlap. If both pass their gates, the natural merge is to use synthetic latents as the encoder input for the scratchpad's text corpus.
- Bet 3 is orthogonal to both.

Suggested week, each step gated by the one before:
1. Student N-best oracle and margins (idea 1, step 1), plus the reranker bound (idea 8). Eval-only.
2. The two existing suites on the hard days (idea 3), which include the same-weights replay (idea 7, step 1). Eval-only.
3. CPU lexical-snap analysis (idea 6). No GPU.
4. Oracle-lexicon upper bound in z-space and canonical raw space (idea 5). Short fine-tunes.
5. Only then a long run, built from whatever passed.

All GPU work goes through `gq`. The BIT notes still carry a 22 November "vast-3 off limits" line while SpeechCortexGen ran vast-3 jobs on 8 December, so confirm with the PI before queueing there.

---

## 6. Kill list

| Idea that sounds good | Why it fails on T15 |
|---|---|
| Regressing causal neural states onto Whisper audio states of TTS | Non-causal target (same flaw as lag-0 hidden KD); motor cortex codes articulation, not acoustics; no parallel audio; the decoder's lexicon is already native |
| Gradient test-time training, TTT-Linear, Titans | Dominated by supervised per-day maps on every val day; no backward pass on the ANE; prize capped at 16 edits on 11 trials |
| Mamba-2 / Gated DeltaNet backbone | Discards pretrained Whisper blocks for about 5% relative in the one speech comparison I found; errors are lexical, not sequence-memory |
| Delayed Streams Modeling | 1B–2.6B parameters; built-in 0.5–2.5 s delay is lookahead; needs word timestamps |
| FastConformer-TDT / Parakeet | About 600M parameters; weak internal LM with no external LM allowed |
| Whisper-large-v3-turbo on device | About 809M parameters, over 450 MB at W8. Fine as an offline teacher |
| Moonshine as the backbone | Solves time-to-first-token, which is not the error; its window includes lookahead |
| U2++ right-to-left rescoring | No pretrained right-to-left Whisper decoder; 8,072 sentences will not train one |
| CTC-guided NAR or block-diffusion refinement | Errors are 96.9% substitutions with no derailment; the project's own diffusion results show order ≈ 0 and revision −1.1 pp only at 22–25% WER |
| MWER / GRPO on training-set N-best | Memorised training set gives almost no confusions and no reward variance |
| Phoneme-CTC N-best rescoring with the current aux head | Already measured: no overall gain beyond beam 5 |
| Internal-LM subtraction | The decoder LM is frozen Whisper; there is nothing fine-tuned to subtract |
| Raw-space flow-matching generator | Already measured: 95–115% WER read-out |
| "Pre-acoustic lead as free lookahead" | `L = 0` is in neural time and the model already sees every array; the lead buys latency against audio, not accuracy |
| Causal JEPA / CPC pretraining on T15 alone | About 40 hours of unlabeled data; no evidence of more than noise-level gains at this scale [H] |
