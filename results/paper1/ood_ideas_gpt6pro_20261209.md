Launching browser mode (target=GPT-6; requested=gpt-6-pro) with ~7,217 tokens.
This run can take up to an hour (usually ~10 minutes).
[browser] Browser control: launch visible Chrome; keeps Chrome in the background.
[browser] Browser guidance: Manual-login mode may show the persistent Oracle Chrome profile for sign-in or automation.
[browser] Browser guidance: Oracle opens its tab in a background window and skips Chrome activation during launch, tab creation, and send (--browser-no-focus). A reattach that falls back to relaunching Chrome can still bring it forward.
[browser] Acquired ChatGPT browser slot 54484db7 (3 max).
[browser] Thinking time: High (already selected)
[browser] ChatGPT thinking - 30s elapsed; status=response streaming; source=inline
[browser] ChatGPT thinking - 1m 0s elapsed; status=active; source=inline
[browser] ChatGPT thinking - 1m 30s elapsed; status=response streaming; source=inline
[browser] ChatGPT thinking - 2m 0s elapsed; status=response streaming; last change 30s ago; source=inline
[browser] ChatGPT thinking - 2m 30s elapsed; status=response streaming; last change 1m 0s ago; source=inline
[browser] ChatGPT thinking - 3m 0s elapsed; status=response streaming; last change 1m 30s ago; source=inline
[browser] ChatGPT thinking - 3m 30s elapsed; status=response streaming; last change 2m 0s ago; source=inline
[browser] ChatGPT thinking - 4m 0s elapsed; status=response streaming; last change 2m 30s ago; source=inline
[browser] ChatGPT thinking - 4m 30s elapsed; status=response streaming; last change 3m 0s ago; source=inline
[browser] ChatGPT thinking - 5m 0s elapsed; status=response streaming; last change 3m 30s ago; source=inline
[browser] ChatGPT thinking - 5m 30s elapsed; status=response streaming; last change 4m 0s ago; source=inline
[browser] ChatGPT thinking - 6m 0s elapsed; status=response streaming; last change 4m 30s ago; source=inline
[browser] ChatGPT thinking - 6m 30s elapsed; status=response streaming; last change 5m 0s ago; source=inline
[browser] ChatGPT thinking - 7m 0s elapsed; status=response streaming; last change 5m 30s ago; source=inline
[browser] ChatGPT thinking - 7m 30s elapsed; status=response streaming; last change 6m 0s ago; source=inline
[browser] ChatGPT thinking - 8m 0s elapsed; status=response streaming; last change 6m 30s ago; source=inline
[browser] ChatGPT thinking - 8m 30s elapsed; status=response streaming; last change 7m 0s ago; source=inline
[browser] ChatGPT thinking - 9m 0s elapsed; status=response streaming; last change 7m 30s ago; source=inline
[browser] ChatGPT thinking - 9m 30s elapsed; status=response streaming; last change 8m 0s ago; source=inline
[browser] ChatGPT thinking - 10m 0s elapsed; status=response streaming; last change 8m 30s ago; source=inline
[browser] ChatGPT thinking - 10m 30s elapsed; status=response streaming; last change 9m 0s ago; source=inline
[browser] ChatGPT archive skipped (conversation-menu-not-found).
[browser] ChatGPT browser slot 54484db7 release decision: isLastLease=true; remaining=0; remainingSessions=none.
[browser] ChatGPT browser slot 54484db7 is final; terminating shared Chrome (session=sirloin-ood-breakthrou-gpt6pro; controllerPid=22750; chromePid=23154; chromePort=59058; target=E4D298064C6EBDD1B4ECDC6800A2F89F; launch=launched).
[browser] Released ChatGPT browser slot 54484db7.
[browser] Model selection evidence: requestedKey=gpt-6-pro; target=GPT-6; resolvedLabel=Latest; status=already-selected; strategy=select; verified=yes; source=chatgpt-model-picker; capturedAt=2026-12-09T09:36:45.182Z
[browser] Thinking effort evidence: requestedLevel=extended; status=already-selected; resolvedLabel=High; verified=yes; failClosed=no; targetModelKind=(none); observedModelKind=(none); source=chatgpt-thinking-picker; capturedAt=2026-12-09T09:36:45.370Z
Answer:
SIRLOIN v3: Breaking the offline teacher ceiling
Executive thesis
I would fundamentally change the research objective from making a causal Whisper student imitate an offline teacher to making a causal decoder outperform its teacher through better decision-making, physiologically informed representations, and continual adaptation.

Your three new findings materially change the research landscape. Before these results, it was reasonable to hypothesize that the primary limitation was information lost through causal processing. Now, there are three substantially more interesting hypotheses:
- The ranking bottleneck: The neural decoder often already contains the information necessary to produce the correct transcription but assigns excessive probability to competing linguistic hypotheses.
- The representation bottleneck: Intracortical speech becomes dramatically easier to synthesize once projected onto a low-dimensional, linguistically meaningful manifold. You may be able to import knowledge from hundreds of thousands of hours of acoustic speech without accurately generating individual neural channels.
- The nonstationarity bottleneck: A disproportionate number of errors arise from localized failures in neural distribution alignment rather than from an intrinsic inability to decode speech causally.
These hypotheses suggest that 4.56% is not a fundamental ceiling. It is the measured performance of one offline model, optimized under a particular architecture, training objective, and data distribution. A better causal model can outperform it, although an equally optimized offline model would retain an informational advantage.

The most exciting paper would not simply demonstrate a faster version of FETTUCCINE. It would demonstrate that speech-motor-specific predictive modeling and sequence-level discriminative training can overcome the accuracy penalty conventionally associated with causal neural decoding.

That is a significantly stronger scientific contribution.

1. Reframing the numerical problem
On 4,675 reference words, every percentage point of WER corresponds to approximately 47 word edits.
Current causal SIRLOIN6.10%
Approximately 285 word edits

Offline Small Teacher4.56%
213 word edits

Primary breakthrough target4.49%
Remove at least 75 net edits

Moonshot target4.00%
Remove approximately 98 net edits


1.1 The beam oracle fundamentally changes the opportunity
FETTUCCINE Base: available accuracy versus selected accuracy
Offline sister-project results, same T15 validation splitGreedy

6.44%




Beam 5 oracle

3.21%




Beam 8 oracle

2.52%




Beam 20 oracle

1.80%





87.8%
Unseen words available inside top-8 hypotheses
3.92 pp
Greedy-to-beam-8 oracle opportunity


If the causal Small model exhibits a comparable oracle gap, recovering even 25–40% of that gap could produce a transformative improvement.

There is, however, an important methodological distinction:

The offline Base oracle result is not yet evidence that causal Small possesses the same recoverable information. Moreover, a reference transcript having lower model probability than the top hypothesis does not necessarily establish that the complete reference is reachable within a practical causal beam.

Your first experiment should therefore be a full causal hypothesis-space audit, not another training run.
1.2 Day 41 is valuable, but cannot solve everything
Day 41 accounts for 16 excess edits relative to the offline teacher.
\[
\frac{16}{4675}\times100=0.342\text{ pp}
\]

Matching the teacher on Day 41 alone would move SIRLOIN from approximately 6.10% to 5.75%. Matching the teacher across all six tail days would recover approximately 0.60 pp.

The significance of Day 41 is not merely those 16 edits. It is that the failure might reveal a general mechanism of neural nonstationarity that affects otherwise less obviously problematic recording blocks throughout the dataset.

A solution that generalizes across blocks could yield substantially more than the Day 41 improvement alone.
1.3 Reconcile the evaluation ledger before proceeding
The supplied brief contains one numerical inconsistency: 283 substitutions + 4 deletions + 5 insertions gives 292 edits, whereas the day-bucket totals give 285 edits. These correspond to 6.25% and 6.10%, respectively.

This may reflect different decoding configurations, but the distinction matters when seven edits represent 0.15 pp. I would freeze a canonical hypothesis file, normalization procedure, reference set, and edit-distance implementation before comparing the proposed methods.
2. The eight OOD research breakthroughs
I would organize the research program around eight substantially different interventions. Each attacks a different limitation rather than offering another variation of the existing architecture.

The WER gains below are conditional engineering hypotheses, not measured results or literature-derived predictions for T15. They overlap and should not be added together mechanically.
01Neural-evidence-grounded sequence optimization

0.6–1.5 pp





02Acoustic-manifold transplantation

0.5–1.3 pp





03Meta-learned neural drift cancellation

0.3–0.9 pp





04Preparatory motor-state prediction

0.4–1.2 pp





05Adversarial latent speech curriculum

0.4–1.1 pp





06Asynchronous transducer / delayed streams

0.3–1.2 pp





07Cross-brain foundation-model distillation

0.3–1.0 pp





08Counterfactual phonetic verification

0.5–1.3 pp





Hypothesized standalone WER reductions if the corresponding mechanism is validated. These are not confidence intervals; an unsuccessful experiment could yield zero or negative improvement.

Breakthrough 1 — Neural-evidence-grounded minimum Bayes risk training
Highest priority
0.6–1.5 pp potential · Low engineering risk · Zero additional deployed weights
A. Literature and core mechanism
Three recent developments are particularly relevant:
- Shivakumar et al., ASRU 2025 — Group Relative Policy Optimization for Speech Recognition. Sequence-level reward optimization achieved up to 18.4% relative WER reduction, alongside improved out-of-domain robustness. 
  
  arXiv+1
- Meng, Xia and Chen, NeurIPS 2024 — SimPO. Reference-free preference optimization using length-normalized sequence probabilities and explicit preference margins. 
  
  NeurIPS Proceedings
- Xiong et al., 2026 preprint — Grounded in Sound. Uses an independently trained acoustic judge during RL training to improve fidelity to the input without deploying the judge. 
  
  arXiv
The third is especially important. Your objective is not to generate more plausible English. It is to make Whisper more sensitive to the actual speech information encoded in intracortical activity.
B. Which objective should you use?
Start with listwise MWER, not DPO or GRPO.
Objective	Advantage	Main limitation
MWER	Directly minimizes expected word errors	Depends on candidate diversity
Sequence-DPO	Stable reference-anchored preference learning	Discards some information about error severity
SimPO	No reference model needed	Length normalization may distort ASR calibration
GRPO	Explores beyond existing beams	More expensive; high reward variance on easy trials
Evidence-grounded MWER	Optimizes WER and fidelity to neural activity	Requires a trustworthy independent neural judge

For 8,072 labeled utterances, an explicit differentiable expected-edit objective is more natural than introducing general-purpose reinforcement learning immediately.
Proposed objective: Neural-MWER
For each training utterance, generate a unique candidate set:
\[
\mathcal H(x)=
\{h_1,\ldots,h_K\}\cup\{y^*\}
\]

Include beam candidates, sampled candidates, phonetic confusions and the reference.

Define the candidate score using the model's actual inference scoring convention:
\[
s_i=\log P_\theta(h_i\mid x_{\le t})
+\ell(h_i)
\]

where \(\ell\) represents the deployed length penalty.

Normalize probabilities over the candidate set:
\[
q_i=\frac{\exp(s_i/\tau)}
{\sum_j\exp(s_j/\tau)}
\]

Then minimize:
\[
\mathcal L_{\mathrm{MWER}}
=\sum_i q_i\,d_{\mathrm{word}}(h_i,y^*)
\]

The critical gradient is:
\[
\frac{\partial\mathcal L}{\partial s_i}
=\frac{q_i}{\tau}(d_i-\bar d)
\]

This means that hypotheses containing fewer word edits receive increased probability, while worse hypotheses receive decreased probability in proportion to their relative error.

Unlike binary preference training, it distinguishes a hypothesis with one wrong word from a hypothesis with four.

Use edit counts rather than independently normalized sentence WER if the goal is the dataset's micro-averaged WER.
Go beyond ordinary MWER: train on the confusions that survive commitment
Your model is streaming. Consequently, ordinary full-utterance MWER is not enough.
Training-only candidate discrimination. The deployed network remains the same. Hypotheses and edit counts are illustrative.
At each 320 ms chunk, compare hypotheses using only the available neural prefix. Optimize committed words against the eligible reference prefix, using training-only timing alignments to define when words become eligible.

Do not punish the model for failing to produce an upcoming word that is not yet inferable. Include WAIT/silence candidates and penalize premature irreversible commits.

My initial loss would be:
\[
\mathcal L=
\mathcal L_{\mathrm{MWER}}
+\lambda_{\mathrm{CE}}\mathcal L_{\mathrm{CE}}
+\lambda_{\mathrm{anchor}}\mathcal L_{\mathrm{KL}}
+\lambda_{\mathrm{prefix}}\mathcal L_{\mathrm{prefix}}
\]

Use an independent phoneme-CTC readout to provide additional preference supervision when the evidence supports a candidate. The judge should initially be used only for training and diagnostics, not as a mandatory second inference model.
C. Why this could remove 0.6–1.5 pp
Suppose causal Small achieves a commit-constrained beam-8 oracle of 3.20%.

The recoverable difference would be 2.90 pp. Recovering 40% of that difference would reduce WER by 1.16 pp, without changing the underlying neural representation.

That would take 6.10% to approximately 4.94% through the objective alone.

The 2025 GRPO-ASR result establishes that large relative improvements from sequence-level post-training are plausible in speech recognition, although its gain cannot be assumed to transfer directly to intracortical decoding.
D. Fatal failure modes
The main danger is overcorrecting Whisper's language prior until the model loses its ability to resolve genuinely ambiguous neural evidence. Other failure modes include preference overfitting on 8,072 sentences, reference candidates far outside the model's natural support, and training against full-utterance candidates that cannot survive causal commitment.

Because you already have low insertion/deletion rates, a reward mechanism that mainly improves stopping calibration is unlikely to deliver your desired breakthrough.
E. ANE feasibility
This is the cleanest intervention for deployment. With LoRA weights merged into the existing model:
- Additional deployed parameters: zero.
- Additional required inference operations: zero, if the original beam-3 policy is retained.
- Additional neural lookahead: 0 ms.
- W8 compatibility: unchanged architecture, but the updated weights still require quantized accuracy verification.
Training with beam 8–16 does not require deploying that beam size.
F. One-day pilot
1. Run the causal Small checkpoint with beam sizes 1, 3, 5, 8, 16 and 20.
2. Measure both unrestricted and actual streaming commit-constrained oracle WER.
3. Generate training candidates using an out-of-fold checkpoint or training-only cross-fitting, emphasizing pseudo-unseen words and difficult blocks.
4. Cache causal encoder states. Freeze the frontend initially.
5. Compare CE control, MWER+CE, SimPO+CE and, if capacity permits, MWER with an independent phonetic judge.
6. Run a short post-training pass and evaluate using the existing beam-3 decoder.
Go/no-go criterion: Causal beam-8 oracle below 3.8%, followed by at least 0.4 pp improvement from the initial sequence-training pilot without materially increasing common-word errors or false speech during silence.

If this succeeds, it becomes the central v3 training objective.

Breakthrough 2 — Acoustic-manifold transplantation: turn neural decoding into native ASR
Moonshot
0.5–1.3 pp potential · Training-heavy · No necessary inference expansion
A. Literature and core mechanism
The most relevant work includes:
- Wairagkar et al., Nature 2025 — An instantaneous voice-synthesis neuroprosthesis. Establishes that T15's intracortical activity supports continuous acoustic speech synthesis. 
  
  DOI
- Wairagkar et al., November 2026 preprint — Brain2voice 2.0. Jointly predicts continuous acoustics, discretized acoustic features, and phonemes at causal 10 ms timesteps. Reports 7% raw PER and 5.24% human-transcribed WER of synthesized speech on its own benchmark. This is unusually relevant to SIRLOIN. 
  
  PubMed+1
- Zhang et al., ICLR 2026 — A cross-species neural foundation model for end-to-end speech decoding. Demonstrates cross-modal contrastive alignment between neural representations and audio-language models. 
  
  ICLR Proceedings
- Zeyer et al., October 2026 — One Mean Log-Mel Vector per Phoneme. Shows that text injection into ASR can work with simple duration-aligned phoneme prototypes instead of expensive neural TTS. 
  
  arXiv
The last two papers support a particularly bold synthesis: you may not need to reconstruct natural speech. You need to reconstruct the subset of acoustic representations that makes speech recognizable.
B. Proposed architecture
Current FETTUCCINE-style learning asks a randomly initialized neural adapter to discover an appropriate input space for Whisper while jointly learning the decoding task.

Instead, explicitly construct a shared neural-acoustic manifold.
Only the neural branch and shared decoder are needed during deployment. The audio branch supplies training targets and additional data.
Generate two or three different TTS renditions of each training sentence. Estimate neural phoneme boundaries through forced CTC alignment, and align TTS phonemes to these boundaries with monotonic time warping.

Use three forms of supervision:

1. Native acoustic-stem alignment. Extract the actual Whisper audio stem representations before contextual encoder blocks. These are more appropriate targets for a causal frontend than whole-utterance bidirectional representations.

2. Local phoneme contrastive alignment. Align neural and acoustic representations of the same phonetic unit across speakers, timings and sentence contexts. Use acoustically similar but incorrect phonemes as hard negatives.

3. Acoustic rehearsal. Interleave real neural inputs and actual acoustic inputs into the same causalized Whisper backbone during training. Prevent Whisper from abandoning its native speech-recognition geometry when adapting to the small neural dataset.

The objective becomes:
\[
\mathcal L=
\mathcal L_{\mathrm{text}}
+\lambda_1\mathcal L_{\mathrm{phone\text{-}contrast}}
+\lambda_2\mathcal L_{\mathrm{acoustic}}
+\lambda_3\mathcal L_{\mathrm{rehearsal}}
\]

However, do not simply regress every component of the TTS signal. Voice identity, absolute pitch, and prosody may be poorly determined by neural activity. Focus primarily on phonetic content, with uncertainty-aware regression for acoustic dimensions.
C. The non-obvious extension: teach Whisper using speech T15 never attempted
Your SpeechCortexGen finding suggests that the adapter representation can be generated much more accurately than raw spikes.

That creates a route for the existing 60,000-sentence generic corpus:
1. Generate a clean acoustic representation from text.
2. Project it into the shared adapter manifold.
3. Add realistic low-dimensional neural-domain residuals.
4. Train the causal Whisper backbone on these inputs.
You could eventually stop using a neural synthesizer for much of the synthetic-data pipeline.

The goal is to create a model that recognizes novel phoneme compositions as ordinary speech, rather than as out-of-distribution neural patterns.
D. Why this could produce a large WER leap
Your adapter currently has only 8,072 directly paired examples to learn an interface with Whisper. Yet the underlying model has an enormously richer acoustic pretraining distribution.

If the native ASR manifold can be preserved, the neural frontend only needs to solve the cortical-to-phonetic mapping, while the pretrained backbone retains its generalization to unfamiliar words.

This attacks the rare-word problem at its source, rather than artificially increasing rare-word output probabilities.

The 98.3% variance captured by 64 PCs is promising, but remember that low variance does not imply low linguistic importance. Some of the remaining 1.7% may encode precisely the phoneme distinctions responsible for substitutions.
E. Fatal failure modes
- Forced alignments may be unreliable for attempted speech.
- TTS can generate the correct textual content but incorrect articulatory timing.
- Bidirectional acoustic teacher representations can recreate the same impossible KD targets that may be hurting Small v2g.
- Excessive acoustic supervision may discard speech-motor information that does not have a direct acoustic equivalent.
- TTS-based supervision might teach lexical prediction rather than genuine neural discrimination.
Use a separate residual neural branch so that acoustic alignment does not constrain the entire adapter representation.
F. ANE and causality
If the acoustic encoder, TTS generator, alignment algorithm, and auxiliary losses are removed after training, the deployed cost is essentially unchanged.

A 768→128→768 bottleneck would require approximately 197,000 weights, or about 0.2 MB under W8 before metadata. Even an expanded representation of this type is modest compared with the existing model.

Native Whisper audio convolutions are not automatically causal. If you reintroduce them at inference, they must be explicitly left-padded or time-shifted. The simpler solution is to keep the acoustic branch training-only.
G. One-day pilot
Use 1,000–2,000 training sentences and compare:
Arm	Supervision
A	Existing causal adapter
B	Duration-aligned mean phoneme embeddings
C	TTS-derived Whisper stem representations
D	TTS alignment + contrastive phoneme negatives
E	D + mixed acoustic/neural rehearsal

Evaluate phoneme error rate, held-out phoneme-sequence accuracy, pseudo-unseen WER, overall WER, and causal oracle WER.

Go/no-go criterion: At least 10% relative improvement in phoneme discrimination or pseudo-unseen WER, accompanied by no meaningful common-word regression.

If mean phoneme prototypes match TTS performance, abandon the more expensive TTS generation pipeline and scale the prototype approach.

Breakthrough 3 — Meta-learned fast-weight neural calibration
0.3–0.9 pp potential · High biological relevance · Small inference state
A. Literature and core mechanism
- Sun et al., ICML 2025, initially proposed in 2024 — Learning to (Learn at Test Time): RNNs with Expressive Hidden States. Treats recurrent hidden states as small models updated through self-supervised learning. 
  
  Proceedings of Machine Learning Research
- Titans, 2025 — Learning to Memorize at Test Time. Introduces adaptive long-term memory learned during inference. 
  
  Google Research
- Yang, Kautz and Hatamizadeh, ICLR 2025 — Gated Delta Networks. Combines selective forgetting with targeted associative-memory updates. 
  
  Research
- Long-term unsupervised recalibration of cursor-based intracortical BCIs using a hidden Markov model, Nature Biomedical Engineering, online 2025. Demonstrates the importance of task-structure-based recalibration and highlights limitations of pure distribution matching. 
  
  Nature
The central insight
Do not use TTT primarily as a replacement for Whisper's transformer. Use it as a learned online neural registration algorithm.

Your current per-day transformation is static throughout a day. But the physiological recording process is not.

Model the observed activity as:
\[
x_t=A_tz_t+b_t+\epsilon_t
\]

where:
- \(z_t\): underlying speech-motor population activity;
- \(A_t\): changing electrode-to-population mixing;
- \(b_t\): changing baseline firing rates;
- \(\epsilon_t\): noise.
DayInputAlignment assumes that the important changes in \(A_t\) and \(b_t\) can be summarized by a fixed day-specific transformation.

Day 41 suggests that this assumption may fail.
B. Proposed model: dual-timescale adaptive registration
Persistent nuisance-state estimates adapt to recording drift while the speech-decoding model remains fixed.
Use the existing \(Q_d\) as an anchor. Add a small dynamic low-rank transformation:
\[
\tilde x_t=(I+UA_tV^\top)Q_d(x_t-b_t)
\]

where \(U,V\) are learned offline and \(A_t\) is a small recurrent adaptation state.

The fast state handles block changes. The slow state handles longer physiological drift.

Crucially, use different adaptation signals for different phases:
- High-confidence silence: update baseline rates and noise statistics.
- Active speech: preserve meaningful population modulation while updating a constrained predictive-error state.
- Detected distribution shift: temporarily increase adaptation, then return to a stable regime.
- Uncertain predictions: avoid updating from the model's own potentially incorrect words.
The innovative component is meta-learning the update rule on training-session drift episodes so that unlabeled adaptation reduces future phoneme and transcript errors.
C. Why TTT could be more valuable than running normalization
Ordinary running normalization cannot distinguish between a firing-rate shift caused by electrode nonstationarity and a firing-rate shift caused by a different phoneme.

A learned adaptation mechanism can exploit population covariance, temporal structure, electrode reliability and prior experience with real neural drift.

The objective should train the adaptation mechanism to preserve phonetic information even when the input distribution changes.

This targets errors that may otherwise require expensive daily recalibration.
D. Fatal failure modes
The most serious problem is identifiability: without external labels, genuine speech changes and changes in the recording process may look similar.

A model that updates too aggressively could erase rare phonemes, adapt toward incorrect pseudo-labels, or create a positive feedback loop after a few incorrect outputs.

Additional concerns include:
- Insufficient preceding data to correct the first affected utterance.
- Electrode failures that irreversibly destroy information.
- Validation trials presented in shuffled rather than chronological order.
- Adaptation that accidentally uses future block statistics.
Use anchored state updates, bounded corrections, uncertainty gating and explicit rollback.
E. Exact deployment approach
Do not attempt to run full online backpropagation through Whisper on the ANE.

Instead, express adaptation as an analytic recurrent update. For example:
\[
M_{t+1}
=\gamma_t M_t
+\eta_t(v_t-M_tk_t)k_t^\top
\]

This is a delta-rule-style memory correction with learned gates.

Four 64×64 FP16 state matrices require 32 KiB. This is negligible relative to the Whisper weights.

The update can be implemented with matrix multiplication, addition and elementwise operations. If recurrent state handling fails to remain ANE-resident, a tiny CPU-side state update is an alternative under a mobile-self-contained requirement, but must be disclosed if the requirement is strictly ANE-only.
F. One-day pilot
Begin with the existing Small model, not a newly trained TTT architecture.
Arm	Day 41 intervention
A	Original static day alignment
B	Causal baseline correction
C	Causal shrinkage covariance alignment
D	Dynamic low-rank delta-rule correction
E	Future-aware block-statistics alignment, diagnostic only

Arm E estimates whether this type of distribution correction has the capacity to rescue Day 41, but cannot count as a causal result.

Train any learned update using historical training blocks and evaluate all validation blocks chronologically.

Go/no-go criterion: Recover at least eight of Day 41's 16 excess edits, while also improving other held-out blocks. Day 41 alone is insufficient evidence of generalization.

If this works, SIRLOIN gains a genuinely novel deployment property: it can adapt to intracortical nonstationarity without retraining its main decoder.

Breakthrough 4 — Decode the articulatory plan before it becomes speech
Strongest neuroscience moonshot
0.4–1.2 pp potential · Strictly causal · No artificial lookahead
A. The most relevant neuroscience paper I found
Abramovich Krasa et al., April 2026 — Premotor cortex uses a compositional neural geometry to plan words.

This is almost directly tailored to your research problem.

Using intracortical recordings from two speech BCI participants, the authors report that preparatory activity encodes multiple upcoming phoneme positions spanning a word, and that word plans are formed compositionally from phoneme representations. The planning signal appears largely limited to the first word in their multiword preparation task. 

PubMed+1

A complementary 2026 study, Distinct neural processes link speech planning and execution, distinguishes discrete preparatory representations from continuous execution-related representations. 

Nature

These findings suggest that an ordinary acoustic ASR architecture may be a poor computational match for speech motor cortex.

An acoustic recognizer receives information primarily as speech is produced. A neural decoder may receive information about upcoming articulatory units before their corresponding acoustic events occur.
B. Proposed architecture: predictive articulatory buffer
Instead of one causal encoder state, explicitly learn two complementary states:
\[
h_t^{\mathrm{execution}}
=f_{\mathrm{exec}}(x_{\le t})
\]

\[
h_t^{\mathrm{plan}}
=f_{\mathrm{plan}}(x_{\le t})
\]

The execution branch describes current articulatory activity.

The planning branch predicts distributions over the next phonemes and future speech-manifold states.
Conceptual timing diagram, not an empirical measurement of T15's preparatory horizon.
Train several prediction horizons:
\[
\Delta\in\{80,160,240,320\}\text{ ms}
\]

The predictive objective is inspired by joint-embedding predictive architectures:
\[
\mathcal L_{\mathrm{predict}}
=
\sum_\Delta w_\Delta
\left\|
g_\Delta(h_t)
-\operatorname{sg}(z_{t+\Delta}^{\mathrm{target}})
\right\|^2
\]

Here, sg stops gradients through the future target representation.

The future target can be an acoustic latent, a phoneme posterior, or an EMA neural encoder representation. Future information is available only as a training target.

This is fundamentally different from asking a causal hidden state to match a bidirectional teacher's hidden state. Instead of pretending the future is known, the model learns explicitly which future variables are predictable.

Audio-JEPA, introduced in 2025, provides an adjacent-field example of representation prediction rather than raw signal reconstruction. 

arXiv

C. Why state-space models are a particularly good fit
There are at least two timescales in the proposed model:
- Short execution dynamics: approximately tens to hundreds of milliseconds.
- Longer preparatory and contextual dynamics: hundreds of milliseconds or more.
Mamba-2, introduced by Dao and Gu at ICML 2024, provides an efficient recurrent state-space formulation. Gated DeltaNet offers more explicit mechanisms for selectively writing and erasing memory. 

Proceedings of Machine Learning Research+1

My preferred first architecture is a small predictive state-space frontend feeding the existing causal Whisper encoder, rather than replacing the full language decoder.

Keep separate short-timescale and longer-timescale states and let a learned gate determine which features support the current phoneme.
D. Why this could deliver a large gain
A 520 ms word contains approximately 26 neural frames at your sampling rate.

If reliable motor preparation supplies an additional 100–200 ms of useful phonetic evidence, the model could potentially exploit another 5–10 frames' worth of temporally preceding information.

That would be particularly valuable for short words, rapid speech, coarticulation and rare phoneme sequences.

This is not a claim that your model is currently missing all of that signal. The predictive probe described below determines whether the additional structure is exploitable.
E. Fatal failure modes
The 2026 preparatory geometry study used controlled instructed-delay tasks. The observed preparation could be stronger there than during continuous conversational attempted speech.

There is also a critical confound in copy-task data: the neural model could learn to decode activity related to the presented sentence cue rather than the participant's intended speech production.

Therefore:
- Compare sentence onsets with middle-of-utterance word transitions.
- Control for preceding phonemes and lexical context.
- Exclude cue-aligned activity where it would be unavailable in natural conversation.
- Evaluate self-generated or conversational speech separately where available.
- Include uncertainty estimates for future predictions rather than regressing only the expected latent.
Otherwise, the model may become a better predictor of experimental prompts without becoming a better speech neuroprosthesis.
F. ANE feasibility
A compact predictive frontend using causal convolutions, linear projections, fixed-size recurrent states, and elementwise gates should have a plausible Core ML path.

The original CUDA kernels of Mamba-2, DeltaNet or RWKV do not automatically translate to ANE kernels. Implement a small explicit recurrent reference version first. Then compile static 16-frame blocks or use persistent state.

Budget approximately 2–8M parameters for the initial predictive frontend. It may replace rather than augment the current 13.3M-parameter adapter.
G. One-day pilot
Do not begin by training the entire predictive frontend.

First freeze the causal neural features and perform a temporal information audit.

Train probes for:
- Current phoneme.
- Phoneme 80 ms in the future.
- Phoneme 160 ms in the future.
- Phoneme 240 ms in the future.
- Next two or three phonemes jointly.
Compare against a text-history-only model, a current-phoneme-only model and shuffled-neural controls.

Repeat the analysis on within-word transitions, middle-of-sentence word boundaries, fast words, and difficult recording blocks.

Go/no-go criterion: At least 5 percentage points of future-phoneme accuracy above matched phonetic-history controls at one meaningful prediction horizon, with replication across recording days.

If this succeeds, train a 2–4M parameter predictive frontend and measure whether it lowers causal oracle WER.

This would be one of the strongest neuroscience-driven contributions in the entire project.

Breakthrough 5 — Adversarial latent speech generation driven by the decoder's own mistakes
0.4–1.1 pp potential · High reuse of SpeechCortexGen · Training-only generation
A. Literature and motivation
The most relevant recent direction is not simply generating more synthetic training data, but generating data targeted at a model's weaknesses.

Kumar et al., July 2026 — When Synthetic Speech Is All You Have: Better Call GRPO reports that sequence-level reinforcement learning can extract significantly more useful adaptation from mismatched synthetic speech than supervised fine-tuning alone. Its experiments concern conventional ASR, but the synthetic-to-real domain gap makes it particularly relevant here. 

arXiv

Related work, Kong et al., Interspeech 2025 — GLCLAP, aligns local word-level speech information with text representations, rather than relying solely on sentence-level semantic alignment. 

ISCA Archive

B. Stop generating random rare-word sentences
Your current generator results are:
Generation space	Frozen readout WER
Raw neural activity	45.6%
Sampled adapter latent	14.7%
Timed adapter latent	5.13%

The timed result is particularly promising, but it uses more informative conditioning. Before treating 5.13% as general-purpose synthetic-data quality, determine exactly how much of the improvement depends on knowing accurate durations or alignments.

My proposed change is to make the synthesizer an adversarial curriculum generator.

For example, suppose the decoder frequently confuses:
- considerable with considered
- prescription with description
- neurological with logical
These are illustrative examples, not reported T15 mistakes.

Rather than generating another 50 random sentences containing prescription, generate training examples specifically designed to distinguish it from the decoder's competing hypothesis.
Closed-loop error-driven data generation. All generator training and confusion mining use training data only.
C. Generate hard positives rather than easy positives
A useful synthesized latent should be:
1. Recognizable as the correct phonetic sequence by an independent readout.
2. Realistic under the distribution of actual neural adapter latents.
3. Difficult enough that the current causal decoder assigns probability to a plausible competitor.
4. Representative of conditions under which the real neural decoder struggles.
The best sample is not necessarily the one with the lowest frozen readout WER.

A generator that produces perfectly recognizable but unnaturally easy speech could contribute almost no useful learning signal.

Define a synthetic-sample utility:
\[
U(z,y)=
\mathcal R_{\mathrm{confusion}}
+\alpha\mathcal R_{\mathrm{realism}}
-\beta\mathcal R_{\mathrm{ambiguity}}
\]

The confusion term favors challenging but meaningful inputs. The realism term penalizes departures from genuine neural latent structure. The ambiguity term prevents generating samples whose claimed text is not supported.

Use the 64-dimensional PCA representation as a starting point, but compare 64, 128 and residual-preserving variants. Measure phoneme discrimination as well as variance explained.
D. A novel training distribution: synthetic neural counterfactuals
Generate paired examples with the same sentence context, day style, duration distribution and nuisance residuals, changing only one phonetic region.

For example:
\[
z^{(+)}=\operatorname{Gen}(\text{correct word})
\]

\[
z^{(-)}=\operatorname{Gen}(\text{confusable word})
\]

Train Whisper to prefer the correct word conditional on each corresponding latent.

This directly teaches the model that changes in phonetic evidence should change the transcription, even when the surrounding language context remains identical.

This is a better use of synthetic data than just expanding vocabulary frequency.
E. Fatal failure modes
The most dangerous failure is circular validation. If the same frozen Whisper model guides generation and determines whether a synthetic example is correct, the generator may discover adversarial patterns that Whisper recognizes but that never occur in real intracortical activity.

Another issue is that offline z_adapter may encode information from future frames. Synthetic latents used for causal training must reproduce a causal interface, not smuggle in offline contextual representations.

Use independent phoneme readouts, real-only evaluation, causal adapter latents and train-only confusion mining.

Do not use the actual BIT-val unseen vocabulary to target generation. Create pseudo-unseen vocabulary splits from training data and evaluate the real unseen bucket only after the method is fixed.
F. Deployment feasibility
No generator, flow model, PCA sampler or synthesis judge needs to ship.

If decoder LoRA updates are merged, the deployed parameter count, inference graph and neural lookahead can remain unchanged.
G. One-day pilot
Using the existing 60,000-sentence corpus, select approximately 2,000–5,000 synthetic examples for each arm.
Arm	Synthetic training strategy
A	Real-only MWER
B	Random latent synthesis
C	Rare-word frequency sampling
D	Confusion-targeted synthesis
E	Confusion-targeted minimal pairs + MWER

Keep the causal frontend frozen initially. Match real examples, optimizer updates, and synthetic token budgets.

Go/no-go criterion: Arm D or E must outperform both random and frequency-based synthesis, particularly on real held-out pseudo-unseen words. A reasonable initial target is at least 0.3 pp incremental overall improvement or 15% relative improvement on the pseudo-unseen bucket.

The stronger scientific claim is not that synthetic data helps. It is that a neural-to-text decoder can improve itself through targeted counterfactual training in its learned speech manifold.

Breakthrough 6 — Abandon utterance-style decoding in favor of asynchronous neural-language streams
0.3–1.2 pp potential · Highest architectural risk · Strong long-term deployment benefit
A. The relevant streaming ASR literature
Several recent developments point toward better streaming architectures:
Research	Relevant innovation
Moonshine, 2024	RoPE and efficient variable-length ASR
Moonshine v2, 2026	Bounded sliding-window streaming encoder
Zhou et al., Interspeech 2025	Causal CTC and Whisper attention-based second-pass decoding
Delayed Streams Modeling, 2025	Streaming sequence learning with synchronized delayed output streams
Hibiki, ICML 2025	Adaptive output timing and multi-stream processing
Hibiki-Zero, 2026	Sequence-level reward optimization of output latency


arXiv+5
B. Which backbone would I actually investigate?
Architecture	SIRLOIN potential	Main concern
Encoder-heavy Whisper	High	Large decoder pruning may damage rare-word priors
Moonshine v2-inspired model	High	Streaming does not automatically imply strict frame causality
Causal FastConformer-TDT	High	Published offline checkpoints may require noncausal context
CTC + integrated Whisper rescoring	Very high feasibility	Candidate coverage and delayed commitment
DSM-inspired neural/text streams	Very high scientific novelty	Training alignment and losing pretrained Whisper advantages
Mask-predict refinement	Moderate	Requires bounded mutable suffix
Block diffusion	Low immediate priority	Multiple refinement passes and uncertain mobile cost

I would not immediately discard Whisper's pretrained decoder. It is too valuable given your limited real data.

Instead, change how the decoder interacts with neural time.
C. Proposed architecture: event-driven speech decoding
Use three streams:
1. A continuous neural state stream at 50 Hz.
2. An articulatory or phoneme-event stream at approximately 12.5–25 Hz, or an adaptive rate.
3. A text token stream that updates only when sufficient evidence becomes available.
Illustrative asynchronous streams. Text emission is triggered by accumulated causal evidence rather than a requirement to decode every frame or chunk.
The encoder accumulates evidence continuously. A lightweight transducer or hazard model determines when the evidence supports a new phoneme or text unit.

Whisper then scores a small number of competing textual trajectories.

This is related to token-and-duration transducers, but with a neuroscience-specific state representation: the neural activity determines the speech evidence and emission timing, rather than treating every 320 ms window as an equivalent decoding event.
D. Go beyond standard U2: bounded deliberation
Maintain an immutable committed prefix and a small mutable suffix.

The suffix can be rescored using:
- The existing Whisper decoder.
- Phoneme-CTC alignment scores.
- A small reverse-direction verifier trained on already observed neural states.
A right-to-left text scorer does not necessarily violate neural-input causality. It can evaluate a candidate over available states, but it cannot revise earlier committed output without counting that revision or delaying commitment.

This distinction is essential.

Your current results show only about 0.09 pp improvement between the committed 320 ms configuration and unrestricted decoding. Therefore, I would not expect a large gain from simply permitting more revision.

The benefit of this architecture must come from better evidence aggregation and candidate ranking, not from silently increasing output delay.
E. ANE and memory feasibility
A possible target model would have:
- 130–180M encoder and frontend parameters.
- 40–80M decoder parameters.
- A small phoneme-event head and transducer joint network.
- Total model size around 180–270M parameters.
These are architectural budgets, not verified sizes of an existing checkpoint.

An encoder-heavy architecture could free memory for longer evidence retention or more diverse candidate generation.

However, retaining a four-layer decoder does not guarantee preserving Whisper's rare-word recognition capabilities. Decoder-depth distillation would be necessary.
F. One-day pilot
Use your current Small causal encoder.

Train only a small streaming phoneme-event model, or use the existing CTC heads to prototype it without retraining.

Compare:
- Original beam-3 decoding.
- CTC-generated proposals with existing Whisper rescoring.
- Neural-evidence-triggered proposal updates.
- Phoneme posterior-guided branch expansion at uncertain words.
- A small mutable suffix with identical maximum commitment latency.
Go/no-go criterion: At least 0.3 pp improvement under a matched latency protocol, or a substantial decrease in causal oracle WER without increasing commitment delay.

I would only fund a full DSM- or TDT-style model if this pilot establishes that event-driven evidence aggregation is valuable.

Breakthrough 7 — Cross-brain teacher distillation without deploying a foundation model
0.3–1.0 pp potential · Data-intensive · Deployment-neutral
A. Literature
The 2024–2026 literature increasingly suggests that neural pretraining can improve the sample efficiency of BCI decoders.
- A Generalist Intracortical Motor Decoder, 2025. Pretrains on approximately 2,000 hours of intracortical motor data spanning more than 30 humans and monkeys, obtaining transfer across multiple downstream tasks. The study also highlights sensor variability as a persistent challenge. 
  
  PubMed
- Zhang et al., ICLR 2026 — A cross-species neural foundation model for end-to-end speech decoding. Establishes the relevance of cross-task neural pretraining and cross-modal alignment for attempted and imagined speech. 
  
  ICLR Proceedings
- Cross-brain transfer of high-performance intracortical speech and handwriting BCIs, 2026. Demonstrates that dataset-specific input layers are critical. Importantly, the strongest benefit is established in low-data settings, and electrode-permuted same-subject data can sometimes be more beneficial than cross-subject transfer. 
  
  PubMed
The last point should temper expectations. T15 already has 8,072 training utterances. Training on more participants is not automatically beneficial.
B. Proposed mechanism: a universal articulatory teacher
Rather than directly deploying a neural foundation model, train a larger offline teacher that learns a shared speech-motor representation from:
- T15's existing real training data.
- The additional 2,778 converted Wairagkar trials.
- Other compatible speech BCI participants.
- Unlabeled neural recordings where legitimately available.
- Acoustic and phonetic targets.
Each participant and recording session gets a separate learned input transform. The deeper representation is shared.

The critical departure from your previous distillation is that the student should not imitate arbitrary future-aware hidden states.

Distill instead:
1. Phonetic posterior distributions.
2. Calibrated confusion probabilities.
3. Shared articulatory embeddings predictable from causal prefixes.
4. Sequence-level preferences.
5. Teacher confidence and uncertainty.
You can use a very large teacher during training while deploying the same 244M model.
C. The strongest version: learning an anatomy-aware representation
Your channels have physical structure: TX and SBP features paired by electrode, electrodes grouped by Utah array, and arrays covering distinct cortical regions.

Use electrode tokens and array-level positional or anatomical embeddings during pretraining.

Generate systematic electrode permutations, channel dropout and mixing transformations consistent with the neural recording process.

Instead of asking the downstream model to memorize specific channels, ask it to infer the common articulatory variables that those channels observe.

This could create a frontend that is much less sensitive to both cross-subject variation and Day 41-type changes.
D. Why the extra Wairagkar data is immediately interesting
The additional 2,778 trials represent approximately a 34.4% increase over your existing 8,072 trials.

A large proportion of the benefit of neural foundation models may be attainable more cheaply through additional same-participant real recordings.

More importantly, the brain-to-voice dataset provides an opportunity to learn acoustic and temporal structure beyond sentence-level transcription.

Your reported 9.4% frozen readout WER on converted data, compared with 6.6% on the native domain, suggests that the conversion preserves substantial speech information, although residual domain shift is still significant.
E. Fatal failure modes
There is a potentially serious data leakage risk because the additional Wairagkar recordings concern the same participant.

The extra trials must be checked for overlap with the BIT validation and locked test sets using recording identifiers, timestamps, acquisition sessions and signal-level fingerprints where necessary. Sentence overlap alone does not identify duplicated neural trials.

Other failure modes include incompatible feature extraction, different array coverage, speech strategies, normalization conventions and timing definitions.

Use domain-specific input transforms and modality masks instead of forcing identical channel coordinates to carry identical meanings.
F. ANE feasibility
Distillation is a deployment-neutral intervention. The universal teacher does not ship.

Use additional auxiliary branches only during training. Fold any linear transformations where possible and retain the existing deployment architecture unless the pretraining study establishes a reason to change it.
G. One-day pilot
Prioritize the extra same-participant recordings over a large cross-subject pretraining project.
Arm	Training data
A	Existing T15 train
B	T15 + converted Wairagkar
C	B + dataset-specific input transforms
D	C + acoustic/phoneme multitask targets
E	C + electrode-permutation pretraining

Compare using a fixed training budget and the same initialization. Pay particular attention to recording-day performance and short-word phoneme error rates.

Go/no-go criterion: At least 0.3 pp improvement over the existing real-only control, or a substantial improvement on held-out sessions without degrading clean-day performance.

Only after that would I invest in a larger cross-brain teacher.

Breakthrough 8 — Counterfactual phonetic verification: make Whisper prove that it heard the word
Original high-upside direction
0.5–1.3 pp potential · Complementary to MWER · Very small possible verifier
A. The underlying problem
Whisper is a probabilistic combination of linguistic expectations and speech evidence.

The model can rank a linguistically common word above a phonemically correct but uncommon word because its internal language prior is too strong relative to its confidence in the neural input.

Your 87.8% unseen-word top-8 coverage is consistent with this hypothesis, although it does not establish it.

Recent ASR work supports the underlying distinction:
- Gong et al., Interspeech 2025 — BR-ASR. Uses speech-conditioned contrastive retrieval and specifically addresses homophone confusion during rare-word recognition. 
  
  ISCA Archive
- Xiong et al., 2026 — Grounded in Sound. Demonstrates the benefit of training with an independent input-fidelity signal rather than optimizing only textual correctness. 
  
  arXiv
I would take this considerably further.
B. Measure how much a candidate is supported by actual neural evidence
For a candidate transcript \(y\), evaluate:
\[
S_{\mathrm{evidence}}(y,x)
=
\log P(y\mid x)
-
\log P(y\mid x_{\mathrm{null}})
\]

where \(x_{\mathrm{null}}\) is a matched null representation, designed to remove phonetic information while preserving appropriate nuisance conditions.

This score approximates how much the neural input contributes to the candidate's probability.

A phrase that Whisper likes regardless of the neural input should receive relatively little evidential credit.

A less common phrase whose probability rises sharply when the correct neural evidence is introduced should receive more credit.

This is conceptually related to conditional pointwise mutual information and internal-language-model correction, but the important extension is to learn neural-specific, localized counterfactuals.

Do not indiscriminately subtract the entire language prior. Linguistic context remains valuable when the neural signal is genuinely ambiguous.
C. Localize the verification to the disputed word
Suppose a candidate beam contains two competing words:
Illustrative decoder confusionHypothesis A

I need a description.

Hypothesis B

I need a prescription.



Ordinary decoder probability
Description


0.76

Prescription


0.24

Neural phonetic evidence
Description


0.21

Prescription


0.79

Hypothetical example: a verifier identifies when neural evidence conflicts with the decoder's preferred linguistic completion.
For each disputed word, use a small candidate-conditioned neural phonetic scorer to measure whether the associated neural interval supports the proposed pronunciation.

The final candidate score could become:
\[
S(y)=
\log P_{\mathrm{Whisper}}(y\mid x)
+\alpha(x,y)S_{\mathrm{phone}}(y,x)
-\beta(x,y)S_{\mathrm{prior}}(y)
\]

The coefficients are learned confidence-dependent gates, not fixed global constants.

When neural evidence is clear, the decoder should rely more strongly on it. When neural evidence is ambiguous, Whisper's linguistic prior should remain useful.
D. The genuinely novel training method: evidence switching
Construct real or synthesized minimal-pair latent segments. Swap the neural evidence supporting one phonetic sequence with evidence supporting a different phonetic sequence, while leaving the surrounding linguistic context unchanged.

Require the model to change its preferred output in response to the neural swap:
\[
\mathcal L_{\mathrm{switch}}
=
\left[
m-s(y^+\mid x^+)+s(y^-\mid x^+)
\right]_+
\]

Add the corresponding inverse condition on \(x^-\).

This differs from ordinary augmentation. You are testing and training the causal dependence of the transcription on phonetic evidence.

The model should not be able to satisfy the objective merely by memorizing which words occur frequently.
E. Why this might outperform ordinary MWER
MWER can learn that a candidate is wrong. It does not explicitly teach the model why it is wrong.

Counterfactual phonetic training attacks the possible mechanism behind the ranking error: excessive dependence on language priors and insufficient sensitivity to localized neural differences.

This is especially valuable for rare words whose pronunciations are distinguishable but whose frequencies are not well represented in the neural training corpus.

Its effect should be complementary to MWER, although some gains will overlap.
F. Fatal failure modes
True homophones cannot always be distinguished through phonetic evidence alone. The language prior is necessary.

Similarly, a zeroed or shuffled neural representation may be outside the model's training distribution, making internal-prior subtraction unreliable.

Finally, independent CTC and Whisper heads can share the same underlying representation errors. Agreement between them is not proof of neural correctness.

Use matched null latents, uncertainty-dependent weighting and a separately trained or earlier-layer phonetic verifier.
G. ANE feasibility
There are two deployment possibilities.

Preferred: Use counterfactual verification only during training and distill its decisions into the existing Whisper model. This adds no deployed parameters or inference cost.

Fallback: Deploy a compact integrated candidate verifier that operates on existing encoder states and a candidate's phoneme sequence.

A 2M-parameter verifier would require approximately 2 MB of W8 weight storage, excluding runtime overhead. It would be an internal neural-evidence model, not an external language model.

Its processing must be bounded to the current available frames and a small number of candidate words.
H. One-day pilot
This can initially be tested without training any new model.

Cache the causal model's N-best candidates and existing phoneme-CTC posteriors. Compute:
1. Existing Whisper ranking.
2. Whisper score minus matched-null score.
3. Whisper + phoneme alignment score.
4. Local disputed-word alignment score.
5. A simple learned gate combining these features, trained exclusively on training-set confusions.
At inference, any diagnostic rescoring must obey the original commitment deadlines.

Go/no-go criterion: Recover at least 20% of the causal N-best oracle gap with evidence-aware reranking, without materially harming common-word recognition.

If successful, train the model to internalize the improved rankings and remove the extra inference procedure.

3. Ranking the top three moonshots
I would rank the experiments using three criteria:
- Conditional WER gain: How much improvement is plausible if the hypothesis is correct?
- Feasibility: How likely is it that the approach can be implemented within your data, compute and deployment constraints?
- Engineering risk: How much architecture replacement, infrastructure work and debugging is required?
The following scores are subjective research-planning estimates rather than statistically calibrated probabilities.
1
Neural-MWER + counterfactual verification
1.20 pp conditional gain · 90% feasibility
0.90




2
Acoustic-manifold transplantation
1.00 pp conditional gain · 75% feasibility
0.50




3
Predictive articulatory buffer + adaptive state
1.25 pp conditional gain · 65% feasibility
0.41




4
Adversarial latent synthesis
0.75 pp conditional gain · 75% feasibility
0.35




5
Cross-brain teacher distillation
0.65 pp conditional gain · 70% feasibility
0.25




6
New asynchronous streaming backbone
1.00 pp conditional gain · 55% feasibility
0.21




Priority score = conditional WER reduction × estimated feasibility / relative engineering risk. Complementary proposals are grouped into research programs.
Moonshot 1: Change what the model optimizes
Neural-grounded MWER + counterfactual preference training.

This is my highest-conviction direction. You already have a reasonably accurate model, meaningful phonetic heads, and compelling sister-project evidence that the correct answer often exists inside the hypothesis space.

The cleanest breakthrough would be to convert oracle coverage into actual accuracy without changing inference.

Conditional target: 4.9–5.4% WER from the existing causal architecture.
Moonshot 2: Change the representation the model learns
Acoustic-manifold transplantation + phonetic latent text injection.

This could turn the project from a small-data intracortical learning problem into a cross-modal speech foundation-model adaptation problem.

Your 5.13% timed latent synthesis result makes this much more compelling than it would have been before the new experiments.

Conditional target: another 0.5–1.0 pp improvement on a successful sequence-trained model, accounting for potential overlap.
Moonshot 3: Change the temporal problem itself
Predictive articulatory buffering + online neural population registration.

This has the greatest potential to become a distinctive neuroscience contribution.

Rather than treating the cortical stream as an imperfect substitute for microphone audio, build an architecture that explicitly exploits preparatory speech-motor activity and compensates for recording nonstationarity.

It could also make SIRLOIN substantially more robust during actual daily use, which validation WER alone may understate.

4. A realistic mathematical path below 4.5%
A useful way to plan the project is in net word edits rather than percentage points.
Interactive breakthrough budget
Adjust the number of net word edits removed by each research mechanism.Projected WER4.39%

Net edits recovered80



Sequence ranking
40 edits




Acoustic / latent generalization
25 edits




Neural drift correction
18 edits




Preparatory dynamics
12 edits




Overlapping gains (subtract)
15 edits





Reset assumptionsIllustrative scenario model, not a predicted experimental result. Baseline: 285 edits over 4,675 words.
An illustrative successful sequence would be:
Intervention	Net or gross edits recovered	Projected WER
Current causal Small	—	6.10%
Sequence-level optimization	40	5.24%
Acoustic/latent generalization	25	4.71%
Online drift correction	18	4.32%
Preparatory modeling	12	4.06%
Account for overlapping improvements	−15	4.39%

This is an ambitious but numerically coherent path.

It does not require every intervention to produce an individually unprecedented result. It requires several complementary mechanisms to recover a modest proportion of the existing errors.

A 4.0% result would be a stretch goal requiring approximately 98 net recovered edits.

5. The experiments I would launch first
I would use the available RTX 5090, RTX 4070 and Colab resources in parallel, but initially allocate them to mechanism-discovery experiments rather than long model training.
Phase 0: Establish the recoverable information
The following five diagnostic experiments should precede major architectural work.
Experiment	Question answered	Decision
Causal N-best oracle audit	Is the correct answer still accessible at L=0?	Determines whether MWER is the primary intervention
Phonetic evidence reranking	Can a second readout distinguish good and bad candidates?	Determines potential for neural-grounded preference learning
Day 41 alignment intervention	Are errors recoverable through registration?	Determines whether online TTT is worthwhile
Future phoneme probes	Is useful preparatory information present?	Determines whether predictive SSM/JEPA work is justified
Acoustic manifold substitution	Can phonetic/acoustic latents drive a causal Whisper decoder?	Determines whether large-scale text injection is viable

The causal oracle audit is the most important
You need to distinguish three different oracle measurements:
1. Full-utterance causal-encoder oracle: Encoder states are causal, but hypotheses can access the entire completed utterance.
2. Streaming mutable-hypothesis oracle: Candidate generation operates chunk by chunk, with some allowable revisions.
3. Commit-constrained oracle: Hypotheses must remain consistent with already committed words under the original output timing policy.
Only the third accurately captures the opportunities available to the deployed streaming system without changing its commitment behavior.

Also compute:
\[
R_{\mathrm{oracle}}
=
\frac{\mathrm{WER}_{\mathrm{baseline}}
-\mathrm{WER}_{\mathrm{new}}}
{\mathrm{WER}_{\mathrm{baseline}}
-\mathrm{WER}_{\mathrm{oracle}}}
\]

This gives the fraction of the original recoverable oracle gap captured by an intervention.

For example, reducing 6.10% to 4.80%, given a 3.00% causal oracle, represents 41.9% oracle-gap recovery.

That is a much more informative scientific metric than reporting WER alone.
Phase 1: Parallel research allocation
Proposed first-week research allocation
Suggested workload distribution; actual runtime will depend on code readiness and throughput.
Ranking

Cross-modal

Neural dynamics

Integration


Resource	Initial assignment
RTX 5090, 32 GB	Causal beam audits, cached-state sequence training, MWER versus preference objectives
RTX 4070, 12 GB	Temporal phoneme probes, Day 41 alignment, small state-space adaptation modules
Colab A100-class compute	Acoustic target extraction, larger manifold-alignment and distillation experiments
Mac ANE	Core ML conversion, causality tests, W8 verification and runtime profiling

I would reserve the majority of your 1,226 Colab compute units until the early pilots establish a mechanism worth scaling.

6. Recommended SIRLOIN v3 architecture
My highest-conviction v3 is not a completely new backbone. It is a fundamentally new training system built around a carefully chosen deployable architecture.
SIRLOIN v3 — Predictive grounded speech decoder
Target architecture, subject to each component passing its individual falsification experiment.
6.1 Neural frontend
Replace the four-level hard-decimation U-Net with an information-preserving causal multiscale architecture, if the predictive pilot succeeds.

The key idea is to preserve both polyphase components of the signal rather than selecting only even-indexed frames.

A simple causal downsampling operator can combine:
\[
u_k=W_0h_{2k}+W_1h_{2k-1}
\]

This uses only frames available at \(2k\).

A more ambitious implementation uses a full-resolution short convolutional branch and a slower recurrent planning branch. This would preserve fine temporal distinctions while offering an effective long memory.

I would target 6–10M parameters for the replacement frontend.
6.2 Whisper backbone
Keep Whisper-Small as the initial reference backbone.

Allow training to adapt more broadly where the cross-modal alignment and acoustic rehearsal experiments demonstrate value. Do not make increasing LoRA rank the center of the project.

The reason to preserve the pretrained backbone is that your neural dataset is small relative to the linguistic generalization demanded by the task.
6.3 Distillation philosophy
Retire unqualified future-aware hidden-state matching as the principal method of causal learning.
Existing approach	Proposed replacement
Encoder hidden-state MSE	Causally predictable phonetic/acoustic targets
Decoder hidden-state MSE	Sequence preferences and evidence-conditioned posterior matching
Full-utterance logit KD	Causal-prefix teacher distributions where possible
Raw-space synthetic augmentation	Acoustic-manifold and causal latent injection
Static day registration	Meta-learned adaptive state
CE-dominated optimization	CE initialization followed by sequence-level risk minimization

The original KD mechanism clearly had value: the Base ablation shows substantial gains from logit distillation. The proposal is not to eliminate distillation, but to distinguish useful information transfer from impossible representation imitation.
6.4 Training sequence
Stage	Objective	Purpose
I	Phonetic/acoustic alignment and predictive SSL	Establish robust speech representation
II	Text CE + CTC + causally compatible KD	Train accurate baseline decoder
III	Real and synthetic acoustic/latent rehearsal	Improve rare-word generalization
IV	Neural-MWER and counterfactual preferences	Correct model ranking
V	Conversational and prefix-risk training	Preserve always-on behavior
VI	W8 conversion and quantized evaluation	Verify deployed accuracy and speed

Do not automatically combine all successful experiments in a single full training run. Introduce components sequentially and measure their incremental benefit.

I would initially prioritize Stages IV and V on the existing causal checkpoint before spending compute on Stages I–III.

7. Strict causality and ANE deployment: the non-negotiable details
There are several important distinctions that Paper 1 should make explicit.
7.1 Zero lookahead is not zero output latency
A model can have strictly causal encoder states and still wait 320 ms for a chunk or additional time before committing a word.

Separate:
\[
L_{\mathrm{encoder}}
\]

\[
L_{\mathrm{chunk}}
\]

\[
L_{\mathrm{commit}}
\]

\[
L_{\mathrm{compute}}
\]

The fact that a word is predicted using currently available neural activity before its associated acoustic realization does not violate causality. That is precisely the predictive motor-state hypothesis.

However, delaying commitment until additional neural frames arrive can improve WER even if the encoder itself uses no right context.

Report both.

I would evaluate a crisp frontier:
Encoder lookahead	Purpose
0 ms	Primary SIRLOIN result
20 ms	Single-frame sensitivity
40 ms	Small local context
80 ms	Comparable to several streaming BCI systems
160 ms	Meaningful accuracy–latency trade-off
320 ms	Diagnostic upper comparison

Measure actual word commitment latency separately for every configuration.
7.2 W8 package size is not peak RAM
Your 256 MB combined Core ML packages are encouraging, but they do not establish that the model remains below 450 MB resident memory.

For example, the naive FP16 KV-cache memory for a 12-layer, 768-dimensional transformer is:
\[
M_{\mathrm{KV}}
=2N_{\mathrm{layers}}Td_{\mathrm{model}}b
\]

where \(b=2\) bytes for FP16.
Approximate KV-cache budget
Cached neural frames512 (10.24 seconds)

Encoder layers12 layers


[x] Include a 12-layer decoder cross-attention KV cache

Encoder KV cache18.9 MB

Weights + selected KV caches281.7 MB


Illustrative lower-level tensor accounting for 244M one-byte weights. Excludes decoder self-attention caches, beam state, activations, quantization metadata, runtime buffers and possible weight expansion. Actual Core ML memory can differ substantially.
At a 2,560-frame context, naive encoder and decoder cross-attention caches together could consume approximately 189 MB.

Together with 244 MB of raw W8 weights, that approaches your RAM limit before accounting for several important runtime allocations.

That is one reason to investigate compact recurrent neural states and bounded local attention even if they do not immediately reduce WER.

Apple's Core ML documentation confirms support for stateful model inference and 8-bit weight quantization. It does not guarantee that a particular recurrent architecture, state update, or compression pattern executes entirely on the ANE. 

Guide to Core ML Tools+1

7.3 Compatibility matrix
Proposal	Deployment changes	Strict neural L=0 feasible?	ANE risk
MWER / SimPO / GRPO	Updated existing weights	Yes	Very low
Acoustic training supervision	None necessarily	Yes	Very low
Latent synthesis	None necessarily	Yes	Very low
Cross-brain teacher	None necessarily	Yes	Very low
Counterfactual training	None necessarily	Yes	Very low
Dynamic registration	Small recurrent state	Yes	Low–moderate
Predictive SSM	New recurrent frontend	Yes	Moderate
Full Mamba/DeltaNet replacement	New sequence backbone	Yes in principle	High
TDT / DSM	New streaming decoder	Yes with proper alignment	Moderate–high
Block diffusion	Repeated suffix refinement	Only over available inputs	High

The easiest route to a deployable breakthrough is therefore training-time complexity rather than inference-time complexity.
7.4 Required deployment tests
Every winning model must pass:
- Prefix-invariance testing in FP64 and after Core ML conversion.
- Batch-versus-streaming equivalence, including arbitrary chunk boundaries.
- Future perturbation testing of all frontend and recurrent state paths.
- W8 versus floating-point WER and rare-word WER comparison.
- ANE operation-placement profiling, rather than assuming all supported operators execute there.
- Sustained p50, p95 and p99 chunk-processing latency.
- Peak resident memory under long conversations, beam expansion and repeated state updates.
- Silence hallucination, pause recovery and turn-boundary tests.
I would require these tests on the target iPhone before claiming mobile deployment. Your current Mac ANE result is useful preliminary evidence, not direct verification of the phone's performance.

8. Protect the validity of the eventual paper
The primary danger of this ambitious research program is not simply that the ideas fail. It is that extensive experimentation against the same 713 validation trials gradually turns BIT-val into a training signal.

Your test lock is necessary, but an additional internal development protocol is advisable.
8.1 Create pseudo-unseen and pseudo-drift evaluation sets
Use a nested split within the 8,072 training trials.

Include whole words excluded from the corresponding model-training fold, recording blocks excluded from training, chronological held-out sessions, difficult phonetic minimal pairs, and controlled electrode drift.

Develop the objectives, sample-generation policy and adaptation rules using these internal folds.

Only run the full BIT-val evaluation after an experimental design and checkpoint-selection rule are defined.
8.2 Require paired uncertainty estimates
At 4,675 words, a 0.1 pp improvement represents fewer than five edits. Those edits may be concentrated in one recording block.

For every major result, report:
Metric	Reason
Micro-averaged WER	Primary benchmark
Paired day/block bootstrap interval	Accounts for correlated errors and neural drift
Rare/unseen WER	Lexical generalization
Common-word WER	Detects excessive rare-word boosting
Causal N-best oracle WER	Representation/candidate coverage
Oracle-gap recovery	Ranking quality
Phoneme error rate	Speech-motor evidence fidelity
Word commitment latency	Practical causal performance
False speech during silence	Always-on safety and usability

Day 41 should become a motivating failure case, not a single hand-tuned target.

The claim that 98.5% of wrong trials are ranking errors also needs a more stringent decomposition. A reference having lower forced sequence probability than the top hypothesis does not, by itself, establish that correcting the ranking is possible with the existing information. Validate candidate reachability, reference margins, prefix pruning and independent phonetic support.
8.3 Benchmark against an equally improved offline teacher
If causal SIRLOIN reaches 4.39% while the old offline teacher remains at 4.56%, that is an impressive result.

However, for scientific completeness, apply the successful sequence-level and cross-modal interventions to an offline model too.

There are two separate scientific questions:
1. Can the causal model outperform the previous offline benchmark?
2. How much causal accuracy loss remains when the offline and causal models receive equally effective training?
The first measures engineering progress. The second measures the actual penalty associated with causality.

9. Additional literature worth examining closely
These are the papers I would assign the research team, in priority order, beyond reading the original FETTUCCINE work.
Priority	Paper	Direct implication
1	Abramovich Krasa et al., Premotor cortex uses a compositional neural geometry to plan words, 2026  PubMed	Direct biological motivation for preparatory phoneme modeling
2	Wairagkar et al., Brain2voice 2.0, 2026  PubMed Central (PMC)	High-fidelity causal acoustic and phonetic neural supervision
3	Shivakumar et al., Group Relative Policy Optimization for Speech Recognition, 2025  arXiv	Sequence-level optimization
4	Zeyer et al., One Mean Log-Mel Vector per Phoneme, 2026  arXiv	Extremely inexpensive phonetic text injection
5	Xiong et al., Grounded in Sound, 2026  arXiv	Independent input-evidence rewards
6	Sun et al., Learning to (Learn at Test Time), 2025  Proceedings of Machine Learning Research	Fast-weight adaptation
7	Zhang et al., A cross-species neural foundation model for end-to-end speech decoding, 2026  ICLR Proceedings	Cross-modal neural representation learning
8	Zeghidour et al., Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling, 2025  arXiv	Native streaming sequence architecture
9	Zhou et al., Adapting Whisper for Streaming Speech Recognition via Two-Pass Decoding, 2025  ISCA Archive	Integrated causal CTC-attention decoding
10	Yang et al., Gated Delta Networks, 2025  Research	Selective recurrent memory modification
11	Kudlur et al., Moonshine v2, 2026  arXiv	Bounded streaming speech encoders
12	Kumar et al., When Synthetic Speech Is All You Have: Better Call GRPO, 2026  arXiv	Sequence training under synthetic-to-real mismatch

There is also a particularly relevant 2026 longitudinal study of T15's real-world use, Long-term independent use of an intracortical brain–computer interface for speech and cursor control. It describes continued decoder recalibration, a causal transformer phoneme decoder, and changes in attempted speaking strategy over time. This is valuable evidence that robustness and physiological adaptation should be central design goals rather than secondary optimizations. 

DOI

Several of the 2026 works are preprints. Their results should be treated accordingly, and they use different datasets, evaluation protocols and model sizes. In particular, Brain2voice 2.0's human-transcribed synthesis WER is not directly comparable to BIT-val transcription WER.

10. My final research recommendation
If I were allocating the lab's next major experimental cycle, I would distribute the effort approximately as follows:


Ranking and neural grounding

35%


Acoustic manifold and synthesis

25%


Online registration

20%


Preparatory motor dynamics

15%


New backbone exploration

5%




I would deliberately allocate very little initial compute to wholesale backbone replacement. Mamba, RWKV, Moonshine, TDT and DSM are intellectually interesting, but your strongest new empirical findings point more directly toward decision-making, representation alignment and neural drift.

The architecture should follow the discovery of the bottleneck, not precede it.

My single preferred experimental trajectory is:

SIRLOIN v2g → causal oracle audit → Neural-MWER → counterfactual phonetic grounding → acoustic-manifold training → adaptive predictive neural frontend → integrated SIRLOIN v3.

I would view the following WER milestones as conditional research targets:
Outcome	Interpretation
5.3–5.5%	Meaningful progress, but not the desired breakthrough
4.8–5.2%	Strong causal sequence-level improvement
4.3–4.5%	Breakthrough; outperforms the existing offline teacher
3.8–4.2%	Exceptional result, requiring unusually successful combined interventions

These are targets rather than statistically supported forecasts. I have not executed experiments against your checkpoints, inspected the complete implementation, or compiled the proposed new modules on the ANE. The feasibility estimates, module sizes and training allocations are engineering decisions I made from your technical brief and the retrieved literature; they require experimental verification.
The larger scientific opportunity
FETTUCCINE demonstrates that pretrained speech recognition models can make brain-to-text decoding efficient enough for mobile hardware. 

PubMed Central (PMC)

SIRLOIN could establish something beyond that:
A causal speech neuroprosthesis does not need to compensate for missing future neural information by relying on increasingly powerful language models. It can instead exploit preparatory motor representations, learn a generalizable acoustic manifold, adapt to changing neural populations, and optimize sequence decisions directly against transcription error.

If your causal model's commit-constrained oracle resembles the sister project's offline oracle, I would regard breaking 4.5% as a credible research objective.

The most important breakthrough may not be building a model that knows more. It may be building a model that makes better use of what the brain has already told it.

10m49s · Latest[browser] · ↑7.22k ↓18.89k ↻0 Δ26.11k
files=1
