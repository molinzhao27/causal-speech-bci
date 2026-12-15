Launching browser mode (target=GPT-6; requested=gpt-6-pro) with ~6,422 tokens.
This run can take up to an hour (usually ~10 minutes).
[browser] Browser control: launch visible Chrome; keeps Chrome in the background.
[browser] Browser guidance: Manual-login mode may show the persistent Oracle Chrome profile for sign-in or automation.
[browser] Browser guidance: Oracle opens its tab in a background window and skips Chrome activation during launch, tab creation, and send (--browser-no-focus). A reattach that falls back to relaunching Chrome can still bring it forward.
[browser] Acquired ChatGPT browser slot 0a1b43d5 (3 max).
[browser] Thinking time: High
[browser] ChatGPT thinking - 30s elapsed; status=response streaming; source=inline
[browser] ChatGPT thinking - 1m 0s elapsed; status=response streaming; last change 29s ago; source=inline
[browser] ChatGPT thinking - 1m 30s elapsed; status=response streaming; last change 59s ago; source=inline
[browser] ChatGPT thinking - 2m 0s elapsed; status=response streaming; last change 1m 30s ago; source=inline
[browser] ChatGPT thinking - 2m 30s elapsed; status=response streaming; last change 2m 0s ago; source=inline
[browser] ChatGPT thinking - 3m 0s elapsed; status=response streaming; last change 2m 30s ago; source=inline
[browser] ChatGPT thinking - 3m 30s elapsed; status=response streaming; last change 3m 0s ago; source=inline
[browser] ChatGPT thinking - 4m 0s elapsed; status=response streaming; last change 3m 30s ago; source=inline
[browser] ChatGPT thinking - 4m 30s elapsed; status=response streaming; last change 4m 0s ago; source=inline
[browser] ChatGPT thinking - 5m 0s elapsed; status=response streaming; last change 4m 30s ago; source=inline
[browser] ChatGPT thinking - 5m 30s elapsed; status=response streaming; last change 5m 0s ago; source=inline
[browser] ChatGPT thinking - 6m 0s elapsed; status=response streaming; last change 5m 30s ago; source=inline
[browser] ChatGPT thinking - 6m 30s elapsed; status=response streaming; last change 6m 0s ago; source=inline
[browser] ChatGPT thinking - 7m 0s elapsed; status=response streaming; last change 6m 30s ago; source=inline
[browser] ChatGPT thinking - 7m 30s elapsed; status=response streaming; last change 7m 0s ago; source=inline
[browser] ChatGPT thinking - 8m 0s elapsed; status=response streaming; last change 7m 30s ago; source=inline
[browser] ChatGPT thinking - 8m 30s elapsed; status=response streaming; last change 8m 0s ago; source=inline
[browser] ChatGPT thinking - 9m 0s elapsed; status=response streaming; last change 8m 30s ago; source=inline
[browser] ChatGPT thinking - 9m 30s elapsed; status=response streaming; last change 9m 0s ago; source=inline
[browser] ChatGPT thinking - 10m 0s elapsed; status=response streaming; last change 9m 30s ago; source=inline
[browser] ChatGPT thinking - 10m 30s elapsed; status=response streaming; last change 10m 0s ago; stale-hint=no UI progress change; source=inline
[browser] ChatGPT thinking - 11m 0s elapsed; status=response streaming; last change 10m 30s ago; stale-hint=no UI progress change; source=inline
[browser] ChatGPT thinking - 11m 30s elapsed; status=response streaming; last change 11m 0s ago; stale-hint=no UI progress change; source=inline
[browser] ChatGPT archive skipped (conversation-menu-not-found).
[browser] ChatGPT browser slot 0a1b43d5 release decision: isLastLease=true; remaining=0; remainingSessions=none.
[browser] ChatGPT browser slot 0a1b43d5 is final; terminating shared Chrome (session=sirloin-sota-causal-t15-gpt6pro; controllerPid=131; chromePid=501; chromePort=56118; target=8EE5CD072EB840CEBFC959ACE1EA8EDA; launch=launched).
[browser] Released ChatGPT browser slot 0a1b43d5.
[browser] Model selection evidence: requestedKey=gpt-6-pro; target=GPT-6; resolvedLabel=GPT-6; status=already-selected; strategy=select; verified=yes; source=chatgpt-model-picker; capturedAt=2026-12-09T08:36:19.864Z
[browser] Thinking effort evidence: requestedLevel=extended; status=switched; resolvedLabel=High; verified=yes; failClosed=no; targetModelKind=(none); observedModelKind=(none); source=chatgpt-thinking-picker; capturedAt=2026-12-09T08:36:20.265Z
Answer:
# **SIRLOIN v3: Scientific and Engineering Battle Plan**

## **Executive assessment**

After examining the supplied technical brief, I do **not** think the current 6.10% WER represents the fundamental performance limit of strictly causal intracortical speech decoding. It looks substantially more like an optimization, representation-learning, and neural-domain adaptation problem than an unavoidable causality penalty.

The distinction is important. You are attempting to convert a bidirectionally pretrained speech recognition architecture, originally designed for an entirely different input modality, into a frame-causal neural decoder while simultaneously changing its frontend normalization, temporal downsampling, attention structure, and training objective.

There are several independent opportunities for improvement within those changes, and none inherently requires abandoning zero lookahead or mobile deployment.

My highest-conviction direction for SIRLOIN v3 is:

- Replace full-context hidden-state distillation with causally compatible output and alignment distillation.
- Preserve the strongest portions of the existing U-Net while repairing its normalization and multiscale information propagation.
- Increase the trainable capacity of the Whisper encoder substantially, without increasing inference parameter count.
- Treat sparse-day neural adaptation as a separate statistical estimation problem.
- Exploit the existing auxiliary CTC heads as independent neural evidence during beam search.
- Prioritize the additional 2,778 real T15 trials over imperfect synthetic neural activity.
- Optimize explicitly for prefix-conditioned decoding rather than assuming a good causal encoder automatically produces a good streaming decoder.

I would **not** immediately replace Whisper with Mamba, build an entirely new Conformer backbone, increase model size to Medium, or conduct another 400–800 epoch training run with the existing objective.

T15 All-45 · BIT-val · WER

Current SIRLOIN Small

# **6.10%**

Proposed v3 target

# **4.9–5.3%**

Offline teacher

# **4.56%**

Base without KD

10.16%

Base v2g Conv-FT

7.32%

Small v2g Conv-FT

6.10%

v3 conservative target

5.30%

v3 stretch target

4.90%

Offline Small Teacher

4.56%

The v3 targets are engineering forecasts, not measured results or statistical confidence intervals.

At 4,675 reference words, the absolute number of errors you need to recover is surprisingly manageable:

| Target WER               | Maximum word edits | Edits to recover from current 285 |
| ------------------------ | ------------------ | --------------------------------- |
| 6.10% — current          | 285                | —                                 |
| 5.75%                    | 268                | 17                                |
| 5.50%                    | 257                | 28                                |
| 5.30%                    | 247                | 38                                |
| 5.20%                    | 243                | 42                                |
| 5.00%                    | 233                | 52                                |
| 4.80%                    | 224                | 61                                |
| 4.56% — teacher, rounded | 213                | 72                                |

You do not need a revolutionary improvement across every trial to reach 5.0–5.3%. You need to recover approximately **38–52 net word errors**.

That is the scale on which I would design, evaluate, and prioritize experiments throughout this project.

# **Part I. Root-cause analysis of the 1.54 pp gap**

## **1. What your current results establish**

Before allocating the gap, there are four particularly important observations.

**First, conventional streaming decoding is not your dominant bottleneck.** Changing the chunk size from 320 ms to 1,280 ms and removing the confidence-based commitment constraint improves WER by only approximately 0.09 pp. You should not spend weeks optimizing Conf-LA3 before fixing the underlying representation quality.

**Second, the sparse 2025 tail is disproportionately important.** Its 566 reference words contain 28 of the 72 excess errors relative to the teacher.

### **Where the additional 72 word errors occur**

Share of validation words

4,675 words

74.6%

13.3%

12.1%

Share of excess word errors

72 additional edits

34

10

28

Days 0–33

Days 34–38

Days 39–44

**Third, the Small training curve is not consistent with a simple model-capacity limitation.** Training loss continues to improve while validation WER deteriorates. Giving the student more time to fit its existing objective is evidently not sufficient.

**Fourth, the 4.56% teacher is a reference point, not a theoretical ceiling.** A causal model trained on additional real trials, better objectives, better alignment, and better regularization could outperform that particular offline teacher. The true causal Bayes-optimal WER is unknown.

### **Important discrepancy in the current results**

Your day-bucket counts sum to 285 student edits, consistent with 6.10% WER. However, the error-type breakdown reports 292 errors:

- 283 substitutions
- 4 deletions
- 5 insertions

That corresponds to 6.25%, not 6.10%.

Before using these error statistics to optimize the architecture, I would identify whether the discrepancy comes from a different checkpoint, decoder configuration, text-normalization pipeline, or alignment implementation.

The seven-edit discrepancy alone is **0.15 pp**, larger than some of the improvements you are currently attempting to measure.

## **2. Quantitative root-cause ranking**

The existing experiments do not uniquely identify how much each architectural component contributes. Multiple changes interact, particularly hidden-state KD, encoder adaptation, and sparse-day alignment.

Nevertheless, the following is my working attribution model for prioritizing experiments.

### **Hypothesized allocation of the 1.54 pp gap**

Training objective and KD mismatch

0.42 pp

Approximately 20 excess word edits

Sparse-day neural adaptation

0.37 pp

Approximately 17 excess word edits

Causal frontend limitations

0.32 pp

Approximately 15 excess word edits

Whisper adaptation bottleneck

0.25 pp

Approximately 12 excess word edits

Residual causal-information limitation

0.18 pp

Approximately 8 excess word edits

Illustrative attribution prior, not a measured decomposition. Interactions can redistribute these contributions substantially.

| Rank | Bottleneck                      | Working attribution | Plausible recoverable improvement     | Confidence it matters       |
| ---- | ------------------------------- | ------------------- | ------------------------------------- | --------------------------- |
| 1    | Training/KD mismatch            | 0.42 pp             | 0.15–0.55 pp                          | High                        |
| 2    | Sparse-day adaptation           | 0.37 pp             | 0.15–0.45 pp                          | High                        |
| 3    | Causal frontend                 | 0.32 pp             | 0.10–0.45 pp                          | Moderately high             |
| 4    | Whisper adaptation              | 0.25 pp             | 0.10–0.40 pp                          | Moderately high             |
| 5    | Causal information availability | 0.18 pp             | Generally requires delay or lookahead | Low confidence in magnitude |

These are deliberately skeptical estimates. Recovering the upper bound of every component simultaneously is unlikely, because several interventions will recover the same errors.

## **3. Training and knowledge distillation: my primary suspect**

### **3.1. Why the current hidden-state objective is structurally problematic**

Your teacher and student are learning different conditional representations.

For the teacher:

\\[ h_t^T=f_T(x\_{1:T})\_t \\]

For the strictly causal student:

\\[ h_t^S=f_S(x\_{1:t}) \\]

Your encoder hidden-state KD objective is effectively:

\\[ \mathcal L\_{\mathrm{hidden}} =\sum_t\\|h_t^S-h_t^T\\|\_2^2 \\]

The student is being asked to reconstruct a representation that contains information not necessarily observable at time \\(t\\).

Under squared-error regression, the optimal causal predictor of the teacher's representation becomes:

\\[ h_t^{S\*}=\mathbb E[h_t^T\mid x\_{1:t}] \\]

This has an undesirable consequence: when multiple future speech continuations are plausible, the student may learn an average representation rather than a discriminative representation of the evidence currently available.

Hidden-state KD penalizes differences between representations formed from different information sets. The orange frames are unavailable to the causal student at time t.

Importantly, this is not merely theoretical speculation. The streaming ASR literature has explicitly identified contextual mismatch between teacher and student encoder representations. Shim et al. (Interspeech 2023), for example, use auxiliary non-streaming branches so that intermediate feature distillation operates between representations with compatible context. More recent work has also explored causal self-distillation to avoid temporal alignment mismatch.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.isca-archive.org\&sz=32)

ISCA Archive+1



### **3.2. Decoder hidden-state KD may be the larger problem**

I am more suspicious of your decoder hidden KD at `0.25` than your encoder hidden KD at `0.08`.

Whisper's decoder hidden states jointly encode:

- Linguistic context from previous tokens.
- Cross-attended neural evidence.
- Learned alignment behavior.
- Token confidence and sentence-level disambiguation.
- Evidence about sentence completion and EOS.

An offline teacher decoder can access bidirectionally contextualized neural representations that a prefix-conditioned streaming student cannot.

However, there is an important qualification: **a full-utterance causal encoder followed by a decoder attending to the entire completed utterance can still use later evidence to decode earlier words.** Thus, decoder hidden KD is not automatically incompatible with every full-utterance causal training example. The mismatch is especially severe when supervising streaming prefixes with representations computed from the complete utterance.

You should test encoder and decoder hidden KD separately.

| Training objective        | My hypothesis                                                 |
| ------------------------- | ------------------------------------------------------------- |
| Logit-only KD             | Best low-risk starting point                                  |
| Encoder hidden KD only    | May improve feature transfer early, potentially harmful later |
| Decoder hidden KD only    | Potentially distorts alignment and prefix uncertainty         |
| Both hidden losses        | Largest opportunity for conflicting gradients                 |
| Prefix-matched teacher KD | Better information compatibility                              |
| Causal-to-causal self-KD  | Best candidate for second-generation distillation             |

### **3.3. The beam-search behavior is suggestive, but not proof of overconfidence**

Your Small model's approximately 0.06 pp beam-search improvement, followed by a larger improvement after Conv-FT, is compelling evidence that something about the posterior distribution or hypothesis ranking changed.

But I would not conclude that hidden-state KD necessarily caused overconfidence without measuring it.

Four different mechanisms could explain this behavior:

| Mechanism                  | Diagnostic signature                                                      |
| -------------------------- | ------------------------------------------------------------------------- |
| Posterior overconfidence   | High logit margins, poor calibration, alternative hypotheses pruned early |
| Poor neural representation | Correct word absent even from beam 32                                     |
| Bad sequence ranking       | Correct transcript appears in N-best but is not ranked first              |
| Streaming alignment error  | Correct alternatives emerge later but have already been committed         |

Measure all four, especially oracle N-best WER.

Also, do not assume applying a single temperature after training will automatically fix decoding. For an isolated token distribution, temperature cannot change the greedy argmax. In sequence beam search, it can change ranking and pruning through prefix-dependent normalization, but it cannot recover evidence that the model never learned.

### **3.4. The actual KD gradient weights may be very different from their nominal coefficients**

This is an important implementation trap.

The following numbers do not establish their relative optimization influence:

```
kd_hidden       = 0.08
kd_dec_hidden   = 0.25
kd_logit        = 0.55
```

You need to inspect:

- KL reduction mode: `batchmean`, token mean, or vocabulary mean.
- Whether the \\(T^2\\) scaling factor is included in temperature KD.
- Whether hidden MSE is averaged across channels, tokens, and valid frames.
- Whether padding, prefix sinks, EOS and synthetic flush frames are masked.
- Whether the teacher and student have identical token shifts.
- Whether the teacher is in `eval()` mode.
- Gradient magnitudes on the adapter, encoder LoRA, and decoder LoRA separately.

For each loss component \\(i\\) and parameter group \\(g\\), record:

\\[ G\_{i,g}=\\|\nabla\_{\theta_g}\lambda_i\mathcal L_i\\|\_2 \\]

and pairwise gradient alignment:

\\[ C\_{ij,g}= \frac{\nabla\_{\theta_g}\mathcal L_i \cdot\nabla\_{\theta_g}\mathcal L_j} {\\|\nabla\_{\theta_g}\mathcal L_i\\| \\|\nabla\_{\theta_g}\mathcal L_j\\|} \\]

If hidden KD repeatedly has negative cosine similarity with supervised CE or phoneme CTC, particularly on late-day examples, that is much stronger evidence of objective conflict than the loss values themselves.

**My intervention:** remove both hidden losses, retain logit KD, and measure whether the model regains generalization and better beam-search diversity.

Expected improvement: **0.15–0.55 pp**, with a working expectation of approximately 0.30–0.40 pp.

## **4. CausalNeuralAdapter: the second major architectural opportunity**

### **4.1. FrameLayerNorm is causal, but it removes potentially useful information**

Per-frame LayerNorm removes the mean and standard deviation across channels independently at every 20 ms frame.

Consequently, if two input activation vectors differ only by a positive scalar and common offset, their normalized representations are approximately identical:

\\[ \operatorname{LN}(ax_t+b) \approx \operatorname{LN}(x_t),\qquad a>0 \\]

That is not necessarily desirable for intracortical data.

Relative changes in activation magnitude may carry information about articulatory effort, movement onset, silence, speech intensity, neural recruitment, or changes in the recording distribution.

The teacher's normalization retains within-utterance temporal amplitude variation relative to its normalization statistics. Your student normalization does not preserve that information in the same way.

I would also verify the implementation of `FrameLayerNorm`. PyTorch LayerNorm applied directly to a tensor of shape `[B,C,T]` can normalize the wrong axis unless the tensor is transposed or the implementation handles this explicitly.

### **4.2. Preferred normalization: causal running group statistics**

I would compare three variants, in this order:

| Normalization                                        | Temporal information                                    | Deployment complexity | Priority          |
| ---------------------------------------------------- | ------------------------------------------------------- | --------------------- | ----------------- |
| Fixed training-set group statistics + learned affine | Preserves temporal magnitude                            | Very low              | First control     |
| Causal exponential moving group normalization        | Preserves temporal variation relative to recent history | Moderate              | Preferred         |
| Frame RMSNorm + explicit amplitude features          | Partially preserves information                         | Low                   | Strong fallback   |
| Pure FrameLayerNorm                                  | Removes frame-level scale and offset                    | Low                   | Existing baseline |

For the exponential version, define group statistics at time \\(t\\):

\\[ m_t=\frac{1}{|g|}\sum\_{c\in g}x\_{t,c} \\]

\\[ q_t=\frac{1}{|g|}\sum\_{c\in g}x\_{t,c}^2 \\]

Then update state using only present and previous frames:

\\[ \mu_t=\beta\mu\_{t-1}+(1-\beta)m_t \\]

\\[ \nu_t=\beta\nu\_{t-1}+(1-\beta)q_t \\]

\\[ \hat x\_{t,c}= \gamma_c\frac{x\_{t,c}-\mu_t} {\sqrt{\max(\nu_t-\mu_t^2,\epsilon)}}+\delta_c \\]

I would initialize the state from training-session statistics rather than zero.

### **Causal normalization memory**

Time constant τ

**640 ms**

80 ms

640 ms

2 s

EMA coefficient at 50 Hz

# **0.9692**

Half-life of past evidence

# **444 ms**

Relative influence of past observations. A longer time constant uses more history, not future information, and therefore does not introduce lookahead.

Start with 16 channel groups and time constants of 320, 640 and 1,280 ms. At downsampled levels, compute \\(\beta\\) using the actual time interval between feature updates, not the original 20 ms interval.

Cumulative temporal normalization has an established precedent in causal speech architectures, including Conv-TasNet, which explicitly replaces global normalization with running statistics when operating causally.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pmc.ncbi.nlm.nih.gov\&sz=32)

PubMed Central (PMC)



There is still a practical caveat: EMA operations across a chunk must be implemented as a causal recurrence or an equivalent triangular calculation. **Normalizing every frame using statistics computed at the end of its chunk introduces leakage.**

For deployment, fixed statistics plus per-frame RMSNorm with an amplitude bypass is my fallback if the EMA implementation causes expensive Core ML partitioning.

### **4.3. Four-level even-index decimation is a real architectural concern**

Your current hierarchy behaves as follows:

Update times at each hierarchical resolution. The deepest bottleneck updates once per 320 ms.

A critical nuance: your network does **not** literally discard all information from 15 out of every 16 input frames.

The causal convolutions preceding each decimation can incorporate preceding odd-index frames into the retained activations. The skip connections also preserve high-resolution information.

The actual problem is that:

1. The deep representation has a coarse update rate.
2. Its information becomes increasingly stale between updates.
3. Downsampling is not explicitly trained or constrained to prevent aliasing.
4. Nearest-neighbor reconstruction repeats an increasingly old representation.
5. Information from a new frame must initially be processed through relatively shallow, high-resolution paths.

At the deepest level, the latest coarse state may be 300 ms old. That is not future leakage or imposed lookahead, but it is a substantial disadvantage when decoding rapidly evolving speech-motor activity.

### **4.4. The lowest-risk repair: causal learned downsampling**

Instead of:

```
h = h[:, :, ::2]
```

use:

```
h = F.pad(h, (4, 0))h = downsample_conv(h)  # kernel_size=5, stride=2
```

with depthwise temporal convolution followed, where necessary, by a pointwise projection.

Mathematically:

\\[ y_k=\sum\_{i=0}^{4}W_i x\_{2k-i} \\]

This preserves your existing time alignment: coarse state \\(k\\) is available at fine-resolution time \\(2k\\). Upsampling it to times \\(2k\\) and \\(2k+1\\) is strictly causal.

For a warm-start conversion, initialize the kernel as an impulse at its current-time tap:

```
with torch.no_grad():    downsample.weight.zero_()    downsample.weight[:, 0, -1] = 1.0
```

For a depthwise convolution with compatible dimensions, this exactly reproduces even-index decimation initially. You can then learn better aggregation without destroying the pretrained representation on step one.

I would not hard-code a strong low-pass filter permanently. Some transient neural features may be valuable, and an aggressive filter introduces effective group delay even when it is mathematically causal.

### **4.5. My preferred architectural upgrade: remove only the deepest rate reduction**

Rather than replace all 13.3M adapter parameters, preserve the U-Net's high-resolution and mid-resolution structure but replace the deepest `::2` operation with dilated temporal blocks.

**Current v2g**

Deep update: every 320 ms

**Proposed v3**

Deep update: every 160 ms

**Both architectures return 50 Hz encoder input.**

The proposed architecture increases the temporal resolution of its deepest learned representation without adding future context.

At 6.25 Hz, use three residual depthwise-separable blocks with:

- Width: 192
- Kernel: 3
- Dilations: 1, 2, 4
- Expansion ratio: 2
- GELU activation
- Causal left padding
- Residual connection
- Dropout: 0.05–0.10

These blocks add an incremental receptive field of 14 coarse intervals, approximately 2.24 seconds of past context, while updating every 160 ms.

The depthwise temporal kernels and pointwise projections add roughly 0.45M parameters across the three blocks, excluding small normalization and projection overheads. They are small relative to the existing frontend.

If necessary, dilated depthwise convolutions can be exported as equivalent expanded kernels with zero-valued intermediate taps to test more ANE-friendly operator layouts.

### **4.6. Should you replace the frontend entirely?**

| Candidate                           | Potential upside | Engineering risk | ANE suitability                   |
| ----------------------------------- | ---------------- | ---------------- | --------------------------------- |
| Repaired causal U-Net               | High             | Low              | Strong                            |
| Full-resolution causal ConvNeXt/TCN | High             | Moderate         | Strong candidate                  |
| Causal Conformer                    | Moderate–high    | Moderate–high    | Conditional                       |
| SSM/Mamba                           | Uncertain        | High             | Requires substantial verification |
| Entirely new transformer frontend   | Uncertain        | High             | Possible but redundant            |

My challenger model would be a full-resolution 384-width depthwise temporal network with 10 residual blocks, kernel size 5, dilation sequence `[1,2,4,8,16] × 2`, followed by a 768-dimensional projection.

Its causal receptive field is 249 frames, or approximately five seconds. Unlike the U-Net, every layer updates at 50 Hz.

That is a useful scientific control against hierarchical rate reduction, but I would not select it as the main v3 architecture before it beats the repaired U-Net in a controlled experiment.

**Expected frontend improvement: 0.10–0.45 pp.**

## **5. Whisper adaptation: you are probably under-adapting the encoder**

Your architecture fundamentally changes the statistical meaning of Whisper's input.

Pretrained Whisper expects features derived from audio spectrograms and a bidirectional encoder. SIRLOIN provides neural adapter embeddings and forces every encoder attention layer to operate causally.

Yet most of Whisper's nonlinear transformations remain frozen.

### **5.1. What rank-16 attention-only LoRA can and cannot do**

Each encoder layer contains attention projections and a feed-forward network. Your LoRA changes the attention projections, but leaves most of the feed-forward transformations unchanged.

That limits the model's ability to:

- Reorganize neural rather than acoustic feature representations.
- Compensate for missing right-context information.
- Learn different token-level alignment features.
- Adapt the nonlinear feature hierarchy to intracortical recording drift.

Increasing rank alone is not my preferred intervention. Increasing the **scope** of adaptation is likely more important.

For Whisper-Small, the approximate training parameter counts are:

| Adaptation scope                     | Additional trainable parameters |
| ------------------------------------ | ------------------------------- |
| Encoder Q/K/V/O rank 16              | 1.18M                           |
| Decoder cross-attention K/V rank 16  | 0.59M                           |
| Total current LoRA scope             | 1.77M                           |
| Encoder Q/K/V/O rank 32              | 2.36M                           |
| Encoder FFN `fc1` + `fc2`, rank 32   | 2.95M                           |
| Full decoder cross-attention rank 16 | 1.18M                           |
| Proposed expanded LoRA scope         | Approximately 6.5M              |

All these LoRA updates can be merged into the existing Whisper weights. They do not require additional inference parameters.

For full unfreezing, one Whisper-Small encoder transformer block contains roughly 7.1M attention and FFN parameters. Unfreezing its final four blocks therefore exposes approximately 28M parameters without increasing deployed model size.

### **5.2. Recommended adaptation hierarchy**

I would test these three levels:

| Configuration           | Encoder adaptation                                  | Decoder adaptation         |
| ----------------------- | --------------------------------------------------- | -------------------------- |
| A — current             | Rank-16 attention + LN                              | Rank-16 cross K/V          |
| B — recommended         | Rank-32 attention and FFN + LN                      | Rank-16 cross Q/K/V/O + LN |
| C — stronger challenger | Full last four blocks; expanded LoRA on lower eight | Same as B                  |

Configuration B is my default. Configuration C is a particularly important challenger because the available 5090 makes selective full fine-tuning viable.

I would not unfreeze the entire decoder immediately. Its pretrained linguistic competence is one of SIRLOIN's most valuable resources, especially for rare and unseen words.

Use a weight-to-initialization regularizer for selectively unfrozen pretrained parameters:

\\[ \mathcal L\_{\mathrm{anchor}}= \sum\_{l} \frac{\\|\theta_l-\theta_l^{(0)}\\|\_2^2} {\\|\theta_l^{(0)}\\|\_2^2+\epsilon} \\]

This is preferable to relying exclusively on AdamW to prevent catastrophic forgetting. Ordinary weight decay penalizes distance from zero, not distance from the pretrained solution.

### **5.3. Do not change positional embeddings yet**

I would retain Whisper's positional representation rather than immediately introducing RoPE or ALiBi.

The modifications would interact with every pretrained attention layer, making the experiment hard to interpret. You already have a more obvious mismatch to address through encoder adaptation.

Nevertheless, audit the following:

- Whether positions 1500–2559 are correctly initialized.
- Whether the four prefix sinks shift all pretrained neural positions.
- Whether positions remain consistent across chunk boundaries.
- Whether rolling context causes position resets not seen during training.
- Whether prefix sinks appear incorrectly in CTC alignments.

A subtle bug here could easily appear as late-word degradation or long-utterance instability.

### **5.4. A causal encoder does not automatically produce a streaming-optimized decoder**

This is one of the most important design observations for the entire paper.

You are effectively training two different inference problems:

\\[ P(y\mid x\_{1:T}) \\]

and

\\[ P(y\_{\mathrm{available}}\mid x\_{1:t}) \\]

The former may use all frames in the completed utterance, even if those frames were individually encoded causally. The latter must determine which tokens can be emitted using only the prefix.

WhisperRT, published in 2026, similarly emphasizes adapting both the causal encoder and the decoder's synchronization to partial encoder states. The latter is necessary to avoid emitting words before sufficient evidence is available.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://ieeexplore.ieee.org\&sz=32)

IEEE Xplore



I would make prefix-conditioned cross-attention a first-class training objective rather than treating prefix crops as a comparatively minor augmentation.

Your current `dual_view_crop_weight = 0.15` is a plausible reason why the model remains better at recognizing completed utterances than making well-calibrated intermediate decisions.

Increase it to approximately `0.30–0.40`, with carefully aligned prefix targets.

**Expected encoder/decoder adaptation gain: 0.10–0.40 pp.**

## **6. Sparse 2025 tail: a small-data neural alignment problem hiding inside a global WER problem**

This is the most attractive localized improvement opportunity.

You have:

- 566 late-day words.
- 74 student errors.
- 46 teacher errors.
- A 28-error discrepancy.

If you recover merely half of those excess errors, global WER falls from 6.10% to approximately **5.80%**, even if nothing improves on the other days.

### **Day-bucket WER**

Teacher

SIRLOIN

**Days 0–33**

4.45%

5.42%

**Days 34–38**

1.93%

3.53%

**Days 39–44**

8.13%

13.07%

### **Error-recovery calculator**

Recovered late-day errors

14 / 28

Recovered other-day errors

24 / 44

Projected global WER

# **5.28%**

Absolute WER reduction

# **0.81 pp**

Assumes no new errors are introduced elsewhere.

### **6.1. Your day-specific orthogonal transformation may have too many degrees of freedom**

Each orthogonal matrix in \\(O(128)\\) has:

\\[ \frac{128(128-1)}{2}=8128 \\]

continuous degrees of freedom.

Across four blocks, that is 32,512 degrees of freedom per session, before channel shifts and scales.

Across 45 sessions, the orthogonal degrees of freedom alone total approximately 1.46M.

The problem is not the total parameter count. It is that many of these parameters are fit from relatively small quantities of session-specific data.

Moreover, the optimal alignment for a bidirectional teacher is not necessarily the optimal alignment for a causal student. A bidirectional backbone may be able to correct alignment imperfections using future context, whereas the causal model cannot.

I would test:

1. Current learned student alignment.
2. Frozen teacher alignment.
3. Interpolation between student and teacher alignment.
4. Teacher alignment with a small, regularized residual.
5. Shared population alignment plus low-dimensional day residual.

For sparse days, my preferred form is:

\\[ Q_d=Q_d^{T}\exp(A_d) \\]

where:

\\[ A_d=U_dV_d^\top-V_dU_d^\top \\]

with \\(U_d,V_d\in\mathbb R^{128\times r}\\), initially \\(r=4\\).

This creates a low-rank skew-symmetric residual around the teacher's orthogonal alignment instead of allowing an almost unrestricted session-specific rotation.

The transformation remains orthogonal, and the residual can be materialized into a fixed matrix before deployment. You do not need a matrix exponential operation on the ANE.

Regularize sparse sessions more strongly:

\\[ \lambda_d=\lambda_0 \sqrt{\frac{N\_{\mathrm{median}}}{\max(N_d,1)}} \\]

Clip this multiplier to a reasonable range, such as `[0.5, 4.0]`.

### **6.2. Day-balanced sampling**

Uniform sampling over trials effectively gives larger sessions more influence over the shared representation.

Completely uniform sampling over sessions can overfit the smallest sessions through excessive repetition.

I would use a tempered sampler:

\\[ P(d)\propto N_d^{0.5} \\]

followed by uniform sampling of trials within the selected day.

Relative to uniform trial sampling, this increases the representation of sparse sessions without allowing a very small session to dominate training.

For a batch size of 16, a useful starting policy is to reserve approximately four examples for the 2025 tail when enough independent training trials are available. Otherwise, use the tempered sampler without a hard quota.

Track the effective number of unique trials seen per epoch. Oversampling the same few sentences alongside strong word-splicing augmentation can otherwise encourage memorization rather than neural invariance.

### **6.3. Causal session adaptation**

For continuous deployment, consider a slowly updated per-channel affine correction based on observed neural statistics.

Do not adapt the entire orthogonal matrix online.

Use robust estimates of baseline TX and SBP activity, with:

- Separate statistics for TX and SBP.
- Conservative update rate.
- Shrinkage toward training-session statistics.
- Bounded gain and shift corrections.
- Optional updates during high-confidence silence.
- Persistent session state.

This must be evaluated chronologically. You cannot estimate normalization from an entire validation day and then retrospectively apply it to the first trial while calling the system causal.

### **6.4. Day 41 deserves its own failure analysis**

Day 41's 31.82% WER is severe, but it contains only 66 reference words. One edit changes its WER by approximately 1.52 pp.

The example:

> Reference: “i hope everything works out up there”\
> Student: “a easy ways out here”

looks more like a neural-evidence or alignment failure than a minor lexical preference.

For all day-41 trials, inspect:

- Per-array TX/SBP distributions.
- Dead, saturated or unstable electrodes.
- Feature-order differences.
- Input alignment singular values for the affine portion.
- Distance between teacher and student day transformations.
- Framewise phoneme CTC confidence and PER.
- Teacher versus student cross-attention patterns.
- Whether long silences or abnormal trial lengths are concentrated on this day.

Compare these measurements against days with good performance, using training trials as the primary adaptation source.

My prediction is that at least some of the tail-day failure is recoverable without any architectural modification to Whisper.

**Expected sparse-day improvement: 0.15–0.45 pp globally.**

## **7. How much of the gap is actually irreducible causality?**

I would be very careful about referring to the remaining gap as an acoustic causality limit.

Your input is attempted-speech-related neural activity, not a microphone waveform. Motor cortical activity can contain anticipatory information related to upcoming articulatory movements, while other discriminative information may only become available later.

Wairagkar et al.'s 2025 intracortical brain-to-voice work provides strong evidence for the feasibility of rapidly decoding attempted speech, although it does not establish the irreducible WER limit for your text-decoding configuration.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://doi.org\&sz=32)

DOI



There are three different latency quantities that need to be separated:

| Latency                 | Definition                                               | Current SIRLOIN |
| ----------------------- | -------------------------------------------------------- | --------------- |
| Encoder lookahead       | Future frames used to represent the current frame        | 0 ms            |
| Chunk acquisition delay | Time until the next inference boundary                   | Up to 320 ms    |
| Token emission delay    | Time between articulatory evidence and committing a word | Variable        |

**Zero encoder lookahead does not mean that every word must be recognized immediately when its first neural evidence appears.**

A causal decoder can wait for additional evidence before emitting a word. The subsequent decision remains causal at the actual time of emission.

Your 200 ms word-end margin, 320 ms chunks, confidence-based commitment and 480 ms final flush are all relevant to this distinction.

### **7.1. The lookahead frontier I would actually measure**

Train or adapt a single multi-context model with bounded total future access, then evaluate the following configurations:

| Total encoder lookahead | Neural bins | Hypothetical WER improvement from a strong L=0 model |
| ----------------------- | ----------- | ---------------------------------------------------- |
| 0 ms                    | 0           | Baseline                                             |
| 20 ms                   | 1           | 0–0.08 pp                                            |
| 40 ms                   | 2           | 0.02–0.15 pp                                         |
| 80 ms                   | 4           | 0.05–0.25 pp                                         |
| 160 ms                  | 8           | 0.10–0.40 pp                                         |
| 320 ms                  | 16          | 0.15–0.60 pp                                         |

These are experimental hypotheses, not measurements.

The most interesting region scientifically is 40–160 ms. If an 80 ms right-context allowance recovers 0.30–0.50 pp after the causal architecture has been optimized, that would be a compelling latency-performance result.

### **7.2. Beware of lookahead accumulation across layers**

This is a potentially serious implementation trap.

Suppose every one of your 12 encoder layers permits eight future bins.

You have not necessarily built a 160 ms-lookahead encoder.

Information can propagate recursively across layers, producing a theoretical maximum future dependency of:

\\[ 12\times8\times20\text{ ms}=1920\text{ ms} \\]

The same issue applies to future access in convolutional layers and other frontend operations.

A simple correct experimental implementation is to introduce all the allowable right context in one designated layer while keeping subsequent layers strictly causal. Alternatively, distribute a fixed global lookahead budget across layers or use a carefully bounded chunk mask.

The published latency must describe the **total end-to-end receptive field**, not merely the local attention mask.

### **7.3. Training with full-context batches**

Your existing `dual_mask_bidir_prob = 0.05` deserves an ablation.

On one hand, multi-context training can help a streaming network learn better representations. On the other, it creates two incompatible operating distributions, and your shared parameters may specialize partly toward the easier full-context task.

My main v3 run would use zero bidirectional student batches.

I would reserve multi-context training for a dedicated Pareto experiment or a training-only auxiliary branch that does not directly change the deployed causal pathway.

# **Part II. Highest-ROI modeling breakthroughs**

## **8. Exploit the existing CTC heads before building anything new**

I consider this your most promising near-zero-training intervention.

You already paid the training cost of learning:

- Token CTC.
- Phoneme CTC.
- Intermediate CTC.

Yet conventional Whisper decoding does not fully exploit those learned probability distributions during inference.

The Whisper decoder has a powerful linguistic prior. That is beneficial, but it can also convert weak neural evidence into a highly plausible incorrect sentence.

A CTC head provides a complementary, more directly aligned neural-sequence score.

This is a well-established approach in end-to-end speech recognition. Joint CTC/attention decoding combines the alignment properties of CTC with the sequence-modeling strengths of an autoregressive decoder. Streaming Whisper adaptations have also successfully incorporated CTC-based candidate generation and rescoring.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://aclanthology.org\&sz=32)

ACL Anthology+2



### **8.1. Proposed scoring function**

For a candidate transcript \\(y\\) and currently available encoder states \\(H\_{1:t}\\):

\\[ \begin{aligned} S(y)= &\log P\_{\mathrm{Whisper}}(y\mid H\_{1:t})\\\ &+\lambda\_{\mathrm{tok}}\log P\_{\mathrm{CTC}}(y\mid H\_{1:t})\\\ &+\lambda\_{\mathrm{ph}}\log P\_{\mathrm{phone}}(\phi(y)\mid H\_{1:t})\\\ &+\beta |y| \end{aligned} \\]

where \\(\phi(y)\\) is a phoneme representation of the candidate.

My initial search grid would be:

| Parameter           | Initial values                              |
| ------------------- | ------------------------------------------- |
| Beam                | 3, 5, 8, 16                                 |
| Token CTC weight    | 0, 0.10, 0.20, 0.35                         |
| Phoneme CTC weight  | 0, 0.05, 0.10, 0.20                         |
| Decoder temperature | 0.85, 1.0, 1.15, 1.30                       |
| Length correction   | Existing baseline, plus small perturbations |

Do not run the full Cartesian product through the streaming decoder. Cache candidate scores and CTC outputs, optimize a small number of parameters on the development subset, and then evaluate the selected configurations through the actual streaming path.

### **8.2. Three increasingly powerful decoding experiments**

**Level 1: N-best rescoring.** Generate candidates with Whisper beam 8–16, then rescore using exact CTC forward probabilities over the available frames. This is the cheapest test.

**Level 2: Joint CTC-prefix beam search.** Integrate CTC prefix probabilities during candidate expansion rather than after pruning. This allows candidates with strong neural support but weaker linguistic priors to survive.

**Level 3: CTC-generated candidates plus Whisper candidates.** Generate a small candidate set from the CTC head and combine it with the Whisper N-best set. Rescore using the self-contained model.

Level 3 is particularly interesting if the correct transcript is often absent from Whisper's N-best list but present in CTC's alternatives.

For phoneme scoring, use a fixed pronunciation lexicon or deterministic pronunciation mapping. That is not an external language model, but it is an additional linguistic resource and should be disclosed in the paper. Avoid a separate neural G2P model if you want the strongest possible self-contained deployment claim.

### **8.3. The oracle analysis determines whether to prioritize decoding**

For every trial, calculate:

\\[ \mathrm{WER}\_{\mathrm{oracle},K} = \frac{\sum_i\min\_{y\in B\_{i,K}} \operatorname{ED}(y,y_i^\*)} {\sum_i|y_i^\*|} \\]

where \\(B\_{i,K}\\) contains the \\(K\\) candidate transcripts.

Interpret the results as follows:

| Beam-16 oracle WER | Interpretation                                          |
| ------------------ | ------------------------------------------------------- |
| 3.5–4.3%           | Major hypothesis-ranking opportunity                    |
| 4.3–5.0%           | Strong case for CTC-assisted search                     |
| 5.0–5.5%           | Moderate decoding opportunity                           |
| Above 5.5%         | Representation quality is probably the dominant problem |

These thresholds are heuristic. Oracle WER is not achievable WER; it represents candidate-set headroom with access to the reference.

Given the evidence you already have, my working estimate for hybrid CTC decoding is **0.10–0.30 pp** of additional improvement. It could be larger if N-best diversity is unexpectedly good.

## **9. Replace the current KD scheme with causally compatible distillation**

### **9.1. Retain logit KD**

The Base no-KD ablation is your strongest direct evidence that distillation matters:

\\[ 10.16\\%-7.81\\%=2.35\text{ pp} \\]

That is approximately a 23% relative reduction in WER.

Do not interpret the suspected hidden-KD pathology as evidence against knowledge distillation generally.

There is also a useful theoretical distinction. When a probabilistically correct full-context teacher supplies output probabilities, the expectation of those probabilities conditional on the student-visible prefix can represent a valid causal posterior. Full-context logit KD is therefore not intrinsically invalid.

The practical risks are imperfect teacher calibration, inconsistent token conditioning, and incompatible target timing.

### **9.2. My preferred v3 objective**

Use:

\\[ \begin{aligned} \mathcal L=& 1.0\mathcal L\_{\mathrm{CE,full}}\\\ &+0.35\mathcal L\_{\mathrm{CE,prefix}}\\\ &+0.45\mathcal L\_{\mathrm{KD,logit}}\\\ &+0.25\mathcal L\_{\mathrm{CTC,token}}\\\ &+0.15\mathcal L\_{\mathrm{CTC,phone}}\\\ &+0.10\mathcal L\_{\mathrm{CTC,mid}}\\\ &+0.05\mathcal L\_{\mathrm{align}}\\\ &+\lambda\_{\mathrm{day}}\mathcal L\_{\mathrm{day}}\\\ &+\lambda\_{\mathrm{anchor}}\mathcal L\_{\mathrm{anchor}} \end{aligned} \\]

where the coefficients are starting points and each loss is normalized consistently over valid tokens or frames.

Set:

```
kd_hidden_weight: 0.0
kd_dec_hidden_weight: 0.0
kd_temperature: 2.0
dual_mask_bidir_prob: 0.0
```

The alignment loss should supervise an emission distribution or causally appropriate alignment window, rather than require direct equality with a bidirectional hidden vector.

### **9.3. CTC posterior distillation requires special treatment**

Do not simply compute:

\\[ \mathrm{KL}(p^T_t\\|p^S_t) \\]

between unaligned teacher and student CTC distributions at every frame.

CTC alignment peaks may shift substantially depending on causality. A student could correctly recognize a phoneme 80 ms after the teacher without making any transcription error.

Framewise KD would nevertheless penalize it.

Better alternatives are:

- Sequence-level CTC distillation.
- Marginalization over plausible alignment windows.
- Teacher-guided forced alignment with uncertainty.
- Prefix-level posterior consistency.
- Causal-to-causal CTC distillation.

For the first v3 run, I would retain supervised CTC and use a weak alignment loss. Introduce CTC posterior KD only if the teacher/student peak alignment is sufficiently well characterized.

### **9.4. Prefix distillation must match available information**

When generating a training prefix ending at frame \\(t\\), the teacher should ideally process the same neural prefix.

It may use bidirectional attention within that available prefix. This is permissible for a training teacher and does not involve neural samples beyond \\(t\\).

The target should include only words reasonably supported by that prefix.

For computational efficiency, sample one or two prefix endpoints per trial and cache teacher outputs when possible. If augmentation modifies the input, ensure the cached teacher target is still meaningful for the transformed example.

### **9.5. EOS and WAIT are not interchangeable**

Your `<|nocaptions|>` WAIT token is an important detail.

I would audit whether it:

- Appears as an autoregressive decoder target.
- Terminates generation.
- Resets decoder state.
- Is treated as an ordinary token during beam scoring.
- Shares semantics with Whisper's pretrained no-speech behavior.

A prefix on which the next word is not yet identifiable is not equivalent to a truly silent segment.

I prefer an explicit distinction between:

- `WAIT`: insufficient evidence to commit another token.
- `SILENCE`: no ongoing attempted speech.
- `EOS`: genuine completed utterance.

This can be implemented without expanding the Whisper vocabulary substantially, for example through a small encoder-conditioned emission/endpoint head.

Do not force the decoder to learn contradictory EOS behavior on mid-speech crops and completed utterances.

## **10. Curriculum: stop training against an objective the model has already overfit**

I would abandon the assumption that Small needs another 400-epoch run.

The Ep-239 checkpoint should be treated as a strong starting point for a controlled continuation study.

### **Recommended warm-start schedule**

| Phase                     | Duration                       | Main objective                                      |
| ------------------------- | ------------------------------ | --------------------------------------------------- |
| Repair                    | 5–10 epochs                    | Remove hidden KD, preserve existing features        |
| Representation adaptation | 40–60 epochs                   | Improved frontend and expanded encoder adaptation   |
| Prefix specialization     | 20–30 epochs                   | Streaming alignment, crop CE, sparse-day robustness |
| Conversational FT         | 15–25 epochs                   | Silence, pauses, multi-turn continuity              |
| Calibration               | No backbone training initially | Beam and CTC score selection                        |

The main warm-start experiment would therefore be approximately 80–125 epochs, with early stopping.

For a separate scratch-trained control, a longer schedule may still be justified.

### **10.1. Optimizer changes**

Your existing combination of large adapter LR, heavy weight decay, high dropout and long training duration is not necessarily optimal for a warm-started Small model.

I would use:

| Parameter group                           | Peak LR                |
| ----------------------------------------- | ---------------------- |
| Newly introduced frontend parameters      | \\(1.5\times10^{-4}\\) |
| Existing frontend parameters              | \\(6\times10^{-5}\\)   |
| Expanded encoder LoRA                     | \\(8\times10^{-5}\\)   |
| Decoder cross-attention LoRA              | \\(4\times10^{-5}\\)   |
| Unfrozen encoder weights, challenger only | \\(1.0\times10^{-5}\\) |
| Day alignment residual                    | \\(1.0\times10^{-5}\\) |

Other defaults:

```
optimizer: AdamW
weight_decay: 0.02
gradient_clip_norm: 1.0
effective_batch_size: 32
warmup_fraction: 0.03
lr_schedule: cosine
ema_decay: 0.999
lora_dropout: 0.05
encoder_dropout: 0.10
encoder_layerdrop: 0.03
frontend_dropout: 0.10
bottleneck_dropout: 0.10
```

Exclude normalization affine parameters and biases from weight decay.

If using gradient accumulation, update EMA on optimizer steps, not microbatches.

### **10.2. EMA timescale deserves attention**

With `ema = 0.9996`, the parameter half-life is approximately:

\\[ \frac{\log(0.5)}{\log(0.9996)} \approx1732 \\]

optimizer updates.

At roughly 505 steps per epoch, that corresponds to about 3.4 epochs. If the effective batch is doubled, the half-life measured in epochs approximately doubles.

This is not necessarily excessive, but it matters when interpreting short Conv-FT or checkpoint continuation experiments.

Evaluate both raw and EMA checkpoints. A short experiment can otherwise look ineffective simply because the evaluation checkpoint substantially lags the trained weights.

### **10.3. Reconsider the intensity of word-level augmentation**

Your current values are aggressive:

```
word_warp_prob: 0.9
word_gain_sd: 0.6
word_crop_prob: 0.4
word_splice_prob: 0.30
```

They may provide useful regularization, but they can also produce unrealistic temporal and inter-electrode structure.

I would reduce them initially:

```
word_warp_prob: 0.50
word_gain_sd: 0.25
word_crop_prob: 0.15
word_splice_prob: 0.10
```

Then test whether stronger augmentation is beneficial after the new representation has stabilized.

Be particularly careful with word crops or splices when the supervision includes teacher outputs computed on the original trial. The transcript may remain valid while the teacher's precise alignment or neural-conditioned distribution no longer matches the transformed input.

## **11. Additional real data: prioritize the 2,778 Wairagkar trials**

This is potentially more valuable than any new frontend architecture.

Increasing training data from 8,072 to 10,850 trials is approximately a 34.4% increase.

But there is an important distinction: these are **converted real neural recordings**, not necessarily 2,778 independent, identically distributed examples.

Your reported conversion quality is encouraging:

- TX \\(R^2=0.89\\)
- SBP \\(R^2=0.94\\)
- Converted readout WER: 9.4%
- Original readout WER: 6.6%

The readout difference is far more informative than the channelwise reconstruction \\(R^2\\). A conversion model can reproduce most neural variance while losing a disproportionate amount of the information that distinguishes phonemes.

Wairagkar et al.'s recordings are especially relevant because they originate from the same participant's attempted-speech activity.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://doi.org\&sz=32)

DOI



### **11.1. Back-of-the-envelope data scaling**

As a planning model, suppose the reducible portion of WER follows:

\\[ E(N)=E\_\infty+AN^{-\alpha} \\]

where \\(E\_\infty\\) is an effective asymptotic error floor.

### **Real-data scaling scenario**

Additional effective trials

**2,778**

Assumed scaling exponent α

0.200.350.500.75

Assumed asymptotic WER

**3.50%**

Projected WER

# **5.84%**

Estimated gain

# **0.26 pp**

Illustrative power-law scenario. Neither the scaling exponent nor the asymptotic floor has been estimated from your data.

A realistic initial expectation is **0.10–0.40 pp** of global improvement, potentially more if the additional recordings substantially improve late-session or rare-word coverage.

### **11.2. Recommended integration architecture**

Give the converted data its own source-conditioned alignment during training:

**BIT T15**

8,072 real trials

**Wairagkar T15**

2,778 converted trials

BIT day alignment

Source-specific alignment

**Shared causal neural adapter**

**Shared Whisper encoder + decoder**

The Wairagkar-specific alignment can be removed when exporting the BIT-deployment model.

I would use an initial 80:20 BIT-to-Wairagkar sampling ratio, with the converted-data loss weighted by 0.5–0.75.

Increase toward the natural dataset ratio only if the converted trials improve held-out BIT performance rather than merely improving their own training loss.

### **11.3. Critical data-integrity checks**

Before integrating the data:

- Deduplicate trials by recording metadata, timestamps and signal fingerprints.
- Ensure the recordings do not duplicate or overlap locked BIT evaluation trials.
- Verify physical electrode ordering and array identity.
- Verify TX thresholds, SBP scaling, sampling frequency and bin alignment.
- Confirm that the conversion does not depend on future frames if it is intended for deployment.
- Separate calibration data used to fit the conversion from evaluation data used to report its accuracy.
- Report additional vocabulary coverage, not merely total trial count.

Any locked-test contamination check should be performed using permitted metadata or an independent evaluation custodian, without exposing test references to the model-development process.

The additional data's effect on rare-word coverage may be more valuable than its raw trial count.

## **12. SpeechCortexGen: latent synthesis is the right next experiment, but I would constrain it aggressively**

Your existing raw-space synthesis results provide a strong reason not to mix large quantities of synthetic neural activity into the full SIRLOIN training pipeline.

A 52.6% frozen-readout WER for the LinearGenerator versus approximately 6.5% for real neural trials represents a substantial conditional distribution mismatch.

The reported improvement from decoder-focused fine-tuning is nevertheless promising.

My interpretation is that some synthetic samples may help the model learn lexical or compositional generalization, but their distribution is not currently reliable enough to train the sensory representation end to end.

### **12.1. Generate at the causal adapter interface**

Define:

\\[ z_t=A\_{\mathrm{causal}}(x\_{1:t}) \\]

where \\(A\_{\mathrm{causal}}\\) is a frozen, validated adapter.

Train SpeechCortexGen to approximate:

\\[ p(z\_{1:T}\mid \text{phonemes},\text{durations},d) \\]

rather than directly reconstruct all 512 raw neural feature channels.

The latent generator should model:

- Phoneme-conditioned structure.
- Duration variation.
- Temporal covariance.
- Day-conditioned distribution shifts.
- Transitions between adjacent phonemes.
- Silence and word boundaries.
- Latent amplitude and feature correlation.

My strongest preference is a conditional residual generator over phoneme-aligned latent prototypes:

\\[ z_t=\mu\_{\phi(t),d}+r_t \\]

where the residual \\(r_t\\) is generated by a conditional flow or diffusion model.

This reduces the problem from generating the full latent trajectory from noise to generating realistic deviations around structured speech-conditioned features.

The generator itself does not need to be deployed, and it may generate entire sequences offline. However, its generated states should not encode information about future transcript tokens in earlier frames that a causal real-data adapter would not plausibly possess.

Otherwise, you risk teaching the student to rely on unrealistically anticipatory synthetic cues.

### **12.2. Synthetic quality gates**

I would require the following before synthetic samples are allowed to update the causal encoder:

| Gate                   | Provisional acceptance criterion                              |
| ---------------------- | ------------------------------------------------------------- |
| Frozen latent readout  | Ideally below 15–20% WER on difficulty-matched synthetic text |
| Phoneme discrimination | Comparable PER and phoneme-confusion structure to real trials |
| Temporal statistics    | Reasonable agreement in duration and autocorrelation          |
| Prefix information     | No anomalously early recognizability of future words          |
| Held-out transfer      | Improvement on real-only development trials                   |
| Common-word protection | No material degradation in common-word WER                    |

The absolute WER threshold must be difficulty-matched. A synthetic corpus intentionally enriched in unseen and rare words cannot fairly be compared against ordinary natural-frequency real trials without controlling lexical difficulty.

I would not require the generator to be perfect. I would require evidence that it is improving the same decision boundary that matters on real neural data.

### **12.3. Keep the synthetic fine-tuning route narrow**

Initially:

```
freeze_day_input: true
freeze_neural_adapter: true
freeze_whisper_encoder: true

decoder_lora_rank: 8
decoder_lora_targets:
  - cross_attn.q_proj
  - cross_attn.k_proj
  - cross_attn.v_proj
  - cross_attn.out_proj

synthetic_fraction: 0.15
synthetic_loss_weight: 0.25
real_replay_fraction: 0.85
```

The effective synthetic gradient contribution should remain small.

Do not train the real encoder on synthetic latents that bypass that encoder, and do not update upstream parameters using a surrogate loss unless the experiment is specifically designed for that purpose.

### **12.4. Rare-word targeting**

Using your sister project's Base-teacher statistics, 58.7% of errors occur on words with fewer than five training occurrences.

That is compelling, although you still need to recompute the same bucket statistics for the actual causal Small checkpoint.

Target:

- Rare words occurring 1–4 times in training.
- Generic-corpus words absent from training.
- Phonetic contrasts responsible for common substitution errors.
- Rare subword combinations.
- Words embedded in varied, plausible contexts.

Do not construct synthetic sentences using knowledge of which specific unseen words appear in BIT-val or BIT-test. Use training frequencies and independently selected generic text.

Evaluate rare-word WER, unseen-word recall, common-word WER, insertion rate and overall WER jointly.

My expectation is **0–0.20 pp** of additional global improvement in the first successful latent-synthesis pilot, with potentially greater upside after generator quality improves.

I would not make reaching 5.3% dependent on the success of SpeechCortexGen.

# **Part III. Diagnostic-first verification plan**

I would run four tightly scoped experiments before allocating the bulk of your GPU compute.

They are ordered by expected information gained per unit of computation. The time estimates below are proposed experiment budgets, not measured runtimes on your machines. In particular, short training runs should be stopped at the specified wall-clock budget if the hardware cannot complete the intended number of steps.

## **13. Experiment D0: Zero-training decoding and hypothesis decomposition**

Highest immediate priority

RTX 5090 · target 30–45 min

**Question:** Is the correct transcript already represented in SIRLOIN's posterior distribution?

### **Procedure**

Use the exact current Small Conv-FT checkpoint. Run offline-causal decoding initially, followed by a streaming replay for promising configurations.

Generate and cache:

```
trial_id
day_id
reference
hypothesis
beam_rank
autoregressive_logprob
token_ctc_logprob
phoneme_ctc_logprob
token_count
decoder_entropy
token_confidences
commit_timestamps
```

Evaluate:

| Configuration                       | Purpose                        |
| ----------------------------------- | ------------------------------ |
| Greedy                              | Existing baseline              |
| Beam 3                              | Reproduce 6.10%                |
| Beam 8                              | Moderate additional search     |
| Beam 16                             | Candidate coverage             |
| Beam 16 oracle                      | Maximum candidate-set headroom |
| Beam 16 + token CTC                 | Neural-evidence rescoring      |
| Beam 16 + phoneme CTC               | Phonetic disambiguation        |
| Union of CTC and Whisper candidates | Identify search-space failure  |

### **Decision criteria**

| Result                                        | Decision                                            |
| --------------------------------------------- | --------------------------------------------------- |
| Oracle WER below 4.5%                         | Prioritize candidate ranking and CTC fusion         |
| Oracle WER above 5.5%                         | Prioritize representation learning                  |
| CTC rescoring recovers at least 8–10 edits    | Promote to v3                                       |
| Increased beam creates virtually no diversity | Investigate logits, pruning and beam implementation |
| CTC PER poor on student-only failures         | Investigate adapter and encoder first               |

Record both the number of corrected baseline errors and the number of newly introduced errors. An intervention correcting 30 errors but introducing 20 is not equivalent to one correcting 10 and introducing none.

### **Additional calibration test**

Measure reliability using teacher-forced next-token probabilities and, separately, free-running token confidence.

Plot:

- Token-level negative log likelihood.
- Expected calibration error.
- Entropy.
- Correct-token rank.
- Top-1/top-2 logit margin.
- Oracle WER as a function of beam width.

Break the results down by day and rare-word frequency.

This experiment could immediately recover some WER or prevent you from wasting days modifying the decoder when the correct candidates are absent.

## **14. Experiment D1: Causal information, normalization and alignment audit**

RTX 5090 · target 30–60 min · no long training

**Question:** How much of the current performance penalty is caused by frontend restrictions, day alignment, or the encoder mask?

### **Procedure A: teacher/student day alignment swap**

Using the exact same student backbone, evaluate:

| Arm | Day alignment                                                   |
| --- | --------------------------------------------------------------- |
| A   | Student                                                         |
| B   | Frozen teacher                                                  |
| C   | 50% teacher-to-student interpolation                            |
| D   | Teacher alignment with student affine components, if compatible |

For orthogonal rotations, avoid naively averaging matrix entries if preserving orthogonality matters. Use an appropriate orthogonal projection or manifold interpolation.

Evaluate all 713 trials if feasible. Otherwise, prioritize all 84 tail-day trials and a fixed representative earlier-day control subset.

**Promotion threshold:** recover at least 8 tail-day edits without introducing more than 3–4 additional errors elsewhere in the diagnostic subset.

A failed teacher swap does not prove that day alignment is irrelevant, because the student backbone may have co-adapted to its current alignment.

### **Procedure B: mask relaxation**

Evaluate the current student using:

```
L = 0 ms
L = 40 ms total
L = 80 ms total
L = 160 ms total
L = 320 ms total
full bidirectional attention
```

Use a correctly bounded global lookahead implementation. Keep decoder settings and neural inputs identical.

If a frozen checkpoint improves dramatically when its encoder mask is relaxed, you have evidence that it can use future context without additional training.

However, the result is an **out-of-distribution sensitivity test**, not a measured causal lower bound. A checkpoint trained for strict causality may use bidirectional attention poorly.

### **Procedure C: matched-context probes**

Extract representations for a fixed subset of training and development trials:

```
raw aligned input
adapter output
encoder layer 3
encoder layer 6
encoder layer 9
encoder layer 12
```

Fit small phoneme CTC or aligned phoneme-classification probes using training examples only.

Compare:

- Teacher versus student.
- Earlier versus late days.
- Full-utterance versus prefix inputs.
- High versus low adapter phase.

A major PER gap emerging immediately after the adapter would implicate the frontend. A gap emerging primarily across Whisper's higher layers would implicate encoder adaptation.

A shallow probe is not a complete measure of representation quality, but it can localize where linearly accessible speech information deteriorates.

## **15. Experiment D2: Factorial hidden-KD knockout**

RTX 5090 · target 45–60 min pilot

**Question:** Which hidden-state objective is responsible for the Small training pathology?

Start from the exact Ep-239 checkpoint. Use identical batches, augmentation seeds, optimizer initialization and LR schedule across all arms.

| Arm         | Encoder hidden KD | Decoder hidden KD | Logit KD |
| ----------- | ----------------- | ----------------- | -------- |
| A — control | 0.08              | 0.25              | 0.55     |
| B           | 0                 | 0.25              | 0.55     |
| C           | 0.08              | 0                 | 0.55     |
| D           | 0                 | 0                 | 0.55     |

This is a proper \\(2\times2\\) factorial design. It estimates the main effect of each hidden loss and their interaction.

### **Fast implementation**

Use cached teacher targets for a controlled training subset where possible. Begin with a 32–64 batch gradient analysis, followed by approximately 100–300 optimizer steps per arm, subject to throughput.

A complete four-arm continuation may exceed the one-hour budget if full teacher inference and decoder training are required. In that case, prioritize the gradient diagnostic and two matched continuations, A and D, before expanding to B and C.

### **Measure**

- CE and CTC gradient cosine similarity with hidden KD.
- Development token NLL.
- Development PER.
- Greedy WER.
- Beam-8 WER.
- Beam-8 oracle WER.
- Tail-day WER.
- Raw checkpoint and EMA performance.

Do not rank short training arms solely by overall WER. With only 4,675 words, small numbers of discrete changes will introduce substantial evaluation noise.

### **Falsification**

The hidden-KD hypothesis is weakened if:

- Gradients are consistently aligned rather than conflicting.
- Removing the hidden losses worsens both PER and development NLL.
- No improvement in search diversity or WER appears after a meaningful continuation.
- The effect disappears when all training variables are controlled.

Conversely, if arm D improves validation behavior while total training loss increases, that would be particularly strong evidence that the original objective was misaligned with the actual task.

## **16. Experiment D3: Frontend and encoder capacity pilot**

RTX 5090 · target 45–60 min pilot

**Question:** Is the main remaining bottleneck the causal frontend or Whisper's frozen representation hierarchy?

Use the best available continuation checkpoint and the same logit-only KD objective across configurations.

| Arm | Frontend                                | Encoder adaptation                    |
| --- | --------------------------------------- | ------------------------------------- |
| A   | Existing                                | Existing                              |
| B   | Learned causal stride-2 downsampling    | Existing                              |
| C   | Improved normalization and downsampling | Existing                              |
| D   | Existing                                | Expanded rank-32 attention + FFN LoRA |

If the initial results favor D, add a follow-up arm selectively unfreezing the last four encoder blocks.

Do not introduce the new 6.25 Hz bottleneck, EMA normalization, full encoder adaptation and new loss simultaneously. That would make the result scientifically uninterpretable.

### **Additional diagnostic: phase sensitivity**

For the adapter experiments, shift the position of a trial relative to the downsampling phase by adding varying amounts of genuine preceding silence or appropriately masked initialization context:

```
0 bins
1 bin
2 bins
4 bins
8 bins
15 bins
```

Realign the outputs and measure:

- Representation distance.
- Phoneme CTC PER.
- WER.
- Timing shifts.

A four-level strided architecture is naturally phase-sensitive, so perfect invariance is not the expected result. But extreme variation based on where speech onset falls within the 16-frame phase would strongly support repairing the multiscale frontend.

The comparison must control absolute positional embeddings, padding and silence handling so that these do not masquerade as downsampling-phase effects.

### **Success criteria**

Promote an architectural change if it shows one or more of:

- At least 0.15–0.20 pp development WER improvement.
- Clear PER improvement with no WER degradation.
- Reduced phase sensitivity.
- Improved sparse-day transfer.
- Lower prefix-conditioned NLL at matched word emission delay.

A 100-step experiment cannot definitively rule out a new architecture. Its purpose is to determine which intervention has the strongest early optimization signal and deserves a longer run.

## **17. Diagnostic decision tree**

**Current 6.10% checkpoint**

Reproduce canonical scoring and causality

**D0: N-best oracle WER**

Strong oracle headroom

CTC fusion and search calibration

Weak oracle headroom

Representation bottleneck

**D1**

Day alignment and context probes

**D2**

Hidden-KD factorial

**D3**

Frontend and adaptation

**Select v3 components from measured effects**

Freeze configuration before the long run

# **Part IV. Single highest-conviction SIRLOIN v3 recipe**

## **18. Proposed architecture**

My selected design is **SIRLOIN Small v3 — Causal Alignment and Representation Adaptation**.

It preserves the existing Small backbone and deployment pathway, while correcting what I believe are the most important weaknesses.

**512-channel TX + SBP**

50 Hz · 20 ms bins

**Anchored day alignment**

Teacher rotation + rank-4 residual · robust affine correction

**Causal multiresolution neural adapter**

16-group running normalization · learned downsampling · 6.25 Hz dilated bottleneck · skip connections

**12-layer Whisper-Small causal encoder**

768 dimensions · 4 prefix sinks · rank-32 attention + FFN adaptation

**Whisper decoder**

Adapted cross-attention

**CTC heads**

Neural sequence evidence

**Joint causal beam search**

Beam 5 · CTC-prefix scoring · confidence-based commitment

**Streaming text output**

L = 0 ms · 320 ms inference cadence · no external LM

### **18.1. Exact proposed configuration**

The following is a conceptual engineering specification, not a claim that your repository already accepts these configuration keys.

```
model:
  name: sirloin_small_v3
  backbone: whisper-small.en
  input_channels: 512
  input_rate_hz: 50
  lookahead_bins: 0
  chunk_bins: 16
  prefix_sink_bins: 4
  max_source_positions: 2560

day_alignment:
  mode: teacher_anchored_lowrank_ortho
  blocks: 4
  block_dim: 128
  residual_rank: 4
  freeze_teacher_base: true
  identity_dropout: 0.05
  sparse_day_regularization: true
  rezero_masks_after_alignment: true
  online_rotation_updates: false

frontend:
  architecture: causal_unet_tcn
  widths: [768, 384, 192, 96]
  bottleneck_width: 192

  downsample:
    levels: 3
    kernel_size: 5
    stride: 2
    padding: causal_left
    mode: depthwise_learned
    initialization: even_index_identity

  normalization:
    mode: causal_ema_group
    groups: 16
    time_constant_ms: 640
    init_from_training_statistics: true
    epsilon: 1.0e-5

  bottleneck:
    blocks: 3
    kernel_size: 3
    dilations: [1, 2, 4]
    expansion: 2
    activation: gelu
    residual: true

  dropout: 0.10
  bottleneck_dropout: 0.10
  output_dim: 768
  output_rate_hz: 50

encoder:
  layers: 12
  attention_mask: strictly_causal
  dual_mask_bidir_prob: 0.0
  unfreeze_layernorm: true
  dropout: 0.10
  layerdrop: 0.03

  lora:
    rank: 32
    alpha: 64
    dropout: 0.05
    targets:
      - self_attn.q_proj
      - self_attn.k_proj
      - self_attn.v_proj
      - self_attn.out_proj
      - fc1
      - fc2

decoder:
  freeze_self_attention: true
  freeze_ffn: true
  freeze_token_embedding: true
  unfreeze_cross_attention_ln: true

  lora:
    rank: 16
    alpha: 32
    dropout: 0.05
    targets:
      - encoder_attn.q_proj
      - encoder_attn.k_proj
      - encoder_attn.v_proj
      - encoder_attn.out_proj

loss:
  ce_full: 1.0
  ce_prefix: 0.35
  kd_logit: 0.45
  kd_temperature: 2.0
  kd_hidden: 0.0
  kd_dec_hidden: 0.0
  ctc_token: 0.25
  ctc_phoneme: 0.15
  ctc_intermediate: 0.10
  alignment: 0.05

  mask_padding: true
  mask_prefix_sinks_for_ctc: true
  normalize_over_valid_targets: true

training:
  init_checkpoint: small_v2g_ep239
  optimizer: adamw
  weight_decay: 0.02
  gradient_clip_norm: 1.0
  effective_batch_size: 32
  ema_decay: 0.999
  warmup_fraction: 0.03
  schedule: cosine

  lr_new_frontend: 1.5e-4
  lr_existing_frontend: 6.0e-5
  lr_encoder_lora: 8.0e-5
  lr_decoder_lora: 4.0e-5
  lr_day: 1.0e-5

  max_main_epochs: 90
  early_stopping_patience: 12

sampling:
  day_exponent: 0.5
  bit_fraction: 0.80
  wairagkar_fraction: 0.20
  wairagkar_loss_weight: 0.60

augmentation:
  word_warp_prob: 0.50
  word_gain_sd: 0.25
  word_crop_prob: 0.15
  word_splice_prob: 0.10

conversation_ft:
  epochs: 20
  lr_multiplier: 0.3
  mid_pause_fraction: 0.20
  two_turn_fraction: 0.15
  long_silence_fraction: 0.05
  kd_hidden: 0.0
  kd_dec_hidden: 0.0
  kd_logit: 0.30

decoding:
  beam_size: 5
  token_ctc_weight: 0.20
  phoneme_ctc_weight: 0.05
  decoder_temperature: 1.0
  beam_len_pen: 0.20
  commit_policy: conf_la3
  hysteresis: 0.15
  external_lm: false

deployment:
  merge_lora: true
  materialize_day_rotation: true
  weight_quantization_bits: 8
  activation_dtype: float16
  inference_chunk_ms: 320
  target_peak_ram_mb: 450
```

Several settings, particularly EMA normalization, the reduction to three downsampling levels and CTC fusion weights, should only be promoted after their corresponding diagnostics succeed. Otherwise, retain the validated baseline component.

### **18.2. Warm-starting expanded LoRA without destroying the checkpoint**

This is easy to overlook.

When expanding rank-16 LoRA to rank 32, do not randomly reinitialize the entire update matrix.

Preserve the learned rank-16 contribution while initializing the newly added rank components so that they initially contribute zero.

Also preserve the effective \\(\alpha/r\\) scaling.

A robust alternative is to merge the existing LoRA weights into the backbone, then initialize a fresh higher-rank LoRA on top of that merged checkpoint.

This ensures that expanding trainable capacity does not itself degrade the initial model.

## **19. Expected WER improvement budget**

The following is my central engineering forecast, conditional on the diagnostic experiments validating the relevant interventions.

### **Illustrative v3 improvement trajectory**

Current Small v2g Conv-FT

6.10%

Logit-only / prefix-matched KD

−0.27 pp

5.83%

Sparse-day protection

−0.21 pp

5.62%

Repaired causal frontend

−0.20 pp

5.42%

Expanded Whisper adaptation

−0.15 pp

5.27%

CTC-assisted decoding

−0.14 pp

5.13%

Additional real T15 data

−0.13 pp

5.00%

Gated latent synthesis

−0.06 pp

4.94%

Speculative sequential net gains after accounting informally for overlap. Actual interactions could be positive or negative.

| Intervention                      | Conservative gain | Favorable gain |
| --------------------------------- | ----------------- | -------------- |
| Corrected KD and prefix training  | 0.15 pp           | 0.45 pp        |
| Sparse-day alignment and sampling | 0.10 pp           | 0.35 pp        |
| Causal frontend improvements      | 0.05 pp           | 0.35 pp        |
| Expanded encoder adaptation       | 0.05 pp           | 0.30 pp        |
| CTC-assisted decoding             | 0.05 pp           | 0.30 pp        |
| Converted real data               | 0.05 pp           | 0.35 pp        |
| Latent synthesis                  | 0 pp              | 0.20 pp        |

These ranges must not be added mechanically. They address overlapping errors and depend on successful implementation.

My proposed outcome thresholds are:

- **Minimum worthwhile v3:** 5.50% WER.
- **Strong paper-quality result:** 5.10–5.30%.
- **Stretch result:** below 5.00%.
- **Exceptional result:** approximately 4.7–4.8% with verified zero lookahead and mobile execution.

The combination of KD repair, sparse-day protection and CTC decoding is particularly attractive because it could recover a meaningful fraction of the gap without requiring a substantial architecture replacement.

# **Part V. Exact mobile ANE compatibility assessment**

## **20. Model weight size is not the same as peak RAM**

Your current 256 MB combined Core ML package size is encouraging, but it does not establish that the running model uses only 256 MB of memory.

The actual runtime memory budget includes:

\\[ M\_{\mathrm{peak}}= M\_{\mathrm{weights}}+ M\_{\mathrm{KV}}+ M\_{\mathrm{activations}}+ M\_{\mathrm{workspace}}+ M\_{\mathrm{runtime}} \\]

The largest hidden risk in the proposed model is not LoRA or the neural adapter. It is potentially the attention cache and decoder beam state.

### **20.1. Parameter and operator compatibility**

| Proposed change              | Additional deployed weights                   | ANE assessment                      |
| ---------------------------- | --------------------------------------------- | ----------------------------------- |
| Rank-32 encoder LoRA         | 0 after merging                               | Strong                              |
| Encoder FFN adaptation       | 0 after merging                               | Strong                              |
| Full encoder unfreezing      | 0                                             | Strong                              |
| Decoder cross-attention LoRA | 0 after merging                               | Strong                              |
| Logit-only KD                | 0                                             | Fully compatible                    |
| Prefix curriculum            | 0                                             | Fully compatible                    |
| Sparse-day sampling          | 0                                             | Fully compatible                    |
| Extra real training data     | 0                                             | Fully compatible                    |
| SpeechCortexGen training     | 0                                             | Fully compatible                    |
| Materialized day rotation    | Negligible additional size                    | Strong                              |
| Learned causal downsampling  | Small                                         | Strong candidate                    |
| Dilated depthwise TCN        | Approximately 0.45M parameters before offsets | Requires operator profiling         |
| Causal EMA normalization     | Negligible weights                            | Requires graph verification         |
| CTC-assisted decoding        | Head-dependent                                | Memory and latency must be profiled |
| Larger beam                  | 0                                             | Runtime cost only                   |

In other words, almost every major proposed training improvement preserves the existing inference model size.

Core ML supports 8-bit weight compression, stateful transformer caches and optimized transformer operators. Apple also explicitly notes that W8A8 can improve Neural Engine throughput on recent hardware, while actual performance depends on graph partitioning and the selected execution units.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+2



I would retain your existing W8 scheme initially rather than introducing activation quantization at the same time as architectural changes.

## **21. Attention cache memory calculation**

A conventional FP16 encoder KV cache requires:

\\[ M\_{\mathrm{encKV}} =2\times n\_{\mathrm{layers}}\times T \times d\_{\mathrm{model}}\times 2\text{ bytes} \\]

For Whisper-Small at 2,560 frames:

\\[ M\_{\mathrm{encKV}} =2\times12\times2560\times768\times2 \\]

That is approximately **94.4 MB** in decimal units.

If you also cache decoder cross-attention keys and values at every decoder layer, the cross-attention cache can consume another 94.4 MB.

Together, the two caches could approach 189 MB before decoder self-attention, temporary activations or runtime overhead.

## **SIRLOIN mobile RAM budget simulator**

Cached encoder context

**1500 bins · 30.0 s**

6.4 s

30 s

51.2 s

Beam width

1358

Cached decoder tokens per beam

**64**

Cache all decoder cross-attention K/V

Assumed resident model weight memory (MB)

Other runtime/workspace overhead

**40 MB**

Estimated total

# **418.4 MB**

Budget remaining

## **31.6 MB**

Resident model weights

256.0 MB

Encoder KV cache

55.3 MB

Cross-attention KV cache

55.3 MB

Decoder beam KV cache

11.8 MB

Other runtime

40.0 MB

Analytical FP16 cache estimate, assuming ordinary multi-head attention, shared cross-attention K/V between beams, and fully materialized caches. Actual Core ML memory can differ considerably.

### **Recommended memory strategy**

For the always-on configuration, test bounded encoder contexts of:

- 640 frames: 12.8 seconds.
- 1,024 frames: 20.48 seconds.
- 1,500 frames: 30 seconds.

Keep the four attention sinks available after context eviction if your attention implementation requires them.

A 1,024-frame cache would require approximately 37.7 MB each for encoder K/V and decoder cross-attention K/V. This is much more compatible with the 450 MB target than maintaining the full 51.2-second context indefinitely.

However, a bounded attention window is an additional modeling restriction. It should be represented during training or fine-tuning and evaluated on continuous multi-turn speech rather than assumed harmless.

## **22. CTC vocabulary size could quietly break the deployment budget**

If your token CTC head uses the full Whisper vocabulary and a separate untied projection, its parameter count could be approximately:

\\[ 768\times 51,865\approx39.8\text{M} \\]

That is nearly 40 MB of W8 weights for one head.

A second full-vocabulary intermediate head would incur a similar cost.

The output logits also consume memory. At 50 Hz, materializing a full-vocabulary FP16 CTC tensor for a 2,560-frame history could require approximately 266 MB.

Do not export all training CTC heads by default.

My deployment preference is:

| CTC head         | Training | Deployment               |
| ---------------- | -------- | ------------------------ |
| Intermediate CTC | Yes      | Remove                   |
| Phoneme CTC      | Yes      | Retain                   |
| Final token CTC  | Yes      | Retain only if efficient |

For the final token CTC head, consider:

- Weight tying where architecturally appropriate.
- A smaller 512–2,048-unit CTC tokenizer.
- Candidate-conditioned scoring that avoids retaining dense historical logits.
- Incremental CTC-prefix state rather than full-history score recomputation.

A 1,024-token CTC projection from 768 dimensions contains only approximately 0.79M weights.

Streaming Whisper research has also explored using a smaller CTC tokenization space while retaining Whisper's original autoregressive vocabulary.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv



I would first establish whether the current full-vocabulary CTC head delivers enough WER improvement to justify its cost. If it does, develop a compact replacement through distillation.

## **23. Actual deployment acceptance criteria**

The reported 20.7 ms p50 inference time on Mac ANE provides considerable nominal headroom under a 320 ms chunk budget, but it does not guarantee the same headroom on an iPhone under sustained load.

My proposed v3 release gates are:

| Metric                          | Engineering target  |
| ------------------------------- | ------------------- |
| Encoder lookahead               | Exactly 0 bins      |
| Inference chunk interval        | 320 ms              |
| End-to-end chunk processing p50 | Below 60 ms         |
| End-to-end chunk processing p95 | Below 150 ms        |
| End-to-end chunk processing p99 | Below 250 ms        |
| Hard chunk processing budget    | Below 320 ms        |
| Peak resident RAM               | Below 450 MB        |
| W8 degradation versus FP16      | Ideally ≤0.10 pp    |
| Sustained execution test        | At least 30 minutes |
| External language model         | None                |

Profile the entire pipeline, including neural preprocessing, state updates, decoder generation, CTC fusion, commitment logic and text handling.

The CPU may perform lightweight beam bookkeeping or CTC dynamic programming while the ANE executes neural model operations. This remains mobile and self-contained, although it should be described as hybrid CPU/ANE execution rather than entirely ANE-resident inference.

The actual acceptance test must run on the target phone, including thermal and memory-pressure measurements. Apple provides stateful Core ML model support and attention optimizations, but their practical benefit depends on the exported graph and hardware.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://machinelearning.apple.com\&sz=32)

Apple Machine Learning Research+1



# **Part VI. Subtle bugs and architectural traps I would audit immediately**

These are sufficiently important that I would complete this audit before interpreting another 0.10–0.20 pp improvement as meaningful.

## **24. Causality must be an end-to-end property**

Your reported exact fp64 causality is excellent, but its scope matters.

The test should cover:

| Component             | Potential leakage or inconsistency                                |
| --------------------- | ----------------------------------------------------------------- |
| Neural preprocessing  | Centered smoothing, symmetric filters or centered feature windows |
| Feature normalization | Whole-trial or whole-session statistics                           |
| Day input             | Statistics estimated from future trials                           |
| Adapter               | Right padding, temporal normalization, interpolation              |
| Downsampling          | Incorrect retained-index timestamp                                |
| Upsampling            | Replication of a coarse state before it becomes available         |
| Encoder               | Mask indexing, prefix sink offsets                                |
| Decoder               | Cross-attention access beyond the observed prefix                 |
| Endpointing           | Use of known trial termination                                    |
| Chunk padding         | Treating unobserved future frames as genuine silence              |
| Rolling inference     | Incorrect phase or positional resets                              |

### **Recommended prefix-invariance test**

For any two neural sequences that share an identical prefix, their encoder representations within that prefix should be identical, subject to numerical precision.

```
@torch.no_grad()def check_causality(encode, x, cuts):    encode.eval()    h_ref = encode(x)    for t in cuts:        x_alt = x.clone()        # Modify every unobserved future input.        x_alt[..., t + 1:] = torch.randn_like(            x_alt[..., t + 1:]        )        h_alt = encode(x_alt)        error = (            h_ref[:, :t + 1]            - h_alt[:, :t + 1]        ).abs().max().item()        print(t, error)
```

Adapt this to your actual output layout, explicitly removing or accounting for prefix sink positions.

Test every phase modulo 16, different utterance lengths, non-multiple-of-16 lengths and actual chunked execution.

Also verify:

\\[ E\_{\mathrm{offline\ causal}}(x) \approx E\_{\mathrm{streaming}}(x) \\]

for the same inputs and initial state.

A prefix perturbation test alone does not establish equivalence between the offline and cached streaming implementations.

## **25. Decoder KV caching may be mathematically stale**

This is an especially subtle Whisper streaming issue.

Encoder representations are stable as new input arrives if the encoder is truly causal.

But decoder representations for earlier text tokens may **change** when new encoder states become available, because those tokens were previously cross-attending to a shorter neural prefix.

In a multilayer decoder, those changed representations can propagate into subsequent decoder self-attention keys and values.

Therefore, simply preserving the entire decoder self-attention cache while appending new encoder frames is not necessarily equivalent to recomputing the decoder against the extended prefix.

There are two valid strategies:

**Strategy A:** Recompute the relevant decoder prefix whenever the encoder context grows, preserving the committed text but refreshing its representations.

**Strategy B:** Define a streaming decoder whose previous tokens are explicitly conditioned only on neural frames available at their emission time, and train with matching alignment restrictions.

Strategy B is attractive for long-term streaming research, but Strategy A is easier to verify against your current Whisper model.

Measure the WER and runtime difference between:

```
Full decoder recomputation every chunk
Committed-prefix cache reuse
Last-k-token cache refresh
```

Do not assume the fastest cached implementation is numerically equivalent to offline-causal decoding.

## **26. Padding and silence artifacts**

The current model uses:

```
word_end_margin_ms: 200
final_flush_pad_ms: 480
```

There is a difference between receiving 480 ms of actual silence and appending 480 ms of zeros because the evaluator knows the trial has ended.

If final flush padding is introduced at the known reference trial boundary, the model has indirectly been given endpoint information unavailable during unrestricted continuous operation.

For isolated BIT-val benchmarking, that may be a legitimate evaluation convention. For an always-on conversational claim, test independently with unknown endpoints and actual or realistically generated continuous silence.

Report results separately for:

- Known trial boundaries.
- Automatic endpoint detection.
- Continuous multi-utterance streams.

The Conv-FT improvements are encouraging, but they do not alone establish continuous conversational robustness.

## **27. CTC implementation audit**

Verify all of the following:

- Blank token ID does not conflict with a Whisper special token.
- Prefix sink positions are removed from frame counts.
- Padding frames do not contribute to the forward probability.
- CTC targets exclude BOS, task tokens, WAIT and inappropriate EOS tokens.
- Tokenizer text normalization matches WER normalization.
- Repeated CTC labels have sufficient time steps.
- The correct pronunciation alternatives are scored where phoneme CTC is used.
- Streaming CTC prefix scores are updated incrementally and not double-counted between chunks.

Also audit the use of PyTorch `CTCLoss(zero_infinity=True)`.

This option can silently turn impossible target alignments into zero loss. If some augmented examples have too few valid frames, those examples may be ignored rather than exposing the underlying data problem.

Log the proportion of such examples explicitly.

## **28. Day alignment and neural feature-order audit**

For the block-diagonal transformations, confirm that each 128-dimensional block truly represents one physical array's 64 TX and 64 SBP features.

If the actual ordering is:

```
[all 256 TX channels, all 256 SBP channels]
```

then naïvely slicing contiguous blocks of 128 would not produce the assumed physical-array structure.

You would instead be mixing electrodes from different arrays or failing to jointly align corresponding TX/SBP measurements.

This is a straightforward check with potentially enormous consequences.

Also verify where masking occurs. Re-zeroing masked features after a dense orthogonal transformation is not necessarily equivalent to removing the contribution of masked input channels before that transformation.

## **29. Knowledge distillation cache consistency**

If teacher outputs are cached, store enough metadata to establish which input produced each target.

At minimum:

```
trial ID
teacher checkpoint hash
augmentation seed/configuration
input length
valid frame mask
token target sequence
token shift convention
prefix endpoint
flush configuration
```

An especially dangerous bug is applying teacher hidden targets generated from unwarped neural data to time-warped student data without correspondingly transforming the alignment.

With hidden KD, this can directly train inconsistent temporal representations.

# **Part VII. Experimental rigor for Paper 1**

## **30. The 713-trial validation set is becoming a development set**

Your insistence on keeping BIT-test locked is correct.

Nevertheless, repeated architectural selection, decoding sweeps, checkpoint selection and synthetic-data optimization against the same 713 BIT-val trials can overfit that validation set.

A 0.10 pp improvement represents fewer than five word edits. It is very easy for repeated selection to make such improvements appear meaningful.

I would establish:

| Split                  | Purpose                                               |
| ---------------------- | ----------------------------------------------------- |
| Inner training holdout | Architecture selection and rapid diagnostics          |
| BIT-val                | Confirmatory comparison of shortlisted configurations |
| BIT-test               | One frozen final evaluation                           |

The inner holdout should be stratified by day and preserve representation of the sparse 2025 sessions.

Do not use all of BIT-val to optimize dozens of decoding coefficients and then interpret the best configuration's WER as an unbiased estimate.

Also, FETTUCCINE's reported 4.39% WER should only be compared directly against SIRLOIN if the evaluation partition, participant, available training data, normalization and scoring protocol match. The published paper is an important benchmark, but your own matched BIT-val teacher is the cleaner reference for estimating the current causal performance gap.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://pmc.ncbi.nlm.nih.gov\&sz=32)

PubMed Central (PMC)



## **31. Quantify uncertainty using paired error counts**

For a baseline and candidate model evaluated on the same trials, define:

\\[ \Delta_i = \operatorname{ED}(y_i^{\mathrm{candidate}},y_i^\*) - \operatorname{ED}(y_i^{\mathrm{baseline}},y_i^\*) \\]

The global paired WER difference is:

\\[ \Delta\mathrm{WER} =100\frac{\sum_i\Delta_i}{\sum_i n_i} \\]

Bootstrap trials within days, and also run a day-cluster bootstrap to assess sensitivity to session-level variation.

Report:

- Absolute WER difference.
- Relative WER reduction.
- Paired confidence interval.
- Number of improved, unchanged and degraded trials.
- Per-day WER.
- Rare and common word performance.
- Results across training seeds for the final model.

The day-cluster analysis is particularly important because nearly 39% of the current excess errors arise from six sessions.

## **32. Attribute gains with controlled comparisons, not sequential storytelling**

The 1.54 pp gap cannot be uniquely assigned to five independent mechanisms from the existing brief.

For publication-quality attribution, compare the four principal repair factors in a factorial or fractional-factorial experiment:

```
A: KD repair
B: frontend repair
C: expanded Whisper adaptation
D: sparse-day protection
```

A complete factorial requires 16 configurations, which may be too expensive. A carefully selected eight-arm fractional-factorial screening design, followed by targeted interaction tests, would be much more informative than four unrelated ablations with different starting checkpoints.

For example, KD repair and expanded encoder adaptation may interact substantially. Removing an incompatible hidden target could allow the newly trainable FFN layers to reorganize toward genuinely causal representations.

This is precisely the kind of synergy a one-factor-at-a-time experiment can underestimate.

# **Part VIII. Compute allocation and execution priorities**

## **33. How I would spend the available resources**

You have a valuable combination of inexpensive local training compute and a 1,226 CU cloud budget.

I would use the RTX 5090 for most architecture development and use the RTX 4070 for lower-memory inference, probes and evaluation.

### **Proposed allocation of the remaining 1,226 cloud CU**

# **1,226 CU**

Planning allocation

Controlled architecture/KD screening

245 CU

Main v3 training and replication

490 CU

Real-data integration

245 CU

SpeechCortexGen experiments

123 CU

Reserve and final validation

123 CU

Suggested budget ceilings, not measured compute-unit costs for particular training runs. Measure throughput before committing allocations.

Do not spend significant cloud resources on raw-space diffusion or flow-matching generators until the latent generator passes its frozen-readout gate.

## **34. Prioritized engineering backlog**

### **v3 execution checklist**

0/15 complete

Reconcile the 285 versus 292 word-edit discrepancy

P0

Canonical trial-level evaluation outputs

Audit end-to-end causality and cached decoder equivalence

P0

Preprocessing, normalization, masks and KV state

Run beam-16 oracle and CTC rescoring

P0

Zero-training hypothesis decomposition

Run teacher/student day alignment swaps

P0

Focus on days 39–44

Run hidden-KD factorial continuation

P1

Ep-239 checkpoint; controlled objective ablation

Expand encoder LoRA to attention + FFN

P1

Preserve initial learned function

Replace hard decimation with identity-initialized causal convolution

P1

Controlled frontend comparison

Test causal running normalization

P1

Fixed-statistics and RMSNorm controls

Integrate the 2,778 converted real trials

P1

Deduplication and source-specific alignment first

Train selected SIRLOIN v3 configuration

P2

Early stopping and independent development holdout

Perform conversational fine-tuning

P2

Unknown endpoints, pauses and multi-turn streams

Evaluate gated latent synthesis

P2

Frozen frontend and encoder initially

Export and profile W8 Core ML

P2

Physical iPhone RAM, p99 latency and sustained execution

Measure 20–320 ms lookahead Pareto frontier

P3

Globally bounded future receptive field

Freeze model and execute final BIT-test evaluation

P3

No further test-driven model selection

&#x20;Copy engineering backlog

# **Part IX. Relevant scientific literature**

These are the research directions I would prioritize when implementing the above changes, rather than pursuing a broad literature search across unrelated architectures.

| Paper or resource                                                                                                                                                        | Direct relevance to SIRLOIN                                                   |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------- |
| [FETTUCCINE (2026)](https://arxiv.org/abs/2611.18561?utm_source=chatgpt.com)                                                                                             | Primary neural-to-text architecture and mobile benchmark                      |
| [WhisperRT (2026)](https://ieeexplore.ieee.org/abstract/document/11716716?utm_source=chatgpt.com)                                                                        | Causal Whisper conversion and decoder synchronization                         |
| [Adapting Whisper for Streaming Speech Recognition via Two-Pass Decoding (2025)](https://arxiv.org/abs/2506.12154?utm_source=chatgpt.com)                                | Causal CTC plus Whisper decoding; smaller CTC token spaces                    |
| [Knowledge Distillation from Non-streaming to Streaming ASR Encoder (2023)](https://www.isca-archive.org/interspeech_2023/shim23_interspeech.pdf?utm_source=chatgpt.com) | Hidden-state contextual mismatch and auxiliary branches                       |
| [Heuristic-Free Knowledge Distillation for Streaming ASR (2025)](https://mlanthology.org/aaai/2025/yoon2025aaai-heuristic/?utm_source=chatgpt.com)                       | Causal self-distillation and alignment mismatch                               |
| [Alignment-Path Distillation from Non-streaming ASR-LLMs (2026)](https://arxiv.org/abs/2609.20121?utm_source=chatgpt.com)                                                | Distillation of emission alignment rather than indiscriminate hidden matching |
| [Joint CTC/Attention Decoding (2017)](https://aclanthology.org/P17-1048/?utm_source=chatgpt.com)                                                                         | Foundational hybrid sequence scoring                                          |
| [Conv-TasNet (2019)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6726126/?utm_source=chatgpt.com)                                                                           | Causal temporal normalization and dilated convolution                         |
| [Cache-aware Streaming Conformer](https://docs.nvidia.com/nemo-framework/user-guide/25.11/nemotoolkit/asr/models.html?utm_source=chatgpt.com)                            | Bounded context, causal convolutions and streaming cache equivalence          |
| [An Instantaneous Voice-Synthesis Neuroprosthesis (2025)](https://doi.org/10.1038/s41586-025-09127-3?utm_source=chatgpt.com)                                             | Additional same-participant intracortical data                                |
| [Deploying Transformers on the Apple Neural Engine](https://machinelearning.apple.com/research/neural-engine-transformers?utm_source=chatgpt.com)                        | Transformer operator layouts and mobile deployment                            |
| [Core ML Optimization Guide](https://apple.github.io/coremltools/docs-guides/source/opt-overview.html?utm_source=chatgpt.com)                                            | W8/W8A8 compression and deployment tradeoffs                                  |

# **Final scientific assessment**

I believe the most important conclusion is that **SIRLOIN's current 6.10% WER should not yet be interpreted as the cost of strict causality.**

Your architecture has several avoidable disadvantages relative to the offline teacher:

1. It is partially trained to reproduce representations containing unavailable future information.
2. Its deepest neural features update at only 3.125 Hz.
3. Its normalization removes temporal amplitude information differently from the teacher.
4. Its pretrained Whisper feature hierarchy is only narrowly adapted.
5. It generalizes disproportionately poorly to sparse recording sessions.
6. Its decoder does not fully exploit its existing neural CTC evidence.

None of these disadvantages is fundamentally required by zero-lookahead inference.

If I had to select just three immediate interventions, they would be **CTC-assisted N-best decoding, logit-only KD continuation from Ep-239, and teacher-anchored sparse-day adaptation.** They have the best combination of empirical motivation, low engineering risk and minimal deployment cost.

The next full training run should incorporate whichever of those experiments succeeds, expanded encoder adaptation, the minimally repaired causal U-Net and the additional real T15 recordings.

I would consider **5.1–5.3% WER a credible engineering target**, and below 5.0% an ambitious but scientifically plausible stretch target. Achieving 5.0% would recover approximately 72% of the current excess word errors relative to the offline teacher, while preserving the principal practical advantage of the system.

Proposed Paper 1 target

# **≤5.0–5.3% WER**

Encoder lookahead

## **0 ms**

External LM

## **None**

Deployment precision

## **W8**

Peak RAM target

## **<450 MB**

Relative WER reduction

## **13–18%**

Inference cadence

## **320 ms**

Such a result would be substantially more compelling than achieving another small offline WER improvement through model scaling. It would demonstrate that a lightweight, self-contained intracortical speech decoder can recover most of the accuracy advantage of bidirectional recognition without requiring access to future neural signals.

**Limitations of this analysis:** I examined the complete supplied 117-line technical brief and relevant literature, but did not inspect the underlying SIRLOIN source code, checkpoints, trial-level prediction files or Core ML execution traces. Accordingly, the identified implementation traps are audit hypotheses, the quantitative WER allocations are experimental priors, the configuration is a proposed specification, and the ANE compatibility assessment is analytical rather than hardware-verified. The diagnostic experiments are specifically designed to turn those assumptions into measurable results.

11m54s · GPT-6[browser] · ↑6.42k ↓26.81k ↻0 Δ33.23k
files=1
