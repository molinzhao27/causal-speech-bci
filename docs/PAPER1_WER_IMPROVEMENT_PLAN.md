# Can a larger neural teacher lower live WER below 5%?

Test whether the existing offline Whisper-Small.en teacher can pick better completions from the causal student's own Beam-3 search. Then train one matched Medium.en teacher and compare their choices on identical candidates. Use the teacher's preferences to train Small on the choices it gets wrong. Keep the deployed model, beam width and latency budget unchanged.

Aim for **at most 233 edits in 4,675 words** (4.98%) on both the 320 ms streaming evaluation and the W8 speech-only mobile replay. That requires 32 and 28 net corrections respectively. Use one causal decoder, zero lookahead on prepared inputs and no external language model. The optional turn-end experiment below has its own scorecard.

## What the current model can still fix

Evidence at `bf6c66ef`, 26 December 2026. T15 All-45 has 8,072 training trials and 713 BIT-val trials from 41 days. Use `--val-only` throughout. Keep BIT-test locked. These comparisons use known utterance boundaries. Autonomous conversations require a separate evaluation.

| Evaluation | Word edits | WER | What it measures |
| --- | ---: | ---: | --- |
| [Frontier Small.en](../results/paper1/t15_all45_small_frontier_s42/summary.json) | 213 | 4.56% | Offline bidirectional teacher, greedy, validation-selected checkpoint |
| [soup3 streaming][stream] | 265 | 5.67% | 320 ms Beam-3, `confla3_075_hyst015`, previously committed words fixed |
| [soup3 endpoint][endpoint] | 259 | 5.54% | Causal encoder, fresh Beam-3 search, length exponent 0.2 |
| [Mobile speech only][mobile] | 261 | 5.58% | W8/Q8 live Beam-3, 411 erased words, normalized erasure 0.0879 |
| [Mobile with Qwen 2B W8][wave] | 175 | 3.74% | Turn-end padded 16 + 8 union, parity cross-fitted blend |

### How many errors can a final choice fix?

The [Wave 4 ledger][ledger] lets us estimate this directly. The live speech-only output and a fresh native Beam-3 search both made 261 edits, but differed on four trials. For each live trial, freeze the words committed strictly before the last arrival. Let an oracle keep the live output or choose a saved endpoint candidate beginning with those words.

| Fixed live commitments | Total edits | Potential savings vs live |
| --- | ---: | ---: |
| Actual live output | 261 | — |
| Best compatible Beam-3 completion | 195 | 66 across 63 trials, including 40 newly exact sentences |
| Best compatible Beam-8 completion | 155 | 106 across 97 trials |
| Best possible unrestricted suffix | 64 | 197 with perfect knowledge of the reference |

With these commitments fixed, 64 edits across 57 trials are unavoidable. The floor is the minimum word edit distance from the committed prefix to **any prefix of the reference**. An arbitrary suffix can then copy the remaining words. This handles insertions and deletions without assuming equal prefix lengths.

If only the final choice changes, reaching the mobile target requires **28 net corrections out of 66 possible in this replay** (42%). These are reference-assisted diagnostics using normalized words and independently restarted beams. Actual search conditions on committed token IDs, so its candidate set can differ in either direction. Recompute the opportunity on real streaming paths before forecasting gains. The appendix reproduces this calculation.

Two results suggest that better ranking is worth trying before wider search.

- In [Wave 4][wave], widening fresh causal search from 3 to 8 improved the unrestricted oracle from 172 to 124 edits. Native top-1 improved by just one edit, 261 to 260. On those same Beam-3 lists the 2B W8 rescoring system saved 59 edits and introduced seven. This illustrates the value of ranking. The primary experiment uses only neural teachers.
- The [CORAL variant][coral] had a stronger Beam-8 oracle than [soup3][endpoint] (109 vs 125 edits) but worse top-1 (277 vs 261). In soup3's endpoint Beam-3, 247 of 259 errors were substitutions. `rare_lt5` accounted for 164 edits in 668 words, including 112 in 311 unseen words. Recompute these slices under the live policy before comparing changes.

## 1. Measure the existing teacher before spending GPU time on scale

Replay the archived baseline from the repository root. Set `CACHE` to the T15 H5, `ALIGN` to its All-45 alignment stem, `SOUP` to the soup3 evaluation directory and `OUT` to a fresh private output directory. Weights and data live in the [project archive](../README.md).

```bash
uv run python scripts/eval_causal_streaming.py --val-only --all-days \
  --cache "$CACHE" --alignments "$ALIGN" --checkpoint-dir "$SOUP" --out "$OUT" \
  --chunk-ms 320 --beam-sizes 1,3,5 --beam-len-pen 0.2 --max-tokens 48 \
  --policies unconstrained,la3,confla3_075_hyst015 --primary-policy confla3_075_hyst015 \
  --word-end-margin-ms 160 --final-flush-pad-ms 480 --max-source-positions 2560 \
  --allow-empty-start --save-nbest 8
```

Check `by_beam.3.chunks.320.policies` for 265 edits under the specified policy and 261 unconstrained. The [streaming evaluator][eval] and [endpoint evaluator][ood] read `BEST.pt`. The archived streaming and endpoint file hash starts with `0fba28ae`, while [conversation replay][conv] used `FINAL_EMA.pt` with `de1ec049`. Compare learned tensors, model configuration and backbone before pooling metrics. For new runs, add explicit checkpoint selection to both evaluators and log the loaded hash. Preserve the original files.

1. **Capture the actual decisions.** Extend `evaluate_chunk_size` to save the committed IDs just before the final decode alongside its existing N-best rows. Keep the first three distinct finished token paths for Beam-3. Record fallback counts and retain the native answer if none finish. Run Beam-8 independently as a diagnostic. Verify identical top-1 with capture disabled. Also audit the single-seed pre-conversation parent used in step 3.
2. **Force-score the same completions.** Feed the frozen teacher the original unflushed neural recording and correct day. Condition each decoder on its prompt and the committed IDs. Score only the remaining lexical tokens and one EOS. Match [`streaming_beam`][beam] with full-vocabulary log-softmax before suppression and divide the sum by `(suffix_tokens + 1)^0.2`. Verify the student's scores against native scores before comparing teachers. For the native ranking comparison, keep the highest-scoring path per normalized text. Preserve the original winner on ties.
3. **Count net edits.** For every teacher, report standalone greedy WER, fixed-list WER, edits saved and added, exact sentences fixed and broken, and remaining distance to the list oracle. Split by word frequency, days 39–44 and length above 1,500 bins. Include a control with the teacher's neural input replaced by a length-matched zero tensor. If the gain survives without the recording, investigate the decoder's language prior before attributing it to neural evidence.

If the actual constrained Beam-3 oracle exceeds 233 edits, reranking its frozen lists alone cannot reach the goal. Start the early-commit experiment in step 4 alongside teacher training.

## 2. Train one matched Whisper-Medium.en teacher

The [Base-to-Small comparison][compare] reduced T15 All-45 WER from 6.50% to 4.56%. Adapter width and training duration also changed. Test the backbone change directly. Scaling the text scorer has weaker support here. [Qwen 4B W8][q4] made 197 padded-union edits against 175 for 2B W8 under the matched recipe.

- Restore `t15_all45_small_frontier_s42/run.json`, `BEST.pt`, `LAST.pt` if available, and the matching `backbone/`. Read the effective settings from the archived run. [The trainer][teacher] defaults to Base.en for 300 epochs and would silently change the experiment.
- Clone the Small settings into a fresh run. Use `--dataset-preset t15 --all-days --val-only --seed 42 --epochs 800 --hf-model openai/whisper-medium.en`. Keep `--adapter-widths 768,384,192,96 --lora-rank 16 --day-input-mode shift_scale_ortho --aux-ctc-type phoneme41`. Match the positive CTC weight, word augmentations, effective batch, LoRA activation epoch, optimizer schedule, EMA and evaluation cadence. Supply the same cache and verified alignments. Record the backbone revision. Change the physical microbatch only as needed for memory.
- Moving from [Small][small] to [Medium][medium] doubles encoder and decoder depth from 12 to 24 and changes hidden width from 768 to 1,024. Keep the pretrained backbone frozen and let [the existing adapter projection and CTC head][model] follow `d_model`. Report updated trainable counts. Both have 1,500 positions. Small compressed 296 training and 34 validation recordings, so measure long-trial errors separately.
- Verify a forward/backward step, one overlength sample, checkpoint reload and score parity before the full run. Measure peak memory and seconds per update with LoRA active. Estimate GPU-hours from measured steps plus evaluation time. Keep the 800-epoch schedule across resumes.
- Compare fixed-budget exports for both teachers. Materialize `LAST.pt["ema"]` when enabled or `LAST.pt["model"]` otherwise into the `model` field of a separate frozen snapshot with its manifest and architecture. The loader reads `model`. If Small's final state is unavailable, rerun the control. Report validation-selected `BEST.pt` separately. The archived Small summary records `best_epoch=519`.

Prefer Medium for transfer if it saves more net edits than Small on the same constrained lists and improves over the native student. Report paired uncertainty and the rare-word tradeoff. If only greedy WER improves, measure how often Medium generates a better transcript missing from Beam-3. That result motivates better candidate generation. It does not demonstrate better ranking.

## 3. Transfer useful choices into the existing causal Small

Use the [14-epoch conversation recipe][recipe] with the [same parent checkpoint][parent] (`14a16edd…`) for every arm. The parent made 261 streaming edits before conversation training. The seed-42 [final EMA][single] made 265. Track both to expose any cost of restoring conversation behavior. Retain stationary normalization, day balancing 0.35, batch 16, audio rehearsal probability 0.25 at weight 0.65, crop/WAIT, silence, pause, two-turn, CE and CTC losses. Keep `--init-from-ckpt`, `--init-from-teacher none` and `--day-anchor-l2 0`. Start with seed 42.

| Arm | Additional training signal | Comparison |
| --- | --- | --- |
| A | None | Matched continuation without distillation |
| B | Pairwise preference for the lower-edit completion | Does ranking supervision alone help? |
| C | Same pairs with confidence from Frontier Small | Does a teacher add value beyond labels? |
| D | Same pairs with confidence from Medium | Does scale improve transfer beyond C? |

Run A and B while Medium trains. Run C with the Small teacher and D if Medium improves fixed-list ranking. For C and D, use the matched fixed-budget teacher exports. Earlier [KD][kd] and [no-KD][nokd] runs made 282 and 263 streaming edits. The [gentle MWER run][mwerresult] made 288. Those recipes differ, so measure each new effect against its own matched control.

Implement the ranking term in [the causal trainer][train] as an opt-in addition to `train_dual_view_batch`. Reuse the batching ideas from [`train_sirloin_mwer.py`][mwer]. Its `candidate_pool` inserts the reference and `score_pools` sums raw log probabilities. Both behaviors need to change for this experiment.

1. Make a separate **train-only** cache of natural Beam-3 lists from the frozen parent, including the committed prefix. Never inject references. If the parent memorized most training sentences, also generate candidates with a fixed seeded channel/time mask, then score the same candidates on clean recordings. Report the number of informative pairs per day and frequency group. Keep validation outputs out of training, sampling and target generation. Key the cache by parent weights, split digest, policy, preprocessing and teacher revision.
2. For each utterance, take the lowest-edit candidate `g` and highest parent-scored strictly worse candidate `b`. Break within-group ties by parent score. Skip lists without a strict edit difference. Both continuations must respect the same committed prefix. Score these paths on a separate clean, completed view matching the cache. Never attach a full-utterance target to an unfinished crop, a silence negative or a different spliced transcript.
3. Let `ΔS = score_student(g) − score_student(b)` and define `ΔT` analogously. Add `0.1 × mean(w × softplus(−ΔS))` to the existing loss every fourth update, cycling through a seeded shuffle of training pairs in batches of 16. Use `w = 1` for B. For C and D use `w = max(0, tanh(ΔT / 2))`, normalized to mean one over the training pairs when nonzero. Assign zero weight when the teacher favors the higher-error candidate. Log active fraction and gradient norms. These are proposed starting settings. Keep batches and augmentation random streams identical across arms.
4. Cache teacher scores offline. Reuse the vocabulary, prefix and EOS checks in `load_kd_teacher`. Check suppression rules separately. Require the correct teacher backbone explicitly because `load_teacher` can fall back to the student's directory. Keep both hidden-state losses and ordinary token KL at zero. Cross-width hidden matching is unsupported. No teacher, pair scorer or extra weights ship on device.

Test suffix scoring against recorded beam scores, including nonempty prefixes, repeated paths, EOS and empty tails. Test a missing teacher backbone, mismatched vocabulary, zero active pairs, prefix masking and resume. With the loss disabled, reproduce the parent trainer's updates on a seeded synthetic batch.

## 4. If final ranking stalls, change when the student commits

Mine **training** replays at the first arrival where an incorrect word would become permanent. For premature commits, pair that prefix with the first later arrival where the aligned word is complete. Keep already-complete errors in the lexical analysis. In the existing crop loss, supervise WAIT before sufficient evidence and the correct lexical continuation once available. Keep matched correct early commitments as controls. Use only evidence available at each cut as input. Compare against A and the winning ranking arm with the confidence policy unchanged. Measure the 64-edit prefix floor again, first-commit time, pre-flush commit fraction and normalized erasure. Reject gains obtained by simply waiting until the last chunk.

If the prefix floor falls but correct words remain absent, use the CORAL model to propose additional **training-only** alternatives. Measure union oracle improvement on matched trials first. Keep reference CE on misses and test whether Small generates the missing words itself at Beam-3.

## 5. Choose the model on live behavior

- Repeat A and the best challenger at seeds 42, 43 and 44 using `FINAL_EMA.pt`. If D wins, also repeat C to isolate size. Report individual runs and compare equal-size weight averages separately. Regenerate the student's beams after training. Publish paired edit deltas and a 95% interval from 20,000 paired resamples of the 41 recording days, recomputing total edits divided by total words. Report teacher and student GPU-hours separately. All results remain exploratory on the reused validation split.
- Require lower streaming and mobile WER and report progress toward 233. Track substitutions, deletions, insertions, `unseen_0`, `rare_1_4`, `common_ge100` and late days against matched controls. Flag any common-word regression and measure live erasures and commitment timing alongside WER. For the optional Qwen path, regenerate the padded union and repeat Wave 4's held-out blend procedure with 2B W8 frozen. Compare with 175 edits. Keep it separate from the speech-only result.
- Run [conversation replay][conversation] with the same CTC-gated controller, train-only calibration and negative suites. Check against [soup3][conv] at 5.90% uncued stream WER, 35 missed and 24 extra turns. Maintain committed silence errors below 0.10 words/minute (4 words in 2,453.44 seconds currently) and [zero heard-word leaks][passive] on both 140-trial listening and reading controls. Check attempted-speech recovery and long pauses so muting the decoder cannot count as progress.
- Verify zero future dependence on prepared inputs, incremental/batch agreement and W8 replay after export. Check the physical device against the 450 MB peak memory limit and 320 ms chunk deadline. Report p99 latency and deadline misses. Mac replay cannot establish phone latency. Archive aggregate results and hashes only. Keep recordings, transcripts, candidate caches and model files private.

## Appendix. Reproduce the commitment bounds

Run this read-only check from the repository root with Python 3. It uses only the checked-in validation ledger. The reference enters after predictions are fixed.

```python
import json
from pathlib import Path

data = json.loads(Path("results/paper1/wave4_accuracy_ablations.json").read_text())
assert data["val_only"]
ledger, replay = data["ledger"], data["stream"]["replay"]
b3 = replay["fixed_policy_order"].index("b3")
live = ledger["outputs"]["live.b3"]["text_index"]

def prefix_floor(prefix, ref):
    row = list(range(len(ref) + 1))
    for word in prefix:
        prev, row = row, [row[0] + 1]
        for j, target in enumerate(ref, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j-1] + (word != target)))
    return min(row)

rows = []
for i, t in enumerate(ledger["trials"]):
    r, n = replay["trials"][i], data["nbest"]["trials"][i]
    assert t["id"] == r["id"] == i
    events = r["commit_counts"][r["commits_by_policy"][b3]]
    k = ([0] + [count for end, count in events if end < t["bins"]])[-1]
    text, edits = t["text"], t["edits"]
    prefix = text[live[i]].split()[:k]
    assert len(prefix) == k
    floor = prefix_floor(prefix, text[0].split())
    costs = [edits[live[i]]]
    for pool in ("C3", "C8"):
        ids = (n["text"][p] for p in n["beam"][pool])
        valid = [j for j in ids if text[j] and text[j].split()[:len(prefix)] == prefix]
        costs.append(min([costs[0]] + [edits[j] for j in valid]))
    assert floor <= min(costs)
    rows.append((floor, *costs))

assert len(rows) == 713 and tuple(map(sum, zip(*rows))) == (64, 261, 195, 155)
assert sum(f > 0 for f, *_ in rows) == 57
assert sum(a > b for _, a, b, _ in rows) == 63
assert sum(a > b == 0 for _, a, b, _ in rows) == 40
assert sum(a > c for _, a, _, c in rows) == 97
```

[stream]: ../results/paper1/sirloin_v3_stationary_s2conv_t15aug_14ep_small_soup3/final_ema_beams_1_3_5_2560/summary.json
[endpoint]: ../results/paper1/sirloin_v3_stationary_s2conv_t15aug_14ep_small_soup3/final_ema_ood_breakdown/summary.json
[conv]: ../results/paper1/sirloin_v3_stationary_s2conv_t15aug_14ep_small_soup3/final_ema_conv_single/summary.json
[passive]: ../results/paper1/sirloin_v3_stationary_s2conv_t15aug_14ep_small_soup3/final_ema_passive_listening_20240407/summary.json
[mobile]: ../results/paper1/mobile_qwen_pareto.md
[wave]: ../results/paper1/wave4_accuracy_ablations.md
[ledger]: ../results/paper1/wave4_accuracy_ablations.json
[q4]: ../results/paper1/qwen35_4b_eval.md
[coral]: ../results/paper1/sirloin_v3_stat_single_gelu_coral_s2conv_14ep_small_s42/final_ema_ood_breakdown/summary.json
[recipe]: ../results/paper1/sirloin_v3_stationary_s2conv_t15aug_14ep_small_s42/run.json
[parent]: ../results/paper1/sirloin_v3_stationary_rehearsal_s2_nokd_t15aug_small_s42/beams_1_3_5_2560/summary.json
[single]: ../results/paper1/sirloin_v3_stationary_s2conv_t15aug_14ep_small_s42/final_ema_beams_1_3_5_2560/summary.json
[kd]: ../results/paper1/sirloin_rehearsal_ft_v1_kd_small_s42/beams_1_3_5_2560/summary.json
[nokd]: ../results/paper1/sirloin_rehearsal_ft_v2_nokd_small_s42/beams_1_3_5_2560/summary.json
[mwerresult]: ../results/paper1/sirloin_mwer_v3_gentle_anchored_small_s42/beams_1_3_5_2560/summary.json
[eval]: ../scripts/eval_causal_streaming.py
[ood]: ../scripts/eval_ood_rerank_ilme_mbr.py
[beam]: ../src/bit_experiments/causal_fettuccine_whisper.py
[compare]: ../docs/PAPER1_COMPARISON_TABLE.md
[teacher]: ../scripts/train_fettuccine_whisper.py
[model]: ../src/bit_experiments/fettuccine_whisper.py
[train]: ../scripts/train_causal_fettuccine.py
[mwer]: ../scripts/train_sirloin_mwer.py
[conversation]: ../scripts/eval_conversational_streaming.py
[small]: https://huggingface.co/openai/whisper-small.en/blob/main/config.json
[medium]: https://huggingface.co/openai/whisper-medium.en/blob/main/config.json
