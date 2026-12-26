# Reaching 2% final WER after beam search and rescoring

**The target is at most 93 word edits in 4,675 words on T15 BIT-val.** That is 1.99% WER. At 94 edits the WER is 2.01%. Count one final transcript per trial after the entire decoding pipeline. Score all 713 trials, including empty outputs and failures.

For this accuracy experiment, restart at turn end from the prompt and allow the entire provisional transcript to change. Use the whole recording, bidirectional passes, independent neural models, wider or diverse beams, external language models (LMs), ensembles and minimum Bayes risk (MBR) decisions. Optimize accuracy first. Report live WER, revision burden, latency, memory and device feasibility separately. The final result may use future context relative to the live display.

**Start with Beam-32 plus padded Pass-2 Beam-8 and Qwen3.5-2B W8.** Replaying these saved candidates with word-edit MBR gives **165 edits (3.53%)**, leaving **72 net corrections** to reach the target. Have the existing offline neural teacher score every candidate. In parallel, train Whisper-Medium.en as an independent final decoder. Measure whether it selects better sentences and whether it generates missing words. Distillation into the streaming student can follow once the full system works.

## A stronger baseline from the saved validation scores

The [Wave 4 ledger][ledger] at `bf6c66ef` contains W8/Q8 neural outputs for 713 cued trials with known turn boundaries across 41 validation days. No new weights were trained. The appendix reproduces these exploratory comparisons.

`Ck` is a fresh causal search of width `k`. `F8` is a bidirectional pass with the same 24 zero bins as the causal flush. `P8` and `P16` omit the padding. All rows use the same Qwen 2B W8 period scores. Maximum a posteriori (MAP) decoding selects the highest combined score. Word-edit MBR picks the text with the lowest expected edit distance to the other candidates under the model's posterior. The oracle uses the reference to pick the lowest-edit available text, which is only possible in analysis.

| Final candidate pool and rule | Edits | WER | Pool oracle edits |
| --- | ---: | ---: | ---: |
| [Archived C16 + F8][wave], parity cross-fitted MAP | 175 | 3.74% | 79 |
| C32 + F8, transferred C16 + F8 blend weights | 169 | 3.61% | 67 |
| C32 + F8, parity cross-fitted MAP | 167 | 3.57% | 67 |
| C32 + F8, same scores with word-edit MBR at temperature 1 | **165** | **3.53%** | 67 |
| All seven saved beams, parity cross-fitted MAP | 182 | 3.89% | 61 |

The replay matched all 713 original C16 + F8 choices. For each pool, choose the causal/Pass-2 blend on the opposite validation-ID parity. C32 + F8 selected 25% Pass-2 on both folds and on every leave-one-recording-day-out fit. The matched MAP change saved 17 edits and cost nine, helping 11 trials and hurting seven. Its paired 95% day-bootstrap interval for WER change was −0.52 to +0.12 percentage points. MBR saved another two net edits. These small gains remain uncertain on repeatedly used validation data.

### Where the remaining 72 corrections have to come from

The 20,022 distinct trial-text pairs in C32 + F8 give two separate problems.

- **Ranking.** Of 165 MBR edits, 98 could disappear with perfect selection among the same candidates. Reaching 93 without new proposals requires removing 72 of those 98 net (73.5%). The oracle after retaining the first 1, 2, 3, 4, 8 or 16 MAP-ranked texts is respectively 167, 114, 99, 90, 81 and 69 edits. A second expert seeing only the top three cannot meet the target by selecting among them. Score the whole list initially.
- **Coverage.** Even perfect selection leaves 67 edits. In 41 trials, 54 reference word occurrences have no matching word anywhere in that trial's pool. A word-level combination of existing hypotheses cannot supply those words. Adding all saved beams lowers the oracle by six edits but increases MAP errors by 15. New candidates need better evidence to separate them from plausible mistakes.

Track `final edits = pool oracle edits + selection regret`, where regret is the extra cost of picking the wrong candidate. Recompute both on each system's own pool. One possible budget is 40 oracle edits plus 53 regret edits. Use that split for planning. Both components must be measured. Report interim progress at 140 edits (below 3%) and 116 (below 2.5%).

## 1. Test neural rescoring and generation separately

Use the [4.56% greedy Frontier Small.en checkpoint][baseline] first. A higher standalone WER can still be useful if the model corrects errors the other decoders share. For each neural expert run the following comparisons on identical trials.

| Run | Proposals | Scoring change | Question |
| --- | --- | --- | --- |
| A | C32 + F8 | Frozen Qwen 2B MAP and MBR | Can the native replay match the ledger? |
| B | Same as A | Add teacher scores | Does the teacher recognize better completions? |
| C | A plus teacher Beam-32 | Same scoring rule as A, applied to all paths | What does coverage alone buy or cost? |
| D | Same as C | Same scoring rule as B | Do the new proposals and scores help together? |

Freeze scoring parameters within A/C and B/D. Fit the additional teacher coefficient on training folds as described in step 3. Calculate oracle changes, net fixes and regressions, and results on trials with novel winning texts. Repeat B–D with Medium, then combine both teachers and remove each in turn. Compare against widening the original model to Beam-64 and Beam-128 at measured decoder cost. Re-run each width independently because beam outputs need not be nested.

- Implement offline scoring around [`FettuccineWhisper.encode` and `_decoder_hidden`][model]. Use each teacher's original unflushed recording, day map, prompt and tokenizer. Cache encoder outputs once per view. Add an offline beam routine next to `greedy`. Test beam one against greedy under identical constraints. Verify raw path scores including EOS before any score renormalization. Keep long trials and log truncation or fallback.
- Deduplicate identical token paths across sources. Within a compatible tokenizer, force-score every path in each view, combine the path scores, then pool alternate tokenizations of each normalized text with log-sum-exp. Preserve the best path for the silence-background correction. For different vocabularies, retokenize each complete text and combine scores at text level. Verify text round trips. A repeated proposal counts once.
- Match [Wave 4][wave] first. For each path combine `0.75 C + 0.25 F` using the forced scores. After text pooling subtract `0.22 × background`, add `0.60 × Qwen` and subtract the word count. Keep the prompt, period suffix, 64-bin background and first-occurrence tie rule fixed. Never use the native beam's length-normalized search score as a forced log likelihood.

## 2. Train a larger independent neural decoder

Restore `t15_all45_small_frontier_s42/run.json`, the checkpoint, matching `backbone/` and verified All-45 alignment files from the [archive][archive]. The [trainer][teacher] defaults to Base.en and 300 epochs. Use the archived Small recipe as the control and change the backbone in a fresh output directory.

- Use `--val-only --all-days --dataset-preset t15 --seed 42 --epochs 800 --hf-model openai/whisper-medium.en`. Preserve `--adapter-widths 768,384,192,96 --lora-rank 16 --day-input-mode shift_scale_ortho --aux-ctc-type phoneme41` and the actual positive CTC weight. Copy effective batch size, word augmentations, learning rates, LoRA activation, EMA and evaluation cadence. Profile memory with LoRA active and adjust physical microbatch size if needed.
- Keep the pretrained backbone frozen. Let the adapter projection and CTC head follow the new hidden width. Verify teacher-specific backbone loading, tokenizer, one training step, reload and long-recording handling. Small compressed 34 validation trials above 1,500 bins. Report their paired changes separately.
- Compare fixed-budget snapshots for both models using `LAST.pt["ema"]` when available or `LAST.pt["model"]` otherwise. Export the chosen weights under `model` with the original architecture and manifest. Keep validation-selected `BEST.pt` results separate. Small's archived `best_epoch` was 519.
- If Medium helps only as a scorer, skip its generation pass. If it only improves coverage, keep its unique proposals and let other models score them. If neither improves, put the next training run into an independent phoneme model or an alternate neural frontend. Judge scale by its contribution to final WER.

## 3. Learn which evidence to trust on competing transcripts

The C32 + F8 list contains 100 edits of MAP regret. An oracle choosing only between first and second place would save 53 of them. Train the scorer on the near misses the decoder actually makes.

1. **Build honest training lists.** Split the 8,072 training utterances by recording block, retaining training examples for each day map. Keep duplicate prompts in one fold where feasible. For each fold, decode held-out recordings with generators fitted on the other folds, including any speech-specific LM adaptation. Reserve within-day blocks for calibration if full cross-fitting is too expensive. Fit normalization, alignment-dependent training and feature scaling inside the training partitions. A decoder already fitted to every training trial cannot supply out-of-fold errors. For a fast diagnostic, use archived checkpoints on fixed validation lists without fitting learned weights to those lists.
2. **Score neural support separately from fluency.** Cache causal, padded, offline Small and Medium log likelihoods, their silence-conditioned counterparts, word and token counts, proposal ranks and model agreement. Add character and phoneme CTC sequence likelihoods using valid frame lengths and the correct blank ID from the [causal model][causal]. For near-tied texts, align the differing words and measure the change in neural preference when the corresponding training-aligned or candidate-aligned frames are masked. At inference, derive spans from the candidates alone. Compare against same-length random masks to detect nonspecific damage.
3. **Use external LMs where they add information.** Start with 2B W8. Test 4B as a separate feature and an independent larger LM on the same texts. The [4B audit][q4] found 197 vs 175 edits for 4B vs 2B W8 on the padded union. The reported 164-edit ensemble was exploratory with a fixed blend. Repeat the combination on held-out folds. Include a speech-domain LM trained only on permitted text, with no validation prompts, reference-derived word lists or retrieval from the evaluation set.
4. **Fit a regularized listwise scorer.** Begin with a linear correction to the frozen MAP score. For each list, normalize scores into probabilities and minimize expected word edits minus the list minimum, with a KL penalty for departing from the baseline distribution. Give extra attention to close winner/runner-up disagreements in a separate ablation. Compare MAP and [word-edit MBR][ood] on the same calibrated posterior. Tune temperature on training folds. Use full lists for the initial comparison and measure the cost of truncating to 8 or 16 later.
5. **Prevent scoring shortcuts.** Store opaque candidate keys, randomize list order and exclude validation IDs, reference indices, edit counts and oracle indicators from features. The [ledger][ledger] deliberately stores the reference at text index zero. Never expose that index to a learned ranker or insert a reference into a candidate list. The [existing MWER trainer][mwer] adds the reference for its training objective, so its candidate construction needs a separate mode here.

## 4. Generate the words missing from every beam

Run this track alongside ranking. Use the 54 missing word occurrences as an aggregate diagnostic only. Generate candidates without knowing which evaluation trials are wrong.

- Add padded bidirectional Beam-32 and independent offline teacher beams. Try the [CORAL variant][coral] as a proposal source. Its Beam-8 oracle was 109 edits versus [soup3's][endpoint] 125, despite worse top-1. Measure incremental oracle gain over C32 + F8 and the change in final WER after full rescoring.
- Add a phoneme-CTC prefix search with a pronunciation lexicon and open-vocabulary spelling fallback. Trigger local expansion on high posterior disagreement or a poor neural match. Propose pronunciation neighbors and low-frequency spellings for the uncertain span, restore the unchanged context and force-score the complete sentence under every neural view. Keep the original hypothesis in competition. Test a text-only suggestion control and count new substitutions on previously correct trials.
- Try word-level confusion-network decoding for complementary errors across candidates. Treat each recombination as a new hypothesis, score it against the recording and recompute its pool oracle. Keep source removal comparisons so one high-volume generator cannot hide regressions elsewhere.

## 5. Verify the final output before optimizing deployment

Use `--val-only` for all experiments. Keep BIT-test locked. The appendix reproduces historical cross-fitting on validation for comparison. For new learned systems, freeze the scorer and search choices using training data before evaluating BIT-val. Report one prediction per trial with the same normalization and denominator. Keep validation claims exploratory.

- Compare against both 175 and 165 edits using paired differences, trials improved and worsened, and 95% recording-day bootstrap intervals. Include substitutions, deletions, insertions, rare and unseen words, common words, days 39–44, candidate oracle, selection regret and missing-word counts. Split gains from admitting new candidates and changing the winner on an unchanged list.
- Start on the workstation. [Rust turn rescoring][rust] and the [CLI][cli] currently allow causal widths 8 and 16. The [Rust union][union] groups tokenizations within each beam before blending. On archived scores this changed 175 edits to 177. Match path scores, EOS, padding, text pooling and selected sentences against the offline implementation before claiming mobile parity.
- Measure live erasure, revisions to previously displayed words, p50/p95 turn-end delay, peak memory and real-device speed. Preserve the existing wake, silence and passive-listening checks. Cued final WER, provisional live WER and autonomous conversational WER belong in separate rows. Compress or distill the winning system only after measuring its unrestricted final accuracy.

## Appendix. Replay the validation ledger

Run from the repository root with Python 3.10+ and NumPy. The script reads the saved rounded scores and never invokes a model. The all-beam diagnostic adds C3, C8, C16, C32, F8, P8 and P16 proposals and uses the same causal/padded scoring features for all of them. The bootstrap resamples days with predictions fixed.

<details>
<summary>Reproduce MAP, MBR, oracle, missing-word and paired results</summary>

```bash
python3 - --val-only <<'PY'
import json, math, sys
from pathlib import Path
import numpy as np

assert sys.argv[1:] == ["--val-only"]
d = json.loads(Path("results/paper1/wave4_accuracy_ablations.json").read_text())
assert d["val_only"] and d["cohort"]["split"] == "val"
rows, beams = d["ledger"]["trials"], d["nbest"]["trials"]
assert len(rows) == len(beams) == 713 and sum(r["words"] for r in rows) == 4675
days = np.array([r["day"] for r in rows])
folds = np.arange(len(rows)) % 2
weights = [0, .25, .5, .75, 1]

def rank(i, pools, w):
    r, n = rows[i], beams[i]
    assert r["id"] == i and not n["w8"].get("pool_changes")
    f, groups = n["forced"], {}
    lm = dict(zip(n["lm_text"], n["w8"]["period"], strict=True))
    for p in dict.fromkeys(p for pool in pools for p in n["beam"][pool]):
        j = n["text"][p]
        if r["text"][j]:
            a = (1-w)*f["C"][p] + w*f["F"][p]
            groups.setdefault(j, []).append((a, f["bg"][p]))
    def score(j):
        peak, bg = max(groups[j], key=lambda pair: pair[0])
        a = peak + math.log(sum(math.exp(x-peak) for x, _ in groups[j]))
        return a - .22*bg + .60*lm[j] - len(r["text"][j].split())
    return [(j, score(j)) for j in sorted(groups, key=score, reverse=True)]

def errors(order):
    return np.array([r["edits"][ls[0][0]] for r, ls in zip(rows, order, strict=True)])

def crossfit(orders, labels):
    err = np.array([errors(o) for o in orders])
    choice = {k: int(err[:, labels != k].sum(axis=1).argmin()) for k in set(labels)}
    return [orders[choice[k]][i] for i, k in enumerate(labels)]

def report(pools):
    orders = [[rank(i, pools.split(), w) for i in range(len(rows))] for w in weights]
    parity = crossfit(orders, folds)
    by_day = crossfit(orders, days)
    candidates = [[r["edits"][j] for j, _ in ls] for r, ls in zip(rows, parity)]
    oracle = [sum(min(e[:k]) for e in candidates) for k in (1, 2, 3, 4, 8, 16, 1000)]
    print(pools, "parity ranks", oracle, "day", errors(by_day).sum())
    print("Trial-text pairs", sum(map(len, parity)))
    return parity, by_day, orders

base, day_base, _ = report("C16 F8")
for name, order in [("cv", base), ("day", day_base)]:
    assert [ls[0][0] for ls in order] == d["ledger"]["outputs"]["w8.UF8."+name]["text_index"]
wide, day_wide, grid = report("C32 F8")
assert wide == day_wide == grid[1]
report("C3 C8 C16 C32 F8 P8 P16")
print("Transferred weights", errors([grid[1 if f else 2][i] for i,f in enumerate(folds)]).sum())
delta = errors(wide) - errors(base)
print("Saved, added", -delta[delta < 0].sum(), delta[delta > 0].sum())
print("Improved, worsened", (delta < 0).sum(), (delta > 0).sum())
miss = []
for r, ls in zip(rows, wide):
    words = {word for j, _ in ls for word in r["text"][j].split()}
    miss.append(sum(word not in words for word in r["text"][0].split()))
print("Missing tokens, trials", sum(miss), sum(x > 0 for x in miss))

def distance(a, b):
    row = list(range(len(b)+1))
    for x in a:
        prev, row = row, [row[0]+1]
        for j,y in enumerate(b, 1):
            row.append(min(row[-1]+1, prev[j]+1, prev[j-1]+(x != y)))
    return row[-1]

def mbr(r, ls):
    tokens = [r["text"][j].split() for j, _ in ls]
    mass = [math.exp(s-ls[0][1]) for _,s in ls]
    risk = [sum(p*distance(a,b) for p,b in zip(mass,tokens)) for a in tokens]
    return [ls[int(np.argmin(risk))]]

risk = [mbr(r, ls) for r,ls in zip(rows, wide)]
print("MBR edits", errors(risk).sum())
step = errors(risk) - errors(wide)
print("MBR improved, worsened", (step < 0).sum(), (step > 0).sum())
words = np.array([r["words"] for r in rows])
totals = np.array([[v[days==day].sum() for v in (delta, words)] for day in np.unique(days)])
draws = np.random.default_rng(42713).integers(len(totals), size=(20000,len(totals)))
diff, count = totals[draws].sum(axis=1).T
print("MAP vs UF8, pp", np.percentile(100*diff/count, [2.5, 97.5]))
PY
```

</details>

[ledger]: ../results/paper1/wave4_accuracy_ablations.json
[wave]: ../results/paper1/wave4_accuracy_ablations.md
[baseline]: ../results/paper1/t15_all45_small_frontier_s42/summary.json
[model]: ../src/bit_experiments/fettuccine_whisper.py
[archive]: ../README.md
[teacher]: ../scripts/train_fettuccine_whisper.py
[causal]: ../src/bit_experiments/causal_fettuccine_whisper.py
[q4]: ../results/paper1/qwen35_4b_eval.md
[ood]: ../scripts/eval_ood_rerank_ilme_mbr.py
[mwer]: ../scripts/train_sirloin_mwer.py
[coral]: ../results/paper1/sirloin_v3_stat_single_gelu_coral_s2conv_14ep_small_s42/final_ema_ood_breakdown/summary.json
[endpoint]: ../results/paper1/sirloin_v3_stationary_s2conv_t15aug_14ep_small_soup3/final_ema_ood_breakdown/summary.json
[rust]: ../mobile/android_bci/crates/bci-core/src/turn_rescorer.rs
[cli]: ../mobile/android_bci/crates/bci-cli/src/args.rs
[union]: ../mobile/android_bci/crates/bci-core/src/turn_rescorer/union.rs
