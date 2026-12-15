# SIRLOIN Paper 1 — Oracle GPT-6 Pro Tie-Breaker (`convft-tiebreaker-gpt6pro-20261210`)
*Date: 2026-12-10 PT | Session: `convft-tiebreaker-gpt6pro-20261210` (`gpt-6-pro`)*

**Recommendation:** Single 28-epoch `S2-Conv` from `v3-Stat S1 BEST`, with clean audio CE-only rehearsal (`--audio-rehearsal-ctc-weight 0.0`), corrected CTC normalization (`--bucket-ctc-norm batch --length-bucket-mult 4`), and conservative conversational augmentation (`0.20 / 0.15 / 0.05`, `--silence-ctc-weight 0.20`), using selection-free **`FINAL_EMA.pt`** as primary headline (`320 ms`, `confla3_075_hyst015`, `beam 3`).

## 1. S2-Conv wins over sequential S3
Carbon's strongest assumption is that completing `pc:782` first will lock in its `unseen_0` improvements. There is no demonstrated mechanism guaranteeing their preservation through another 24 epochs.

Joint optimization gives the shared encoder and decoder the entire schedule to reconcile lexical generalization with conversational suppression. It also avoids another validation-selected initialization and learning-rate restart.

**Start S2-Conv now.** Retain S3 as a contingency if joint training demonstrably sacrifices lexical accuracy.

## 2. Exact recommended recipe
Clone `pc:782`'s training configuration (optimizer schedule, seed, EMA, architecture, clean audio cache, zero-KD) and apply these overrides:

```bash
--max-epochs 28 \
--day-anchor-l2 0 \
--dual-mask-bidir-prob 0.01 \
--dual-view-crop-weight 0.20 \
--audio-rehearsal-prob 0.28 \
--audio-rehearsal-weight 0.70 \
--audio-rehearsal-ctc-weight 0.0 \
--ctc-weight 0.25 \
--silence-ctc-weight 0.20 \
--bucket-ctc-norm batch \
--length-bucket-mult 4 \
--midpause-aug-prob 0.20 \
--midpause-quanta-range 4,20 \
--twoturn-aug-prob 0.15 \
--twoturn-gap-quanta 1,4 \
--long-silence-neg-prob 0.05 \
--long-silence-quanta-range 6,48 \
--save-eval-snapshots \
--val-only
```

- **Remove audio CTC entirely (`--audio-rehearsal-ctc-weight 0.0`):** Dedicating direct CTC supervision to neural activity is the cleaner design for an endpointing-critical head. Audio CE still influences shared representations.
- **Additional code confound caught:** `ConversationalMixture.example()` forces `crop_ctc=True` even for ordinary examples (`train_causal_fettuccine.py:334`), whereas standard dual-view training defaults to `False` (`:251`). Treat `pc:782` as a recipe-level comparator.

## 3. Preventing missed turns
Keep `0.20 / 0.15 / 0.05`, silence weight `0.20`, and `quiet_tail_quanta=8`. Restoring batch CTC normalization already removes potential silence underweighting; increasing negative frequency and blank pressure simultaneously risks suppressing legitimate speech. Quiet-tail (`conversational_streaming.py:252–264`) requires existing unchanged displayed words (resolves stuck endpoints, not failure-to-wake).

## 4. Minimal verification order
| Priority | Action |
|---|---|
| 0 | Fix stationary-mode guards (`eval_conversational_streaming.py:147`, `bench_coreml_v2d.py:49`). Replay all v2b turns with quiet tail off/on. Run v2g Conv-FT and `pc:772` conversational suites with tail 8. |
| 1 | Compare `pc:782` and S2-Conv `FINAL_EMA.pt` under identical deployed decoding (`320 ms`, `confla3_075_hyst015`, `beam 3`). |
| 2 | Evaluate uncued speech, silence, midpause, chains, gap sweeps, and listening/splice controls with WAIT enabled (`< 0.10` fwpm, `<= 2%` missed turns). |
| 3 | Benchmark the winning W8 export on claimed hardware (ANE placement, peak RAM, sustained chunk latency, streaming accuracy). |

Primary headline: fixed-epoch `FINAL_EMA.pt`, `320 ms`, `confla3_075_hyst015`, `beam 3`, zero external LM, no reviser. Distinguish **zero architectural lookahead** from measured display and endpoint latency.
