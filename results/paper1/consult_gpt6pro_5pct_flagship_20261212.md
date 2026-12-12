# Oracle GPT-6 Pro — Independent Tiebreaker Consultation (`<= 5.0%` WER Flagship SIRLOIN, 2026-12-12)

*Session: `sirloin-5pct-flagship-gpt6pro-v2` · Model: `gpt-6-pro` (`browser`, `5m50s`) · Strictly `--val-only` (`BIT-test` LOCKED).*

# Independent tiebreaker verdict

**Keep Whisper Small as the flagship this week. Prioritize C -> D -> E.** If you have an independent GPU available, start a Turbo experiment in parallel. I would allocate essentially no compute to Medium until Turbo has been evaluated.

You need a **10.73% relative WER reduction**. That is ambitious but plausible given your error distribution and existing candidate quality.

## 1. Priority ranking

| Rank | Intervention | Estimated net edits recovered | Recommendation |
|---|---|---:|---|
| 1 | **C. On-policy perturbed MWER** | 12–24 | Primary investment |
| 2 | **D. Character-CTC joint decoding** | 4–12 | Run immediately |
| 3 | **E. Lexically diverse audio rehearsal** | 6–15 | Parallel training experiment |
| 4 | **B. Large-v3-Turbo** | -20 to +35 | High-upside parallel experiment |
| 5 | **F. Causal gap and day robustness** | 4–12 | Targeted intervention |
| 6 | **A. Whisper Medium** | -15 to +25 | Defer |

### Why I favor this combination
- **164 of 262 errors** come from the 668 unseen and rare words. Improving those errors by just 17.1% relative would recover 28 edits.
- Increasing beam width from 3 to 8 recovers only three edits. Your current scoring function appears to be a much larger bottleneck than search width.
- The matched beam-8 oracle gap is **136 edits** (`259 - 123`). The 139 figure compares beam-3 top-1 against beam-8 oracle. The actual 320 ms beam-3 oracle remains the most important missing measurement.
- Even perfectly matching the same-weights bidirectional model would leave you at 241 edits, eight above target.

## 2. C — On-policy perturbed MWER

Start from your conversationally validated v3-Stat checkpoint:
- Duration: 2 neural epochs, evaluate after each; effective neural batch 16; AdamW; Cross-attention LoRA LR `1e-5`; Encoder LoRA LR `0` initially; Adapter / day maps / CTC heads frozen; grad clip `1.0`.
- Candidate generation: Online beam 3, `lp=0.2`; perturbed 50% of trials using existing neural augmentation; MWER temperature `1.0`; cap MWER gradient contribution at 25% of existing objective gradient norm; **SimPO weight `0.0` initially**.
- Retain existing 25% audio rehearsal (`audio_ctc=0.0`), `silence_ctc=0.20`, `KD=0.0`, and all conversational CE / WAIT / EOS / negative objectives.
- Measure training-beam diversity immediately: if fewer than 10% of 512 perturbed examples contain candidates with different edit counts, increase perturbation or use training-only beam 8 before committing to a long run.

## 3. D — CTC rescoring is your fastest experiment

- Main CTC head has **28 character classes**; Inter-CTC has 41 phoneme classes. Start with the character head.
- Note existing hybrid beam implementation (`causal_fettuccine_whisper.py:2274-2307`) expands the shortlist fourfold and disables ordinary early stopping, confounding ranking with search/latency.
- **First experiment:** Rerank the unchanged beam-3 candidates using:
  `S_joint = S_Whisper + 0.20 * log P_CTC(y|x) / max(1, |y|_char)`
  (prefix probability for unfinished hypotheses, completed CTC probability at endpoints; lexicon penalty = 0; preserve wake/WAIT/EOS/hysteresis decisions).
- Falsification: if CTC cannot produce a positive paired edit improvement at fixed candidate support, abandon inference-time fusion.

## 4. E — Scale lexical diversity while preserving conversational training

- Audio cache: **75,000 utterances** selected using **training-only vocabulary frequencies** (never BIT-val!), rewarding unfamiliar words, uncommon BPE continuations, and diverse phoneme sequences.
- Mixture: 60% clean audio / 40% T15-matched augmentation, 25% rehearsal prob, audio batch 16, `audio_ctc=0`, `silence_ctc=0.20`, Conv-FT fully active, 12 epochs, LR `2e-5 / 1e-5 / 2e-6`, sample without replacement. Run a matched continuation with the original 15k cache as control.

## 5. Medium versus Large-v3-Turbo

- **Choose Turbo.** Published FETTUCCINE offline validation WER: Whisper Small `5.29%` T15 / `15.00%` T12 vs **Whisper Large-v3-Turbo `4.74%` T15 / `12.07%` T12** (~26 edits on T15!).
- Hardware comparison:
  - Medium: 24 enc / 24 dec, d=1024, ideal W4 `384.5 MB`, dense MACs `5.64 + 0.405*N` B/chunk.
  - Turbo: 32 enc / 4 dec, d=1280, ideal W4 `404.5 MB`, `0.26x` decoder work/token, `0.21x` decoder KV size/token, dense MACs `10.28 + 0.158*N` B/chunk (crossover at ~19 decoder positions/chunk).
- For Turbo: start with W4 FFNs, W6 attention projections, W8 embeddings/output projection, FP16 norms; rebuild audio cache for 128 mel bins. Main uncertainty: whether Turbo's 32-layer encoder retains its advantage under a strictly causal mask.

## 6. F — Causal gap and Day 41 selectively

- 14 of the 21 net bidirectional improvements occur on unseen words (causal and lexical problems heavily overlap).
- Day 41 contains only 17 errors total. Retain stationary adapter and day balancing; avoid day-specific validation-derived fixes and broad bidirectional hidden-state KD.

## 7. Falsification & Deployment Criteria

- Primary cued WER `<= 233 edits` (`<= 4.984%`); common-word errors `<= 35`; I+D `<= 14`; pure silence `< 0.10` FWPM; passive listening `0/140` leaks; uncued recall `<= 0.5 pp` deterioration; quantization degradation `<= 3` edits (still `<= 233`); sustained iPhone latency p99 `< 250 ms` (`0` chunks `>= 320 ms`); strict future-perturbation invariance.
- Central bet: **Small + diversified conversational rehearsal + on-policy MWER + existing-head CTC** (~15 + 8 + 5 = ~28 edits -> **`233/4,675 = 4.984%` WER**), with **Large-v3-Turbo** as an independent high-upside parallel track!
