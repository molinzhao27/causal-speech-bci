# Pre-Registration: Locked `BIT-test` Evaluation for Interspeech 2027 Paper 1 (`Causal-v2d + Conv-FT`)

**Status:** **STRICTLY LOCKED** — Do NOT execute any `BIT-test` evaluation until all `BIT-val` runs and Fable 5.2 reproducibility audits complete AND Molin explicitly unlocks `BIT-test`.

## 1. Frozen Single Decoding & Evaluation Configuration

One single hyperparameter configuration is locked identically across all champions and participants (zero test-set tuning):

- **Streaming chunk size (primary):** `320 ms` (`16` neural bins, `L = 0 ms`, `frame_ln` 20 ms causality, `2,560`-bin context). Secondary ablation: `640 ms`, `1280 ms`.
- **Emission policy (primary):** `confla3_075_hyst015` (secondary report: `unconstrained`, `la3`).
- **Decoding:** `beam_size = 3`, `beam_len_pen = 0.2`, `word_end_margin_ms = 160` (plus `beam_size = 1` greedy comparison).
- **Shared-Decoder Pass-2 (secondary end-of-turn score):** Same frozen checkpoint (`mode_embedding[1]`, `0 MB` extra weights) over the live turn window.
- **Always-on conversational controller:** `ctc_gated_decoder` with train-calibrated CTC wake threshold, `w_preroll = 48`, `--quiet-tail-quanta 8`.
- **Evaluated trials:** 100% of locked `BIT-test` trials (`n = 713` T15; `n = 440` T12).

## 2. Pre-Registered Checkpoint Manifest (Single Clean Pass Only)

### Primary Matched All-Session Champions (Apples-to-Apples vs. FETTUCCINE / BEST / LightBeam)
1. **T15 All-45 Flagship Small (`244M`, `Causal-v2d + Conv-FT`):** `pilot2_causal_l0_v2d_all45_small_convft_s42/BEST.pt` (SHA-256 recorded upon completion & Fable audit).
2. **T15 All-45 Lighter Base (`74M`, `Causal-v2d + Conv-FT`):** `pilot2_causal_l0_v2d_all45_base_convft_s42/BEST.pt`.
3. **T12 All-24 Base (`74M`, `Causal-v2d + Conv-FT`):** `pilot2_causal_l0_v2d_all24_t12_base_convft_s42/BEST.pt`.

### Offline Teacher Reference Anchors (Exact Causality-Gap Pairing on `BIT-test`)
4. **T15 All-45 Small Offline Teacher:** `t15_all45_small_frontier_s42/BEST.pt` (greedy & `beam=3`).
5. **T15 All-45 Base Offline Teacher:** `t15_all45_base_frontier_s42/BEST.pt`.
6. **T12 All-24 Base Offline Teacher:** `t12_all24_base_frontier_s42/BEST.pt`.

*(Chronological-holdout models — `T15 0..33` and `T12 0..15` — are evaluated strictly on unseen future validation days `days 34..44` / `days 16..23` for Pillar 3 chronic survival and do not need `BIT-test`.)*

## 3. Primary Metrics & Reporting Commitments

- Report **all** pre-registered runs verbatim regardless of outcome (corpus WER, corpus CER, 10,000-trial bootstrap 95% CI, median word emission lag, flicker/revision rate, delivered-turn WER, silence FWPM).
- Report **learned vs. total parameter counts**, per-day `shift_scale_ortho` input maps, `phoneme41` aux CTC + train-only GRU alignments, and exact single-seed vs. multi-seed status alongside every number.
