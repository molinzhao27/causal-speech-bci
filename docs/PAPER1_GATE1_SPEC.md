# Paper 1 Gate 1 Specification v2 (`CausalFettuccineWhisper` — Carbon + Fable 5.2 Audited)

*Locked 2026-12-01 — Ideated by Gemini 4 Carbon (High), adversarially audited by Claude Fable 5.2, built by Gemini 4 Neon (High).*

---

## 1. Strictly Historical Alignment + Causal Word-End Emission Margin

- **Zero-leakage source:** All 10 existing `checkpoints/stage1_ctc/*` runs and `data/processed/phoneme_frames/f4c4b15b8510.npz` used all 45 T15 days (`0..44`) and `ssl_human/BEST_core` (future-session SSL leakage). They MUST NOT supervise Gate 1 training on `days 0..33`.
- **`scripts/build_historical_t15_alignments.py`:**
  - Derives `days 0..33` (`split["past"]`, T15) or `days 0..15` (`--pretrain-max-day 15`, T12) word intervals strictly from a scratch historical `ctc_recal.CTCRecal` model (`scripts/train_ctc_recal.py --init none --pretrain-max-day 33`, `scope == "past_only_from_scratch"`).
  - Accepts `--ctc-checkpoint <BEST.pt>` (to reuse Paper 2's strictly historical scratch T15 `gru_phoneme_ctc`/`bit_phoneme_ctc` checkpoint, verifying its metadata proves `init == "none"` and `pretrain_max_day <= 33`) OR `--train-if-missing` to fit a scratch `gru_phoneme_ctc` strictly on `train.indices(split["past"])`.
  - Runs `phoneme_frames.align` + `mechinterp.word_frames` on `train.indices(split["past"])` and `val.indices(split["past"])` ONLY (never future days or `test`).
  - Validates and logs alignment statistics on **day 25** (`day 25 ∈ 0..33`, cross-checked against `NEURAL_TO_MIC_OFFSET_NONFINAL_MS = 510 ms` / optional `--day25-mic-json`).
  - Writes `<out>.npz` + `<out>.json` containing `scope="past_only_from_scratch"`, `manifest=split`, `pretrain_max_day`, `init="none"`, and `npz_sha256`.
  - `train_causal_fettuccine.py` hard-verifies `scope == "past_only_from_scratch"`, `manifest == split`, and `npz_sha256` (rejecting `f4c4b15b8510*` or any non-historical cache).
- **Causal word-end emission margin (`--word-end-margin-ms`, default `400.0`, sweepable `300..500`):**
  - Because intracortical CTC non-final word-ends lead microphone acoustic completion by `~500 ms` (`0 ms` margin trains premature guessing), word `w_j` `(w_start_ms, w_end_ms)` counts as completed on a prefix of duration `t_crop_ms = 320 * m` **iff `w_end_ms + word_end_margin_ms <= t_crop_ms`**.
- **Aux Causal Character-CTC Head (100% phoneme-free on `CausalFettuccineWhisper`):**
  - Locked Vocab (`CTC_VOCAB_SIZE = 28`): `0="<blank>"`, `1=" "`, `2..27="a".."z"`.
  - Head: `nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 28))` applied directly to the causal Whisper encoder outputs (`50 Hz` frames).
  - Contraction-safe word-preserving mapping (`encode_ctc_words(sentence) -> tuple[list[int], list[int]]`): strip non-`[a-z]` **within** each `textmetrics.normalize(s).split()` word (`"don't" -> "dont"`), inserting `CTC_SPACE_ID=1` (`owner=-1`) between words and `[w_idx] * len(letters)` for word `w_idx` (preserving exact word-count parity with normalized transcripts).
  - Silent crops (`len(y_ctc) == 0`): supervise `-log_probs[b, :L_b, 0].mean()` directly without calling cuDNN `F.ctc_loss` on empty targets.

---

## 2. `--stop-token {eos,nocaptions}` Through Frozen `WhisperDecoder`

- **Why `eos` (`50256`) is default:** Under prefix-invariant encoding, frames cannot retroactively mark "crop edge"; stopping must fire on the absence of a next spoken word, which is Whisper's pretrained `<EOS>` (`50256`) behavior. Mid-sequence `50361` (`<|nocaptions|>`) is inside `suppress_tokens` and competes with `<EOS>` on trailing silence in a 50/50 mixture.
- **`stop_mode: str = "eos"` (default) vs. `"nocaptions"` (≤30-min pilot ablation):**
  - **`stop_mode == "eos"` (DEFAULT):** Both full trials and non-terminal prefix crops (including pre-speech silent crops `k == 0 -> [50256]`) end with `eos_token_id` (`50256`). In `greedy(allow_empty_start=True)` and `streaming_greedy`, strip `eos_token_id` from `begin_suppress_tokens` (at `step == 0, c_len == 0`) and `suppress_tokens`. The stream controller (`eval_causal_streaming.py`), NOT `ended`, decides wait vs. utterance-done via `final` (`closed = bool(final)` so trailing BPE stems stay unlocked on non-final chunks).
  - **`stop_mode == "nocaptions"` (Pilot Ablation):** Non-terminal crops (`k < len(spans)` or `t_crop_ms < last_end_ms + margin_ms`) end with `wait_token_id = 50361`; full trials end with `eos_token_id = 50256`. When `allow_wait=True` (`not final`), explicitly strip BOTH `50361` and `50256` from `suppress_tokens` AND `begin_suppress_tokens`, keep `50361` unmasked at **all** `step >= 0` (for any `c_len`), and stop on either `50361` (`waited=True, ended=False`) or `50256` (`ended=True, waited=False`). On `final=True` (`allow_wait=False`), mask `50361` so final flush ends with `50256`.

---

## 3. Eliminating All 6 Acausal Leaks (`src/bit_experiments/causal_fettuccine_whisper.py`)

1. **`CausalTable11Augment(FettuccineTable11Augment)`:**
   - 7-tap causal half-Gaussian `grid = torch.arange(-6, 1).float()` (`[-120..0 ms]`, zero future taps) with left-only zero-pad `F.pad(..., (6, 0))` in `_smooth`.
   - **Causal jitter only:** Restrict jitter shifts to **nonnegative causal delays `shifts in [0, jitter_steps]`** (negative shifts read future bins and fail `train()` perturbation invariance!). `forward(self, x, *, apply_jitter=True, jitter_mask=None, return_shifts=False)`: rows where `apply_jitter=False` or `jitter_mask[b] == False` (prefix crops) get exact `0` shift.
2. **`ChannelGroupNorm(nn.GroupNorm)`:**
   - Subclasses `nn.GroupNorm` (preserving exact `state_dict` keys), normalizes `(B, C, T)` per-frame across `C` only via `(B * T, C)` in `fp32` (`0` cross-time stats, eliminates the $6.8\times$ zero-pad variance explosion).
3. **`CausalConv1d(nn.Conv1d)` & `CausalNeuralAdapter` (`quantum = 16` bins = `320 ms`):**
   - `CausalConv1d` subclasses `nn.Conv1d(..., padding=0)` (or symmetric padding if `causal=False`) with left-only `F.pad(x, ((k - 1) * d, 0))` in `forward` (preserving `FettuccineWhisper` `adapter.*` key names).
   - Bit-exact (`torch.equal` / `< 1e-5`) prefix invariance holds **ONLY** when `L % 16 == 0` (intra-block lookahead is up to `300 ms` = `15` bins with **`0 ms` across `320 ms` block edges**).
   - `encode(trials, *, apply_jitter=True, jitter_mask=None, strict_quantum=False)`: when `strict_quantum=True` (all non-final streaming chunks), raise `ValueError` if any `len(x) % 16 != 0`. Right-padding to `ceil(L / 16) * 16` is used **only** on `final=True` / full-trial boundaries. Zero adapter outputs at `t >= L_b`.
4. **Dynamic-Length Block-Causal `WhisperEncoder` (`transformers 4.48.2` & `5.20.1` compatible):**
   - NEVER zero-pad to `1500`! Encode `T_enc = max(L_b)`, slice `encoder.embed_positions.weight[:T_enc]`.
   - Build 4D additive mask `(B, 1, T_enc, T_enc)` (`0.0` allowed, `torch.finfo(dtype).min` masked): for valid `q, k < L_b`, allow all `k < L_b` if `lookahead_bins is None`, else `k < ((q // chunk_bins) + 1) * chunk_bins + lookahead_bins`; for padded query rows `q >= L_b`, set diagonal `q == k` to `0.0` (prevents `softmax([-inf,...]) = NaN` in backward!).
   - Call `WhisperEncoderLayer` with **keyword args only** (`4.48.2` takes `layer_head_mask` and returns a tuple; `5.20.1` rejects 3rd positional arg and returns a bare `Tensor`):
     ```python
     out = layer(x, attention_mask=attn_mask, layer_head_mask=None) if self._enc_layer_has_head_mask else layer(x, attention_mask=attn_mask)
     x = out[0] if isinstance(out, tuple) else out
     ```
   - Zero `x` at `t >= L_b` after `encoder.layer_norm`.
5. **Decoder Cross-Attention Mask Injection:**
   - `WhisperDecoder.forward` in HF `4.48.2` rejects `encoder_attention_mask` (`TypeError`) and eager `WhisperAttention` requires exact shape `(bsz, 1, tgt_len, src_len)`.
   - Inject `(B, 1, 1, T_enc)` additive mask directly on each `decoder.layers[l].encoder_attn` via `register_forward_pre_hook(..., with_kwargs=True)` expanding `.expand(bsz, 1, tgt_len, T_enc)` during teacher-forced `forward()`, `streaming_greedy()`, and `score_tails_from_encoder()`.
6. **`>30 s` (`>1500`-bin) Trials via Extended Frozen Sinusoids (`max_source_positions=2560`, `51.2 s`):**
   - Do **NOT** use a 30 s sliding window (shifts absolute positions and breaks KV caching + prefix invariance on the `4.9%` of T15 val trials `>30 s`, max `43.4 s`).
   - Because `WhisperEncoder.embed_positions` is a frozen analytic sinusoid table, extend `encoder.embed_positions` in `__init__` to `max_source_positions=2560` (`requires_grad_(False)`): copy original `0..orig_len-1` (`0..1499`) **bit-for-bit**, fill `orig_len..max_source_positions-1` with exact `whisper_sinusoids(max_source_positions, d_model)[orig_len:]`, and extend dynamically if an input ever exceeds `max_source_positions`. `window_offsets == 0` everywhere.

---

## 4. Locked Public API (`src/bit_experiments/causal_fettuccine_whisper.py`)

- **Constants:** `QUANTUM_BINS = 16`, `CTC_BLANK_ID = 0`, `CTC_SPACE_ID = 1`, `CTC_VOCAB_SIZE = 28`, `WHISPER_WAIT_ID = 50361`, `VALID_LOOKAHEAD_BINS = (0, 16, 32, 64, None)`
- **Functions:**
  - `whisper_sinusoids(length: int, channels: int, max_timescale: float = 10000.0) -> torch.Tensor`
  - `encode_ctc_words(sentence: str) -> tuple[list[int], list[int]]`
  - `encode_ctc_text(sentence: str) -> list[int]`
  - `learned_state(model) -> dict[str, torch.Tensor]` (`adapter.*`, `ctc_head.*`, `*.a.weight`, `*.b.weight`)
  - `restore(model, state, *, allow_missing_ctc: bool = False) -> None`
  - `load_causal_model(directory: Path) -> tuple[CausalFettuccineWhisper, WhisperTokenizerFast]`
- **Dataclasses:**
  - `CausalDecode(tokens: list[int], mean_logprob: float, complete: bool, waited: bool = False, no_speech_prob: float = 0.0)`
  - `StreamingDecodeBatch(tokens, logprobs, stop_tokens, stop_logprobs, ended, waited, no_speech_probs, attn_peaks_bins=None, attn_valid_mass=None)`
- **`CausalFettuccineWhisper`:**
  - `__init__(backbone, widths=WIDTHS, *, adapt_augment="auto", in_channels=512, chunk_bins=16, lookahead_bins=0, stop_mode="eos", wait_token_id=50361, max_source_positions=2560, causal_unet=True)` *(keeps `WhisperDecoder` 100% frozen!)*
  - `encode(trials, *, apply_jitter=True, jitter_mask=None, strict_quantum=False) -> BaseModelOutput` *(attaches `valid_lengths`, `encoder_attention_mask`, `window_offsets` via `out.__dict__`)*
  - `ctc_log_probs(encoder_outputs) -> tuple[Tensor, LongTensor]`
  - `ctc_loss_from_encoder(encoder_outputs, ctc_targets, *, silence_ctc_weight=0.2) -> Tensor`
  - `forward(trials, decoder_input_ids, *, apply_jitter=True, jitter_mask=None) -> Tensor`
  - `loss_with_parts(trials, targets, prompt, *, ctc_targets=None, lambda_ctc=0.3, silence_ctc_weight=0.2, apply_jitter=True, jitter_mask=None) -> tuple[Tensor, dict[str, float]]`
  - `loss(trials, targets, prompt, **kwargs) -> Tensor`
  - `greedy(trials, prompt, max_tokens, *, allow_empty_start=False, allow_wait=False) -> list[CausalDecode]`
  - `streaming_greedy(encoder_outputs, prompt, committed_batch, max_tokens, *, allow_empty_start=True, allow_wait=False, return_attn_peaks=False) -> StreamingDecodeBatch` *(AlignAtt filters heads to `< n_layers, < n_heads` with fallback to last layer all heads for tiny test configs)*
  - `score_tails_from_encoder(encoder_outputs, row_indices, prompt, committed_batch, tail_batch, stop_tokens) -> list[float]` *(parallel 1-pass teacher-forced mean log-prob over `tail + [stop_token]` given `prompt + committed`)*

---

## 5. Training & Streaming Evaluation Contract (`scripts/train_causal_fettuccine.py`, `scripts/eval_causal_streaming.py`)

- **50/50 Prefix-Crop Mixture (`train_causal_fettuccine.py`):**
  - Tokenize original cased `full_tokens = tokenizer(ref, add_special_tokens=False).input_ids` and `spans = token_word_boundaries(tokenizer, full_tokens)` (never re-tokenize lowercased `normalize(ref)`).
  - `50%` full trial (`y = full_tokens + [eos]`, `y_ctc = encode_ctc_text(ref)`, `jitter_mask = True`).
  - `50%` `16 * m` prefix crop (`jitter_mask = False`, with `30%` of crops = `15%` overall sampled in pre-speech silence `320 * m <= onset_ms` when `onset_ms >= 320`):
    - Let `k = count(w_end + word_end_margin_ms <= 320 * m)` (default `word_end_margin_ms = 400.0`).
    - Active crop stop token: `crop_stop = eos_id if stop_mode == "eos" else wait_token_id`.
    - If `k == 0`: `y = [crop_stop]`, `y_ctc = []`.
    - Elif `k < len(spans)` or `t_crop_ms < last_end_ms + word_end_margin_ms`: `y = full_tokens[:spans[k - 1][1]] + [crop_stop]`, `y_ctc = encode_ctc_text(" ".join(ref_words[:k]))`.
    - Else: `y = full_tokens + [eos_id]`, `y_ctc = encode_ctc_text(ref)`.
  - Preemption-safe `LAST.pt` / `BEST.pt`, live val WER + pre-speech silence over-generation logging, optional `--rclone-dest gdrive:BIT/paper1/checkpoints/<name>` sync, strictly `--val-only`.
- **Streaming Eval (`eval_causal_streaming.py`):**
  - Enforces `chunk_ms % 320 == 0` for `causal` models (`1280 / 640 / 320 ms`, `strict_quantum=True` on non-final chunks).
  - Evaluates `unconstrained`, `append_only`, `la2`, `la3`, `conf_085`, `alignatt_600`, `alignatt_200`, AND **`ar_tail_w{2,4}_hyst`** (`delta=0.15` nats/token + `delta=0.0` control):
    - `TailHystPolicyState` duck-types `StreamingPolicyState`. Pure appends or `final=True` accept immediately (`0` erasure, `0` lag). When `erased_now > 0` on non-final chunk, batch-scores `prev_tail + [active_stop_id]` vs. `cand_tail + [active_stop_id]` via `score_tails_from_encoder` and accepts iff `score_cand - score_prev >= delta`. Locks `spans[:-1 - W]` into `committed_ids`.
  - **Fair non-oracle unmodified baseline:** Supports `--model-kind {causal,fettuccine}` + `--onset-no-speech-thresh <float>` (and `--calibrate-onset-on-train`) latching open on first chunk with `no_speech_prob <= thresh`.
  - Exports `edit_help_rate_incl_neutral = helped / (helped + hurt + neutral)` and evaluates pre-registered kill-gates in `summary.json["kill_gates"]`.

---

## 6. Pre-Registered Kill-Gates (Gate 1 & Gate 2)

1. **Gate 1 CPU + CUDA Smoke Verification (before any training):**
   - `+1000.0` future-perturbation invariance (`< 1e-6` same-shape, `< 1e-12` in `fp64`) and batch-padding / cross-row isolation in **BOTH `eval()` and seeded `train()` mode** with padded variable-length batches.
   - `WhisperDecoder` 100% frozen; `transformers 4.48.2` + `5.20.1` compatible; CUDA `bf16` SDPA + `ctc_loss` smoke verified at `micro_batch_size=8` on `pc`.
   - Alignment provenance proves `scope == "past_only_from_scratch"`, `init == "none"`, `pretrain_max_day <= 33`, `exact_word_interval_frac >= 0.95`, and Wairagkar `t15_day025` (post-implant day 25 = **BIT `day 0`, 2023-08-11**, `n=279` overlapping historical trials; distinct from BIT `day 25`, 2023-12-17) microphone offsets measured before choosing `--word-end-margin-ms` (`160.0 ms`, based on `-50 ms` non-final / `-40 ms` overall GRU offset vs mic) and `--final-flush-pad-ms` (`480.0 ms` = `160 + 320 ms`, resolving end-of-trial stop conflict).
2. **Gate 1 Pilot (`equal-epoch relative ablation`, executed at `80` epochs / `33,600` updates each on `pc`, `eos` arm vs. `nocaptions` arm):**
   - Stop control check: held-out prefix `overgen_chunk_rate <= 0.10`, pre-onset `pre_onset_hallucination_rate <= 0.05`.
   - Arm selection (Fable B1 amendment): pick whichever stop mode achieves higher aligned-complete word recall & lower val WER at equal epochs (`nocaptions` won: `-2.12 pp` @ `320 ms`, exact $p=0.0082$, `20/30` sessions, `0.07%` pre-onset, `1.9%` over-gen, `85.8%` vs `84.4%` recall).
3. **Gate 1 Full (`t=0`, no oracle VAD, single pre-registered primary policy `la3` across chunks on the SAME historical aligner):**
   - Pre-registered primary policy (locked before viewing Full results): **`la3`** (matched directly against the re-scored `Oracle-VAD LA-3` and train-calibrated non-oracle `fettuccine-base-s42` comparators on `t15_past33_gru_align.npz`, across `1280 / 640 / 320 ms`: `WER <= 7.7 / 9.5 / 19.0%`, non-final neural commit lag `p50 <= 2620 / 1360 / 1060 ms`, `NE_ref <= 0.94 / 1.76 / 3.08`; offline causal `WER <= 9.5%`; pre-onset hallucination `< 0.02`). Secondary diagnostic policies (`append_only`, `la2`, `conf_085`, `alignatt_*`, `ar_tail_w{2,4}_*`, `unconstrained`) are also reported to map the full `(WER, sUPL, cUPL, NE, repetition-loop)` frontier.
4. **Gate 2 Headroom & Prior-Preservation Gates (before/during `WhisperEditDecoder`):**
   - **Headroom on Gate 1 model:** `append_only_wer - unconstrained_wer >= 2.0 pp` AND non-frontier retrospective `edit_help_rate_incl_neutral > 0.50` (neutral edits counted in denominator!).
   - **Stage-2a LibriSpeech M2T+SCOPE:** Within `0.5 pp` of a **same-budget LibriSpeech AR fine-tune** on `dev-clean`/`dev-other`, within `1.0 pp` of zero-shot Whisper on an OOD ASR set, and zeroed encoder states yield `<WAIT>`/empty (not text).
