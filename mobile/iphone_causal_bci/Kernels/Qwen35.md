# Qwen3.5 on-device turn scores

The same Swift and Metal code runs the 0.8B and 2B **Base** checkpoints. It scores completed speech hypotheses, with no generation or network request. The caller supplies normalized strings and owns acoustic combination, ILME, minimum Bayes risk (MBR), UI and cancellation.

## Integration

The Metal XcodeGen target already takes `Kernels/*.swift` and `Kernels/*.metal`. The new files are [Qwen35Tokenizer.swift](Qwen35Tokenizer.swift), [Qwen35MetalEngine.swift](Qwen35MetalEngine.swift) and [Qwen35.metal](Qwen35.metal). The engine uses the existing app's `MetalBackgroundError` and its classifier in [MetalContext.swift](MetalContext.swift). The ordinary Core ML target does not load the scorer. Stage just the selected model's **three** files in one directory accessible to the app. Do not add both models to the same directory.

```swift
// Keep the engine alive across turns. Load and score off the main thread.
let engine = try Qwen35MetalEngine(directory: url)
let scores = try engine.score(candidates: ["i can", "i can't"], format: .spokenPrompt)
```

Scores are sums of natural log probabilities in input order. Duplicates stay in the output. Calls on an instance serialize access to its scratch buffers. A denied submission throws `MetalBackgroundError`. Discard this turn's incomplete scores and retry in the foreground. Other command errors propagate. The engine bounds a call to 64 candidates, 4,096 UTF-8 bytes per candidate, 256 predicted positions per sequence including prompt tokens after BOS, and 4,096 evaluated nodes.

The tokenizer uses NFC, the snapshot's Unicode splitting expression, byte IDs, added tokens and ranked pair merges. Normalized lowercase ASCII words with single spaces, hyphens and apostrophes use a byte scanner for the same split rules. The special start ID is 248044 (EOS because the base tokenizer has no BOS). Encode the prefix, body and suffix separately. The score excludes the prefix and includes the suffix. There is no additional EOS score.

| Format | Prefix | Body | Suffix |
|---|---|---|---|
| `rawLower` | empty | supplied normalized text | empty |
| `sentPeriod` | newline | sentence case | `.` |
| `spokenPrompt` | `The person said: "` | sentence case | `."` |

Sentence case capitalizes standalone “I” and the initial character. An empty raw string follows the validation script's −50 sentinel. An empty list returns an empty list.

## Computation

The engine stores each unique input prefix once. A sentence's final token only needs a probability, unless it is also an input to a longer sequence. The last RMS normalization gathers just those nodes that predict scored tokens. Each layer works on the whole trie before the next layer reuses its scratch buffers.

Full attention reads only self and ancestor keys and values. It uses eight queries, two KV heads, per-head zero-centered RMS norms, 64 rotary dimensions out of 256, positions along the branch and the per-query sigmoid gate.

For each DeltaNet head, store the four-tap causal convolution inputs and normalized key, value, decay and update weight at each node. With parent state `S_p`, decay `d` and update weight `b`, the recurrent state and its query read are

```text
S = d (I - b k kᵀ) S_p + b k vᵀ
qᵀ S = c vᵀ + [d (q - c k)]ᵀ S_p,    c = b qᵀ k
```

The second identity lets one SIMD group walk the parent chain with a query and accumulator in registers. Each ancestor supplies the same stored factors to every child. No dense 128 × 128 state is copied on a fork. This is suitable for short turns. Work per node grows with depth. Each branch uses the same update order in independent and shared-prefix evaluation. The final DeltaNet RMS weight multiplies directly, then SiLU of the Z projection gates the result.

The exporter packs 8 outputs × 32 input channels in SIMD operand order. W4 and W6 have FP16 affine scales and offsets with data-free least-squares refinement. W8 has signed codes and an FP16 symmetric scale. The equal group length makes these 5, 7 and 8.5 bits per matrix element including metadata. FP16 is also available for a control. The engine qualifies the GPU's 32-lane matrix layout at load. SHA-256 covers the complete padded weight file and the tokenizer. The loader checks shapes, offsets and all expected tensors before giving the GPU pointers. It can split a single tied vocabulary across page-aligned buffers.

The matrix kernels dequantize directly into Metal 3 SIMD-group matrix operands and accumulate in FP32. RMS normalization, attention and the fused gate/up SwiGLU write activations in the lane order of the next matrix multiply. The attention output and MLP down projections partition the input channels across eight groups for 0.8B and four for 2B. The next RMS normalization reduces these partial sums into the residual stream. A fixed partition per model keeps the order of floating-point additions independent of the number of candidates.

The tied output projection retains a maximum and exponential sum per 16 vocabulary entries, plus selected logits for outgoing edges. A second reduction combines the tile statistics and writes target log probabilities. Scratch space for the reduction is 124,160 bytes per scored row, versus 993,280 bytes for a full FP32 vocabulary. The app submits one serial compute encoder and waits at the end of the turn.

The reusable buffer capacity is the larger of the node count and target edge count, rounded up to 64. At capacity 64 the engine requests 10.21 MiB of scratch for 0.8B and 10.59 MiB for 2B. At capacity 128 these grow to 20.43 and 21.18 MiB. These are sums of requested Metal buffer lengths. They exclude weights, tokenizer, pipeline objects, allocator overhead and verification-only buffers.

## T15 validation on the M5 Pro

The validation set contains 713 turns and 4,675 reference words. The top acoustic candidates made 262 edits (5.60% WER). All rows use parity cross-validation with silence-conditioned ILME. The errors in the last column compare natural log probabilities with the BF16 PyTorch reference. Timings cover a single turn after five warmups. These are Mac results. The generic iOS build checks compilation only.

| Base | Format | Beam | Rule | BF16 edits | W8 edits (WER) | W8 ms p50 / p95 / p99 | RMSE token / sentence |
|---|---|---:|---|---:|---:|---:|---:|
| 0.8B | `spokenPrompt` | 8 | MAP | 199 | 202 (4.32%) | 7.82 / 14.44 / 16.25 | 0.0517 / 0.1456 |
| 0.8B | `sentPeriod` | 16 | MBR | 206 | 208 (4.45%) | 11.76 / 22.03 / 28.49 | 0.1208 / 0.3232 |
| 2B | `sentPeriod` | 16 | MAP | 185 | 192 (4.11%) | 26.93 / 52.18 / 68.59 | 0.0648 / 0.1675 |
| 2B | `sentPeriod` | 8 | MBR | 195 | 194 (4.15%) | 17.96 / 32.77 / 37.59 | 0.0646 / 0.1670 |

The following controls score the same candidate lists. The initial implementation is commit `6568f21`. The split implementation is commit `8b7c5fc`. Its two models use eight and four partial sums, respectively. The flat control still batches hypotheses. The separate head writes shards of 16,384 logits per scored row.

| W8 wall time in ms, p50 / p95 / p99 | 0.8B Beam-8 | 2B Beam-16 |
|---|---:|---:|
| Initial flat, separate head | 23.15 / 34.93 / 37.62 | 76.54 / 124.69 / 130.96 |
| Initial trie, fused head | 11.57 / 17.04 / 23.66 | 38.57 / 56.95 / 74.29 |
| Split flat, fused head | 18.88 / 27.94 / 30.57 | 63.74 / 107.62 / 118.76 |
| Split trie, separate head | 7.96 / 14.52 / 16.30 | 26.73 / 51.35 / 67.60 |
| Split trie, fused head | 7.82 / 14.44 / 16.25 | 26.93 / 52.18 / 68.59 |

The split flat and trie runs have identical ordered probability hashes across 4,796 Beam-8 candidates and 9,543 Beam-16 candidates. Sharing prefixes reduced median time by 2.41× and 2.37×. The fused head avoids a logits buffer. Its median speed difference versus a sharded head was under 2% in either direction. W4 reduced storage without a consistent speed advantage on this Mac.

The precision comparison uses the split implementation throughout. The byte count includes weight padding. W4E8 uses W4 transformer projections and a W8 tied vocabulary table. The dash indicates a combination measured only with the initial implementation.

| Precision | 0.8B bytes | MAP edits | p50 ms | 2B bytes | MAP edits | p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| W4 | 473,923,584 | 222 | 7.84 | 1,181,990,912 | 195 | 27.11 |
| W4E8 | — | — | — | 1,404,485,632 | 185 | 27.05 |
| W6 | 661,749,760 | 211 | 8.18 | 1,652,015,104 | 186 | 28.37 |
| W8 | 802,619,392 | 202 | 7.82 | 2,004,533,248 | 192 | 26.93 |
| FP16 | 1,506,967,552 | 206 | 8.44 | 3,767,123,968 | 187 | 28.84 |

In the split build, using BF16 calibration on the opposite fold gave 199 and 187 W8 MAP edits. Repeating calibration on the W8 scores gave 202 and 192. The latter 2B result exceeded the 189-edit target. The 2B W4E8 model made 185 edits after fold-specific calibration (γ = 0.30, λ = 0.60, β = 0.0 or 0.5) and 194 under the BF16 settings. Its token RMSE was 0.409 nats. Do not transfer the W8 settings to W4E8 without checking them.

The [benchmark archive](qwen35_benchmarks.json) includes the W8 fold settings, raw and frozen edit counts, mixed precision controls, revision and weight hashes, GPU timing percentiles and layer errors. The probe uses one synthetic sentence. Its first hidden-state entry is the embedding and the following 24 are decoder layer outputs.

## Reproduction

Run from the repository root. Use the cached snapshots and a Python environment with PyTorch, Transformers 5.20.1, NumPy, SciPy, safetensors, huggingface_hub and editdistance. No calibration corpus is required. Keep exports, probes and per-candidate files outside version control. Set `DATA` to the directory containing the original paired `soup3_nbest_b16_val.json` and `soup3_bg_logp.json`. The reference and metrics tools check the exact cache hashes and require `--val-only`.

On the shared Mac, run every export, GPU job and validation sweep through its GPU queue. The following Bash helper keeps jobs in this checkout and accepts the queue's descriptive submission output.

```bash
PY=/Users/molin/Documents/BIT-Experiments/.venv/bin/python
V="$PWD/mobile/iphone_causal_bci/Verification"
CLI="$V/build/Qwen35RescoreTests"
OUT="$(mktemp -d)"
run_qwen() {
  local name="$1" job message result=0
  shift
  message=$(gq submit --on mac --project bit --name "$name" --gpu --cwd "$PWD" -- "$@") || return
  job=$(grep -Eo 'mac:[0-9]+' <<< "$message" | head -1)
  [[ -n "$job" ]] || return 1
  gq wait "$job" || result=$?
  gq log "$job"
  return "$result"
}
"$V/build_qwen35.sh" --val-only
"$V/build_metal_ios.sh" --replay-only
run_qwen q35-unit "$PY" -m pytest -q tests/test_qwen35_metal.py
```

W8 is the exporter default for its low log-probability error. For the smaller 2B pack use `--bits 4 --embedding-bits 8`. Choose the first line below for 0.8B and the second for 2B. To reproduce the secondary arms, use `sentPeriod` and Beam-16 for 0.8B or `sentPeriod` and Beam-8 for 2B.

```bash
MODEL=Qwen/Qwen3.5-0.8B-Base BITS=8 FMT=spokenPrompt BEAM=8
# MODEL=Qwen/Qwen3.5-2B-Base BITS=8 FMT=sentPeriod BEAM=16
```
Use a fresh export path each time. Optional `--embedding-bits` and `--attention-bits` override `--bits` for the tied vocabulary and attention matrices.

```bash
PACK="$OUT/${MODEL##*/}-w$BITS"
REF="$OUT/${MODEL##*/}-reference"
TAG="$PACK-$FMT-b$BEAM"
run_qwen q35-export "$PY" scripts/export_qwen35_metal.py --val-only \
  --model "$MODEL" --bits "$BITS" --out "$PACK"
run_qwen q35-ref "$PY" "$V/qwen35_reference.py" --val-only --data "$DATA" \
  --model "$MODEL" --formats "$FMT" --out "$REF"
run_qwen q35-check "$CLI" --val-only --pack "$PACK" --corpus "$REF/candidates.json" \
  --format "$FMT" --check --out "$TAG-probe.json"
run_qwen q35-layers "$PY" "$V/qwen35_parity.py" --val-only --pack "$PACK" \
  --probe "$TAG-probe.json" --out "$TAG-layers.json"
run_qwen q35-metal "$CLI" --val-only --pack "$PACK" --corpus "$REF/candidates.json" \
  --format "$FMT" --beam "$BEAM" --out "$TAG.json"
run_qwen q35-report "$PY" "$V/qwen35_metrics.py" --val-only --data "$DATA" \
  --reference "$REF/$FMT.json" --beam "$BEAM" --run "$TAG.json" --out "$TAG-metrics.json"
```

Omit `--run` for the BF16 reference. The Swift harness accepts `--flat` to disable prefix sharing and `--unfused` to reduce separate 16,384-token vocabulary shards. Pass the resulting file as `--compare` to the metrics tool. A short `--limit N` run samples evenly spaced trials and reports timings and probability error only.

Each timing includes formatting, tokenization, trie construction, CPU encoding, Metal execution, completion and score gathering. Model loading, five warmup turns, JSON I/O and CPU ILME/MBR are excluded. Compare `probabilitySHA256` across runs to check the complete ordered sequence of token and sentence probabilities independently of the timings.

The metrics tool combines duplicate normalized texts by acoustic log-sum-exp and takes background scores from the strongest acoustic path. It searches the original 343 MAP and 1,029 MBR settings in order, training on A and scoring B, then reversing roles. Only the first minimum wins a tie. The same parity grid applies to each precision. The additional `frozen_bf16` result selects the settings on the BF16 training fold and uses those settings on the Metal evaluation fold. Choosing a precision after reviewing validation WER is exploratory model selection.
