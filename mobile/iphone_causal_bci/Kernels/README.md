# SIRLOIN on Apple GPUs

The Metal 3 engine runs the live encoder, CTC tap, cached decoder and beam search on Apple GPUs. It accepts prepared 128-, 256- or 512-channel arrivals and uses no external language model. One full arrival contains 16 consecutive 20 ms bins. **Live model lookahead is 0 ms.** Waiting for those bins, computation, display policy and any revision after the turn each add separate delays. The causality checks start at prepared inputs. They cannot validate how the recording was normalized upstream.

[Measured results](#v2-measurements-on-m5-pro) · [Cache and search options](#pack-and-runtime-choices) · [Work counters](#kernel-behavior-and-accounting) · [Swift integration](#using-a-native-session-from-swift)

For a first live run, export W8 and use `--gpu-search --beam-draft --steps-per-submission 16`. The cache choice depends on which comparison matters.

| Goal | Export options | Runtime cache | Evidence on trained Small |
|:---|:---|:---|:---|
| Reproduce the previous Metal outputs | `--quant w8` | `--kv-cache fp16` | All 713 beam-three transcripts matched the parent. |
| Reduce live memory | `--quant w8` | `--kv-cache q8_0` | All three caches are compressed. Peak footprint fell to 195.0 MB. Four CTC blank winners differed from PyTorch. |
| Check the original calibration and bidirectional encoder | `--quant w8 --fp32-preprocess` | `--kv-cache q8_cross_blocks` | All 713 endpoint checks passed and all 713 final streaming IDs matched PyTorch. Only decoder cross KV is compressed. |

The gate is opt-in. Check its decisions in shadow mode before skipping arrivals. Dual-mode packs can reuse the same weights for native bidirectional revision. The hybrid pack remains available for applications that require the Core ML encoder.

For the main paired results in [benchmarks.json](benchmarks.json), start at `metal_v2`. The `pristine_e51f535` section contains the unchanged parent. Under `unpaced_713.runs`, `e51f535_w8` is the instrumented parent and `w8_four` is the W8/Q8 release. Their `work.full_chunk`, `work.expansion` and `work.full_chunk_launches` fields contain the exact totals and distributions. Use `matched_cadence_8` for timing with the same recordings, `release_gate` for the full skip checks, `release_gate_cadence_8` for matched paced and unpaced gate runs, `gate_word_timing` for alignment, `native` for revision, and `numerics` for parity. The `pilots` section records separate experiments, including settings that were slower.

## Reproduce a validation run

Use Xcode with its Metal compiler and the project Python environment with PyTorch and Transformers 4.48.2. Standalone export works without coremltools. Work from the repository root. Keep checkpoints, recordings, outputs and full probes outside version control. The [measurement archive](benchmarks.json) contains aggregates only.

```bash
kit=mobile/iphone_causal_bci
verify="$kit/Verification"
cli="$verify/build/Replay"
ck=checkpoints/sirloin_v3_stationary_rehearsal_s2_nokd_t15aug_small_s42
corpus=results/paper1/coreml_v2g_small_convft_w8/corpora/713val/iphone_benchmark_bundle.json
work="$(mktemp -d)"

mac_gpu() {
  local run_name="$1" estimated_time="$2"
  shift 2
  gq submit --on mac --gpu --project bit --cwd "$PWD" --name "$run_name" --est "$estimated_time" -- "$@"
}

"$verify/build.sh"
python scripts/export_sirloin_metal_pack.py --val-only --checkpoint-dir "$ck" \
  --out "$work/w8" --quant w8
python "$verify/metal_paced_subset.py" --val-only --corpus "$corpus" --out "$work/paced8"
mac_gpu sirloin-fp16 6m "$cli" --val-only --v2d "$work/w8" --corpus "$corpus" \
  --skip-plans --modes beam3 --kv-cache fp16 --gpu-search --out "$work/fp16.json"
mac_gpu sirloin-q8 6m "$cli" --val-only --v2d "$work/w8" --corpus "$corpus" \
  --skip-plans --modes beam3 --kv-cache q8_0 --gpu-search --out "$work/q8.json"
mac_gpu sirloin-q8-draft 6m "$cli" --val-only --v2d "$work/w8" --corpus "$corpus" \
  --skip-plans --modes beam3 --kv-cache q8_0 --gpu-search --beam-draft --steps-per-submission 16 --out "$work/draft-live.json"
mac_gpu sirloin-paced 2m35s "$cli" --val-only --v2d "$work/w8" \
  --corpus "$work/paced8/iphone_benchmark_bundle.json" --skip-plans --modes beam3 \
  --kv-cache q8_0 --gpu-search --beam-draft --steps-per-submission 16 --paced --out "$work/paced.json"
mac_gpu sirloin-same-eight 10s "$cli" --val-only --v2d "$work/w8" \
  --corpus "$work/paced8/iphone_benchmark_bundle.json" --skip-plans --modes beam3 \
  --kv-cache q8_0 --gpu-search --beam-draft --steps-per-submission 16 --out "$work/same-eight.json"
mac_gpu sirloin-revision 2m "$cli" --val-only --v2d "$work/w8" --corpus "$corpus" \
  --skip-plans --modes pass2 --kv-cache fp16 --gpu-search --out "$work/revision.json"
```

All Mac GPU jobs, including probes and simulator checks, go through the queue. Submissions are asynchronous. Wait for the corresponding job IDs with `gq wait` before reading outputs or rebuilding the executable. Run the full 713-recording cohort **unpaced**. The paced subset takes the midpoint of each duration octile before looking at predictions, orders the eight recordings by ID and schedules one arrival every 320 ms. A one-shot dispatch timer with zero leeway waits on the fixed arrival grid. It never warms the GPU between arrivals. The report records the largest wakeup delay separately from inference. The subset contains 453 arrivals and 445 full, nonfinal chunks over eight different days.

```bash
python "$verify/metal_work.py" --val-only --run fp16="$work/fp16.json" \
  --run q8="$work/q8.json" --run draft="$work/draft-live.json" > "$work/paired.json"
python "$verify/metal_work.py" --val-only --compare-pacing \
  --run sweep="$work/same-eight.json" --run paced="$work/paced.json" > "$work/clocks.json"
python "$verify/metal_work.py" --val-only --run native="$work/revision.json" \
  --revision-pack "$work/w8" > "$work/revision-checked.json"
python "$verify/metal_work.py" --val-only --manifest "$work/w8/bundle_manifest.json" \
  --visible 516 --prefix 4 --beam 3 --steps 1 --kv-cache q8_0
python "$verify/metal_work.py" --val-only --manifest "$work/w8/bundle_manifest.json" \
  --revision-bins 1031 --direct-revision-kv --prefix 4 --beam 1 --steps 3 --kv-cache q8_0
python "$verify/metal_paced_subset.py" --val-only --corpus "$corpus" \
  --out "$work/eligible" --unpaced-pass2-limit 1500
python "$verify/build_metered_parent.py" --val-only --match-pacing --out "$work/baseline"
mkdir "$work/v1"
git archive e51f535 src scripts mobile/iphone_causal_bci | tar -x -C "$work/v1"
python "$work/v1/scripts/export_sirloin_metal_pack.py" --val-only --checkpoint-dir "$ck" \
  --quant w8 --out "$work/v1-pack"
"$work/v1/$verify/build.sh"
for executable in "$work/v1/$cli" "$work/baseline/Replay"; do
  label=original
  if [ "$executable" = "$work/baseline/Replay" ]; then label=metered; fi
  mac_gpu "sirloin-$label" 6m "$executable" --val-only --v2d "$work/v1-pack" \
    --corpus "$corpus" --skip-plans --modes beam3 --out "$work/$label.json"
  mac_gpu "sirloin-$label-paced" 2m35s "$executable" --val-only --v2d "$work/v1-pack" \
    --corpus "$work/paced8/iphone_benchmark_bundle.json" --paced --skip-plans --modes beam3 \
    --out "$work/$label-paced.json"
done
```

The [baseline builder](../Verification/build_metered_parent.py) reads `e51f535` from Git into a temporary directory. It instruments the Swift arrival, command buffer and dispatch boundaries and compiles the original shaders. Run it with an original v1 pack. The optional build flag `--match-pacing` also gives the metered executable V2’s arrival timer. Omit it to retain the original continuous clock sleep. The unmodified parent build always uses that sleep. Pure W8 exports here have the same packed weight digest as that checkpoint's original export. The v2 sidecar and manifest add revision and cache metadata. Keep mode order, corpus, flush, token cap, policy, pacing and build settings fixed in each comparison. [compare_metal.py](../Verification/compare_metal.py) also checks file digests and paired forced decoder contexts.

## Pack and runtime choices

The outer manifest stays at schema 3. `metal.version = 2` adds `kv_cache` and `quant_overrides`. The loader also reads the original version 1. When a v1 pack is loaded, the default cache precision is FP16. Both versions use output-major row codes, 256-byte tensor offsets, SHA-256-checked file mappings and one tied vocabulary for embeddings and classification. The packer folds LoRA, stacks Q/K/V, stacks all decoder cross K/V projections and preserves physical channel order. Standalone packs retain the original tokenizer JSON. A SHA-bound table in `sink_states.npz` maps every lexical ID to its decoded bytes. It avoids constructing a large Swift dictionary when a session starts. The self-test checks every byte and search-control ID against the original file. Packs without the table use the original loader. It uses each stack's own depth and FFN dimensions.

- `--quant w8` uses signed codes with a symmetric FP16 scale per output row. `w4` and `w6` store an FP16 scale and minimum for each group of 32 inputs. W6 packs four codes in three bytes. Tail padding is excluded from extrema. `mixed_w4_w6` gives FFN fc1/fc2 matrices four bits and all other quantizable matrices six. `fp16` is also supported. CTC, normalization, biases and sink state retain their prescribed precision.
- `--quant-profile PATH` accepts a JSON object such as `{"enc.0.fc1":4,"dec.0.qkv":6,"cross_kv":8,"vocab":"w8"}`. Names refer to packed tensors after folding and stacking. Values are `4`, `6`, `8`, `16` or `w4`, `w6`, `w8`, `fp16`. Unknown names, protected tensors, duplicate keys and unsupported widths fail. Unspecified tensors use `--quant`. A training profile wraps the map in `tensors` and supplies `split="train"`, `checkpoint_sha256` and an optional `train_index_sha256`. Match the checkpoint and its training index. A bit map selects precisions. Use the calibration tool's materialized pack for fitted codes or clipping grids. For probes from those packs, pass `--fitted-pack PATH` to `metal_parity.py`. The optional calibration module reads the actual fitted coefficients. Its PyTorch execution checks the pack against the checkpoint, training and validation indices, sidecar digests, and the probe’s weight digest. The streaming reference uses that reader automatically for calibrated packs. Ordinary probes use the independent checkpoint simulator.
- `--fp32-preprocess` preserves FP32 smoothing coefficients and day affine maps on a standalone Metal pack. The default stores these in FP16 for compatibility. Both live and revision use the selected parameters. The smoothing coefficients occupy 28 bytes instead of 14, within the same aligned allocation. The trained day sidecar grows from 5,944,320 to 11,888,640 bytes. The learned projection matrices stay unchanged.
- `--kv-cache fp16` is the export default. An explicit runtime flag overrides the pack. `q8_0` compresses encoder self, decoder cross and decoder self KV. `q8_cross` compresses only decoder cross, `q8_source` compresses encoder self and decoder cross, and `q8_decoder` compresses decoder cross and decoder self. Each K and V for one head at one position gets a separate binary16 scale from the largest absolute value divided by 127. Codes use nearest-even rounding and clamp to ±127. Zero scales produce zeros. Attention reconstructs half values in its tile. No expanded sequence is written to memory.
- `q8_cross_blocks` keeps encoder and decoder self KV in FP16. It quantizes each half of a 64-wide cross head independently. One vector takes 68 bytes including two binary16 scales. A high-amplitude channel affects the rounding of just its own 32-channel group. This mode can be paired with `--fp32-preprocess` when checking the original checkpoint.
- `q11_0` is an additional option for 64-wide heads. It stores all three caches with a binary16 scale equal to the largest magnitude divided by 1,023 and a signed 11-bit code. Each group of eight values takes eight low bytes and three high bytes. A full head with its scale takes 90 bytes, versus 66 for Q8 and 128 for FP16. Decoder self KV uses the same code and scale semantics as the tiled source caches.
- `--gpu-search` records a reusable autoregressive step as a public Metal indirect command buffer on supported devices. At each selection, the GPU sets the next execution range to zero on completion. Empty ranges issue zero compute kernels. The driver still processes the ranges. When eligible, the encoder, prompt and all steps share one submission. For beam three, a parent can be dropped when even a suffix with zero log loss and the maximum length penalty cannot beat the best terminal. Equality preserves the earlier terminal. The GPU selects a program with one, two or three parents. The grid spans the current keys rounded up to a bucket of at most 256 additional frames. It is independent of the largest previous turn. `--steps-per-submission 2` through `8` cap each group. With GPU search, values through `16` are valid. If the first group cannot finish the search, the next submission continues from the same GPU state. The default value of 1 means a full search with `--gpu-search` and one prompt or step per submission on the direct path. The direct path handles the simulator, atypical dimensions, long prompts and wrapped source windows. Forced-tail verification can add a separate submission. All beam widths 1–8 retain the same scoring policy. The shape calculator accepts `--active-rows 1` to model one surviving parent on a single expansion.
- `--gpu-search --beam-draft` proposes up to four beam expansions using the preceding arrival’s token IDs and parent links. The new prompt and three siblings per depth share a dispatch grid. Each sibling sees just the prompt, its ancestors and itself. The GPU reranks under the current source, verifies each surviving token and parent, and reorders the matching KV slots. At the first miss it resumes ordinary search from the last verified level. The previous arrival supplies no scores, KV or stop decision. If exactly one candidate was committed, its previous local top three can supply the next siblings. Deeper proposals require an unchanged prompt. This option applies to nonfinal, unwrapped native beam-three searches with 64-wide heads and aligned blocks of width at least 512. The four levels allow prompt lengths up to 13, 10, 5 and 4 tokens respectively. All proposed rows must fit a single 16-row tile and the remaining token budget. Other searches take the ordinary path.
- `--ctc-gated` evaluates the causal CTC tap at each live arrival. The gate requires `--ctc-min-frames` hits (1–32, default 2). Bins with nonblank probability ≥ `--ctc-threshold` (default 0.35) within the most recent 32 bins count as hits. Once open, the gate stays open until reset. Before that, an empty, uncommitted display can bypass prefill and search entirely. The causal encoder and cross KV keep advancing. The final flush, an existing commitment and revision always decode. `--ctc-shadow` records the same decisions with decoding enabled. Compare the mask digests on the same weights, precision and cohort. The two runs also hash every full arrival’s proposed tokens and log probabilities, display and committed prefix separately. This catches differences hidden by an identical final transcript. The hashes are computed after the chunk timer stops. This gate exactly implements the specified CTC decision. CTC cannot prove that an ungated autoregressive search would have emitted WAIT. Report its WER separately. The gate applies only to live calls. You can include Pass 2 if every recording fits the native revision window. The gate checker excludes the revision rows and rejects greedy fallbacks.
- `--modes pass2` on a dual-mode pure pack re-encodes the arrived turn with the second mode embedding and bidirectional encoder attention. Use the default greedy search for a direct comparison to the older hybrid path, or add `--revision-beam 3` for native beam search. `beginRevision` and `endRevision` isolate the revision cache and preserve the live state. When the turn is finished, `reviseFinalTurn` instead releases the live pages before allocating revision storage. That call ends the stream and requires a reset before the next live input. In a live session, both revision paths limit the input length to the number of arrived bins. A standalone revision benchmark receives the completed turn. The additional model matrix bytes are zero. Small needs the raw 4 × 768 FP32 sink prefix (12,288 bytes plus archive headers) and temporary workspace. Native capacity is `max_source_positions - prefix_sink_bins`. The older Core ML path retains its 1,500-bin cap. Compare revisions on the common eligible cohort and account separately for fallback. The live path never uses the second embedding or a future key.
- `--modes beam3,pass2 --gpu-search --revision-draft` verifies the final beam-three transcript for the same recording. A single vector batch includes the model prefix and as many draft tokens as fit in 16 rows. The ordinary greedy selector evaluates each proposal with the original first-token mask, lexical tie rule and EOS. The first disagreement is itself a valid new greedy decision. The GPU continues from that decision, overwriting the remaining draft. An ineligible draft uses the ordinary search. This requires a supported indirect search, 64-wide heads, width at least 512, an aligned decoder, a prefix of one to five tokens and more than 32 arrived positions including sinks. The phone runner accepts `V2D_GPU_SEARCH=1 V2D_REVISION_DRAFT=1`. In Swift supply `liveDraft` from the current turn to `reviseFinalTurn`. The CLI does not read external drafts.
- `--modes beam3,pass2 --revision-reuse` retains mode-independent neural activations for the current turn, in 128-frame FP32 pages. `reviseArrivedTurn(frames:)` consumes an arrived prefix and releases the live KV. It applies the revision embedding and the complete bidirectional stack. The frame limit excludes sinks. Use the actual recording length to exclude final flush bins. Reset the recording day before any further live input. This mode replays both phases of each turn together and can combine with greedy draft verification or beam-three revision. The separate offline frontend and the live 16-bin frontend use different projection tiles. Rounding can change revision logits. This option changes transient memory use and adds zero weight bytes.
- To keep an ANE encoder, pass `--hybrid-encoder` with a matching schema-2 export or `--build-hybrid-encoder w8`. This requires coremltools for conversion. Core ML can choose its own placement and output backing. The bridge ingests only the arrived slice.

To compare ordinary and draft-assisted greedy revision, keep both modes in both runs. These are unpaced full-cohort jobs.

```bash
mac_gpu sirloin-two-pass 7m "$cli" --val-only --v2d "$work/w8" --corpus "$corpus" \
  --skip-plans --modes beam3,pass2 --kv-cache q8_0 --gpu-search --out "$work/ordinary.json"
mac_gpu sirloin-draft 7m "$cli" --val-only --v2d "$work/w8" --corpus "$corpus" \
  --skip-plans --modes beam3,pass2 --kv-cache q8_0 --gpu-search --revision-draft --out "$work/draft.json"
# Optional, consume the live frontend and verify the same draft.
mac_gpu sirloin-reuse 7m "$cli" --val-only --v2d "$work/w8" --corpus "$corpus" \
  --skip-plans --modes beam3,pass2 --kv-cache q8_0 --gpu-search --revision-draft \
  --revision-reuse --out "$work/reused.json"
# After the queue jobs have completed
python "$verify/metal_work.py" --val-only --run ordinary="$work/ordinary.json" \
  --run draft="$work/draft.json" --run reused="$work/reused.json" --revision-pack "$work/w8" > "$work/paired-revision.json"
```

## Kernel behavior and accounting

For aligned stationary U-Nets, the frame-normalization kernel applies GELU and scatters directly into the three taps of the next convolution. One thread owns each history element it replaces, including both previous chunks at dilation 16. A four-level frontend skips 13 separate window dispatches per arrival. The input projection also fuses positioning and the selected entry GELU when no other stage consumes its intermediate value. The split attention kernel stores 64-float partials together and places their FP32 maximum and denominator pairs in a separate plane. Complete query tiles use direct SIMD matrix stores.

[MetalCache.swift](MetalCache.swift) reserves 128-position pages on Metal 3 tier-2 hardware. Its GPU address table grows without copying previous pages. At the next live reset, the session retains pages up to the previous turn length plus one spare page. It clears freed addresses before it reuses the table. A short turn can therefore return memory from a preceding long turn. The contiguous fallback resizes in slabs. Shared decoder storage grows in four-token blocks. The live position lookup reads the original table from the mapped archive and converts only the requested rows to FP16 on aligned models. Encoder and cross KV wrap independently with pinned sinks. Decoder self KV grows in token and beam capacity, and a parent-index table routes each new path without copying KV. The CTC tap reuses the residual buffer after the encoder’s final norm. Attention outputs reuse the pre-projection normalization buffer. Two buffers serve the U-Net, transformer and classifier in sequence. Convolution windows, QKV, the FFN intermediate and cross projections reuse the first buffer, backed by an untracked Metal heap when available. The second holds the smoothed frames, convolution output and later the attention partitions. The classifier gives its larger output to the larger buffer. Serial encoding, explicit indirect barriers and completed submissions order these lifetimes.

[MetalDispatch.swift](MetalDispatch.swift) binds the live page table to the indirect decoder. When that table is stable, a change in capacity or attention span replaces just the split attention and merge commands for each layer and parent count. A buffer identity or beam-width change requires a fresh program. The command encoder declares the pages in use on each submission. The report separates program builds, partial updates and CPU-side command recordings from GPU kernel executions. Trimmed bytes are cumulative freed payload across turns. They cannot be subtracted from the peak footprint.

[Sirloin.metal](Sirloin.metal) uses online softmax, 64-wide head tiles, register unpacking and SIMD-group matrices. The stationary U-Net uses causal dilations. The original frame-normalized U-Net decimates and repeats rows. Both accept `single_gelu` and `double_gelu`. Adapter-tapped CTC retains the pre-GELU projection. Short projections combine residual updates with the next normalization where possible. Compact geometries can share a group across normalization and QKV or both FFN layers. Full-turn revision batches the frontend and reuses weight tiles. At widths of at least 512 with 64-wide heads, a 32-frame SIMD-group kernel writes complete cross-attention heads and their scales directly to cache pages. Other shapes reuse a bounded region of the FFN workspace.

The trained model has 51,864 vocabulary rows. Full eight-parent W4/W6 tiles share each weight across the eight queries using SIMD-group matrix products. Smaller batches share a pair of weight rows using vector dot products. Suppressed tiles skip candidate selection, lexical stores and the tie fallback. EOS, WAIT and forced tokens remain scoreable. **All rows still contribute to log-sum-exp.** Each 128-row tile can reuse earlier suppressed rows when the packed codes, all quantization parameters and biases are bit-identical for each member of a pair. Reinsert the logits at their original indices before reduction. This saves 98 W8 or 64 W4/W6/mixed dot products per classification on this checkpoint. Omitting other suppressed scores would generally change the normalized confidence and can change a beam decision. The probes include high suppressed logits and FP16 ties.

[MetalWork.swift](MetalWork.swift) samples Metal allocation at startup, during buffer growth before a replaced slab is released, and at measured arrivals. The operating system’s lifetime peak physical footprint includes CPU state. Clean file-backed weights can contribute to allocated bytes without a corresponding charge to physical footprint. Neither number predicts an iPhone memory termination threshold. The meter records all submissions, serial compute encoders, direct dispatches, executed indirect dispatches, empty ranges and blocking waits. GPU milliseconds are summed from completed command buffers using `gpuEndTime - gpuStartTime`. A joined command has one GPU interval. It cannot be accurately split into per-step GPU times. Separate direct runs retain individual step timing. Use the full-chunk distributions for a like-for-like comparison. All-arrival counts include partials, final flushes and any extra forced scores. Open and closed gates have separate command and timing distributions. Revision intervals include the selected greedy or beam-three decoder. Core ML does not expose its internal command buffers to the hybrid meter.

On the Mac, add `--trace-work` to a single live mode to retain each full arrival, its exact prefix and visible lengths, each expansion's surviving parents and dispatch count, forced tails, and the timing and work of the command buffers. Trace storage and JSON serialization cost memory and time. Keep the ordinary benchmark runs separate. For example, run these commands in order, waiting for the GPU job before the independent CPU check.

```bash
mac_gpu sirloin-trace 10s "$cli" --val-only --v2d "$work/w8" \
  --corpus "$work/paced8/iphone_benchmark_bundle.json" --skip-plans --modes beam3 \
  --gpu-search --kv-cache q8_0 --trace-work --out "$work/trace.json"
python "$verify/metal_work.py" --val-only --run traced="$work/trace.json" \
  --trace-pack "$work/w8" --query-tiles > "$work/trace-checked.json"
```

The checker independently reconstructs the per-arrival and per-expansion operand counts from model dimensions, cache precision, classifier duplicates and observed search geometry. It checks command totals and recomputes timing percentiles. The paired output excludes per-trial content and per-arrival traces. `--revision-pack` reconstructs each turn's encoder, cross-projection tile count and search work, including each surviving parent on the beam-three path.

Ordinary pairs require the same pacing mode. To isolate the schedule, use `--compare-pacing` with an unpaced and then a paced run of the same live mode, model and recordings. It requires the same ordered outputs, integer work distributions, launch counts, search settings and gate digests. Durations, physical memory and energy remain separate measurements.

On aligned 64-wide heads, `--query-tiles` adds another accounting view. It reconstructs every query group from the trace. A pair of eight-query groups shares a source tile in the packed path. In the FP16 path each group reads its own KV. The older kernel reads the masked suffix of a partial 32-key tile. The new kernel supplies zeros for the missing keys. The counts include the padded QK and AV matrix products and the self-attention path of each beam. Scale broadcasts count once per head in a tile. For aligned Base, Small and Medium packs, the report also gives total dot-product MACs and FLOPs including decoder prompt row padding and the CTC output tile. It pairs those tile-level KV payloads with the same per-invocation packed weight sizes. Neither count includes cache-line amplification or measures physical DRAM transactions.

For hardware-independent comparisons, keep `--visible` (including sinks), `--prefix`, beam width, surviving parent counts and number of expansions fixed. The revision calculator takes the number of arrived neural bins without sinks. It counts full bidirectional attention, including sinks, plus cross projections and one decoder prompt. Pass `--direct-revision-kv` for the fused cross projection. The report checker detects this setting automatically. Integer count percentiles use the observed value at zero-based rank floor((n − 1) × p). Wall and GPU timing percentiles interpolate adjacent values.

The shape calculator counts dense, convolution, physical day transform, temporal smoothing, QK and AV MACs. FLOPs are twice the useful MACs. Nonlinearities, masking, scalar epilogues, padding, ranking and integer unpacking are excluded. Live drafts charge three projected rows per offered level even on a miss or an immediate stop. At six or more prefix tokens the matrix and vector groups read the decoder matrices separately, so both streams count. The fused classifier uses a single weight pass for up to 13 rows of the live tree. With `--manifest`, set `--beam-draft` and optionally `--second-draft`, `--third-draft` and `--fourth-draft` to `accepted` or `miss`. A miss prevents deeper hits. `--steps` counts separate expansions, including a retry.

Each matrix, its packed parameters and bias count once per invocation. Embedding lookups count their rows without bias. One visible KV sequence is shared across the attention queries, with a separate logical self path per expanded beam. KV writes are separate. These **exact packed operand bytes** measure algorithmic traffic under that reuse convention. They exclude temporary activations, position tables, cache line fills, reloads and evictions. Physical DRAM bytes depend on the execution and hardware. The M5 Pro exposed only `GPUTimestamp` in its public Metal counter sets. GPU allocation samples and the OS process high-water physical footprint also measure different things. Memory values in tables are decimal MB. Task CPU energy excludes GPU work and is unavailable when the OS supplies no advancing counter.

## Verification

```bash
mac_gpu sirloin-focused 1m "$(command -v python)" -m pytest -q tests/test_coreml_ane_metal.py tests/test_sirloin_metal_verification.py
mac_gpu sirloin-fixtures 4m env PYTHON="$(command -v python)" "$verify/check_metal.sh" --val-only --simulator
# Wait for the fixture job to finish rebuilding the executable.
mac_gpu sirloin-probes 5m "$cli" --val-only --v2d "$work/w8" --corpus "$corpus" \
  --kv-cache fp16 --gpu-search --probe-bins 0 --probe-trials 713 --out "$work/probes"
```

Wait for the fixture job to finish before submitting the probes, then wait for the probes before running the CPU checks. The fixture suite generates signals and weights locally. It exercises odd head dimensions, asymmetric FFNs, T12 channel order, wrapped FIFO, both frontends, both GELU entry modes, mixed overrides, Q8 codes, stop scores, duplicated parents, direct versus indirect search, growth after a cache trim and revision cache isolation. Probes compare the actual keys, values and scales after changing future bins, alongside hidden states, blank probabilities and decoder outputs. The optional simulator check creates and deletes its own temporary iPhone 17 Pro on iOS 26.4. Override `SIRLOIN_SIM_TYPE` or `SIRLOIN_SIM_RUNTIME` to use a different installed device type or runtime.

```bash
python "$verify/metal_parity.py" --val-only --checkpoint-dir "$ck" \
  --corpus "$corpus" --probe "$work/probes" --jacobian
gq submit --on mac --cpu --project bit --cwd "$PWD" --name sirloin-fp64 --est 22m -- \
  "$(command -v python)" "$verify/metal_parity.py" --val-only --checkpoint-dir "$ck" \
  --corpus "$corpus" --probe "$work/probes" --full-jacobian
gq submit --on mac --cpu --project bit --cwd "$PWD" --name sirloin-parity --est 35m -- \
  "$(command -v python)" "$verify/metal_parity.py" --val-only --checkpoint-dir "$ck" \
  --corpus "$corpus" --probe "$work/probes" --check-beam8 --summary "$work/parity.json"
gq submit --on mac --cpu --project bit --cwd "$PWD" --name sirloin-stream --est 100m -- \
  "$(command -v python)" "$verify/metal_streaming_reference.py" --val-only --checkpoint-dir "$ck" \
  --pack "$work/w8" --corpus "$corpus" --report "$work/fp16.json" --out "$work/reference.jsonl"
```

To check the original day calibration and bidirectional encoder with reduced cross KV, use the same option on the replay and probes. The per-endpoint checks use greedy revision by default. Add `--revision-beam 3` to the probe for a beam-three comparison. The full streaming policy requires a separate `metal_streaming_reference.py` run.

```bash
python scripts/export_sirloin_metal_pack.py --val-only --checkpoint-dir "$ck" \
  --out "$work/precise" --quant w8 --fp32-preprocess --kv-cache q8_cross_blocks
mac_gpu sirloin-precise 5m "$cli" --val-only --v2d "$work/precise" --corpus "$corpus" \
  --skip-plans --gpu-search --beam-draft --steps-per-submission 16 --modes beam3 \
  --out "$work/precise-live.json"
mac_gpu sirloin-precise-probes 4m "$cli" --val-only --v2d "$work/precise" --corpus "$corpus" \
  --skip-plans --gpu-search --probe-bins 0 --probe-trials 713 --out "$work/precise-probes"
# Wait for the probe job before the PyTorch reference.
gq submit --on mac --cpu --project bit --cwd "$PWD" --name sirloin-precise-pt --est 35m -- \
  "$(command -v python)" "$verify/metal_parity.py" --val-only --checkpoint-dir "$ck" \
  --corpus "$corpus" --probe "$work/precise-probes" --check-beam8 --summary "$work/precise-parity.json"
```

For gate checks, repeat the same live run with `--ctc-shadow` and `--ctc-gated`. Use the same runtime flags, cache mode and pack for the ungated probes. Verify the complete decision sequence against the CTC probabilities independently of Swift. Before wake, each arrival completes the encoder to read the causal CTC scores. With `--gpu-search`, subsequent arrivals rejoin encoder and decoder once the latch has opened. The report includes `joined_arrivals` and omits decoder-only times for any group with joined commands. Closed arrivals retain a separate decoder timer, including a measured zero for bypassed calls.

```bash
for gate in shadow gated; do
  mac_gpu "sirloin-$gate" 6m "$cli" --val-only --v2d "$work/w8" --corpus "$corpus" \
    --skip-plans --modes beam3 --kv-cache fp16 --gpu-search "--ctc-$gate" --out "$work/$gate.json"
done
# Wait for these two jobs and the FP16 probe job.
python "$verify/metal_work.py" --val-only --run shadow="$work/shadow.json" \
  --run gated="$work/gated.json" --gate-probes "$work/probes" > "$work/gate-check.json"
```

To check the one-hit setting, add `--ctc-min-frames 1` to both commands. To reproduce the traced W8/Q8 gate, use `--kv-cache q8_0 --beam-draft --steps-per-submission 16 --trace-work` on both replays with a new Q8 probe set. Keep the untraced pair for performance. To audit other thresholds, use `--trace-work` on the shadow run and pass only that report to `metal_work.py --val-only --run shadow=... --gate-probes ... --gate-sweep`. The sweep counts nonempty proposals, displays and commitments on arrivals each rule would have skipped. These are exploratory counts on shadow outputs. Replay the selected policy to check all subsequent decisions and WER.

For the matched gate timings, repeat both shadow and gated replay on the eight-recording corpus with `--kv-cache q8_0 --gpu-search --beam-draft --steps-per-submission 16 --ctc-min-frames 1`. Run each first with `--paced`, then without it, and keep separate output files. Pass each pair to `metal_work.py --val-only --compare-pacing` in unpaced, paced order. Compare shadow with gated separately within each schedule using the Q8 probes. The two checks answer different questions. Changing cadence should preserve all counts. Skipping a decode should reduce work on that arrival.

To check when the gate opens relative to estimated speech, add `--gate-alignments alignments/t15_all45_gru_align.json` to the paired `metal_work.py` command. The matching NPZ must be beside the JSON file. This retrospective check verifies the archive digest, validation index, day, duration and word count. It reads only the validation timing arrays. Each full chunk is classified by its intersection with the interval from the first aligned word onset to the last word end. This span includes pauses. Missing alignments and recordings without an open full chunk have separate counts. Supplying traced reports adds wall and GPU percentiles for each interval. Word times never affect a gate decision.

The CPU reference starts from the checkpoint, folds LoRA, independently simulates weight and cache boundaries, and applies a dense causal mask in absolute coordinates. Each endpoint compares the prompt and two forced three-beam steps. The acceptance checks require maximum absolute error ≤ 0.05, RMSE ≤ 0.005 and cosine ≥ 0.99999 for hidden states and logits, CTC blank error ≤ 0.002 and exact decoded token IDs. The blank class must win on the same frames as in PyTorch. The report separates this decision from probability bitwise equality, the 0.5 diagnostic threshold and the 0.35 nonblank wake threshold. The summary retains failures even when the command exits nonzero. The first recording exercises all within-quantum perturbation cuts at startup, with a warm halo, at the first page boundary and after FIFO eviction where applicable. Each subsequent eligible recording has one deterministic future-perturbation check. The first endpoint also checks wide beam, forced-tail scoring, beam reordering and completion. `--jacobian` uses an independent seeded projection of every hidden feature at all 31 temporal cuts of the first two arrivals. It checks every future input channel in FP64 and requires a nonzero derivative on the observed side. The slower `--full-jacobian` streams identity-basis derivatives in blocks of 16 output coordinates. It checks every entry in the strictly future triangle of that 32-frame sample, with no random projection. The bidirectional check includes a separate `model.encode(..., bidirectional=True)` call. The FP16-preprocessing probe also records the difference to the original FP32 calibration in `revision_original_preprocessing`. The FP32-preprocessing probe needs no calibration substitution. The independent streaming replay applies the confidence policy at every arrival and compares final IDs on each trial.

```bash
python "$verify/make_metal_fixture.py" --val-only --arch medium --out "$work/medium" \
  --quant w8 w6 mixed_w4_w6 w4 --bins 1031 --seed 42
mac_gpu sirloin-medium 15s "$cli" --val-only --v2d "$work/medium/w8" \
  --corpus "$work/medium/iphone_benchmark_bundle.json" --skip-plans --modes greedy,beam3 \
  --max-tokens 4 --policy unconstrained --kv-cache q8_0 --gpu-search --beam-draft \
  --steps-per-submission 16 --out "$work/medium.json"
mac_gpu sirloin-profile 30s "$cli" --val-only --v2d "$work/medium/w8" \
  --corpus "$work/medium/iphone_benchmark_bundle.json" --probe-bins 0 --max-tokens 4 \
  --policy unconstrained --gpu-search --kv-cache q8_0 --profile-kernels 20 --out "$work/medium-probe"
```

The Medium stub is a timing and memory control with random weights. It has no meaningful WER. Kernel profiles record warmed repeated projection timings and the separate native revision encoder and whole-turn times. Do not mix repeated turns with the trained validation distribution.

For the full-window pressure check, generate a separate fixture with `--channels 512 --bins 2556` and the same seed. Compare beam three with a four-token cap, then allow 48 tokens with `--modes beam8` or `--modes beam3,pass2 --beam-draft --revision-reuse --revision-draft`. Keep `--gpu-search --steps-per-submission 16 --policy unconstrained` for these runs. For the 256-channel control also select `--channels 256 --neural-entry-mode single_gelu`. Only use the corpus generated alongside the selected pack.

The verification script also checks live proposals on a short Base-width fixture. It reverses the candidate order and forces partial and complete misses, requiring unchanged results, log probabilities and step counts at each of the four depths. A second check supplies stale suffixes to the greedy reviser and verifies the exact continuation point, token IDs and log probabilities. The optional [geometry matrix](../Verification/check_metal_matrix.sh) exercises all twelve combinations of Base, Small and Medium, 256 and 512 channels, and single and double GELU. Each synthetic W8 model gets a 159-frame stationary input and separate FP16 and Q8 cache probes. Run these stages in order, waiting for each job to finish. The parity stage preserves every summary and returns failure if any check fails. To exercise the other frontend, set `FRONTEND=frame_ln` for all three stages and choose a fresh directory. The reported 96 cases use both frontends and four cache formats. Supply `KV_CACHE_MODES="fp16 q8_0 q11_0 q8_cross_blocks"` in the probe and parity job environments. The optional fourth stage, `jacobian`, differentiates each original encoder once using the first probe of each model.

```bash
matrix="$verify/check_metal_matrix.sh"
gq submit --on mac --cpu --project bit --cwd "$PWD" --name sirloin-packs --est 4m -- \
  env PYTHON="$(command -v python)" "$matrix" --val-only fixtures "$work/geometry"
# Wait for the fixtures job to finish before the probe, and the probe before parity.
mac_gpu sirloin-geometry 2m "$matrix" --val-only probe "$work/geometry"
gq submit --on mac --cpu --project bit --cwd "$PWD" --name sirloin-geometry-check --est 6m -- \
  env PYTHON="$(command -v python)" "$matrix" --val-only parity "$work/geometry"
```

## Using a native session from Swift

The Metal build accepts a typed configuration when the application creates its validation session. The configuration overrides the process flags. A nil cache selection uses the pack’s setting. The gate and both draft paths are opt-in. Here `pack` is a standalone dual-mode pack URL, `day` is the recording day and `arrival` contains 16 newly arrived bins.

```swift
let settings = SirloinMetalConfiguration(
    cache: .q8, gpuSearch: true, beamDraft: true, stepsPerSubmission: 16,
    wake: .gated(threshold: 0.35, minFrames: 1),
    reuseFrontend: true, revisionDraft: true)
let session = try CausalStreamingEngine.V2d(
    bundleDirectory: pack, metalConfiguration: settings)
try session.reset(day: day)
let first = try session.appendAndDecode(
    arrival, start: 0, count: 16, beam: 3, final: false)
```

Keep one session on a serial executor. Pass the stable token prefix as `committed` on subsequent arrivals. The last arrival can be short. At a known endpoint, decode with `final: true`. To revise, pass the completed live IDs to `try session.reviseArrivedTurn(frames: arrivedBins, liveDraft: live.ids)`. Count the recorded frames without the final flush. To go idle without revising, call `try session.discardMetalTurn()` between arrivals. It drops the turn’s caches and any pending revision. Both operations require a fresh `reset(day:)` before the next turn.

Conversation Studio sets `gpuSearch: true, wake: .always` and a maximum of 48 lexical tokens. Its own wake controller takes the second-highest FP32 nonblank probability in the last 32 arrived frames. Read `session.ctcNonblankProb` before the next append or reset. The FP16 blank trace remains available for parity checks. A hypothesis carries the winning terminal in `stop`. WAIT must strictly beat EOS. A lexical length cap has no terminal. Bidirectional pipelines and buffers are created on first revision.

## iOS 18 and later

[prepare_metal_app.sh](../Verification/prepare_metal_app.sh) copies shared Swift inputs to the disposable build directory and applies [MetalApp.patch](MetalApp.patch) there. This keeps the legacy project and its schema 1 and 2 loading paths intact. Both the Mac CLI and iOS targets compile the same integrated code. Rebuild after changing the patch. The scanner checks authored Swift and Metal, linked frameworks and undefined Mach-O symbols for private accelerator APIs or direct runtime lookups. It permits Swift runtime linkage of `dlsym`. A successful scan cannot guarantee App Store acceptance.

```bash
"$verify/build_metal_ios.sh" --replay-only
# Sign and install the generated app on the selected device before transfer.
V2D_DEVICE="$device" V2D_REPLAY_ONLY=1 V2D_SKIP_PLANS=1 V2D_GPU_SEARCH=1 V2D_BEAM_DRAFT=1 V2D_KV_CACHE=q8_0 \
  "$verify/run_on_iphone.sh" --val-only "$work/w8" "$work/paced8" "$work/iphone.json" CPU_AND_NE 1 beam3 16
```

The [replay-only target](ReplayOnly.yml) generates `Verification/build/ios-replay/CausalBCIBench.xcodeproj` and uses `org.bitexperiments.SirloinValidation`. It omits the demo resources. The [full overlay](project.yml) checks the staged validation model, conversation pack and sample recordings in the built app. Supply the app Resources directory through `SIRLOIN_RESOURCES` if necessary. Omit `V2D_REPLAY_ONLY` for the original app identifier. The unsigned build uses `Verification/build/ios`. The [Studio instructions](../README.md#sirloin-conversation-studio) cover the signed build in `Verification/build/ios-device`.

The transfer script verifies validation metadata, day IDs, sizes and packed hashes before device I/O. **It replaces the target app's Documents/V2dHostReplay directory and terminates its running instance.** It installs the selected recordings, launches a replay and retrieves a fresh completed report. The pacing argument is 0 for a sweep or 1 for 320 ms arrivals. Use `V2D_BEAM_DRAFT=1` with `V2D_GPU_SEARCH=1` and beam three to enable live proposals. The final positional argument is the submission group size. Leave it at 1 for a single GPU search submission when eligible. Use `V2D_CTC_GATE=shadow` or `gated` and optionally `V2D_CTC_THRESHOLD` and `V2D_CTC_MIN_FRAMES` for matched gate checks. Set `V2D_REVISION_BEAM=3` to exercise native beam-three revision. With modes `beam3,pass2`, add `V2D_REVISION_REUSE=1` to consume the arrived frontend activations. Keep phone, app, corpus, flags and power conditions fixed across each pair.

**Supported geometry.** The native pack targets a causal 16-bin Whisper block with GELU, a tied vocabulary, shared encoder/decoder head count, physical 128-channel arrays and a WAIT token. The loader checks even hidden width up to 2,048, head width up to 256, 1–32 encoder layers, 1–64 decoder layers, FFN widths up to 16,384, vocabulary up to 131,072, 1–16 sinks, up to 32,768 source positions, up to 2,048 token positions, one to four frontend levels, and 128/256/512 input channels. Packs need 32-bit-addressable offsets, space for each individual matrix and cache on the target device, and a compatible Apple GPU. Checkpoint constructors can impose narrower limits. Hybrid export also needs four sinks, equal layer counts, a dual-mode training checkpoint and the validated `ane_bc1s` / `matmul4d` ABI.

## V2 measurements on M5 Pro

**W8 with Q8 caches** took 3.811 ms per full beam-three chunk at the median, 26.68% lower than the unmodified V1 replay. Its process peak was 195.036 MB. **W4 with Q8 caches** took 3.556 ms and made 15 more edits than W8. Its median was 6.70% lower and its packed read volume was 34.57% lower. The all-cache Q8 live process met the Small and Medium memory targets on this Mac. Sampled Metal allocations were higher than those targets. The latency targets for live Small, paced Small, Medium and full-turn revision were missed. We have no V2 iPhone measurement or device memory limit.

Times are **p50 / p95 / p99** in ms. Peak MB is the process lifetime physical footprint. Metal MB is the maximum sampled Metal allocation, including clean file mappings. GPU times sum the completed command-buffer intervals for each sample. A dash marks unavailable data. The [aggregate archive](benchmarks.json) includes exact bytes, integer counts, quantiles, job IDs, executable and report hashes, paired edits, thermal states, CPU energy and pilot results under `metal_v2`.

### T15 v3-Stat Small, unpaced

Each run used 713 validation recordings from 41 days, 4,675 reference words, 40,688 arrivals and 39,975 complete nonfinal chunks. All used the same 16-bin schedule, final flush and confidence policy. V1 used W8 and FP16 caches. V2 used GPU search with four-level draft verification and a 16-step submission limit unless indicated. The GPU and workload columns require instrumentation. The pristine parent is the end-to-end reference.

The OS reported nominal thermal state throughout these Small sweeps. The queue serialized GPU jobs. CPU checks could run concurrently. Clock rates, system activity and first-use costs can still affect timings.

| Setting | Wall ms | GPU ms | Peak MB | Metal MB | Edits (WER) |
|:---|---:|---:|---:|---:|---:|
| V1 W8, pristine | 5.197 / 12.350 / 18.301 | — | 340.461 | — | 260 (5.561%) |
| V1 W8, metered | 5.923 / 14.268 / 20.502 | 4.763 / 11.505 / 16.374 | 346.342 | 469.172 | 260 (5.561%) |
| W8, FP16 | 4.080 / 8.964 / 13.342 | 3.497 / 8.297 / 12.455 | 279.823 | 438.125 | 260 (5.561%) |
| W8, Q8 cross | 4.119 / 8.888 / 12.946 | 3.559 / 8.217 / 12.103 | 240.092 | 398.180 | 259 (5.540%) |
| W8, Q11 | 4.112 / 9.010 / 13.362 | 3.511 / 8.281 / 12.355 | 228.214 | 386.286 | 260 (5.561%) |
| W8, Q8 | 3.811 / 8.268 / 12.246 | 3.312 / 7.686 / 11.450 | 195.036 | 353.354 | 259 (5.540%) |
| W6, Q8 | 3.706 / 8.070 / 12.342 | 3.283 / 7.412 / 11.572 | 196.085 | 321.978 | 260 (5.561%) |
| Mixed, Q8 | 3.676 / 8.032 / 12.213 | 3.248 / 7.364 / 11.438 | 196.347 | 293.667 | 268 (5.733%) |
| W4, Q8 | 3.556 / 7.691 / 11.543 | 3.137 / 7.096 / 10.855 | 196.019 | 259.244 | 274 (5.861%) |
| W8, grouped cross¹ | 4.083 / 8.877 / 12.958 | 3.569 / 8.248 / 12.204 | 241.091 | 399.491 | 258 (5.519%) |
| W8, FP16¹, no draft | 5.901 / 13.329 / 19.125 | 5.091 / 12.338 / 17.612 | 286.967 | 440.435 | 260 (5.561%) |
| W8, Q8, no draft | 5.528 / 12.253 / 17.136 | 4.804 / 11.400 / 15.935 | 201.262 | 355.533 | 259 (5.540%) |
| W8, Q11¹, no draft | 5.375 / 12.289 / 17.198 | 4.690 / 11.424 / 16.026 | 231.343 | 386.417 | 260 (5.561%) |

¹ FP32 day calibration and smoothing. All other rows retain the packaged FP16 preprocessing. Controls marked ‘no draft’ use ordinary GPU search.

At fixed weight precision, Q8 KV changed W8, W6, mixed and W4 edit totals by -1, +0, +0, -2 respectively. The W8/Q8 path matched 712 of the FP16-cache transcripts and made one fewer edit. W4 improved by two edits against its own FP16 cache, outside a strict one-edit absolute band. Across 10,000 paired recording-day bootstrap draws, the W8/Q8 WER change relative to V1 had a 95% interval of -0.071 to +0.000 percentage points. With FP32 preprocessing, grouped cross changed 2 final token sequences and made 2 fewer edits than its FP16-cache control. These validation differences do not establish a population improvement.

A separate job on the first 64 trials ran metered V1, V2 W8/Q8 twice and metered V1 again. Medians in launch order were V1 5.761 → V2 4.000 → V2 4.031 → V1 5.514 ms.

### Same model on the 320 ms arrival grid

The same eight recordings contribute 51 words and 445 full chunks. The pristine baseline uses its original sleep. The metered baseline and V2 use the strict timer. These runs include the effect of waking a cold GPU. The 320 ms grid spacing and any wakeup delay are outside the inference timer. The largest observed wakeup delays were 148.979 ms for pristine V1, 11.660 ms for timer-matched V1 and 0.120 ms for V2 W8/Q8. Use the metered V1 row for the comparison with matching timers.

| Setting | Wall ms | GPU ms | Peak MB | Metal MB | Edits (WER) |
|:---|---:|---:|---:|---:|---:|
| V1 W8, pristine | 14.124 / 18.987 / 20.398 | — | 339.346 | — | 1 (1.961%) |
| V1 W8, metered | 13.643 / 18.121 / 22.255 | 11.474 / 15.205 / 17.412 | 338.576 | 469.172 | 1 (1.961%) |
| W8, FP16 | 12.454 / 15.785 / 18.952 | 10.598 / 13.681 / 15.193 | 222.741 | 381.501 | 1 (1.961%) |
| W8, Q8 | 11.658 / 14.893 / 16.594 | 10.324 / 12.876 / 14.147 | 165.496 | 324.059 | 1 (1.961%) |
| W6, Q8 | 11.848 / 15.015 / 17.043 | 10.387 / 12.917 / 14.601 | 166.266 | 292.684 | 1 (1.961%) |
| Mixed, Q8 | 11.822 / 15.325 / 17.271 | 10.363 / 13.051 / 15.109 | 166.937 | 264.372 | 1 (1.961%) |
| W4, Q8 | 11.604 / 14.792 / 16.553 | 10.227 / 12.889 / 14.403 | 166.642 | 229.949 | 1 (1.961%) |
| W8, grouped cross¹ | 12.050 / 15.224 / 16.831 | 10.441 / 13.233 / 14.965 | 202.491 | 356.139 | 1 (1.961%) |

Replaying just these eight recordings unpaced held tokens, integer work and launch counts fixed within each pair. Multipliers compare paced and unpaced medians on that subset. CPU energy uses all 453 arrivals and excludes GPU energy.

| Setting | Unpaced wall ms | Unpaced GPU ms | Wall ratio | GPU ratio | CPU mJ/arrival, unpaced / paced |
|:---|---:|---:|---:|---:|---:|
| V1 metered | 5.123 / 7.123 / 7.908 | 4.245 / 6.000 / 6.630 | 2.66× | 2.70× | 2.130 / 1.418 |
| W8, FP16 | 4.087 / 5.960 / 7.430 | 3.565 / 5.450 / 6.852 | 3.05× | 2.97× | 1.458 / 1.423 |
| W8, Q8 | 3.820 / 5.499 / 6.486 | 3.333 / 4.957 / 6.029 | 3.05× | 3.10× | 1.579 / 1.918 |
| W6, Q8 | 3.804 / 5.299 / 6.322 | 3.295 / 4.714 / 5.778 | 3.11× | 3.15× | 1.304 / 1.521 |
| Mixed, Q8 | 3.719 / 5.186 / 6.320 | 3.230 / 4.624 / 5.759 | 3.18× | 3.21× | 1.383 / 1.478 |
| W4, Q8 | 3.576 / 4.992 / 5.965 | 3.085 / 4.416 / 5.442 | 3.24× | 3.32× | 1.309 / 1.703 |
| W8, grouped cross¹ | 3.671 / 5.215 / 6.295 | 3.267 / 4.790 / 5.868 | 3.28× | 3.20× | 0.952 / 1.296 |

### Commands, MACs and packed bytes

The first four numeric columns give medians over full chunks and over separately executed decoder expansions. The next two give totals over 39,975 full chunks. The last two give per-chunk percentiles. Each submitted buffer here has one compute encoder and one CPU completion wait. Accepted sibling work belongs to prefill. The command count includes additional forced scores. The GPU timestamp covers a joined command as a unit.

| Setting | Chunk MACs | Chunk read bytes | Step MACs | Step read bytes | Submissions | Dispatches | Dispatches per chunk | Waits per chunk |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 W8, metered | 2,992,281,600 | 457,986,634 | 454,035,456 | 165,319,836 | 141,455 | 25,276,666 | 532 / 1337 / 1820 | 3 / 8 / 11 |
| W8, FP16 | 3,005,910,528 | 386,172,526 | 450,713,088 | 167,345,232 | 41,373 | 15,841,864 | 324 / 758 / 1069 | 1 / 1 / 3 |
| W8, Q8 cross | 3,005,910,528 | 378,101,614 | 450,713,088 | 154,417,488 | 41,413 | 15,848,698 | 324 / 758 / 1069 | 1 / 1 / 3 |
| W8, Q11 | 3,005,910,528 | 376,180,654 | 450,713,088 | 159,191,952 | 41,377 | 15,842,880 | 324 / 758 / 1069 | 1 / 1 / 3 |
| W8, Q8 | 3,005,910,528 | 369,869,998 | 450,768,384 | 154,042,512 | 41,369 | 15,843,448 | 324 / 758 / 1091 | 1 / 1 / 3 |
| W6, Q8 | 3,001,774,080 | 322,260,758 | 450,846,720 | 136,077,712 | 41,507 | 15,823,266 | 324 / 758 / 1104 | 1 / 1 / 3 |
| Mixed, Q8 | 3,007,236,096 | 282,893,750 | 450,902,016 | 121,996,624 | 41,425 | 15,897,275 | 324 / 758 / 1104 | 1 / 1 / 3 |
| W4, Q8 | 3,007,236,096 | 237,203,030 | 450,957,312 | 101,529,040 | 41,547 | 15,916,570 | 324 / 758 / 1104 | 1 / 1 / 3 |
| W8, grouped cross¹ | 3,005,910,528 | 378,606,984 | 450,713,088 | 154,834,512 | 41,423 | 15,854,628 | 324 / 758 / 1091 | 1 / 1 / 3 |

V1 issued 141,455 waits and V2 W8/Q8 issued 41,369. The latter executed 3,053,010 indirect dispatches and submitted 579,135 empty execution ranges. Empty ranges launched zero kernels. Processing those ranges still costs driver time. Every full W8/Q8 search used one command buffer, including the encoder and all executed expansions. Of the 39,975 arrivals, 39,278 needed no other submission and 697 required two more for forced tail scores.

The V2 run counted 14,224,449,711,402 packed weight bytes and 1,115,493,850,944 visible KV bytes. The combined payload was 30.02% lower than V1. Useful dot-product work was 0.51% higher (253,106,635,898,880 → 254,399,572,546,560 FLOPs). Checking extra proposed tokens can increase useful dot products while sharing a single weight read.

An independent trace reconstruction counts repeated attention tiles and padded dot products. Across the same full chunks, weight plus tiled KV payload was 33.04% lower than V1, tiled KV alone was 73.07% lower, and dot MACs were 1.48% lower. The public counter set on this host contained only `GPUTimestamp`. Exact physical DRAM transactions remain unobserved.

| Setting | Tiled dot MACs | Tiled dot FLOPs | Tiled KV bytes | Weights + tiled KV bytes |
|:---|---:|---:|---:|---:|
| V1 W8, FP16 | 135,471,419,891,712 | 270,942,839,783,424 | 4,220,838,457,344 | 22,939,490,037,366 |
| W8, Q8, no draft | 134,101,558,161,408 | 268,203,116,322,816 | 1,657,191,666,240 | 20,362,720,606,750 |
| W8, Q8, two levels | 133,921,740,676,608 | 267,843,481,353,216 | 1,232,290,616,832 | 16,293,217,191,426 |
| W8, Q8, four levels | 133,464,741,014,016 | 266,929,482,028,032 | 1,136,765,836,800 | 15,361,215,548,202 |

For a fixed shape, the following counts use 516 visible positions, a four-token prompt and one separately executed expansion. All three parents survive except in the last pair. The step row is part of the chunk. Useful FLOPs are twice the useful MACs.

| Setting | MACs | FLOPs | Weights B | KV B | Total B |
|:---|---:|---:|---:|---:|---:|
| V1 W8, FP16, chunk | 2,863,294,464 | 5,726,588,928 | 392,846,402 | 57,765,888 | 450,612,290 |
| V1 W8, FP16, step | 445,575,168 | 891,150,336 | 139,957,404 | 19,574,784 | 159,532,188 |
| V2 W8, FP16, chunk | 2,862,993,408 | 5,725,986,816 | 392,694,698 | 57,765,888 | 450,460,586 |
| V2 W8, FP16, step | 445,349,376 | 890,698,752 | 139,881,552 | 19,574,784 | 159,456,336 |
| W8, Q8, chunk | 2,862,993,408 | 5,725,986,816 | 392,694,698 | 29,785,536 | 422,480,234 |
| W8, Q8, step | 445,349,376 | 890,698,752 | 139,881,552 | 10,093,248 | 149,974,800 |
| W8, Q8 cross, chunk | 2,862,993,408 | 5,725,986,816 | 392,694,698 | 39,338,496 | 432,033,194 |
| W8, Q8 cross, step | 445,349,376 | 890,698,752 | 139,881,552 | 10,361,088 | 150,242,640 |
| W8, grouped cross¹, chunk | 2,862,993,408 | 5,725,986,816 | 392,826,808 | 39,932,928 | 432,759,736 |
| W8, grouped cross¹, step | 445,349,376 | 890,698,752 | 139,881,552 | 10,658,304 | 150,539,856 |
| W8, Q11, chunk | 2,862,993,408 | 5,725,986,816 | 392,694,698 | 40,616,640 | 433,311,338 |
| W8, Q11, step | 445,349,376 | 890,698,752 | 139,881,552 | 13,763,520 | 153,645,072 |
| W6, Q8, chunk | 2,863,097,856 | 5,726,195,712 | 342,364,998 | 29,785,536 | 372,150,534 |
| W6, Q8, step | 445,427,712 | 890,855,424 | 121,935,760 | 10,093,248 | 132,029,008 |
| Mixed, Q8, chunk | 2,863,097,856 | 5,726,195,712 | 299,897,670 | 29,785,536 | 329,683,206 |
| Mixed, Q8, step | 445,427,712 | 890,855,424 | 107,779,984 | 10,093,248 | 117,873,232 |
| W4, Q8, chunk | 2,863,097,856 | 5,726,195,712 | 244,929,030 | 29,785,536 | 274,714,566 |
| W4, Q8, step | 445,427,712 | 890,855,424 | 87,216,976 | 10,093,248 | 97,310,224 |
| W8, Q8, one parent, chunk | 2,566,093,824 | 5,132,187,648 | 392,693,154 | 29,595,456 | 422,288,610 |
| W8, Q8, one parent, step | 148,449,792 | 296,899,584 | 139,880,008 | 9,903,168 | 149,783,176 |

In this fixed example, transferring each counted Q8-cache operand once through a hypothetical 60–80 GB/s memory interface would take W8 5.28–7.04 ms, Mixed 4.12–5.49 ms, W4 3.43–4.58 ms. These are byte counts divided by assumed bandwidth. A GPU can reuse cached data, reload a line or spend time on unpacking, arithmetic and synchronization. No phone latency is inferred.

The four live levels accepted 27,059/30,486, 6,543/7,157, 3,721/3,958, 2,259/2,438 proposals, in order. This replaced 39,582 of the 60,072 ordinary expansions. W8/Q8 matched ordinary search on every full arrival’s proposal IDs, scores, displayed text tokens and committed prefix. At a four-token prompt with two three-parent expansions, verifying both used 272,624,114 bytes instead of 572,512,058 for the same 3,308,398,080 useful MACs. Misses still pay for the proposed rows.

#### Why smaller weights helped less than their byte count suggests

In a separate eight-recording pilot, W4 reduced the classifier interval by 23.1%. The encoder and decoder still took more than a millisecond each. The indirect range interval barely changed. This diagnostic used extra serial encoders and fences, and apportioned GPU time using public counter timestamps. Each row shows a median over 445 chunks. These medians do not add to a whole-chunk time. Use the uninstrumented parent and the live table above for throughput.

| Diagnostic block | W8 median µs | W4 median µs |
|:---|---:|---:|
| Frontend | 463.4 | 438.2 |
| Encoder | 1194.9 | 1103.9 |
| Cross KV | 87.6 | 87.6 |
| Decoder | 1264.6 | 1117.9 |
| Classifier | 185.2 | 142.4 |
| Indirect ranges | 117.2 | 117.6 |

### Optional CTC gate

For this W8/Q8 beam-three check we used **one** hit at 0.35 in the 32 most recent bins. Independent reconstruction from the causal CTC probes found 6,642 closed arrivals out of 39,975 (16.62%). “Closed” means the model’s gate had not opened. There are no independent silence annotations in this comparison.

The shadow control evaluated the same gate and decoded every arrival. Across the 39,975 full chunks, skipping the decoder changed 0 proposed token sequences, 0 scored hypotheses, 0 displays and 0 committed prefixes. The final token IDs matched on 713/713 trials. The two-hit default closed 7,192 chunks and changed 67 displays and two committed prefixes. The final transcripts still matched. Neither setting guarantees equivalence to an ungated model on other inputs.

The following release timings use the same eight recordings with and without the 320 ms arrival grid. The two schedules produced identical ordered outputs, gate decisions and integer work distributions for each arm. The shadow and gated series also matched on scores, displayed and committed tokens.

| Arrivals | Chunks | Wall ms | GPU ms | Decoder ms | CPU mJ/chunk |
|:---|---:|---:|---:|---:|---:|
| Sweep, closed, shadow | 111 | 3.859 / 4.327 / 7.197 | 3.110 / 3.279 / 6.265 | 1.699 / 1.861 / 2.227 | 2.200 |
| Sweep, closed, gated | 111 | 2.072 / 2.564 / 3.272 | 1.703 / 1.821 / 2.792 | 0.000 / 0.000 / 0.000 | 1.676 |
| Sweep, open, shadow | 334 | 4.106 / 5.682 / 6.923 | 3.561 / 5.160 / 6.372 | — | 1.194 |
| Sweep, open, gated | 334 | 4.085 / 5.674 / 6.856 | 3.523 / 5.142 / 6.315 | — | 1.270 |
| Paced, closed, shadow | 111 | 10.560 / 12.870 / 15.417 | 9.009 / 10.068 / 10.376 | 3.133 / 4.329 / 5.025 | 1.451 |
| Paced, closed, gated | 111 | 7.258 / 7.737 / 9.016 | 6.327 / 6.784 / 6.943 | 0.000 / 0.000 / 0.000 | 1.515 |
| Paced, open, shadow | 334 | 12.088 / 15.526 / 16.678 | 10.565 / 13.254 / 14.799 | — | 0.946 |
| Paced, open, gated | 334 | 11.651 / 14.122 / 17.216 | 10.575 / 13.007 / 15.452 | — | 1.144 |

Each skipped chunk had exactly one encoder submission and zero decoder work. A joined command on an open gate has no separate decoder timer. Task CPU mJ is measured around the arrival and excludes GPU energy. On the earlier four-level build, mean CPU energy per closed arrival fell from 1.398 to 0.835 mJ over the full unpaced cohort. In its paced subset it rose from 1.015 to 1.129 mJ. These samples do not establish consistent energy savings. Idle time, battery life and sustained iPhone thermals are unmeasured. The one-hit setting was chosen after examining validation traces. It needs independent evaluation.

The release gate checks used the one-hit rule. These are paired within each configuration. A matching display or commitment requires the entire ordered series to match. Each row had zero decoder time while closed.

| Weights | Closed | Nonempty shadow displays | Same displays | Same commits | Same final IDs | Edit change |
|:---|---:|---:|---:|---:|---:|---:|
| W8 + revision | 6,642 | 0 | yes | yes | 713/713 | +0 |
| W8 grouped cross¹ + revision | 6,642 | 0 | yes | yes | 713/713 | +0 |
| W6 | 6,642 | 0 | yes | yes | 713/713 | +0 |
| Mixed | 6,641 | 0 | yes | yes | 713/713 | +0 |
| W4 | 6,646 | 0 | yes | yes | 713/713 | +0 |

The release W8/Q8 run also retained arrived frontend entries for end-of-turn revision. These unpaced live times exclude revision. CPU energy compares shadow with gated replay.

| Gate | Chunks | Shadow wall ms | Gated wall ms | Gated GPU ms | CPU mJ/chunk |
|:---|---:|---:|---:|---:|---:|
| Closed | 6,642 | 3.860 / 5.526 / 6.262 | 2.128 / 2.682 / 3.064 | 1.637 / 1.769 / 1.883 | 0.986 / 0.556 |
| Open | 33,333 | 4.387 / 9.303 / 13.383 | 4.411 / 9.320 / 13.434 | 3.570 / 8.414 / 12.310 | 0.683 / 0.712 |

With one-hit gating and end-of-turn revision enabled, the W8/Q8 process peaked at 219.252 MB. FP32 preprocessing with grouped cross KV made 258 live edits and 292 after revision. Its peak of 256.361 MB exceeded the 250 MB target despite fitting in 241.091 MB for live replay alone.

#### Where the gate stayed closed

All 713 recordings had word timings from the checkpoint’s scratch GRU aligner (80 ms resolution). These retrospective estimates use the reference transcript. They cannot establish true listening or silence. An interval from the first aligned word onset through the last word includes pauses between words. The table uses W8/Q8 release traces on the same recordings, including tracing overhead. The timing columns compare the one-hit shadow and gated paths. The two-hit counts use a separate run of the default rule.

| Aligned interval | Full chunks | One hit closed | Two hits closed | Shadow wall ms | One hit wall ms | One hit GPU ms |
|:---|---:|---:|---:|---:|---:|---:|
| Before first word | 7,153 | 6,629 | 6,885 | 3.879 / 4.596 / 5.118 | 2.133 / 3.788 / 4.076 | 1.665 / 2.934 / 3.112 |
| Overlapping word span | 26,944 | 13 | 307 | 4.271 / 7.811 / 12.021 | 4.218 / 7.692 / 11.976 | 3.528 / 6.924 / 11.009 |
| After last word | 5,878 | 0 | 0 | 5.040 / 12.197 / 16.434 | 4.956 / 12.156 / 16.178 | 4.151 / 11.145 / 14.819 |

The one-hit gate stayed closed through at least one overlapping chunk on 12 recordings. The two-hit gate did so on 190. Every recording eventually had an open full chunk. Relative to the first estimated word onset, the first open arrival was 0.000 / 240.000 / 400.000 ms for one hit and 160.000 / 880.000 / 1180.800 ms for two hits. These offsets use the 320 ms arrival grid. They exclude inference and display latency.

### Same-weights end-of-turn revision

The first two rows restrict the comparison to the 679 recordings (4,347 words) within the hybrid encoder’s limit. Native greedy revision was 2.86× faster at the median. The hybrid GPU interval is unavailable because Core ML manages the encoder. The remaining rows in this table use 713 recordings without fallback. They use W8 except where labeled. The beam-three rows use the same release binary as the live comparison. Time includes the bidirectional encoder and the decoder.

Revision shares the live 252,772,352-byte W8 matrix file. It adds **zero matrix bytes** and needs a 12,288-byte raw sink prefix plus working buffers. The whole standalone W8 pack grew from 270,567,482 to 271,002,290 bytes. The 434,808 extra bytes include that prefix, a separate 421,956-byte tokenizer lookup table, archive headers and metadata.

| Setting | Wall ms | GPU ms | Peak MB | Metal MB | Edits (WER) |
|:---|---:|---:|---:|---:|---:|
| Hybrid, 679 | 152.727 / 164.510 / 169.918 | — | 383.927 | 250.249 | 238 (5.475%) |
| Native, 679 | 53.421 / 84.388 / 96.493 | 47.506 / 75.263 / 86.676 | 220.104 | 376.570 | 242 (5.567%) |
| Native greedy, FP16, 713 | 54.952 / 97.358 / 131.419 | 48.625 / 88.551 / 118.870 | 265.176 | 420.233 | 291 (6.225%) |
| Native greedy, Q8, 713 | 52.247 / 92.024 / 120.663 | 48.187 / 86.074 / 115.662 | 225.379 | 380.600 | 291 (6.225%) |
| Native beam 3, FP16, 713 | 52.351 / 93.297 / 124.574 | 49.116 / 89.165 / 120.818 | 269.976 | 424.739 | 286 (6.118%) |
| Native beam 3, Q8, 713 | 51.902 / 91.406 / 121.187 | 48.495 / 87.254 / 117.252 | 228.820 | 383.238 | 286 (6.118%) |
| Native beam 3, W6, Q8, 713 | 50.529 / 88.438 / 118.444 | 47.970 / 85.608 / 115.585 | 229.180 | 350.814 | 285 (6.096%) |
| Native beam 3, Mixed, Q8, 713 | 50.521 / 89.242 / 118.671 | 47.528 / 85.511 / 114.866 | 228.361 | 322.503 | 291 (6.225%) |
| Native beam 3, W4, Q8, 713 | 49.971 / 87.773 / 116.733 | 46.656 / 83.804 / 112.111 | 228.345 | 288.080 | 293 (6.267%) |

The combined W8/Q8 workflow runs beam three live and greedy revision at the endpoint. The W8/Q8 live pass made 259 edits. Greedy revision made 291 and beam-three revision made 286. Beam-three revision added 19–27 edits relative to the corresponding live search across all four weight settings with Q8 caches. This checkpoint did worse with either revision, so leave revision off for live accuracy. The optional pass can reuse the arrived frontend and verify the live transcript. The earlier verification path re-decoded the full turn on a miss. The current path keeps every confirmed decision.

The release verified 575 whole proposals and matched 713 of 713 ordinary greedy revisions. The remaining 138 proposals differed. The first disagreement can itself end the turn. A separate diagnostic re-decoded the same bidirectional state and confirmed all 713 sequences and log probabilities. It reused 5,042 decisions and needed 697 additional expansions on 137 recordings. The largest entry cache was 7.078 MB. Peaks in this table cover both live and revision work.

| Setting | Wall ms | GPU ms | Peak MB | Metal MB | Edits (WER) |
|:---|---:|---:|---:|---:|---:|
| Full frontend, ordinary | 54.259 / 94.901 / 125.943 | 48.526 / 87.000 / 116.043 | 236.602 | 388.448 | 291 (6.225%) |
| Reuse frontend, ordinary | 47.761 / 83.931 / 112.441 | 44.343 / 79.440 / 107.093 | 216.892 | 370.622 | 291 (6.225%) |
| Reuse frontend, verify whole draft | 40.711 / 74.416 / 102.773 | 37.437 / 69.913 / 97.574 | 222.561 | 370.622 | 291 (6.225%) |
| Reuse frontend, continue at first miss | 39.489 / 71.481 / 98.857 | 36.302 / 67.471 / 94.419 | 218.367 | 368.443 | 291 (6.225%) |

An earlier two-level live build peaked at 258.475 MB with revision enabled. The four-level diagnostic build with direct cross-cache writes peaked at 218.645 MB, observed after bidirectional encoding. Both returned the same live and revised IDs. They differ in multiple places, so the comparison cannot attribute the change to one optimization.

On the same 679 recordings as the hybrid control, the additional greedy revision after W8/Q8 live replay took 38.579 / 63.146 / 71.093 ms. This was 3.96× faster at the median than standalone hybrid revision. The comparison includes the benefit of work done during live inference. GPU time was 35.670 / 58.981 / 66.748 ms. The combined process peaked at 220.988 MB. There were 242 revision edits (+4 relative to hybrid) and 668 identical token sequences. Both modes matched the corresponding 679 trials of the full replay.

### Synthetic Medium

The seed-42 double-GELU model used 512 channels, 1,031 bins, unconstrained search and a four-token cap. These random-weight controls measure throughput and memory only. The historical protocol runs greedy before beam three. GPU times in that protocol pool 128 chunks from the two modes. The next table isolates the 64 beam-three chunks in fresh processes.

| Greedy then beam three | Beam-three wall ms | Both modes GPU ms | Peak MB | Metal MB |
|:---|---:|---:|---:|---:|
| V1 W8 | 10.609 / 11.502 / 11.623 | — | 696.010 | — |
| W8, Q8 | 8.706 / 12.226 / 12.995 | 13.882 / 17.891 / 18.071 | 223.561 | 916.472 |
| W6, Q8 | 8.139 / 11.589 / 12.032 | 13.080 / 16.359 / 16.750 | 224.544 | 817.594 |
| Mixed, Q8 | 7.883 / 11.113 / 11.422 | 12.223 / 15.553 / 16.450 | 224.790 | 716.931 |
| V1 W4 | 10.420 / 11.182 / 11.288 | — | 695.863 | — |
| W4, Q8 | 7.673 / 10.314 / 10.756 | 11.378 / 14.304 / 14.813 | 224.953 | 622.543 |

| Setting | Wall ms | GPU ms | Peak MB | Metal MB |
|:---|---:|---:|---:|---:|
| V1 metered W8, FP16 | 11.900 / 13.103 / 60.082 | 10.837 / 12.005 / 14.854 | 683.542 | 1343.881 |
| W8, Q8 | 8.758 / 12.498 / 79.190 | 8.006 / 11.714 / 15.670 | 223.545 | 915.390 |
| W6, Q8 | 8.291 / 11.972 / 66.605 | 7.504 / 10.685 / 13.773 | 224.298 | 816.513 |
| Mixed, Q8 | 8.067 / 11.190 / 58.910 | 7.242 / 10.305 / 13.200 | 224.511 | 715.850 |
| W4, Q8 | 7.679 / 10.423 / 50.883 | 6.974 / 9.585 / 12.496 | 224.232 | 621.462 |

The single beam-only W8/Q8 run had a higher p99 than V1. Four more traced runs per setting started new processes in interleaved order. In all 12 runs the first chunk was the slowest. These are the ranges across runs. The tables above include startup. The last column below isolates the other 63 chunks. Time outside the command buffer’s GPU interval includes host and driver work. The trace cannot assign it to a specific cause.

| Fresh process | First wall ms | First GPU ms | All 64 p99 ms | Remaining 63 p99 ms |
|:---|---:|---:|---:|---:|
| V1 W8 | 187.245–196.442 | 18.537–20.011 | 78.011–81.235 | 12.435–13.863 |
| W8, Q8 | 176.220–189.334 | 18.581–18.932 | 72.938–77.413 | 11.647–12.876 |
| W4, Q8 | 86.258–132.979 | 13.968–18.012 | 38.743–56.078 | 10.643–11.687 |

At the 2,556-bin limit, a separate 256-channel, single-GELU Medium W8 replay peaked at 623.216 MB with FP16 caches and 375.490 MB with Q8. Q8 wall time was 9.583 / 12.574 / 15.314 ms. On the 1,031-bin fixture a separate 20-repeat FP16-cache profile measured 143.337 ms median GPU encoder time and 161.244 ms median turn time for revision.

A second 512-channel stress test extended the identical first 1,031 synthetic frames to 2,556, using the same weight blobs. Each fresh process measured 159 full chunks. The last two runs permit up to 48 decoder tokens. The joint run retains frontend entries and includes the peak during a single revision of 632.028 ms. Live percentiles exclude the revision. These measurements cover this synthetic input and its actual search lengths.

| Full source window | Token cap | Live wall ms | Live GPU ms | Peak MB | Metal MB |
|:---|---:|---:|---:|---:|---:|
| W8, FP16, beam 3 | 4 | 10.737 / 12.977 / 14.717 | 10.071 / 12.063 / 14.115 | 611.387 | 1303.052 |
| W8, Q8, beam 3 | 4 | 9.329 / 11.677 / 13.392 | 8.704 / 11.023 / 12.806 | 366.462 | 1058.128 |
| W4, Q8, beam 3 | 4 | 8.302 / 10.668 / 12.855 | 7.563 / 9.929 / 12.076 | 367.314 | 764.199 |
| W8, Q8, beam 3 + revision | 48 | 9.928 / 15.561 / 17.592 | 9.139 / 14.969 / 17.008 | 386.582 | 1075.298 |
| W8, Q8, beam 8 | 48 | 18.682 / 20.674 / 21.674 | 17.923 / 20.068 / 20.763 | 387.794 | 1076.691 |

At 1,031 bins, the encoder and cross caches together reserved 116,785,472 bytes for 1,152 positions. At 2,556 bins, they reserved 259,522,880 bytes for 2,560 positions, including the two page tables. The FP16 pair at the same capacity used 503,316,800 bytes. The full-window revision above used one prompt and 47 expansions, totaling 2,500,208,984,064 useful FLOPs for the turn.

The release also ran standalone greedy revision and a separate 20-repeat warm probe on this fixture. Each repeat required the same IDs and log probabilities. The first turn is a single observation. Its GPU time includes the decoder.

| Revision | First peak MB | First wall ms | First GPU ms | Warm encoder GPU ms | Warm turn wall ms |
|:---|---:|---:|---:|---:|---:|
| W8, FP16 | 273.843 | 263.700 | 162.533 | 139.951 / 140.224 / 140.340 | 154.706 / 155.075 / 155.101 |
| W8, Q8 | 218.695 | 261.430 | 164.720 | 140.483 / 140.730 / 140.773 | 154.267 / 154.728 / 154.735 |
| W6, Q8 | 218.613 | 243.544 | 161.537 | 141.429 / 141.870 / 142.083 | 154.147 / 154.837 / 154.867 |
| Mixed, Q8 | 218.793 | 233.200 | 160.319 | 140.949 / 143.549 / 144.374 | 152.884 / 155.443 / 156.187 |
| W4, Q8 | 218.531 | 221.849 | 159.236 | 140.727 / 141.408 / 141.609 | 151.880 / 152.499 / 152.592 |

For W8/Q8, the Medium encoder and cross projection account for 880,970,056,704 of 885,428,339,712 useful FLOPs. They took 140.483 ms of GPU time at the warm median, or 6.27 useful TFLOP/s. Completing this entire turn in 55 ms would require 16.10 useful TFLOP/s including decoder and host time. A median Small W8/Q8 greedy revision needs 229,544,030,208 useful FLOPs, equivalent to 9.18 useful TFLOP/s at a 25 ms deadline.

### Causality and numerical checks

Live lookahead is **0.000 ms** at prepared inputs. The complete 32-frame FP64 check returned a maximum future derivative of **0.00000000** across 195,035,136 trained T15 Small entries, 65,011,712 synthetic T12 Base entries and 260,046,848 synthetic T15 Medium entries. Seeded projections at 744 cuts across all 24 synthetic geometries also returned zero. The GPU future-perturbation maximum was exactly zero. On the grouped-cross release build that included 39,261,048 prompt logits and 339,760,512 cache bytes across 757 boundaries.

Each row compares 713 Metal endpoints against PyTorch with the corresponding folded weights, preprocessing and KV format. Live and revision maxima cover hidden states and forced logits, including the direct `bidirectional=True` encoder check. The minimum cosine is over those endpoint comparisons. The next columns count changes in the blank winner, the 0.5 blank threshold and the 0.35 nonblank threshold per bin. The last two columns count distinct recordings. The first counts any live or revision tensor above 0.05 maximum absolute error, below 0.99999 cosine, or with a different CTC blank winner. The second also checks RMSE, blank probability error, token IDs and future response. Greedy and beam-three endpoints cover all 713 recordings. The beam-eight spot check covers the first recording.

| Weight / cache | Live max | Revision max | Min cosine | Blank changes | 0.5 changes | 0.35 changes | Tensor or blank failures | Any failure |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| W8 / FP16 | 0.008512 | 0.003365 | 0.999999964 | 0 | 1 | 0 | 0 | 0 |
| W8 / FP16¹ | 0.040886 | 0.003245 | 0.999999978 | 0 | 0 | 2 | 0 | 0 |
| W8 / FP16¹, reuse | 0.040886 | 0.002865 | 0.999999975 | 0 | 0 | 2 | 0 | 0 |
| W8 / Q8 cross | 0.022016 | 0.007952 | 0.999999733 | 0 | 1 | 0 | 0 | 3 |
| W8 / Q8 cross¹ | 0.040886 | 0.009023 | 0.999999930 | 0 | 0 | 2 | 0 | 1 |
| W8 / grouped cross¹ | 0.040886 | 0.005812 | 0.999999913 | 0 | 0 | 2 | 0 | 0 |
| W8 / Q11 | 0.039133 | 0.016991 | 0.999999532 | 0 | 1 | 2 | 0 | 5 |
| W8 / Q11¹ | 0.035386 | 0.013517 | 0.999999723 | 0 | 0 | 0 | 0 | 1 |
| W8 / Q8 | 0.156826 | 0.121240 | 0.999970073 | 4 | 2 | 4 | 104 | 689 |
| W6 / FP16 | 0.009947 | 0.008174 | 0.999999979 | 0 | 0 | 0 | 0 | 0 |
| W6 / Q8 | 0.208636 | 0.112700 | 0.999948381 | 4 | 4 | 6 | 101 | 678 |
| Mixed / FP16 | 0.026070 | 0.014516 | 0.999999743 | 0 | 0 | 0 | 0 | 1 |
| Mixed / Q8 | 0.151899 | 0.064113 | 0.999973140 | 4 | 2 | 3 | 90 | 685 |
| W4 / FP16 | 0.009453 | 0.006841 | 0.999999978 | 0 | 0 | 0 | 0 | 0 |
| W4 / Q8 | 0.267518 | 0.087304 | 0.999976669 | 3 | 3 | 2 | 118 | 681 |

With FP32 preprocessing and grouped cross KV, the original bidirectional checkpoint comparison had maximum absolute error 0.001318. Its live blank winner agreed on all 662,674 bins. 660,447 blank probabilities were bit-identical. The deployed FP16 smoothing and day maps matched the corresponding packaged reference but produced a maximum 0.244601 difference from the original preprocessing. All-cache Q8 missed the numerical target and changed 4 blank winners, despite the small WER delta. Of 689 failed W8/Q8 endpoints, 104 violated the absolute error, cosine or blank-winner requirements. Another 547 failed solely on RMSE. The remaining 38 had a blank probability or search error, sometimes alongside an RMSE miss. Across all 713, blank probability error exceeded 0.002 on 43 recordings and exact search decisions differed at 2 endpoints.

Changing the Metal cache itself from FP16 to all-cache Q8 changed 17 blank winners, 9 decisions at 0.5 and 13 nonblank decisions at 0.35. The maximum hidden and logit differences were 0.877020 and 0.699010. With FP32 preprocessing, changing just the decoder cross KV to grouped Q8 preserved all 508,933,632 live encoder values and all 662,674 blank probabilities bit for bit. Against Metal FP16 caches, grouped cross changed forced logits by up to 0.176995 with minimum cosine 0.999988978. The passing PyTorch comparison above uses the same grouped quantization on both sides.

Reusing the arrived FP32 frontend with FP16 caches matched fresh GPU revision tokens on 713/713 trials. The largest absolute differences were 0.000963 for encoder states and 0.003139 for forced logits. Compared with the bidirectional PyTorch encoder using the original day maps, the maximum error was 0.001608.

The FP32/Q11 control met the absolute and cosine limits, matched every blank winner and matched all 713 beam-three and revision endpoint outputs. Its one greedy disagreement remains a failed endpoint.

A separate full streaming-policy replay compared final W8 IDs to PyTorch, including commitment decisions. Matches were FP16 713/713, Q8 712/713, Q11 712/713, Q8 cross 712/713, grouped cross¹ 713/713. These results are distinct from the forced endpoint comparisons. A train-calibrated pack loaded the fitted coefficients and passed 16/16 endpoint checks. Its final beam-three IDs matched PyTorch on 16/16 recordings.

The FP16 KV comparison to V1 matched all 508,933,632 hidden values, 258,853,224 forced logits and 662,674 blank probabilities. Removing the 1,605 suppressed scores from the denominator changed all 4,991 log normalizers by more than 1e-6. The largest log-probability shift was 0.050503. The classifier keeps this mass.

**Binary repeatability.** The release probes and earlier V2 probes agreed on all 713 live outputs, revision encoder values and revision decisions in each of 5 W8 settings. The strict byte comparison returned a difference for 4 settings. For each of these, three recordings changed only the forced revision logits. They were the only ones where the earlier cross projection used its vector reduction for a final tile of three or five rows. The fused projection uses the matrix reduction throughout. The grouped-cross comparison used fused projections on both sides and matched every tensor.

A separate control disabled only the fused projection and reran those three inputs and two unaffected ones. Across all five settings the maximum absolute logit change was 0.000775337. The selected tokens and transcripts did not change. The PyTorch table above uses independent full-cohort comparisons for the five release settings.

The 96 synthetic cases cover both GELU modes, both causal frontends, 256 and 512 channels, and Base, Small and Medium. All had zero blank-class changes and zero future response. The release matrix checked 224,052,480 prompt logits and 2,534,768,640 live cache bytes over 4,320 separate perturbation boundaries. The worst endpoint absolute error was 0.0126544 and the lowest cosine was 0.999994566. Endpoint failures by cache were FP16 0/24, Q8 2/24, Q11 0/24, grouped cross 0/24.

The two mismatches were on 256-channel double-GELU inputs. Medium `frame_ln` changed a revision decision with a PyTorch margin of 0.00390625. Small `frame_ln_stationary` changed a live greedy decision with a margin of 0.001953125. In the earlier three-cache sweep, one Q8 greedy mismatch and two Q11 revision mismatches occurred at one FP16 logit step (0.001953125). A separate 2,556-bin T12 Q8 Medium case changed a revision token at a PyTorch tie. The checks count these as failures.

### Build checks

The full and replay-only arm64 iOS Release builds passed the public API scan. A second build checked the Metal integration against app commit `84f2f91`. Mac and iOS Simulator replays matched on 4 modes with mixed weights and Q8 caches. The focused Python suites passed 233 tests on Transformers 4.48.2 and 232 on 5.20.1, with 1 skip in the latter environment because coremltools was unavailable there. The separate calibration compatibility suite passed 76 tests. No physical iPhone was benchmarked for V2.

## Archived V1 measurements on M5 Pro

All timing entries below are milliseconds in **p50 / p95 / p99** order. The [full numerical record](benchmarks.json) includes sample counts, hashes, individual GPU execution distributions, per-mode edit totals and process footprint. Runs used an arm64 Release build on a 48 GB M5 Pro, macOS 27.3, Xcode 27.2. No external language model was used. The Core ML runs requested `CPU_AND_NE`. Both engines used the same T15 validation recordings, day maps, 24-bin flush, 48-token cap and `confla3_075_hyst015` display policy unless specified below.

### Small v3-Stat, full validation cohort

All 713 recordings from 41 days used the same prepared FP32 signals and 4,675 reference words. The first 64 recordings matched the smaller export byte for byte. The checkpoint stayed frozen throughout replay. For each beam width there were 39,975 nonfinal full chunks. The timings measure computation, excluding the time to collect 16 input bins.

| Operation | Core ML W8 | Metal W8 | Speedup by percentile | Hybrid W8 | Metal W4 |
|---|---:|---:|---:|---:|---:|
| Causal encoder | 6.630 / 6.710 / 7.180 | 2.007 / 2.291 / 2.796 | 3.30× / 2.93× / 2.57× | 6.813 / 7.092 / 7.386 | 1.954 / 2.199 / 2.662 |
| Greedy step | 3.838 / 3.877 / 3.932 | 1.379 / 1.545 / 1.642 | 2.78× / 2.51× / 2.40× | 1.424 / 2.475 / 2.640 | 1.316 / 1.487 / 1.585 |
| Beam-3 step | 5.153 / 5.212 / 5.306 | 1.464 / 1.629 / 1.730 | 3.52× / 3.20× / 3.07× | 1.534 / 2.583 / 2.737 | 1.401 / 1.569 / 1.671 |
| Full beam-3 chunk | 20.784 / 47.638 / 74.697 | 5.145 / 12.436 / 17.399 | 4.04× / 3.83× / 4.29× | 12.058 / 17.883 / 22.620 | 4.980 / 12.173 / 17.359 |

| Model | Greedy errors | Beam-3 errors | Beam-3 full chunk | Peak MB | Arrivals over 320 ms |
|---|---:|---:|---:|---:|---:|
| Core ML W8 | 265 (5.67%) | 256 (5.48%) | 20.784 / 47.638 / 74.697 | 487.999 | 0 |
| Hybrid W8 | 263 (5.63%) | 254 (5.43%) | 12.058 / 17.883 / 22.620 | 357.942 | 0 |
| Metal FP16 | 267 (5.71%) | 261 (5.58%) | 6.313 / 15.718 / 22.121 | 333.694 | 0 |
| Metal W8 | 269 (5.75%) | 260 (5.56%) | 5.145 / 12.436 / 17.399 | 349.849 | 0 |
| Metal W6 | 270 (5.78%) | 260 (5.56%) | 5.156 / 12.457 / 18.014 | 330.532 | 0 |
| Metal W4 | 287 (6.14%) | 276 (5.90%) | 4.980 / 12.173 / 17.359 | 348.718 | 0 |

W6 saved 32,423,936 bytes of weights compared with W8 at nearly the same median latency. The lower measured FP16 process peak here does not imply a smaller model. The OS can reclaim file-backed pages and the observed peak varies between runs. Metal allocated 719,028,224 bytes for FP16 versus 469,172,224 for W8.

The next table pairs individual beam-3 outputs. Positive differences mean the second engine made more errors. Intervals resample complete recording days with replacement in 10,000 draws using seed 42, pooling edit and reference-word counts per draw. These descriptive validation intervals do not establish equivalence.

| Comparison | Exact IDs | Improved / tied / worse | Edit difference | WER difference in pp [95% interval] |
|---|---:|---:|---:|---:|
| Core ML to Metal W8 | 699/713 | 4 / 703 / 6 | +4 | +0.086 [-0.094, +0.320] |
| Core ML to hybrid W8 | 710/713 | 2 / 711 / 0 | -2 | -0.043 [-0.105, +0.000] |
| Metal W8 to W4 | 649/713 | 17 / 668 / 28 | +16 | +0.342 [+0.021, +0.664] |
| Metal W8 to W6 | 695/713 | 8 / 697 / 8 | 0 | 0.000 [-0.134, +0.133] |
| Metal W8 to FP16 | 699/713 | 5 / 702 / 6 | +1 | +0.021 [-0.122, +0.158] |

With Metal W8, beam 8 made 259 word errors (5.54% WER), one fewer than beam 3. It matched the beam-3 IDs on 711/713 recordings. Beam-8 steps measured 1.970 / 2.160 / 2.287 ms and complete live chunks measured 5.699 / 15.570 / 22.288 ms. The process peaked at 366.757 MB.

### Small v3-Stat, 64 recordings and 417 reference words

The original replay agreed with the archived Core ML report on all 128 outputs. The first profile identified cross-KV ingest at 2.562 ms and prompt evaluation at 6.251 ms, in addition to the encoder and individual decoder steps. Metal includes cross-KV ingest in its encoder measurement and GPU selection in its decode measurements. The legacy Core ML step timer excludes external CPU selection. **Full chunk** measures the entire update including search, forced scoring when needed and display changes, excluding waits, final arrivals and incomplete chunks. There were 3,597 such arrivals per beam width. Decoder step counts depend on predictions.

| Operation | Core ML W8 | Metal W8 | Speedup by percentile | Hybrid W8 | Metal W4 |
|---|---:|---:|---:|---:|---:|
| Causal encoder | 6.745 / 8.243 / 9.215 | 1.981 / 2.273 / 2.600 | 3.40× / 3.63× / 3.54× | 6.809 / 7.090 / 7.496 | 1.949 / 2.227 / 2.551 |
| Greedy step | 3.948 / 4.140 / 4.388 | 1.382 / 1.634 / 1.694 | 2.86× / 2.53× / 2.59× | 1.607 / 2.534 / 2.688 | 1.310 / 1.563 / 1.630 |
| Beam-3 step | 5.229 / 5.364 / 5.463 | 1.459 / 1.714 / 1.781 | 3.59× / 3.13× / 3.07× | 1.621 / 2.589 / 2.753 | 1.395 / 1.644 / 1.714 |
| Full beam-3 chunk | 20.960 / 41.990 / 75.700 | 5.077 / 10.760 / 18.899 | 4.13× / 3.90× / 4.01× | 11.837 / 16.195 / 24.024 | 4.954 / 10.899 / 21.262 |

W8 Metal prefill took 1.454 / 2.090 / 2.217 ms. At beam 8 the step took 1.970 / 2.283 / 2.374 ms and the full chunk 5.636 / 13.256 / 22.720 ms. Beam 8 had 22 edits. In the isolated 30-sample vocabulary microbenchmark, fusion reduced the W8 beam-8 median from 301.46 to 272.11 µs. For beam 3 the medians were 167.69 and 168.39 µs. The end-to-end improvement includes the change in cache management, encoder, prefill and search.

With 320 ms pacing on the first four recordings, the 218 full beam-3 chunks took 41.546 / 51.291 / 53.676 ms on Core ML, 16.356 / 20.145 / 23.323 ms on Metal and 29.848 / 33.889 / 35.273 ms on hybrid. The paced encoder alone was slower at the median on Metal (8.744 vs 7.469 ms). A repeat gave unpaced W8 chunk medians of 20.771 and 5.091 ms and paced medians of 42.146 and 16.352 ms for Core ML and Metal respectively.

The repeat used public Mach task accounting. Beam-3 CPU energy per arrival was 5.527 / 1.727 / 2.161 mJ for Core ML / Metal / hybrid unpaced, and 1.184 / 0.419 / 0.533 mJ paced. On the 713-recording unpaced replay the three readings were 5.981 / 1.693 / 2.208 mJ. The counter covers the replay window, including paced waiting, and excludes model loading. [Apple's task accounting](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/kern/task.c#L6402) uses a [CPU energy counter](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/kern/recount.h#L131). **Device power, GPU energy and Neural Engine energy remain unmeasured.** Missing counters are omitted.

### Other geometries

The earlier Base checkpoint had day maps for 47 of the 64 recordings. Both W8 engines made 16 beam-3 errors in those 307 words, with identical IDs on 45 recordings. The 2,540 measured chunks took 8.230 / 19.192 / 30.028 ms on Core ML and 2.569 / 6.505 / 10.871 ms on Metal. The Metal W4 run made 19 errors.

Medium is a **synthetic throughput and memory check** on 24 layers per stack, 16 heads, width 1,024, FFN width 4,096, 2,560 source positions and a 51,864-entry head. A 1,031-bin generated recording yielded 64 full beam-3 chunks. All runs used four tokens and an unconstrained display. The weights are random. No Medium accuracy inference follows.

| Medium operation | Core ML W8 | Metal W8 | Core ML W4 linear | Metal W4 |
|---|---:|---:|---:|---:|
| Causal encoder | 18.218 / 20.641 / 25.932 | 4.267 / 4.676 / 5.118 | 18.203 / 18.611 / 32.580 | 4.384 / 4.763 / 4.842 |
| Greedy step | 9.908 / 10.230 / 10.276 | 3.044 / 3.296 / 3.336 | 9.775 / 9.959 / 10.060 | 2.868 / 3.089 / 3.112 |
| Beam-3 step | 13.562 / 13.742 / 15.481 | 3.226 / 3.473 / 3.526 | 13.655 / 13.884 / 15.896 | 3.040 / 3.264 / 3.485 |
| Full beam-3 chunk | 56.448 / 57.369 / 67.736 | 10.645 / 11.548 / 11.715 | 56.948 / 57.949 / 78.300 | 10.386 / 11.201 / 11.356 |

### Storage and process memory

These are exact logical bytes in the source bundles. They include the required weights and sidecars, excluding the app, compiled artifacts and recording data. Peak process footprint is the OS physical ledger in decimal MB from the 64-recording Small run or the synthetic Medium run. The ledger and the Metal allocation can account for shared and file-backed pages differently. Do not add them.

| Model | Core ML bytes | Metal bytes | Core ML peak MB | Metal peak MB | Metal allocated bytes |
|---|---:|---:|---:|---:|---:|
| Small W8 | 274,063,308 | 270,567,482 | 509.920 | 342.820 | 469,172,224 |
| Small W4 | 148,602,822 | 175,408,931 | 515.589 | 342.689 | 374,013,952 |
| Medium W8 | 800,450,337 | 797,239,885 | 887.769 | 696.010 | 1,343,881,216 |
| Medium W4 | 410,362,956 | 502,261,693 | 949.290 | 695.863 | 1,048,903,680 |

Hybrid Small W8 peaked at 325.994 MB. The original archived W8 process measured about 433 MB. The 509.920 MB value above is from the matched fresh run. Small Metal weight bytes were 502,628,352 for FP16, 252,772,352 for W8, 220,348,416 for W6 and 157,614,080 for W4. Medium W8 and W4 used 784,384,000 and 489,406,464 weight bytes. W4 reduces Metal allocation and file size substantially, with little change in measured process peak. Its per-group scale and offset add four bytes per 32 weights and make this pack larger than Core ML's per-row W4 linear export.

On the trained 64-recording subset, Core ML W4 linear made 142 beam-3 edits and Metal W4 made 23. Different quantizers and resulting search lengths make a direct speedup claim misleading. The small latency benefit of Metal W4 over Metal W8 also came with a larger p99.

### Numerical agreement and causality

The independent W8 PyTorch **streaming** replay matched final Metal IDs on all 713 greedy and 713 beam-3 recordings. It evaluated the display policy at every arrival and checked the resulting final IDs. On the smaller 64-recording replay, all four quantizers matched all 512 corresponding streaming outputs. Neither check asserts bitwise agreement of hidden state or identical intermediate displays.

On the first 64 validation recordings, each format was checked against its independently materialized PyTorch reference. There were 448 forced decoder rows and 23,235,072 logits per format. All 512 endpoint predictions matched exactly across greedy and beam 3. The largest CTC blank-probability difference was 0.0004883. Minimum logit cosine exceeded 0.99999998.

| Format | Largest absolute logit error | Largest endpoint RMSE | Largest hidden-state error |
|---|---:|---:|---:|
| FP16 | 0.002151 | 0.000885 | 0.009110 |
| W8 | 0.002382 | 0.000634 | 0.004009 |
| W6 | 0.002460 | 0.000750 | 0.003700 |
| W4 | 0.003550 | 0.000973 | 0.005745 |

**The original Core ML implementation gives different logits.** For the same 448 forced contexts, Core ML and Metal W8 picked the same raw argmax 442 times. RMSE was 0.18917, with maximum absolute difference 1.09376. Greedy endpoint IDs agreed on 60/64 recordings and beam 3 on 59/64. The hybrid matched 445 argmaxes, 61 greedy and 63 beam-3 endpoints. These endpoint checks decode afresh after the final flush. They do not apply streaming commitments.

For CTC, hybrid reproduced all 59,632 Core ML blank probabilities exactly. Pure Metal W8 had RMSE 0.03238 versus Core ML, maximum difference 0.99985, and 148 frame decisions changed at a diagnostic threshold of 0.5. The independent PyTorch W8 reference agreed with Metal within 0.000489. A single frame threshold is only a diagnostic. Recheck any CTC-dependent endpoint policy before changing its encoder.

For the original Core ML W8 vs Metal W8 **streaming** comparison, exact ID agreement was 59/64 for greedy and 60/64 for beam 3. Each engine made 25 greedy and 22 beam-3 errors. One beam-3 recording improved and one worsened. The paired WER difference was 0.00 percentage points with a descriptive 95% interval of −0.73 to +0.63. Hybrid matched Core ML on 62/64 and 63/64 respectively. It made 23 and 21 errors. Cross-backend numerical differences can change individual predictions even at equal edit totals.

The model uses zero lookahead on prepared inputs. A non-vacuous FP64 PyTorch derivative check at six boundaries returned **0.00000000** for future frames. On the GPU, changing the suffix of a chunk left earlier outputs exactly unchanged at 30 cuts spanning startup and a warm state. A short-cache fixture also crossed eviction, for 45 cuts. These are sampled checks. They say nothing about how the original signals were normalized upstream or whether a clinical system can detect endpoints autonomously.

In a separate stress probe, appending 470 silent bins to the longest validation recording produced 2,639 bins. This exceeded the 2,556 neural slots available after reserving four sinks. W8 and W4 both matched PyTorch greedy, beam-3 and beam-8 IDs after wraparound. Maximum logit discrepancies were 0.001366 and 0.000538. A 127-position prompt exercised a 17-token forced tail plus WAIT across three projection batches. The largest mean-score discrepancy was below 0.000003. This extended probe contributed no words to WER.

### Build and test record

- The macOS 15 arm64 CLI passed 215 CPU checks across 33 bundle variants. The generated test matrix passed all 12 cases and 540 future perturbations. A separate 25-endpoint matrix also matched PyTorch beam 8. Selected runs with both Metal API and shader validation enabled reported no faults.
- The original iOS app, the app with Metal enabled and the dedicated validation target built for generic iOS 18 arm64 in Release with zero errors. Xcode reported skipped App Intents metadata extraction. On the iOS 26.4 simulator, greedy, beam 3 and beam 8 matched the Mac for a generated fixture and a trained Small recording.
- All 75 focused Python tests passed on Transformers 4.48.2. The Transformers 5.20.1 environment passed 74 and skipped Core ML conversion. The full pinned suite passed 1,784 tests with 38 skips and three failures. Those same three failed on the unchanged starting commit `9930442`. They concern legacy optimizer bit equality and two pseudo-label WER assertions. They passed individually on the second environment. A separate exploratory full run there was incomplete due to dependency and API differences (1,344 passed, 82 skipped, 15 failed and 12 errors).

The phone evidence is historical. The archived 7.246 ms encoder and 7.687 ms decoder medians came from a synthetic Small checkpoint (`a4e826e3`). The 28.528 ms unpaced and 48.550 ms paced full-chunk medians came from an earlier trained Small checkpoint (`3090bbb9`). Its 64-recording process peak was 2,186.51 MB. The v3-Stat run uses `14a16edd`. No paired iPhone latency, memory or energy improvement has yet been measured.
