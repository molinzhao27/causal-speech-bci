# SIRLOIN on Apple GPUs

For the trained T15 v3-Stat Small checkpoint, **W8 Metal cut median beam-3 chunk time from 20.784 to 5.145 ms on the M5 Pro** over 713 validation recordings. Peak process memory fell from 488.0 to 349.8 MB. Beam-3 WER rose from 5.48% to 5.56% (four extra edits in 4,675 words). At real-time pacing on four recordings the corresponding medians were 41.55 and 16.36 ms. The paired iPhone19,3 was unavailable. These measurements apply to the Mac.

Use W8 first. The groupwise W4 file saves 95,158,272 weight bytes over Metal W8 on Small, but gave 16 extra beam-3 word errors. Choose the hybrid export if the application needs the optional bidirectional revision pass or the original Core ML encoder's CTC probabilities. The hybrid median was 12.058 ms with 5.43% beam-3 WER. The causal path has zero model lookahead. A 16-bin arrival still takes 320 ms to accumulate at 50 Hz.

## Build and run

Use the repository's Python environment with PyTorch and Transformers 4.48.2, and Xcode with the Metal toolchain. Core ML conversion also needs coremltools. Run from the repository root. Keep the checkpoint, recordings, per-trial reports and raw probes outside version control. Only the aggregate [measurements](benchmarks.json) are part of this kit.

```bash
kit=mobile/iphone_causal_bci
verify="$kit/Verification"
cli="$verify/build/Replay"
src=results/paper1/preflight_coreml_v3_stat_w8
corpus="$src/corpora/64val/iphone_benchmark_bundle.json"
ck=checkpoints/sirloin_v3_stationary_rehearsal_s2_nokd_t15aug_small_s42
work="$(mktemp -d)"
"$verify/build.sh"
python scripts/export_sirloin_metal_pack.py --val-only --checkpoint-dir "$ck" \
  --out "$work/w8" --quant w8
python scripts/export_sirloin_metal_pack.py --val-only --checkpoint-dir "$ck" \
  --out "$work/hybrid" --quant w8 --hybrid-encoder "$src"
"$cli" --val-only --self-test "$src" "$work/w8" "$work/hybrid"
```

For a new dual-mode checkpoint, replace `--hybrid-encoder "$src"` with `--build-hybrid-encoder w8` to build only the two Core ML encoder functions. The decoder can use `--quant fp16`, `w8`, `w6` or `w4` independently. Standalone Metal export and the CPU bit-layout tests work without coremltools.

For queued Mac measurements on this project, run the following replay commands in a job submitted through `gq submit --on mac --gpu --project bit`. Use the same mode order, token budget, policy, corpus and pacing for both processes.

```bash
replay() {
  "$cli" --val-only --v2d "$1" --corpus "$corpus" --compute CPU_AND_NE \
    --skip-plans --modes greedy,beam3 --out "$2"
}
replay "$src" "$work/before.json"
replay "$work/w8" "$work/after.json"
replay "$work/hybrid" "$work/hybrid.json"
python "$verify/compare_metal.py" --val-only --before "$work/before.json" \
  --after "$work/after.json" --before-pack "$src" --after-pack "$work/w8" \
  --out "$work/paired.json"
```

Add `--paced` to measure repeated cold arrivals. Select `--modes beam8` on a Metal decoder for a separate wide-beam sweep. The Swift API supports every integer width from 1 to 8. `--steps-per-submission 1` is the default. Values 2–8 group successive expansions after the initial prompt. Early completion suppresses later kernels in the group. The benchmark reports the wall time of each grouped submission under `decode_batch` and counts the actual autoregressive steps separately. The default preserves per-step timings and avoids extra work after short hypotheses stop.

### iOS 18 and later

```bash
"$verify/build_metal_ios.sh" --replay-only
# Sign and install the generated Release app on the selected phone first.
V2D_DEVICE="$device" V2D_REPLAY_ONLY=1 V2D_SKIP_PLANS=1 "$verify/run_on_iphone.sh" --val-only \
  "$work/w8" "$(dirname "$corpus")" "$work/iphone.json" CPU_AND_NE 1 greedy,beam3 1
```

The [replay-only build](ReplayOnly.yml) generates `Verification/build/ios-replay/CausalBCIBench.xcodeproj`. It uses the same app entry point with `--autorun-v2d` in its own `org.bitexperiments.SirloinValidation` container. Launch it through the transfer tool. It omits the legacy demo recordings and models. The unsigned arm64 app measured 2,521,194 bytes, versus 276,550,967 bytes including the legacy demo. Both exclude any packs and recordings transferred later.

The [full app overlay](project.yml) builds in `Verification/build/ios` if you omit `--replay-only`. It needs the original app's Resources directory. Set `SIRLOIN_RESOURCES` if those local files are missing from this checkout. Omit `V2D_REPLAY_ONLY` to target the original app identifier. Both builds compile the current App sources and shaders. Generic builds disable signing. For a signed run, select your development team in the generated project.

The transfer tool verifies the validation index, days, file sizes and packed digests before any device I/O. It copies only the recordings listed in the validation manifest. **It replaces the selected app's `Documents/V2dHostReplay` directory, terminates any existing instance, launches one replay and retrieves a fresh completed report.** Run it with one selected phone at a time. Use identical flags, corpus and app build for paired runs. Set the pacing argument to `0` for throughput or `1` for 320 ms arrivals.

The overlay sets `SIRLOIN_METAL` and Metal 3.0 with safe math. The original project can still run schema 1 and 2 Core ML bundles. A schema 3 bundle requires the Metal build. Existing `CausalStreamingEngine.V2d` clients select the implementation by loading the bundle. Use `reset(day:)`, optional `setDayAffineOverride`, `append` and `decode` as before. Only the hybrid and original Core ML packs have a separate `beginRevision` / `endRevision` pass. That pass is acausal and excluded from live latency. No view or older non-v2d playback route is changed.

## Verification

Run `"$verify/check_metal.sh" --val-only` for the generated fixtures without any downloaded model or signal data. Add `--simulator` for both an arm64 device build and an installed iOS Simulator run. Set `PYTHON` to the project interpreter if needed. The simulator check creates, boots and deletes its own temporary iPhone 17 Pro on iOS 26.4. Override `SIRLOIN_SIM_TYPE` and `SIRLOIN_SIM_RUNTIME` with installed CoreSimulator identifiers for another configuration. Use the Mac GPU queue for the full check.

The static gate checks authored Swift and Metal code, linked frameworks and undefined Mach-O symbols for private accelerator APIs and direct runtime lookups. It permits Swift runtime linkage of `dlsym`. This check cannot guarantee App Store acceptance.

```bash
"$cli" --val-only --v2d "$work/w8" --corpus "$corpus" --probe-bins 0 \
  --probe-trials 64 --profile-kernels 30 --out "$work/probes"
"$cli" --val-only --v2d "$src" --corpus "$corpus" --probe-bins 0 \
  --probe-trials 64 --compute CPU_AND_NE --out "$work/coreml-probes"
python "$verify/compare_metal.py" --val-only --before "$work/before.json" \
  --after "$work/after.json" --before-pack "$src" --after-pack "$work/w8" \
  --before-probes "$work/coreml-probes" --after-probes "$work/probes" --out "$work/numerics.json"
python "$verify/metal_parity.py" --val-only --checkpoint-dir "$ck" \
  --corpus "$corpus" --probe "$work/probes" --check-beam8
python "$verify/metal_parity.py" --val-only --checkpoint-dir "$ck" \
  --corpus "$corpus" --probe "$work/probes" --jacobian
python "$verify/metal_streaming_reference.py" --val-only --checkpoint-dir "$ck" \
  --pack "$work/w8" --corpus "$corpus" --report "$work/after.json" --out "$work/reference.jsonl"
python -m pytest -q tests/test_coreml_ane_metal.py tests/test_sirloin_metal_verification.py
```

The first probe includes 35 controlled search cases, grouped and individual submissions at widths 1–8, independent forced-tail scores, and future perturbations at startup and after a warm chunk. A short-cache fixture additionally tests eviction. Hybrid checks inspect the projected cross KV and CTC probabilities and compare interactive revisions with a separate revision-only run. Only the verification CLI reads out full logits. Each endpoint saves a shared prompt and two three-beam steps with duplicated and reordered parents. The optional beam-8 check replays every prefix from scratch for each captured wide endpoint.

The PyTorch reference starts from the checkpoint, folds LoRA, independently simulates the quantizer and uses FP16 KV and classification boundaries with FP32 internal arithmetic. Its dense causal mask uses absolute positions. Logit and hidden-state checks require maximum absolute error ≤ 0.05 and RMSE ≤ 0.005. Logit cosine must reach 0.99999 and CTC blank probabilities must agree within 0.002. Greedy and beam-3 IDs must match exactly. The separate streaming test applies the repository's confidence and revision policy at each arrival. It compares final IDs for each trial and mode. Agreement with the quantized reference does not establish accuracy relative to full-precision training.

For a deterministic, full-size random Medium fixture, use the same Python process to generate all pack variants. The model fingerprint binds the reports to the generated weights. Omit the `coreml-*` entries to avoid Core ML conversion.

```bash
python "$verify/make_metal_fixture.py" --val-only --arch medium --out "$work/medium" \
  --quant w8 w4 coreml-w8 coreml-w4_linear --bins 1031 --seed 42
"$cli" --val-only --v2d "$work/medium/w8" --corpus "$work/medium/iphone_benchmark_bundle.json" \
  --skip-plans --modes greedy,beam3 --max-tokens 4 --policy unconstrained --out "$work/medium.json"
"$cli" --val-only --v2d "$work/medium/w8" --corpus "$work/medium/iphone_benchmark_bundle.json" \
  --probe-bins 0 --max-tokens 8 --out "$work/medium-probe"
python "$verify/metal_parity.py" --val-only --fixture-arch medium \
  --corpus "$work/medium/iphone_benchmark_bundle.json" --probe "$work/medium-probe" --check-beam8
```

Other fixtures include `tiny` with causal centering, `odd` with 70 hidden units, five heads, three sinks and unequal FFN widths, and `asymmetric` with one physical array, 193-wide heads and an adapter CTC tap. The `wrapped` case exercises T12 channel order, a nonidentity physical transform and the transition from matrix attention to a wrapped FIFO. All use generated signals.


## Where the time and memory go

A schema 3 pack carries the dimensions and byte offsets that drive the pipeline. The encoder and decoder have independent layer counts and FFN widths. The packer folds LoRA, stacks Q/K/V projections and all decoder-layer cross K/V projections, binds the physical TX/SBP order, and stores one tied input/output vocabulary. The trained Small vocabulary has **51,864 entries**. The GPU reads output-major codes directly from page-aligned, SHA-256-checked file mappings. Each tensor starts on a 256-byte boundary. Whole tensors are grouped under the device's single-buffer limit.

- W8 uses a signed symmetric per-output scale with FP16 rounding. W6 and W4 use independent scale and minimum pairs per 32 inputs. W6 packs four values in three bytes. Tail padding does not affect group extrema. Norms, biases, CTC and sink state stay at higher precision. The W6 recipe differs from the Core ML LUT recipe.
- The pure encoder submits one command buffer per arrival. It smooths the signal, applies the physical day transform and writes the initial causal convolution windows. The stationary frontend uses left-context dilation. The older frame-normalized frontend decimates and repeats rows. The encoder computes and ingests cross K/V for newly arrived bins once.
- The hybrid encoder requests Core ML's CPU and Neural Engine compute units. Its output backings are directly shareable with Metal. The bridge transposes only the new slice on the GPU. Core ML can choose where to place each operation or supply a different output backing, in which case the host copies that output into the supplied backing.
- The decoder uses SIMD reductions for vector products and SIMD-group matrices for larger batches. Linear kernels unpack weights in registers and fuse bias, residual addition or GELU as appropriate. Attention streams over keys with online softmax. For 64-wide heads, matrix tiles accelerate the common contiguous case. The generic path handles wraparound, unusual widths and long prompts.
- Encoder self K/V and decoder cross K/V have separate rings. Prefix sinks stay pinned. Decoder self K/V grows to the greatest beam width used and remains resident during search. A parent-index table routes attention when beams fork, reorder or duplicate. At width 3, Small reserves 14,155,776 bytes for decoder self K/V. Width 8 needs 37,748,736 bytes.
- The aligned vocabulary kernel combines projection, lexical filtering, local top-K and softmax statistics. A reduction merges the tiles. Suppressed IDs still contribute to the confidence denominator, consistent with the original policy. Beam 3 keeps raw scores on the GPU for the original tie order. Only completion state, the chosen path and any forced-tail log probabilities return to the CPU. Verification has a separate raw-logit path.
- The default makes one submission for prefill and one per expansion. Across eight recordings, grouping 4 steps reduced search submissions from 2,672 to 1,930 with the same 1,650 autoregressive steps and all 16 matching outputs. Beam-3 chunk p99 fell from 24.39 to 22.95 ms, but p50 rose from 5.05 to 5.81 ms. Larger groups still encode later dispatches when an earlier step stops.

**Supported geometry.** The native pack targets a causal 16-bin Whisper block with GELU, a tied vocabulary, shared encoder/decoder head count, physical 128-channel arrays and a WAIT token. The loader checks even hidden width up to 2,048, head width up to 256, 1–32 encoder layers, 1–64 decoder layers, FFN widths up to 16,384, vocabulary up to 131,072, 1–16 sinks, up to 32,768 source positions, up to 2,048 token positions, one to four frontend levels, and 128/256/512 input channels. Packs need 32-bit-addressable offsets, space for each individual matrix and cache on the target device, and a compatible Apple GPU. Checkpoint constructors can impose narrower limits. Hybrid export also needs four sinks, equal layer counts, a dual-mode training checkpoint and the validated `ane_bc1s` / `matmul4d` ABI.

## Matched M5 Pro measurements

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

## Changed files

- `mobile/iphone_causal_bci/` contains [AGENTS.md](../AGENTS.md).
- `mobile/iphone_causal_bci/App/` contains [RunConditions.swift](../App/RunConditions.swift), [V2dBenchmark.swift](../App/V2dBenchmark.swift), [V2dBundle.swift](../App/V2dBundle.swift), [V2dRuntime.swift](../App/V2dRuntime.swift), [V2dSearch.swift](../App/V2dSearch.swift).
- `mobile/iphone_causal_bci/Kernels/` contains [MetalContext.swift](MetalContext.swift), [MetalFrontend.swift](MetalFrontend.swift), [MetalSession.swift](MetalSession.swift), [README.md](README.md), [ReplayOnly.yml](ReplayOnly.yml), [Sirloin.metal](Sirloin.metal), [benchmarks.json](benchmarks.json), [project.yml](project.yml).
- `mobile/iphone_causal_bci/Verification/` contains [KernelChecks.swift](../Verification/KernelChecks.swift), [MetalProbe.swift](../Verification/MetalProbe.swift), [V2dReplay.swift](../Verification/V2dReplay.swift), [V2dSelfTest.swift](../Verification/V2dSelfTest.swift), [build.sh](../Verification/build.sh), [build_metal_ios.sh](../Verification/build_metal_ios.sh), [check_metal.sh](../Verification/check_metal.sh), [check_public_apis.sh](../Verification/check_public_apis.sh), [compare_metal.py](../Verification/compare_metal.py), [make_metal_fixture.py](../Verification/make_metal_fixture.py), [metal_parity.py](../Verification/metal_parity.py), [metal_streaming_reference.py](../Verification/metal_streaming_reference.py), [run_on_iphone.sh](../Verification/run_on_iphone.sh), [stage_validation.py](../Verification/stage_validation.py).
- `scripts/` contains [export_causal_v2d_ane.py](../../../scripts/export_causal_v2d_ane.py), [export_sirloin_metal_pack.py](../../../scripts/export_sirloin_metal_pack.py).
- `src/bit_experiments/` contains [coreml_ane_metal.py](../../../src/bit_experiments/coreml_ane_metal.py), [coreml_ane_v2d.py](../../../src/bit_experiments/coreml_ane_v2d.py).
- `tests/` contains [test_coreml_ane_metal.py](../../../tests/test_coreml_ane_metal.py), [test_sirloin_metal_verification.py](../../../tests/test_sirloin_metal_verification.py).
