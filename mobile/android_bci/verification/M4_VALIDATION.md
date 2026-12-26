# Vulkan validation on Apple M4

These historical measurements cover C++ v1 and the GLSL kernels archived at
`fb7eef8`. The [Rust workspace](../README.md) uses the same shader sources.
Measure the Rust binary separately for current performance comparisons.
The original build, benchmark harness and changed-file inventory remain
available in [the archived revision](https://github.com/molinzhao27/BIT-Experiments/tree/fb7eef8/mobile/android_bci).

Measured on macOS 26.7.3, Apple M4, MoltenVK, native subgroup width 32,
Apple Clang 21, shaderc 2026.5-rc1 and CMake 4.5.2. All replay inputs were
validation-only. The Small speech packs use synthetic weights and inputs,
512 input channels, 12 encoder and 12 decoder layers, width 768, W8 and a
12-token budget. These timings measure offline replay on this host.
I did not run on Mali or Adreno hardware or the Lavapipe software driver.

## Throughput and latency

Times are milliseconds. The speech baseline is the supplied M4 measurement.
Each optimized number is the median of the corresponding metric across
three CLI runs, two Release builds with submission timing enabled and one
production build with self-tests disabled. The timing runs disabled probes
and validation. The Qwen baseline uses the unmodified binary on the same
16-candidate corpus. Model loading is outside the measured calls.

| Workload | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| SIRLOIN Pass 2, 1,488 bins, encode | 1,351.5 | 312.555 | 4.32× |
| SIRLOIN Pass 2, GPU time | 1,409.5 | 317.998 | 4.43× |
| FETTUCCINE, 1,500 bins, encode | 1,449.4 | 346.451 | 4.18× |
| FETTUCCINE, decode | 292.9 | 69.286 | 4.23× |
| FETTUCCINE, GPU time | 1,713.4 | 391.483 | 4.38× |
| SIRLOIN live, p50 | 193.4 | 65.617 | 2.95× |
| SIRLOIN live, p95 | 354.0 | 70.576 | 5.02× |
| SIRLOIN live, maximum per run | 387.9 | 90.081 | 4.31× |
| Qwen3.5-0.8B W8, real trie | 414.202 | 125.386 | 3.30× |
| Qwen3.5-0.8B W8, real flat | 830.497 | 251.466 | 3.30× |
| Qwen3.5-0.8B W4E8, synthetic trie | 406.782 | 119.458 | 3.41× |
| Qwen3.5-0.8B W4E8, synthetic flat | 830.678 | 249.538 | 3.33× |

Live replay shared one encoder across greedy, Beam-3 and Beam-8. Each row
below compares a fresh run of the unmodified binary with the three-run
medians. The 512-bin p50 improved by 1.83×, below the 2× target at that
length. All token IDs and stop reasons matched the unmodified replay.

| Bins | Arrivals per run | Before p50 / p95 / max | After p50 / p95 / max | p50 / p95 / max speedup |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 32 | 120.527 / 145.625 / 149.561 | 65.694 / 74.589 / 83.909 | 1.83× / 1.95× / 1.78× |
| 1,488 | 93 | 172.797 / 255.161 / 261.620 | 65.901 / 70.709 / 76.475 | 2.62× / 3.61× / 3.42× |
| 2,544 | 159 | 235.842 / 372.647 / 388.767 | 64.552 / 72.683 / 76.923 | 3.65× / 5.13× / 5.05× |

The unmodified run exceeded 320 ms on 37/284 arrivals. Pooling all 852
optimized arrivals gave p50 **65.894**, p95 **85.708**, maximum **91.038**
and **zero** overruns. The longest GPU submission in the instrumented
Small runs was 23.241 ms. GroupNorm at 1,500 × 768 took 0.399–0.421 ms
across the default build's CTest modes.

## Incremental Qwen3.5

The real-pack test times the same ordered candidate set three times.
Stateless scoring includes the complete trie. The next call reuses a
prefilled prefix and computes new tails. The third call reuses the scores.
These are individual normal-mode wall times in ms with synchronization
validation enabled. They exclude speculative prefix prefill.

| Real weights | Candidates | Cached tokens | Stateless | New tails | Speedup | Memo hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8B W8 | 16 | 6 | 123.578 | 112.652 | 1.10× | 0.059 |
| 0.8B W8 | 3 | 11 | 47.629 | 36.043 | 1.32× | 0.016 |
| 0.8B W8 | 3 | 249 | 347.113 | 51.982 | 6.68× | 0.150 |
| 2B W4E8 | 3 | 249 | 826.201 | 103.904 | 7.95× | 0.108 |
| 2B W8 | 3 | 249 | 869.623 | 109.468 | 7.94× | 0.050 |

Every memo hit submitted zero GPU work. On a separate integrated CLI
run the six-token prefill cost 40.045 ms, followed by 112.902 ms to score
16 candidates. The stateless call took 129.691 ms. A new short prefix can
therefore cost more on its first use. In the longer stress sequence, a
second three-candidate set at 11 cached tokens took 48.927 ms against
48.048 ms stateless.

With the default cache, all 21 candidate batches on each of three real
packs and the synthetic 0.8B pack matched stateless sentence scores exactly
in normal and split-lane runs, through 249 cached tokens. Real 0.8B W8 also
passed with forced-16, wide, shared-memory and software-half options
together. These nine runs covered 189 fresh batches and 189 memo hits.
The unit tests exercise 256 tokens, rollback, edits, format and suffix changes,
independent sessions, A/B/A memoization and failed advances. The integrated CLI also
matched the token and sentence scores of the flat and shared trie exactly
on the 16 real-pack candidates and 63 synthetic candidates spanning all
three formats, in all three replay modes.

The default cache preserves the operation order by storing rank-one
factors. For 18 DeltaNet layers, its state allocation grows from 4.57 MiB
at 16 positions to 73.13 MiB at 256 positions. The optional compact
build keeps an 18 MiB state plus a 1 MiB conversion buffer. Its maximum
sentence differences were 0.006904 nats on real 0.8B W8 and 0.006198 on
real 2B W4E8. The dense conversion reached **0.346432 nats** on the
long random-weight stress case, above the 0.01 target. Use the default
cache when comparing scores across packs.

## Validation gates

- Each of the default, compact and ASan/UBSan builds passed 9/9 CTests.
  Each run exercised 630 case executions and 44,363,807 checks across
  normal, forced-16, wide, split-lane, software-half, shared-wide, portable
  and split-lane software-half modes. These counts include repetitions.
  A separate ASan/UBSan run of the standalone fixture suite passed all
  111 cases and 4,091,783 checks. The three integrated CPU, replay and
  output-preflight tests also passed.
- All 12 entry points built in eight variants with `glslc -std=460 -Werror`.
  All 96 embedded modules passed `spirv-val`. Maximum declared workgroup
  storage was 14,720 bytes. The validation layer recorded zero errors.
  It warned about the spelling of `VK_KHR_portability_subset` on this
  Homebrew installation, 63 times per CLI parity run.
- `verify_android_parity.py --val-only` passed 44/44 cases on CPU and on
  Vulkan normal, forced-16 and split-lane. Each forced run matched the
  normal run across 44 cases, 45 auxiliary runs and 229 byte-identical
  probes totaling 18,191,777 bytes. The split-lane test confirmed distinct
  physical subgroups for the two logical half-warps.
- The integrated fixture suite passed 125 cases and 4,092,133 checks
  per mode in normal, forced-16, portable, software-half and combined
  portable/forced-16/wide/software-half. Split-lane alone passed 126
  cases and 4,092,197 checks. In each mode all 168 ranked Beam-8/16
  TurnSearch paths matched CPU. All 42 Beam-3 terminal sums matched a
  separate full-vocabulary calculation using teacher-forced logits within
  0.001 nats, including WAIT/EOS and excluding the committed prefix.
- With real CausalV2d weights and generated 512-channel inputs, all 18
  captured paths and six winners agreed with CPU at 16, 128 and 512 bins.
  The largest CPU/Vulkan difference in raw acoustic sum was 0.015504 nats.
  There were zero blank-winner flips.
- On the synthetic Studio fixture with real 0.8B W8, `--live-qwen
  --incremental-qwen --paired-arrivals` produced matching traces after
  excluding timings across the three Vulkan replay modes. Each had five
  sequences, 173 arrivals, 141 scoring records, 139 memo hits and two
  endpoints. Separate turn-end replay produced the same decision with
  and without the incremental option. The loader rejected pairing the
  independent synthetic speech and language packs with different
  validation indices.

### End-to-end logit precision

The requested absolute limit of 0.0001 held for the isolated projection
tests and FETTUCCINE, whose maximum logit difference was 1.72e-7 or less.
**Seventeen SIRLOIN values exceeded that limit** against the Python
reference. Each differed by one FP16 step. All token IDs and CTC blank
decisions matched. The measurements below use the original reference
tensors and unchanged parity thresholds.

| SIRLOIN probe | Values | Stock Vulkan above limit | CPU above limit | Optimized Vulkan above limit | Optimized max absolute | Largest per-case RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Live | 7,364 | 14 | 12 | 13 | 0.0009765625 | 0.000030109 |
| Pass 2 | 7,364 | 28 | 4 | 4 | 0.0001220703 | 0.000006559 |

Directly comparing optimized Vulkan to CPU, one live value and two
Pass 2 values exceeded 0.0001. Pooled RMSE was 0.00001139 for live and
0.00000263 for Pass 2. The CPU and Python references themselves can differ
by more than twice the requested tolerance. For example, on
`sirloin-tiny-t15-02-w4-q8_decoder`, live row 0, token 12, CPU and Vulkan
both gave 0.79931640625 while Python gave 0.7998046875. No single value
can be within 0.0001 of both references at that location.

The isolated GEMM checks compare four weight widths, all four fusions,
unaligned slices and shard boundaries within 6e-6 of the CPU reference.
The model-width W8 check uses 1e-5 and requires every 16-bin quantum to
match the corresponding part of the 1,488-bin projection bit for bit.

## Reproduction

For the current CLI, follow the [build instructions](../README.md) and
[shader contract](../shaders/SHADER_CONTRACT.md). Set `REPLAY` to
`mobile/android_bci/target/release/bci_replay_rs`, `BENCH` to the staged Small benchmark
directory, `QWEN` to the 0.8B W8 pack and `OUT` to a fresh output directory.
Use separate output directories for repeat runs.

```sh
"$REPLAY" --val-only --backend vulkan --no-probes \
  --sirloin "$BENCH/sirloin_small/pack" --corpus "$BENCH/sirloin_small/corpus.json" \
  --modes greedy,beam3,beam8,pass2 --revision-reuse --out "$OUT/sirloin.json"
"$REPLAY" --val-only --backend vulkan --no-probes \
  --fettuccine "$BENCH/fettuccine_small/pack" --corpus "$BENCH/fettuccine_small/corpus.json" \
  --out "$OUT/fettuccine.json"
"$REPLAY" --val-only --backend vulkan --no-probes --qwen35 "$QWEN" \
  --corpus "$BENCH/qwen35_08b/corpus.json" --out "$OUT/trie.json"
"$REPLAY" --val-only --backend vulkan --no-probes --qwen35 "$QWEN" \
  --corpus "$BENCH/qwen35_08b/corpus.json" --incremental-qwen --out "$OUT/prefix.json"
```

The [Rust incremental tests](../crates/bci-vulkan/tests/incremental.rs)
can include the same validation pack with `BCI_VULKAN_QWEN_PACKS="$QWEN"`
and `BCI_VULKAN_QWEN_CORPUS="$BENCH/qwen35_08b/corpus.json"` for a
`spokenPrompt` validation corpus. Run `cargo test --manifest-path mobile/android_bci/Cargo.toml --offline --locked --release -p bci-vulkan --test incremental`.
