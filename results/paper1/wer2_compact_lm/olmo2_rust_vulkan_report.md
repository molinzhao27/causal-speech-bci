# OLMo-2-0425-1B rescoring on Rust CPU and Vulkan

**Vulkan took 131.28 ms at p50 for W8 and 129.19 ms for W4E8** after prefix prefill on an Apple M4. All four runs matched their own flat scores exactly with both trie and incremental scoring. Cross-backend differences were small but measurable. W8 tracked the cached BF16 scores more closely than W4E8.

This was local T15 BIT-val replay on macOS 26.7.3 with 16 GB unified memory, a four-thread CPU backend and Vulkan 1.3 through MoltenVK. BIT-test stayed locked. The Rust workspace passed an Android arm64 compile check. These measurements cover turn-end LM calls on prepared candidates. Galaxy Tab execution, end-to-end speech decoding, WER, thermal behavior and live arrival latency remain unmeasured here.

## Turn-end timings and memory

Each timing cell gives p50 / p95 in ms over 50 warm turns of 16 candidates. The last timing column sums each turn's two calls before taking percentiles. Peak RSS in MiB covers the whole fresh process for that row, including model loading, warmup and flat replay. The macOS counter includes resident mapped pages.

| Linear pack | Backend | Flat | Trie | Prefill | Incremental | Prefill + incremental | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| W8 | CPU 4t | 644.97 / 803.43 | 323.76 / 458.28 | 72.10 / 105.44 | 322.57 / 456.48 | 396.70 / 528.38 | 1614.47 |
| W8 | Vulkan | 307.94 / 389.47 | 131.46 / 207.98 | 29.28 / 67.23 | 131.28 / 207.77 | 171.68 / 237.12 | 1548.47 |
| W4E8 | CPU 4t | 660.66 / 818.63 | 337.93 / 469.34 | 75.98 / 123.03 | 338.86 / 469.49 | 416.11 / 545.33 | 1169.25 |
| W4E8 | Vulkan | 297.88 / 384.15 | 128.87 / 204.81 | 26.75 / 62.30 | 129.19 / 205.24 | 165.73 / 232.11 | 1101.11 |

Each run used the [Apple fixture](olmo2_incremental_metal_report.md) in `olmo-verify/v32bench.jsonl`. The 51 batches are the first 16 C_v32 texts at validation indices ⌊712i/50⌋ for i = 0…50. The first batch warms each mode and counts toward parity and memory only. Quantiles use linear interpolation at q(n − 1). The release CLI timed each synchronous scoring call, including tokenization, submission and readback where applicable. It scored a fresh trie, reset the session, prefilled the shared words except the last, then scored the same batch incrementally. Flat scoring used a separate pass. Validation layers were off during timing.

The warm batches reused **1.58 tokens on average**, including the anchor. There were zero memo hits. The incremental call cost about as much as a fresh trie on these short prefixes. Charging prefill on the same turn increased the median for every configuration.

### Comparison with the earlier Qwen3.5-2B runs

The [historical spoken Qwen3.5-2B results, section 3](ondevice_quant_report.md) used the same host and 16 candidates per turn. The trials, candidate pools and tokenizers differ. Qwen averaged 2.8 cached tokens. The percentages compare observed incremental medians across these two workloads. They do not isolate the effect of caching.

| Qwen pack | Backend | Qwen incremental p50 / p95 ms | OLMo incremental p50 / p95 ms | Lower OLMo p50 | Qwen / OLMo peak RSS MiB |
|---|---|---:|---:|---:|---:|
| W8 | CPU 4t | 464.2 / 766.4 | 322.57 / 456.48 | 30.5% | 2018.9 / 1614.5 |
| W8 | Vulkan | 197.9 / 405.1 | 131.28 / 207.77 | 33.7% | 1978.8 / 1548.5 |
| W4E8 | CPU 4t | 494.5 / 793.2 | 338.86 / 469.49 | 31.5% | 1439.5 / 1169.25 |
| W4E8 | Vulkan | 195.6 / 401.2 | 129.19 / 205.24 | 34.0% | 1406.5 / 1101.1 |

## Token and score agreement

Both Rust backends matched every Swift `ids.jsonl` sequence on both packs, **816 of 816 paths per configuration**. The partial path matched the same IDs without the separately encoded period. The prompt is one unscored token (100257). The tokenizer preserves Unicode input without NFC normalization, applies sentence capitalization and standalone I, and uses the exported cl100k merge table. Blank text has the anchor only.

Each configuration scored **6,567 token occurrences** over the 816 paths. On CPU W8, CPU W4E8, Vulkan W8 and Vulkan W4E8, all four maximum absolute differences were **0 nats** for trie versus flat and incremental versus trie at both token and sentence level. The acceptance limit was 0.00001 nats. The saved Metal benchmark scores also matched the corresponding first 16 entries from the full Metal validation rows exactly.

The table compares sentence log probabilities on the same 816 paths in order. Δ is the absolute difference in nats. Metal uses its own SIMD layout for the corresponding precision. Cross-implementation comparisons are numerical measurements and do not meet the within-backend exactness threshold. The BF16 reference is the saved [OLMo cache](../wer2_wave6b_lm/lm_caches/olmo2_1b.json), joined by exact candidate text. Those differences also include quantization.

| Pack | Comparison | Mean Δ | Median Δ | p95 Δ | Max Δ | Pearson r |
|---|---|---:|---:|---:|---:|---:|
| W8 | CPU vs Vulkan | 0.003809 | 0.003091 | 0.009742 | 0.018390656 | 0.999999908 |
| W8 | CPU vs Metal | 0.003366 | 0.002751 | 0.008699 | 0.016173601 | 0.999999923 |
| W8 | Vulkan vs Metal | 0.003418 | 0.002830 | 0.008532 | 0.019589424 | 0.999999920 |
| W8 | CPU vs BF16 | 0.136532 | 0.111578 | 0.353768 | 0.685367581 | 0.999873684 |
| W8 | Vulkan vs BF16 | 0.137325 | 0.112903 | 0.356268 | 0.677860734 | 0.999872527 |
| W4E8 | CPU vs Vulkan | 0.004164 | 0.003270 | 0.010600 | 0.016927242 | 0.999999888 |
| W4E8 | CPU vs Metal | 0.004030 | 0.003243 | 0.010439 | 0.021194458 | 0.999999888 |
| W4E8 | Vulkan vs Metal | 0.003680 | 0.002914 | 0.010564 | 0.019804001 | 0.999999904 |
| W4E8 | CPU vs BF16 | 1.899194 | 1.238515 | 6.172213 | 8.831103913 | 0.972317923 |
| W4E8 | Vulkan vs BF16 | 1.899274 | 1.244106 | 6.171911 | 8.840209119 | 0.972303607 |

At token level, CPU versus Vulkan had mean / maximum absolute differences of 0.001206 / 0.013228 nats for W8 and 0.001283 / 0.015815 for W4E8. The Metal comparison uses sentence scores.

## Pack and runtime checks

The constructors detect `olmo2_manifest.json` and validate schema 2, linear layout, the validation index, geometry, 115 tensor entries, alignment, lengths and file digests. The input directories under `mobile/iphone_causal_bci/.inputs` were used directly. Their shared tokenizer SHA-256 is `e2d0ab7d62372ce85262f6c6dddca24858bf888a4c476995ff0c39a5825b637e`.

| Directory | Weight bytes | SHA-256 |
|---|---:|---|
| OLMo2-1B-W8-linear | 1,578,123,264 | `eb236cc95ba9d581e8fd52818445d5b566e509e75286628b318966d3da868f0c` |
| OLMo2-1B-W4E8-linear | 1,108,361,216 | `a41b79098b5495f25a71aa1e2a6ec009c917f1e3cfcecb09ecf3c7f80b3b2f2c` |

Both backends keep FP32 residuals and KV. They normalize Q and K independently across 2,048 channels before half-split RoPE, traverse trie ancestors then cached positions in reverse order, and normalize each projected branch before residual addition. Each of the 16 layers uses 16 query and 16 KV heads of width 128. A cached position uses 262,144 bytes for KV across all layers. Capacity grows in blocks of 64 up to 256 positions. The session retains a boundary residual and previously computed token scores. No DeltaNet state is allocated. Public C headers are unchanged.

The workspace suite passed **268 tests** with both real packs and Vulkan validation enabled. The tests include the existing Qwen, FFI and shader ABI checks, malformed manifests, tokenizer comparisons, rollback, duplicate and empty candidates, and memo reuse. A forked partial advanced from 60 to 68 cached positions on each backend and precision. Both paths retained exact token scores after reallocation and period completion. The validation layer warned that it did not recognize `VK_KHR_portability_subset` on this host. It emitted no validation errors.

The release CLI passed **13/13 self-checks on CPU and 13/13 on Vulkan**. Formatting, Clippy with warnings denied, and `cargo check --workspace --target aarch64-linux-android` passed. Both CPU runs reproduced the same token-score digests per precision. The timing tables use the final CPU build.

## Reproduce locally

Run in `mobile/android_bci` with the existing local Apple inputs, Rust, glslc and Homebrew Vulkan installation. The comparison script checks validation index `bc7c6edc8f21d94bc0191062d2f3bcfe5c10c4f7b05fab462b8f3aa3b2dc10f4`, pack identities, token lengths, batch membership and score deltas.

```bash
export VK_LAYER_PATH=/opt/homebrew/opt/vulkan-validationlayers/share/vulkan/explicit_layer.d
export VK_ICD_FILENAMES=/opt/homebrew/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json
export DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib
export BCI_OLMO2_INPUTS="$PWD/../iphone_causal_bci/.inputs"
BCI_VULKAN_VALIDATION=1 cargo test --workspace --locked --offline
cargo build --release -p bci-cli --locked --offline
python3 verification/olmo2_parity.py --val-only --prepare
for backend in cpu vulkan; do
  target/release/bci_replay_rs --val-only --backend "$backend" --self-test \
    --out "target/olmo/self-$backend.json"
  for precision in W8 W4E8; do
    stem="target/olmo/$backend-$precision"
    /usr/bin/time -l target/release/bci_replay_rs --val-only --backend "$backend" \
      --threads 4 --olmo2 "$BCI_OLMO2_INPUTS/OLMo2-1B-$precision-linear" \
      --corpus target/olmo/val51.json --incremental-olmo2 \
      --out "$stem.json" 2>"$stem.time"
  done
done
python3 verification/olmo2_parity.py --val-only
```
