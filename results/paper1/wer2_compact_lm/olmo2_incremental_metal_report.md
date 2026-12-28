# OLMo-2-0425-1B on Apple Metal

## Scope and scoring

This is local, offline replay on an Apple M4 with 16 GB of unified memory, macOS 26.7.3, Swift 6.4.4 and Metal 3.0. No physical iPhone measurements or closed-loop claims. All runs used T15 training calibration and BIT-val only. BIT-test stayed locked.

The C_v32 checkpoint is `0c656a03497af458019f42b6c872f19f6fce0605e1d9cd4485fa8198199c0242`. It is the C column in `wer2_causal_ecausal_v32crm_soup/_causal_work`. The similarly named four-expert archive assigns C to a different checkpoint. The extractor takes **only C32**, removes duplicate token paths, pools identical texts with log-sum-exp over C and takes the background score from the highest-C path. No F8, R, M, C2, fused beams, extra CTC, agreement or word-support feature enters the score. The Wave-4 validation ledger supplies references only.

The fixed score is pooled C minus 0.22 times background log probability plus 0.60 times sentence LM log probability minus 1.0 per word. Here β is the positive penalty being subtracted. MBR minimizes posterior expected word edits over the full text pool at temperature 1. The baseline is the archived stock Qwen3.5-2B W8 sentPeriod cache in `wer2_causal_ecausal_w8/_phase0_work/w8.jsonl`. Its weight digest matches the local Metal W8 pack.

Training calibration minimizes MBR edits independently for each pack on the 1,211 train calibration trials (archived noise SD 1.65), testing β from 0 through 2 by 0.05. Ties prefer the value nearest 1, then the smaller penalty. The same selected penalty is used for MAP and MBR. The selector freezes before reading validation labels. There is no validation cross-validation. The training split digest is `6d8b197180b9d1d7b022d34a5be83824288c7382fb32bdfaf80ccbfe2ebba972`.

## Causal-only validation results

**W8 preserved 18 of the 19 edits saved by BF16** against the fixed stock baseline. Training-only calibration saved another six W8 edits. W4E8 saved 896,172,032 bytes versus stock W8, but the fixed seven-edit difference was inconclusive. W8 saved 426,409,984 bytes.

The full denominator is 4,675 words over 713 trials and 41 days. The unseen subset excludes the 81 training-prompt matches and contains 4,136 words over 632 trials. Cells show edits (WER). The last column is the exact two-sided day sign-flip probability against **fixed** stock Qwen using the corresponding decision rule. Each sign multiplies the entire day's paired edit difference. Probabilities include ties and have no multiplicity correction.

| Model | β | MAP | Unseen MAP | MBR | Unseen MBR | p MAP / MBR |
|---|---:|---:|---:|---:|---:|---:|
| Stock Qwen W8 fixed | 1.00 | 190 (4.064%) | 171 (4.134%) | 191 (4.086%) | 173 (4.183%) | 1 / 1 |
| OLMo BF16 cached | 1.00 | 172 (3.679%) | 160 (3.868%) | 172 (3.679%) | 159 (3.844%) | .039585 / .020088 |
| OLMo W8 fixed | 1.00 | 173 (3.701%) | 160 (3.868%) | 173 (3.701%) | 159 (3.844%) | .040314 / .022335 |
| OLMo W4E8 fixed and calibrated | 1.00 | 179 (3.829%) | 165 (3.989%) | 184 (3.936%) | 169 (4.086%) | .315876 / .452400 |
| Stock Qwen W8 calibrated | 0.40 | 185 (3.957%) | 168 (4.062%) | 186 (3.979%) | 169 (4.086%) | .500000 / .250000 |
| OLMo W8 calibrated | 0.20 | 166 (3.551%) | 153 (3.699%) | **167 (3.572%)** | **153 (3.699%)** | .009705 / .004829 |

On the calibration split, fixed → selected MBR edits were 175 → 173 for stock, 171 → 164 for W8 and 171 → 171 for W4E8. Against **calibrated** stock, calibrated W8 saved 19 MBR edits (p = .010023, MAP p = .012774). Calibrated W4E8 saved two MBR edits (p = .904282, MAP p = .590591).

## Metal scores versus cached HF BF16

All 19,553 unique C32 validation texts matched keys in `wer2_wave6b_lm/lm_caches/olmo2_1b.json`. A repeated text had an identical Metal score across batches. Values are sentence log probabilities in nats. Signed error is Metal minus cached BF16. Absolute errors include differences in source precision, kernels and quantization.

| Metal | Signed mean | Mean absolute | Absolute p50 / p95 / p99 | Max absolute | Pearson r |
|---|---:|---:|---:|---:|---:|
| W8 | −0.036240 | 0.130505 | 0.099842 / 0.354785 / 0.555924 | 1.081758 | 0.99989831 |
| W4E8 | −0.326884 | 1.457079 | 0.965809 / 4.916656 / 7.508702 | 10.820479 | 0.98483102 |

## Verification

The 13 OLMo tests passed alongside all 105 existing Qwen incremental cases. The CPU oracle compares dense triangular attention with a per-node reverse-order online softmax and immutable prefixes. The maximum absolute per-token difference was 1.77636e-15 in FP64 (limit 1e-13) and 9.53674e-7 in FP32 (limit 1e-5), with zero relative tolerance. The Swift regression covers duplicate candidates, reversed forks, suffix changes, empty text, a rewritten prefix, Unicode normalization, memo hits, resets and growth past 64 tokens. The iOS 18 arm64 Swift type-check and Metal compilation passed. Studio protocol conformance is enabled by `OLMO2_STUDIO` alongside `QWEN35_METAL` and `SIRLOIN_METAL`. No app model-picker or packaging configuration was changed.

## Turn-end latency and process memory

One fresh process per pack replayed 51 validation batches, each taking the first 16 distinct C32 texts. Trial IDs are the integer parts of 51 equally spaced values from 0 through 712. The first batch warmed the pipelines and is included only in parity and peak memory. Each cell shows wall-clock p50 / p95 in ms over the other 50 batches. Timings include tokenization, command encoding, GPU execution and readback. The flat and trie passes start cold with respect to the turn. The incremental pass follows a separate prefill of common words with the last word held back. Each batch resets its session. No memo hit is timed here.

| Pack | Flat ms | Trie ms | Prefill ms | Incremental ms | Peak RSS / footprint MiB |
|---|---:|---:|---:|---:|---:|
| OLMo W8 | 111.98 / 133.76 | 54.36 / 76.66 | 13.48 / 16.16 | 54.18 / 76.60 | 1533.69 / 158.80 |
| OLMo W4E8 | 115.70 / 138.92 | 56.44 / 79.16 | 10.31 / 12.95 | 56.09 / 79.47 | 1085.66 / 158.63 |
| Qwen 2B W8 | 186.65 / 217.08 | 83.04 / 117.79 | 17.30 / 24.66 | 84.08 / 120.25 | 1954.91 / 193.83 |
| Qwen 2B W4E8 | 192.94 / 228.04 | 85.19 / 120.94 | 13.38 / 20.59 | 86.79 / 123.28 | 1382.70 / 194.77 |

Both OLMo packs had **zero maximum absolute per-token difference** between trie and flat and between incremental and trie across all 816 candidate paths per pack. OLMo averaged only 1.58 prefix tokens including the anchor. The median incremental time was close to a fresh trie, and charging prefill separately increased total cost. The first-token anchor differs across families. Qwen averaged 2.66 / 2.58 cached tokens for W8 / W4E8. Both Qwen flat checks were exact. The existing Qwen incremental control differed from its own trie by at most 0.00616837 / 0.00778389 nats per token. These controls supply latency comparisons only. C32 baseline WER uses the frozen stock cache.

Peak RSS and footprint come from separate counters in macOS `/usr/bin/time -l` over the entire benchmark including flat runs. Mapped model pages can contribute to RSS without a comparable footprint charge. Qwen binary SHA-256 was `e8df449092935aca886f909ef4ec6dc0862d37c9d686ff21ea82599081d36b52` for W8 (2,004,533,248 bytes) and `698a16b2b8926b22680ca605ddf2f5983f76fbef18ce19eb4a5a1fb1cac820b6` for W4E8 (1,404,485,632 bytes).

## Live Studio replay

Studio replayed the 713 individual validation recordings with the existing causal soup3 pack (checkpoint prefix `de1ec049`), 16-bin arrivals, Beam-3, fixed 0.35 wake threshold and extended hold. Each clip started with a rewind. There was no end flush, oracle release or turn-end LM pass. The live policy uses the existing Qwen 2B settings for every pack (sentPeriod without suffix, λ = 0.60, β = 0, hysteresis 0.15, commit confidence 0.75). These numbers measure the display at recording end, including drafts. They use a different neural checkpoint, candidate generator and scoring policy from the C_v32 table.

| Pack | Displayed edits (WER) | Drafts at EOF | Arrival p50 / p95 ms | LM calls | LM p50 / p95 ms |
|---|---:|---:|---:|---:|---:|
| OLMo W8 | 277 (5.925%) | 671 | 13.86 / 31.94 | 29,584 | 15.77 / 17.38 |
| OLMo W4E8 | 278 (5.947%) | 671 | 13.78 / 28.25 | 29,585 | 12.73 / 13.14 |
| Stock Qwen 2B W8 | 282 (6.032%) | 672 | 13.84 / 38.74 | 29,647 | 24.03 / 24.67 |

**The historical 4.92% Qwen live WER was not reproduced.** The repository contains a prior benchmark executable but no matching per-arrival reference trace was used here. The cause of the discrepancy is unresolved. Both OLMo rates exceed the historical figure. Against the directly matched 6.032% Qwen run, OLMo W8 saved five edits (18 trials improved, 19 worsened, paired day p = .760298), and W4E8 saved four (20 improved, 25 worsened, p = .818322). Neither live difference is conclusive. The stronger C32 gains do not establish an improvement in streaming accuracy.

Arrival timing spans the synchronous decoder call over all 40,688 packets per model, including idle packets. LM timing spans incremental calls only, including memo hits. All steps including first-use costs are retained. The two denominators explain why the median LM call can exceed the median arrival. These are unpaced compute times. One OLMo W8 arrival (328.16 ms) and one Qwen arrival (371.55 ms) exceeded 320 ms. W4E8 peaked at 148.08 ms. A low p95 alone cannot establish a hard 320 ms deadline.

## Schema 2 for Metal and Rust/Vulkan

The source is `allenai/OLMo-2-0425-1B` revision `a1847dff35000b4271fa70afc5db10fd29fedbdf`, exported from the original FP32 safetensors. All four packs are local under `mobile/iphone_causal_bci/.inputs/`. Files are `olmo2_manifest.json`, `olmo2_tokenizer.json` and `olmo2_weights.bin`. SHA-256 covers the entire padded binary. All tokenizer files have SHA-256 `e2d0ab7d62372ce85262f6c6dddca24858bf888a4c476995ff0c39a5825b637e`.

| Directory | Weight bytes | Weight SHA-256 |
|---|---:|---|
| OLMo2-1B-W8 | 1,578,123,264 | `27ca07ec50bd9ce663775f09b2ab1467ecfd59bd33f7f4463d9f3992d64121fa` |
| OLMo2-1B-W8-linear | 1,578,123,264 | `eb236cc95ba9d581e8fd52818445d5b566e509e75286628b318966d3da868f0c` |
| OLMo2-1B-W4E8 | 1,108,361,216 | `d52598877d6a93637fbf9e842a02bcb186e3c721b373e5ac9ddb4fc27a8c4556` |
| OLMo2-1B-W4E8-linear | 1,108,361,216 | `a41b79098b5495f25a71aa1e2a6ec009c917f1e3cfcecb09ecf3c7f80b3b2f2c` |

- Both layouts declare `schema=2`, `split=val`, `groupSize=32` and `val_index_sha256=bc7c6edc8f21d94bc0191062d2f3bcfe5c10c4f7b05fab462b8f3aa3b2dc10f4`. Read `layout` explicitly. Metal accepts `metal_simd` only. The portable layout is `linear`.
- Each of 115 entries in `tensors` specifies byte `offset`, `bytes`, `rows`, `cols`, `bits`. Offsets align to 256 bytes and `weightBytes` rounds to 16,384 bytes. All values are little-endian. Bits 0 denotes raw FP32 gain vectors.
- Linear matrices are [output, input], row-major. Read all codes, then all parameters starting at offset + rows × cols × bits / 8. W8 uses signed int8 × FP16 scale per group of 32 consecutive inputs. W4 stores even inputs in low nibbles, odd in high, followed in the parameter plane by interleaved FP16 (scale, offset) per group. Decode as unsigned code × scale + offset. Refinement uses two data-free least-squares iterations. SIMD uses the existing Qwen 8 × 32 lane permutation, 272 or 160 bytes per tile. Inverting the SIMD permutation matched **all codes, parameters and FP32 gains** against both linear exports. This checks serialization, without running Vulkan.
- `vocab` and `lm_head` are separate 100,352 × 2,048 W8 matrices in both modes. `norm` is the final RMS gain. Each layer i = 0…15 has `i.in` (6,144 × 2,048, stacked Q then K then V), `i.qk` (1 × 4,096, Q gain then K gain), `i.out` (2,048 × 2,048), `i.ff` (16,384 × 2,048, alternating gate/up rows), `i.down` (2,048 × 8,192) and two 2,048-element gains, `i.post_attention` and `i.post_feedforward`. The four block matrices use W8 or W4.
- Normalize Q and K across 2,048 coordinates separately before splitting into 16 heads. Full half-split RoPE pairs d with d + 64 at angle position × 500000^(-d/64). Use MHA with 16 KV heads, scale 1/√128, no gate. Each residual adds the RMS-normalized branch after output or down projection. All gains multiply directly, epsilon 1e-6. No input norm. SwiGLU computes SiLU(gate) × up.
- Tokenizer schema 1 contains the split regex, 256 byte IDs, 22 added tokens and base64 little-endian uint32 merge triples (left, right, result) in rank order. No Unicode normalization. The sentence anchor is [100257] alone. Capitalize the initial ASCII letter and standalone i, encode the period separately, and omit it for live partials. Swift and the HF tokenizer matched all 54,062 candidate token sequences in the 1,924 batches.
- Cache storage is FP32 [position, layer, K/V, head, coordinate], 262,144 bytes per committed token, plus one 8,192-byte final residual. Capacity grows by 64 through 256 tokens. The last committed word is held back for BPE stability. New branches follow parent pointers back to the shared prefix in reverse time. Cached token log probabilities and the boundary residual cover both fully cached sentences and one-edge continuations. Session reset, changed format, incompatible IDs or failed advancement invalidate the turn. No DeltaNet state is allocated.

## Reproduction

Run from the checkout root in zsh with the Python environment, local model snapshot and validation archives available. The live benchmark also requires the existing soup3 CausalV2d and Conversation resource packs. The commands assume fresh export directories. The Swift harness reads one JSON array of candidate strings per line for score, bench, tokenize and check. The live mode reads Studio packets directly.

```sh
set -e
root=$PWD
py="$root/.venv/bin/python"
app="$root/mobile/iphone_causal_bci"
out="$app/.inputs/olmo-verify"
snap="$app/.inputs/a1847dff35000b4271fa70afc5db10fd29fedbdf"
mkdir -p "$out"
for layout in metal_simd linear; do
  suffix=""
  if [[ $layout == linear ]]; then suffix=-linear; fi
  for bits in 8 4; do
    name=W8
    if [[ $bits == 4 ]]; then name=W4E8; fi
    "$py" scripts/export_olmo2_metal.py --val-only --snapshot "$snap" --layout "$layout" \
      --bits "$bits" --out "$app/.inputs/OLMo2-1B-$name$suffix"
  done
done
"$py" -m pytest -q tests/test_olmo2_incremental.py tests/test_qwen35_incremental.py
"$py" tests/test_olmo2_incremental.py --val-only --verify-packs
"$py" tests/test_olmo2_incremental.py --val-only --emit score > "$out/v32.jsonl"
"$py" tests/test_olmo2_incremental.py --val-only --emit bench > "$out/v32bench.jsonl"
cd "$app"
# Use the existing patched MetalApp tree. Prepare it on a clean checkout.
if [[ ! -d Verification/build/MetalApp ]]; then Verification/prepare_metal_app.sh; fi
for shader in Sirloin Qwen35 Olmo2; do
  xcrun --sdk macosx metal -std=metal3.0 -mmacosx-version-min=15.0 -fno-fast-math \
    -c "Kernels/$shader.metal" -o "$out/$shader.air"
  xcrun --sdk macosx metallib "$out/$shader.air" -o "$out/$shader.metallib"
done
cli="$out/Olmo2RescoreTests"
xcrun --sdk macosx swiftc -O -D SIRLOIN_METAL -D QWEN35_METAL -D OLMO2_STUDIO \
  -parse-as-library -target arm64-apple-macosx15.0 Kernels/*.swift \
  Verification/build/MetalApp/{BenchmarkMetrics,RunConditions,CausalStreamingEngine,V2dBundle,V2dRuntime,V2dSearch,V2dBenchmark,DemoClipLibrary,ConversationTimelineModel,StudioModel,ConversationDecoder,ConversationTranscript,TurnRescorer}.swift \
  Verification/{ConversationSeed,Olmo2RescoreTests}.swift -o "$cli"
"$cli" --val-only .inputs/OLMo2-1B-W8 tokenize < "$out/v32.jsonl" > "$out/ids.jsonl"
"$py" "$root/tests/test_olmo2_incremental.py" --val-only --tokenizer-snapshot "$snap"
for model in OLMo2-1B-{W8,W4E8}; do
  head -1 "$out/v32bench.jsonl" | "$cli" --val-only ".inputs/$model" check
  "$cli" --val-only ".inputs/$model" score < "$out/v32.jsonl" > "$out/$model-v32.jsonl"
done
"$py" "$root/tests/test_olmo2_incremental.py" --val-only
for model in OLMo2-1B-{W8,W4E8} Qwen35-2B-Base-{W8,W4E8}; do
  /usr/bin/time -l "$cli" --val-only ".inputs/$model" bench < "$out/v32bench.jsonl" \
    > "$out/$model-v32bench.jsonl" 2> "$out/$model-v32bench.time"
done
for model in OLMo2-1B-{W8,W4E8} Qwen35-2B-Base-W8; do
  "$cli" --val-only ".inputs/$model" live > "$out/$model-live.jsonl"
done
"$py" "$root/tests/test_olmo2_incremental.py" --val-only --live
```
