# Android / Samsung Galaxy Tab BCI Port (`mobile/android_bci/`)

Portable **C++20 + Vulkan 1.3 Compute + Kotlin/Jetpack Compose** port of all three neural speech BCI pipelines targeting the **Samsung Galaxy Tab S12+ / S12 Ultra** (MediaTek Dimensity 9500 `MT6993`, Arm Mali-G1 Ultra MC12, 12–16 GB LPDDR5X @ 85.3 GB/s, Android 17 / One UI 9) with automatic runtime compatibility across Galaxy Tab S11, S10, and Snapdragon Tab S9 (`minSdk = 33`, `arm64-v8a`).

## Included Pipelines

1. **Always-On Causal SIRLOIN + Same-Weights Bidirectional Pass-2** — 16-bin (320 ms) strictly causal streaming (`0.000 ms` lookahead), `frame_ln_stationary` & `frame_ln` U-Nets, `single_gelu` & `double_gelu`, 128/256/512 channels (T15 & T12), `center_tau` EMA centering, physical Utah-array `day_affines.bin` + runtime `set_day_affine_override`, all 7 `KvCacheMode` formats (`fp16`, `q8_0`, `q8_decoder`, `q8_source`, `q8_cross`, `q8_cross_blocks`, `q11_0`), Greedy / Beam-3 / Beam-8, ConfLA-3 / LA-3 / unconstrained, Speech BCI Studio wake/hold/rollover controller, and same-weights Pass-2 (`--revision-reuse`, `--revision-draft`).
2. **Offline FETTUCCINE Reproduction** — Whole-sentence Whisper Base/Small neural decoder with hot-swappable daily `pre_adapter` (block-diagonal `4×128`/`2×128` and dense `[C, C]`), optional `day_input`, acausal 13-tap Gaussian smoothing (`SD=1.25`), exact `capacity = 1500` zero-padding / integer-window `adaptive_avg_pool1d`, odd-length `1500 → 750 → 375 → 187 → 93` acausal `NeuralAdapter` U-Net with full-sequence FP32 `GroupNorm`, optional `LatentRecalibration`, `double_gelu` Whisper encoder, and English greedy decoding (`max_tokens = 96`).
3. **Optional Turn-End LM Rescoring** — Off by default. Whisper Beam-8/16 dual-normalizer N-best + exact `day = min(dayIds)` 64-bin silence-conditioned ILME prefix-tree teacher pass + Qwen3.5-0.8B / 2B Gated DeltaNet & GQA trie rescorer (`schema=2` linear row-major + streaming `schema=1` support) + MAP / word-edit MBR combination.

## Directory Layout

- [core/include/bci/](core/include/bci/) — C++20 runtime interfaces, the stable [C ABI](core/include/bci/c_api.h) and [optional C extensions](core/include/bci/c_api_extensions.h).
- [backend_cpu/](backend_cpu/) — FP32/FP16 reference kernels, Arm NEON and optional `dotprod` / `i8mm` acceleration.
- [backend_vulkan/](backend_vulkan/README.md) — Vulkan 1.3 Compute engine (`volk`, 44 AOT SPIR-V modules, shared-memory virtual-32-lane warp primitive for Mali-G1 16-wide / Adreno 64-wide warps, `FORCE_VIRTUAL_SUBGROUP_16=1`, `vkCmdDispatchIndirect` single-submission search, sharded vocab SSBOs, persistent `VkPipelineCache`, optional `VK_KHR_cooperative_matrix`).
- [cli/](cli/README.md) — Headless `--val-only` `bci_replay` CLI, `self_test`, and NDK `AThermal_getThermalHeadroom()` telemetry.
- [android_app/](android_app/README.md) — 14.6" tablet-first Kotlin + Jetpack Compose Speech BCI Studio + Offline FETTUCCINE + SAF/microSD `PackManager` + Benchmark & unplugged battery-soak HUD + thin `jni_bridge.cpp`.
- [verification/](verification/) — `export_fettuccine_pack.py`, `convert_qwen35_linear.py`, `make_android_fixtures.py`, `verify_android_parity.py`, and `run_on_tablet.sh`.

## Runtime behavior

- Debug builds of the core and utf8proc retain debug information and use `-O2` with Clang or GCC. The CPU code disables implicit FP contraction. Vulkan defaults to four steps per submission and cooperative matrices disabled. Use `--coopmat` to opt in on supported devices.
- Studio keeps up to 144 bins of idle context. On CPU, a sliding window is processed as one causal batch. The gate stops at the CTC tap, skipping decoder cross-attention projections and, for an adapter tap, the Whisper encoder. On wake the CPU finishes the deferred work. A different live backend replays the original quanta. Live CPU decoding and ConfLA-3 tail scoring share the expanded cross-attention cache.
- Reference arithmetic is the default on Arm64. Enable `--fast-int8`, set `SirloinRuntimeConfig::fast_int8`, or call `bci_studio_set_fast_int8` to try approximate activation quantization for supported single-vector W4/W8 Whisper decoder and vocabulary products. It uses `dotprod` or `i8mm` when available and falls back to FP32 otherwise. The encoder, CTC gate and Qwen scoring keep their reference arithmetic. Check parity on the intended pack and device before using this option.
- Android Arm64 workers share one affinity mask for up to four of the fastest allowed cores. Call `bci_cpu_refresh_affinity` from the foreground thread on resume to recheck the allowed set. The scheduler can move work among these cores.
- CPU speech weights and linear Qwen schema-2 weights use private read-only mappings when supported. Keep the files unchanged for the lifetime of the handle. Non-mappable seekable sources use positional reads. Qwen schema 1 streams legacy panels into linear storage. Switching LMs releases the old model first. A failed replacement leaves turn scoring disabled.

See [native replay and embedding](cli/README.md) for timing fields, validation checks, reset behavior and cancellation.

## Quickstart (macOS / Linux / Android Tablet)

### 1. Build Unified C++20 + Vulkan 1.3 Engine on macOS
```bash
cmake -S mobile/android_bci -B mobile/android_bci/build-integrated -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBCI_ENABLE_VULKAN=ON
cmake --build mobile/android_bci/build-integrated
VK_LAYER_PATH=/opt/homebrew/opt/vulkan-validationlayers/share/vulkan/explicit_layer.d \
  ctest --test-dir mobile/android_bci/build-integrated --output-on-failure
```

### 2. Run Synthetic Cross-Backend Parity (CPU + Vulkan + Forced Subgroup-16)
```bash
python -m pytest -q tests/test_android_bci_exporters.py tests/test_qwen35_metal.py
work="$(mktemp -d)"
python mobile/android_bci/verification/make_android_fixtures.py --val-only --out "$work/fixtures"
python mobile/android_bci/verification/verify_android_parity.py --val-only \
  --bci-replay mobile/android_bci/build-integrated/bci_replay \
  --fixtures "$work/fixtures" --backend cpu --out "$work/cpu"
python mobile/android_bci/verification/verify_android_parity.py --val-only \
  --bci-replay mobile/android_bci/build-integrated/bci_replay \
  --fixtures "$work/fixtures" --backend vulkan --out "$work/vk"
export BCI_REPLAY="$PWD/mobile/android_bci/build-integrated/bci_replay"
cat > "$work/replay-16" <<'SH'
#!/bin/sh
if [ "$3" = vulkan ]; then
  exec "$BCI_REPLAY" --force-virtual-subgroup16 "$@"
fi
exec "$BCI_REPLAY" "$@"
SH
chmod +x "$work/replay-16"
python mobile/android_bci/verification/verify_android_parity.py \
  --val-only --bci-replay "$work/replay-16" --self-test \
  --fixtures "$work/fixtures" --backend vulkan --out "$work/vk16"
```

### 3. Build Android Tablet APK & Run on Physical Galaxy Tab
See [android_app/README.md](android_app/README.md) for Gradle/NDK APK build commands and run [verification/run_on_tablet.sh](verification/run_on_tablet.sh) once the Galaxy Tab is connected over USB or wireless `adb` (unplugged for battery-soak measurements). Always pass `--val-only` (`BIT-test` remains strictly locked).
