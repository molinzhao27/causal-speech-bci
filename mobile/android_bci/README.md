# Speech BCI Studio for Samsung Galaxy Tab

**[Galaxy Tab S12+ and S12 Ultra bring-up](TABLET_BRINGUP.md)** provides the one-command wireless run, APK and alignment checks, parity matrix, real-pack benchmarks, 30-minute soak and physical acceptance checklist.

The [Jetpack Compose app](android_app/README.md) and the `bci_replay_rs` command-line tool use a single six-crate Rust workspace. The CPU backend supports Arm NEON. The Vulkan 1.3 backend compiles [GLSL 4.60 shaders](shaders/SHADER_CONTRACT.md) to SPIR-V at build time and loads Vulkan at runtime. Gradle packages Rust's `libbci_jni.so` directly. C++ v1 and the last dual-stack milestone are archived at `fb7eef8`.

- **SIRLOIN and Studio** process 16-bin (320 ms) arrivals, with a wake gate, pause holds, window rollover and optional bidirectional Pass-2 revision.
- **FETTUCCINE** decodes whole validation trials with optional daily input adapters or a fitted latent model.
- **Qwen3.5 and OLMo-2** rescore turn candidates with ILME. Both support incremental and live Beam-3 scoring. OLMo-2 caches only KV, token scores and the boundary residual.

**BIT-test stays locked.** Use `--val-only` for every export and replay, including self-tests. Keep model files immutable while mapped. Keep weights, recordings, probes and reports outside the source tree. Host replay measures agreement on prepared inputs. Tablet latency, battery use and clinical performance require separate evaluation.

## OLMo-2 validation replay

The Rust CPU and Vulkan LM constructors detect `olmo2_manifest.json` in a directory or a named descriptor set. Use the existing schema-2 **linear** W8 or W4E8 directory with the matching tokenizer and weights. The shared LM interface retains the Qwen names for compatibility. The CLI accepts `--olmo2 PACK`, `--incremental-olmo2` and `--live-olmo2` in the corresponding LM slots. In Studio, use `sentPeriod` without a terminal suffix on partials. The standalone JSON corpus takes `split` set to `val`, the pack's `val_index_sha256`, `format` set to `sentPeriod`, and a flat `candidates` list grouped in turns of 16.

From this directory, after building the release CLI, replay the local Apple validation fixture on CPU with

```bash
python3 verification/olmo2_parity.py --val-only --prepare
target/release/bci_replay_rs --val-only --backend cpu --threads 4 \
  --olmo2 ../iphone_causal_bci/.inputs/OLMo2-1B-W8-linear \
  --incremental-olmo2 --corpus target/olmo/val51.json --out target/olmo/example.json
```

Set `BCI_OLMO2_INPUTS` to the absolute Apple `.inputs` path to include both real packs and the Swift tokenizer fixtures in the workspace tests. See the [M4 benchmark](../../results/paper1/wer2_compact_lm/olmo2_rust_vulkan_report.md) for the four-run comparison.

## Build and test

Run from the repository root in Bash. Use stable Rust, a populated Cargo cache for [Cargo.lock](Cargo.lock), and a Vulkan 1.3-capable `glslc` on `PATH` or in `GLSLC`. Even CPU-only replay builds the embedded shaders. The [build script](crates/bci-vulkan/build.rs) reads `../../shaders` relative to the crate and writes its modules only to Cargo's output directory.

```bash
export PATH="$HOME/.cargo/bin:$PATH"
android=mobile/android_bci
manifest="$android/Cargo.toml"
replay="$android/target/release/bci_replay_rs"
cargo build --manifest-path "$manifest" --release --offline --locked
cargo clippy --manifest-path "$manifest" --workspace --all-targets --offline --locked -- -D warnings
"$replay" --val-only --self-test
```

For Vulkan tests, install a Vulkan 1.3 driver and the Khronos validation layer. On Apple Silicon with Homebrew's MoltenVK and validation layers, use the following settings.

```bash
if [[ "$(uname -s)" == Darwin ]]; then
  export VK_LAYER_PATH="$(brew --prefix vulkan-validationlayers)/share/vulkan/explicit_layer.d"
  export VK_ICD_FILENAMES="$(brew --prefix molten-vk)/etc/vulkan/icd.d/MoltenVK_icd.json"
  export DYLD_FALLBACK_LIBRARY_PATH="$(brew --prefix)/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
fi
BCI_VULKAN_VALIDATION=1 cargo test --manifest-path "$manifest" --workspace --release --offline --locked
bash "$android/android_bridge/verify_host.sh"
(cd "$android/android_app" && ./gradlew :hostTests:test)
```

The [host bridge tests](android_bridge/README.md) need a C11 compiler, Python 3, `nm` and a JDK. The Kotlin host suite uses JDK 17 and runs without an Android SDK or NDK. The first Gradle invocation needs access to its dependencies.

## Reproduce synthetic parity

Activate a Python environment with PyTorch, Transformers, NumPy and the project dependencies. Use fresh output directories. The [verification guide](verification/README.md) covers fitted adapters, independent references, full validation cohorts and tablet capture.

```bash
verify="$android/verification"
work="$(mktemp -d)"
python "$verify/make_android_fixtures.py" --val-only --out "$work/fixtures"
parity=(python "$verify/verify_android_parity.py" --val-only --fixtures "$work/fixtures"
        --replay "$replay" --self-test)
"${parity[@]}" --backend cpu --out "$work/cpu"
BCI_VULKAN_VALIDATION=1 "${parity[@]}" --backend vulkan --out "$work/vk"
BCI_VULKAN_VALIDATION=1 BCI_VULKAN_FORCE_SPLIT_LANE=1 \
  "${parity[@]}" --backend vulkan --out "$work/split"
BCI_VULKAN_VALIDATION=1 BCI_VULKAN_FORCE_VIRTUAL_SUBGROUP_16=1 \
  "${parity[@]}" --backend vulkan --out "$work/virtual16"
python -m pytest -q tests/test_android_bci_exporters.py
```

The suite checks 7 SIRLOIN cache configurations, 30 FETTUCCINE participant and adapter combinations, 6 Qwen layout and prompt combinations, and 1 Studio library. Vulkan runs also include CPU fast-int8 controls. Check `vulkan_validation_errors` and `vulkan_validation_warnings` separately. Homebrew's layer can warn about the spelling of `VK_KHR_portability_subset` on MoltenVK.

To exercise the optional exported-pack tests, point `BCI_CORE_FIXTURES`, `BCI_FFI_FIXTURES` and `BCI_VULKAN_FIXTURES` at the **absolute** path to the generated fixtures directory and rerun the workspace suite. Use `BCI_FFI_TEST_VULKAN=1` to require both backends in the ABI suite.

[Historical M4 results](verification/M4_VALIDATION.md) describe C++ v1. The optional [comparison script](crates/bci-cli/tests/compare_with_cpp.py) accepts archived captures from that revision and a Rust capture from the same device and inputs. Run `python "$android/crates/bci-cli/tests/compare_with_cpp.py" --val-only "$ARCHIVED_CPU" "$work/cpu"` to compare decoded values and binary probes. Building the archived runtime is unnecessary for normal verification.

## Android arm64

The [app build](android_app/README.md#build) targets arm64-v8a, Android 13 (API 33) or newer. Set `ANDROID_HOME` to the SDK, install the Rust target and make the locked Cargo dependencies available. The [bridge helper](android_bridge/README.md) can also supply an already built JNI library with `-PbciPrebuiltJniDir=...`.

```bash
rustup target add aarch64-linux-android
cargo check --manifest-path "$manifest" --workspace --target aarch64-linux-android --offline --locked
export ANDROID_NDK_HOME="$ANDROID_HOME/ndk/27.2.12479018"
(cd "$android/android_app" && ./gradlew :app:assembleDebug)
```

The tablet runner uses a separate executable. Build it with the API 33 NDK linker. Its default path is `mobile/android_bci/target/aarch64-linux-android/release/bci_replay_rs`. To override the executable, pass `--replay PATH`.

```bash
host=linux-x86_64
if [[ "$(uname -s)" == Darwin ]]; then host=darwin-x86_64; fi
ndk_bin="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$host/bin"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$ndk_bin/aarch64-linux-android33-clang"
CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="-C link-arg=-Wl,-z,max-page-size=16384" \
  cargo build --manifest-path "$manifest" -p bci-cli --release --offline --locked --target aarch64-linux-android
PYTHON="$(command -v python)" bash "$verify/run_on_tablet.sh" --val-only --usb \
  --fixtures "$work/fixtures" --backend vulkan --out "$work/tablet"
```

## Replay options

- For streaming, pass `--sirloin PACK --corpus JSON`. Select `--modes greedy,beam3,beam8,beam16,pass2` or one width with `--beam 1|3|8|16`. Greedy verifies up to 15 tokens from the previous uncommitted draft by default. Use `--no-beam-draft` for the control and `--beam-draft` to request it explicitly. Pass 2 needs a dual-mode pack. `--reuse-frontend` aliases `--revision-reuse`. `--revision-draft` supplies a draft for revision.
- For whole-trial decoding use `--fettuccine PACK --corpus JSON`. For independent candidate scoring use `--qwen35 PACK --corpus JSON`. To rescore speech turns, add `--qwen35 PACK` and include `turn_rescore` in `--modes`. Use `--incremental-qwen` for prefix caching or `--live-qwen` for live Studio Beam-3. The default is MAP. `--mbr-temperature T` enables word-edit MBR.
- Studio uses `--sirloin PACK --studio-pack JSON` or the directory containing `conversation_pack.json`. It defaults to ConfLA3. `--paired-arrivals` checks the live trace with and without turn scoring. Use references produced with the same turn-end LM when adding one. The stock Studio fixture assumes no LM. `--closed-gate-backend cpu` can keep the main decoder on Vulkan.
- Studio can combine encoding and decoding on an already awake, same-day arrival. Use `--separate-arrivals` as a control. With live Beam-3, `--live-qwen-margin 1.5` skips Qwen for a single normalized text or a lead of at least 1.5 nats over every competing text. The default is zero, which disables this gate. Compare `live_qwen_calls` across runs to measure actual savings. `live_qwen_skipped_margin` counts qualifying proposals, including some that would already have avoided scoring. Check the transcript for regressions.
- `--allow-unseen-days` opts into replay on a day absent from the calibration table. Split, index and fitted-adapter day checks still apply. `--fast-int8` opts into supported CPU decoder kernels. `--steps-per-submission N` groups up to four Vulkan search steps. `--enable-coopmat` aliases `--coopmat` on compatible devices. `--pipeline-cache PATH` uses per-engine filename suffixes.
- `--paced` schedules 16-bin arrivals at 320 ms intervals and disables future and silence-background probes unless `--probes` or `--probe-out DIR` requests them. `--no-probes` conflicts with both. `--with-timing` belongs to the Python verifier and runs both timed variants separately.
- `--fp16-activations` requests typed Vulkan activations. The default keeps this optimization off. `--paced --soak-seconds 1800` runs a single continuous greedy Studio timeline. The [tablet runner](TABLET_BRINGUP.md) adds wireless power and thermal sampling.
- `--out REPORT.json` preflights and holds a regular file before loading models. A rejected replay preserves the previous report. Omit it or use `--out -` for JSON on stdout. Failures print to stderr and exit with status 1.

## Architecture and safety boundaries

| Rust component | Role and safety boundary |
| --- | --- |
| [bci-types](crates/bci-types/src/lib.rs) | Shared model manifests, runtime settings, errors and backend traits. Forbids unsafe Rust. |
| [bci-core](crates/bci-core/src/lib.rs) | Validates packs, controls search, streaming, Studio, FETTUCCINE sessions and turn rescoring, and writes replay reports. Unsafe code is denied at the crate root and allowed only in the private [mmap module](crates/bci-core/src/mmap.rs) for mappings, descriptor ownership and platform telemetry. |
| [bci-cpu](crates/bci-cpu/src/lib.rs) | CPU models and a pool of up to four workers. Unsafe operations cover Arm kernels, platform math and feature discovery, worker lifetime and affinity, and mapped files and descriptors. |
| [bci-vulkan](crates/bci-vulkan/src/lib.rs) | Rust host for the [Vulkan compute shaders](shaders/). Unsafe operations are concentrated in the `ash` device, command, buffer and pipeline cache wrappers and descriptor handling. |
| [bci-ffi](crates/bci-ffi/src/lib.rs) | [C ABI](include/bci/) and [JNI](crates/bci-ffi/src/jni_bridge.rs) entry points isolate raw pointers and handles. The [streaming adapter](crates/bci-ffi/src/streaming.rs) and session runtime forbid unsafe Rust. The CLI calls the adapter through its safe Rust API. |
| [bci-cli](crates/bci-cli/src/main.rs) | Forbids unsafe Rust. Selects the CPU or Vulkan implementation, dispatches to [core replay](crates/bci-core/src/replay.rs), and writes JSON for the [Python verifier](verification/verify_android_parity.py). |

Use a directory or borrowed file descriptors for the shared streaming adapter. For interfaces that take ownership, transfer detached descriptors once, including on failure. Join users of a native handle before closing it. The CPU, Vulkan and FFI crates deny unsafe operations inside unsafe functions unless the operations are in explicit unsafe blocks.
