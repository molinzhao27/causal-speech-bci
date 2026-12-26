# Speech BCI Studio for Android

The Jetpack Compose tablet app replays **validation recordings** through the [Rust workspace](../README.md). Its CPU and Vulkan 1.3 backends share the same Rust JNI bridge. The Vulkan backend embeds GLSL 4.60 compute shaders compiled to SPIR-V. C++ v1 is archived at `fb7eef8`. Use only exports produced with `--val-only`. Keep BIT-test locked. The app rejects model stubs, mismatched validation fingerprints, and incomplete packs. The APK contains no model or recording data. The app has no network or broad storage permission.

## Build

Run from `mobile/android_bci/android_app` with JDK 17, the Gradle 8.13 wrapper, SDK platform 35 and build tools 35.0.0. Set `ANDROID_HOME` or `sdk.dir` in `local.properties`. For a source build, install NDK 27.2.12479018, Rust, Python 3 and `glslc` (on `PATH`, via `GLSLC`, or in the NDK). Use `ANDROID_NDK_HOME` for a standalone NDK or `-Pbci.ndkVersion=...` for a different SDK-managed revision.

```sh
export PATH="$HOME/.cargo/bin:$PATH"
rustup target add aarch64-linux-android
# Populate the Cargo cache once when dependencies are available.
cargo fetch --manifest-path ../Cargo.toml --locked --target aarch64-linux-android
./gradlew :app:assembleDebug :app:assembleRelease :app:testDebugUnitTest :app:lintDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Gradle's `buildRustJni` task runs the [bridge helper](../android_bridge/build_android_rs.sh) before packaging. Cargo builds `bci-ffi` in release mode with `--offline --locked`. The helper checks the C and JNI exports, ELF library name and 16 KiB alignment, then stages `app/build/generated/rustJniLibs/arm64-v8a/libbci_jni.so`. [NativeBridge.kt](app/src/main/java/org/bitexperiments/bci/NativeBridge.kt) loads it with `System.loadLibrary("bci_jni")`. No CMake step or C++ runtime is required.

For offline CI with cached Gradle dependencies, point `bciPrebuiltJniDir` at a directory containing `arm64-v8a/libbci_jni.so`. A relative directory resolves from `android_app/`. The prebuilt task checks the ELF type, architecture and 16 KiB alignment of every loadable segment and stages only this file. Use a trusted [bridge build](../android_bridge/README.md) with the matching ABI. This path needs the SDK and skips Cargo and the NDK.

```sh
./gradlew --offline -PbciPrebuiltJniDir="$PWD/../target/jniLibs" :app:assembleDebug
```

The installable debug APK and unsigned release APK target API 35 and support arm64-v8a devices from API 33. Use the signed release APK for sustained measurements. Sign the unsigned release with your own key and install it on the tablet. Keep credentials outside this repository. For example, point `KEYSTORE` and `KEY_ALIAS` at an existing key and run the following commands. The signing tool prompts for the password.

```sh
tools="$ANDROID_HOME/build-tools/35.0.0"
"$tools/apksigner" sign --ks "$KEYSTORE" --ks-key-alias "$KEY_ALIAS" \
    --out /tmp/bci-release.apk app/build/outputs/apk/release/app-release-unsigned.apk
"$tools/apksigner" verify /tmp/bci-release.apk
adb install -r /tmp/bci-release.apk
```

An update requires the same signing key as the installed app. Preserve imported data and reports before switching signing keys. Both APK variants use the release Rust profile by default. A debuggable APK is still useful for profiling and fixture tests. Each benchmark records the actual native `build_type` together with `app_version`, `device_model` and `weight_sha256`.

### JVM and device tests

The host module compiles the same Kotlin session, data, and scoring code with an injected test engine. The first command needs only JDK 17 and dependency access on its first run. It bypasses the Android plugin, SDK, NDK and Cargo. The remaining commands use the app build described above.

```sh
./gradlew :hostTests:test
./gradlew :app:testDebugUnitTest :app:assembleDebug :app:assembleDebugAndroidTest
./gradlew :app:connectedDebugAndroidTest
```

For the tablet layout, use a 2960 × 1848 landscape arm64 AVD at 240 dpi. The default instrumented suite exercises the activity, foreground service, power reader, read-only report access, detached descriptors and Compose workflow. The optional native suite needs only synthetic validation fixtures, generated with the repository's verification Python environment. Use an empty local scratch destination.

```sh
mkdir -p .tmp
python ../verification/make_android_fixtures.py --val-only --out .tmp/fixtures
./gradlew :app:assembleDebug :app:assembleDebugAndroidTest
adb install -r -t app/build/outputs/apk/debug/app-debug.apk
adb install -r -t app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
adb shell run-as org.bitexperiments.bci mkdir -p cache/fixtures
( cd .tmp/fixtures && COPYFILE_DISABLE=1 tar -cf - studio sirloin/tiny-t15-00-w8 fettuccine/tiny-t15-* ) |
    adb shell -T run-as org.bitexperiments.bci tar -C cache/fixtures -xf -
adb shell am instrument -w -e fixtures fixtures \
    org.bitexperiments.bci.test/androidx.test.runner.AndroidJUnitRunner
```

Add `-e checkVulkan true` before the runner name to require Vulkan for the paced cohort, the descriptor-based Studio replay and FETTUCCINE. Keep the CPU run as the baseline. For a paired LM check, generate an index-matched synthetic companion before the tar step.

```sh
PYTHONPATH=../verification python -B - --val-only <<'PY'
import json, sys
from pathlib import Path
from qwen35_fixture import weights, write_pack
assert sys.argv[1:] == ["--val-only"]
root = Path(".tmp/fixtures/studio")
data = json.loads((root / "conversation_pack.json").read_text())
assert data["split"] == "val" and data["is_architecture_stub"]
write_pack(root / "qwen", weights(42), "linear", data["val_index_sha256"], val_only=True)
PY
```

The companion exercises Beam-3 rescoring, cache telemetry, word-boundary throttling and toggling on a single handle. Its random weights can change the released sentence. The test compares cached releases with stateless Qwen on the same pack. The default Studio golden file covers acoustic releases only.

With the fixtures installed, this optional long check repeats a paced native trial through the real session owner and foreground service. Use wireless ADB, disconnect external power, and allow at least five minutes. The check requires Android's battery reading, a continuous unplugged window and a complete report. Its scratch reports are deleted after the assertions. For a retained measurement, run the benchmark from the app instead.

```sh
adb shell am instrument -w -e fixtures fixtures -e checkSoak true \
    -e class org.bitexperiments.bci.NativeIntegrationTest#pacedCohortPublishesNativeTimesAndTheRequestedBackend \
    org.bitexperiments.bci.test/androidx.test.runner.AndroidJUnitRunner
```

The fixture harness accepts synthetic model manifests only, inside the debuggable app's cache. Real models belong in the normal pack directories. A software Vulkan device can exercise the shader and JNI paths. Emulated battery state checks the monitoring logic only. Throughput, battery life, thermal behavior and physical microSD handling need verification on the intended hardware.

## Load recordings and weights

1. Place each pack in its own directory under `files/packs` or the app's external files directories, including removable volumes. Rescan after changing cards. The scanner visits up to three subdirectory levels and reads metadata on the session worker. Removable volumes use detached descriptors so the CPU backend reads weights into memory and can handle card removal without a stale file mapping.
2. In **Settings & packs**, choose **Link folder** to keep a model in a document tree. Select the folder containing its manifest. Android persists read permission. The app passes named detached file descriptors to native code and closes them on every failure path. **Unlink** releases the permission.
3. For providers that do not support random access, select **Import copy**. The foreground service protects the import. Each folder is listed once and unnamed entries are skipped. The app verifies the staged copy before publication and removes abandoned `.incoming-*` directories at startup. Recording and validation folders are always staged locally. Allow free space for a complete copy.
4. Select a model and recording library with matching `val_index_sha256` and channel count. All manifests and corpora require `split` set to `val`. See the [daily adapter export instructions](../verification/README.md#fitted-daily-adapters). The optional daily adapter must match the FETTUCCINE checkpoint, validation index, channels, and recording day. For older exports without `adapter_day`, explicitly choose the fitted file.

| Folder | Required files |
| --- | --- |
| SIRLOIN | `bundle_manifest.json`, `metal_weights.bin`, `day_affines.bin`, `sink_states.npz`, `tokenizer_meta.json` |
| FETTUCCINE | `fettuccine_manifest.json`, `fettuccine_weights.bin`, `fettuccine_sidecars.npz`, `tokenizer_meta.json`, plus `day_affines.bin` when declared |
| Qwen3.5 | `qwen35_manifest.json`, `qwen35_weights.bin`, `qwen35_tokenizer.json` in schema 2 linear layout |
| Studio | `conversation_pack.json`, `conversation_pack.bin` with T15 512-channel binary16 recordings |
| Validation corpus | A JSON object with `trials` and its referenced recording files. Each trial carries an ID, day, bin count and `spikes` or `spikes_file`. Little-endian float16/float32 raw files, C-order NumPy matrices and inline arrays are supported. |

## Replay and compare

**Studio** starts with Greedy, ConfLA-3, a fixed 0.35 gate, long pause hold and LM scoring off. Pick a trial by ID or recording date without seeing its attempted words. Use **Solo**, **+** or **Dice** to build a take. Select a block to edit or split it. Replay advances 16 recorded 20 ms bins per arrival, including the final partial packet. The raster displays only observed TX samples. Repeated pauses use recorded rest. Ending the recording leaves any draft unreleased. **+10 s rest & replay** retries with additional recorded samples when a same-day rest donor exists.

Turn-end scoring uses a matching Qwen3.5-0.8B or 2B Base pack. Toggling it off releases the extra model and clears both Qwen options. The transcript shows the original words alongside a revision. Live WER includes the original draft, displayed WER includes revisions and any remaining draft, and released WER counts autonomous releases only. Partner messages are excluded.

When **Turn-End LM Rescore** is on, two independent options appear in **Settings & packs**. Both start off. The corresponding C entry points are part of the v3 extensions.

- **Incremental Qwen Prefix Cache** reuses committed words at release. With live scoring off, the decoder warms the cache once near the end of a hold. A failed warmup leaves the regular cold scoring path available.
- **Live Incremental Qwen (Beam-3)** lets Qwen influence the draft before release. Switching to Greedy or Beam-8 disables live scoring. The default rewrite threshold is 0.15. Higher thresholds can reduce flicker and delay corrections. **Score at word boundaries only** skips calls when just the unfinished final word changes. Diagnostics show time, cached tokens and memo reuse for the latest live call. Both scoring options share one cache when enabled together.
- **Acoustic margin** defaults to **Margin off**. At 0.5, 1.5 or 3.0 nats the app accepts Whisper's winner when the candidates agree after normalization or its acoustic score leads the best other text by at least that amount. A higher threshold skips fewer calls. The diagnostics show calls and qualifying proposals for the last update. A skip can affect the displayed words. Compare the [matched validation runs](../TABLET_BRINGUP.md) before enabling it. The original JNI method still handles zero margin. Positive margins use an additional JNI method and leave the C ABI unchanged.

A GPU context loss restores the last released turn and rebuilds decoder history from the observed prefix. Recovery verifies release times and endpoint types and keeps the original text and revisions. It reruns Qwen during recovery only if live scoring participates in decoding. A second loss switches both paths to CPU. A near-tie may change the replayed text on that switch. Subsequent restores on the same backend must match its replayed text exactly.

**Settings & packs** offers a fixed 0.35 wake threshold, a checkpoint-specific calibrated value when available, and a custom threshold in (0, 1]. Vulkan cooperative matrices are off by default. Enable them to request the optimized path on supporting devices. The playback deadline is 320 ms at normal speed and about 213 ms at 1.5×.

**FETTUCCINE** runs a full trial from the selected recording day. Compare zero-shot against physical and shuffled block rotations, shift/scale, full rotation, affine, block-affine, low-rank and latent arms. Changing the input adapter reuses the base model. Latent and combined arms open the full fitted pack. Changing the trial clears the comparison. A corpus can set `max_tokens` for both offline and streaming validation. The defaults are 96 for FETTUCCINE and 48 for SIRLOIN.

**Benchmark** runs one synchronous native request per validation trial. Every recording day must have a map in a day-conditioned pack. Greedy is selected by default. Pass-2 requires positive `pass2_max_bins`. Selecting multiple searches measures their combined chunk latency. Use one search per run for independent latency and deadline measurements. The 320 ms clock is local to each trial. Stop takes effect after the current native call. The report contains per-trial output, pooled chunk percentiles, deadline misses, shared-encoder-aware GPU time, per-mode word edits and a power trace. It is atomically checkpointed in private `files/reports` every 30 seconds at trial boundaries and on completion or stop. Interrupted runs are marked incomplete. **Share JSON** opens Android's chooser only on request. Reports may include sensitive trial IDs, decoded text, references and device measurements.

**Battery soak** requires wireless ADB with USB and all other external power disconnected. Choose 5 or 30 minutes. Paced replay repeats short cohorts as needed and stops at the first trial boundary after the target. `cohort_completed` records whether a full pass finished. A valid timed run may cover only part of a long cohort. The report includes time-weighted `unplugged_run_average_mw` and `unplugged_5min_average_mw`.

The signed `current_raw` value is stored alongside `current_unit` (`uA`, `mA` or `invalid`) and normalized `current_ua`. While unplugged with the screen on, a nonzero magnitude below 20,000 is treated as milliamps. When available, a charge-counter change of at least 500 µAh over at least a minute provides an independent unit check. Power in mW is the magnitude of current in µA times voltage in mV divided by 1,000,000. Zero current, a failed counter check, external power, missing readings or a gap above 30 seconds invalidate a soak. The app checks charging state and cannot identify the ADB transport.

## Runtime boundaries

The activity observes immutable state. One executor owns all native model handles. The foreground service holds a renewable, time-limited partial wake lock during playback, benchmark runs, offline decoding and folder imports. A single **Step 320 ms** uses no service. The notification requests a stop and the owner closes handles after in-flight JNI work drains. Idle handles are released when the activity stops outside a configuration change. Grant the notification permission in settings to make the Stop action visible.

The [Rust JNI bridge](../crates/bci-ffi/src/jni_bridge.rs) checks the input shape and direct buffer bounds, passes the original spikes and day offset to the session, then copies the UTF-8 JSON prediction into the reused output buffer. JSON serialization and parsing still allocate. The [public C ABI](../include/bci/) is available to separate clients. Under `codeCacheDir` the app uses `bci_vk_sirloin.cache`, `bci_vk_fettuccine.cache` and `bci_vk_qwen35.cache`.

## Project files

Paths are relative to this Gradle project.

| Directory | Files |
| --- | --- |
| `.` | `.gitignore`, `README.md`, `build.gradle.kts`, `gradle.properties`, `gradlew`, `gradlew.bat`, `settings.gradle.kts` |
| `app` | `build.gradle.kts` |
| `app/src/androidTest/java/org/bitexperiments/bci` | `ActivityTest.kt`, `NativeIntegrationTest.kt`, `StudioComposeTest.kt` |
| `app/src/main` | `AndroidManifest.xml` |
| `app/src/main/java/org/bitexperiments/bci` | `MainActivity.kt`, `NativeBridge.kt`, `SessionService.kt`, `StreamingSession.kt`, `StudioViewModel.kt` |
| `app/src/main/java/org/bitexperiments/bci/data` | `AndroidPower.kt`, `AndroidStorage.kt`, `Benchmark.kt`, `Conversation.kt`, `Offline.kt`, `PackManager.kt`, `PowerMonitor.kt`, `RasterRing.kt`, `Transcript.kt`, `ValidationCorpus.kt` |
| `app/src/main/java/org/bitexperiments/bci/ui` | `BenchmarkScreen.kt`, `ComposerPane.kt`, `DiagnosticsHUD.kt`, `FettuccineScreen.kt`, `NeuralRasterCanvas.kt`, `SettingsSheet.kt`, `StudioApp.kt`, `StudioScreen.kt`, `TranscriptPane.kt` |
| `app/src/main/res/drawable` | `ic_studio.xml` |
| `app/src/main/res/values` | `strings.xml` |
| `app/src/main/res/xml` | `data_extraction_rules.xml`, `report_paths.xml` |
| `app/src/sharedTest/java/org/bitexperiments/bci` | `FakeEngine.kt`, `SyntheticData.kt` |
| `app/src/test/java/org/bitexperiments/bci` | `BenchmarkTest.kt`, `ConversationTest.kt`, `FettuccineTest.kt`, `PackManagerTest.kt`, `PowerMonitorTest.kt`, `StudioViewModelTest.kt` |
| `gradle/wrapper` | `gradle-wrapper.jar`, `gradle-wrapper.properties` |
| `hostTests` | `build.gradle.kts` |
