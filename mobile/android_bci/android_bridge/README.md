# Rust JNI and C ABI

The [Compose app](../android_app/README.md) loads the [Rust JNI entry points](../crates/bci-ffi/src/jni_bridge.rs) from `libbci_jni.so`. [C11 callers](../crates/bci-ffi/tests/host/client.c) use the same library through the two headers in [include/bci](../include/bci/). The C++ v1 implementation is archived at `fb7eef8`.

## Build the arm64 library

Run from the repository root on macOS or Linux. Use stable Rust, Python 3 and a populated Cargo cache. The helper uses `--offline --locked`. Shader compilation needs a Vulkan 1.3-capable `glslc` on `PATH`, an absolute executable in `GLSLC`, or the NDK shader tools when linking. Older compilers may omit the optional cooperative matrix shader.

```sh
export PATH="$HOME/.cargo/bin:$PATH"
android=mobile/android_bci
bridge="$android/android_bridge"
rustup target add aarch64-linux-android
"$bridge/build_android_rs.sh" --check
export ANDROID_NDK_HOME="$ANDROID_HOME/ndk/27.2.12479018"
"$bridge/build_android_rs.sh"
```

`--check` type-checks without linking. With no arguments and no `ANDROID_NDK_HOME`, the helper also runs this check. An explicit destination always requires the NDK.

The regular build uses the NDK API 33 linker. It verifies exported names, the ELF SONAME and at least 16 KiB alignment for every load segment. Cargo emits `target/aarch64-linux-android/release/libbci_ffi.so` under the workspace. The helper copies it to `target/jniLibs/arm64-v8a/libbci_jni.so` by default. An optional directory argument replaces the `target/jniLibs` root.

The app's default Gradle task calls this helper with a generated directory under `app/build`. For a prebuilt library, pass a directory containing the ABI subdirectory to Gradle. Use the Android SDK and cached Gradle dependencies for this offline build.

```sh
(cd "$android/android_app" && ./gradlew --offline \
    -PbciPrebuiltJniDir="$PWD/../target/jniLibs" :app:assembleDebug)
```

## Test on the host

The [host script](verify_host.sh) needs a C11 compiler, `nm`, Python 3 and JDK 17 with JNI headers. It generates Java declarations from the Kotlin signatures, checks the exported symbols, and exercises C and Java clients on temporary validation packs. The JVM runs with assertions and `-Xcheck:jni`. No Android tooling is required.

```sh
bash "$bridge/verify_host.sh"
(cd "$android/android_app" && ./gradlew :hostTests:test)
```

To run the client against the compiled Kotlin classes, set `KOTLIN_STDLIB` to the absolute path to the Gradle Kotlin standard library JAR after running the host suite.

```sh
BCI_FFI_KOTLIN_CLASSPATH="$PWD/$android/android_app/hostTests/build/classes/kotlin/main:$KOTLIN_STDLIB" \
  bash "$bridge/verify_host.sh"
```

For all four live and idle backend pairings and both offline backends, configure the [Vulkan validation layer](../README.md#build-and-test) and use the [synthetic suite](../verification/README.md#synthetic-parity). The optional comparison checks Studio arrivals including score bits, SIRLOIN Greedy, Beam-3 and Pass-2 token IDs, and FETTUCCINE Greedy token IDs. C tests exercise Qwen loading and recovery through Studio. The CLI provides standalone Qwen scoring.

```sh
work="$(mktemp -d)"
python "$android/verification/make_android_fixtures.py" --val-only --out "$work/fixtures"
BCI_FFI_FIXTURES="$work/fixtures" BCI_FFI_TEST_VULKAN=1 BCI_VULKAN_VALIDATION=1 \
  bash "$bridge/verify_host.sh"
```

See the [device test instructions](../android_app/README.md#jvm-and-device-tests) for the optional Android instrumentation suite.

## ABI and ownership

[check_exports.py](check_exports.py) compares the exported `bci_*` and `Java_*` symbols to the checked-in declarations and rejects missing or extra names.

| Public contract | Rust implementation |
| --- | --- |
| [c_api.h](../include/bci/c_api.h) | All 12 base symbols and the C layouts for options and named file descriptors |
| [c_api_extensions.h](../include/bci/c_api_extensions.h) | All 10 v3 extension symbols, including incremental turn scoring and live Beam-3 rescoring |
| [NativeBridge.kt](../android_app/app/src/main/java/org/bitexperiments/bci/NativeBridge.kt) | All 15 JNI methods under `Java_org_bitexperiments_bci_NativeBridge_`, including direct-buffer streaming and typed `NativeFailure` errors |

- C clients include the existing headers. Free each successful JSON result once with `bci_free_string`. Read `bci_last_error_code` on the failing thread immediately after failure. A nonempty error buffer receives NUL-terminated UTF-8.
- For each pack, supply a directory or a named array of detached descriptors. Ownership transfers on entry, even if validation or loading fails. Keep the backing files immutable while the model is mapped. Disable rescoring to release Qwen. Replacement releases the old model before loading the next one, and a failed load leaves live decoding available with rescoring off.
- A zero-initialized C options struct selects CPU, greedy search, 48 tokens and a 0.35 CTC threshold. Kotlin supplies an explicit threshold in `(0, 1]`. Samples must be finite with `abs(x) < 65504`.
- After loading Qwen, call `bci_studio_set_incremental_qwen` (`studioSetIncrementalQwen`) for turn-end prefix caching. With Beam-3, `bci_studio_set_live_qwen_rescore` (`studioSetLiveQwenRescore`) can also score live candidates. Both options default to off. Live scoring shares the turn cache and suppresses speculative prefill during the hold. Reapply both settings after replacing the model.
- Pass the original unmasked recording to `bci_studio_step_mixed_json`. JNI always uses this behavior, including an explicit `dayStart = 0`. Dropped `-100` rows then preserve idle preroll. Use aligned direct native-order float input and a writable direct output buffer exclusively for the duration of the call. Read exactly the returned byte count.
- Operations on a handle are serialized. `bci_studio_cancel_benchmark` may interrupt a running benchmark from another thread. Stop and join all calls, including cancellation, before closing a C handle once.
