#!/usr/bin/env bash
# Run from any directory. The optional destination is a jniLibs root.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
export PATH="$HOME/.cargo/bin:$PATH"
triple=aarch64-linux-android
target="$root/target"
args=(--manifest-path "$root/Cargo.toml" -p bci-ffi --target "$triple"
      --target-dir "$target" --offline --locked)

if (( $# > 1 )); then
    echo "Usage: $0 [--check | JNI_LIBS_DIR]" >&2
    exit 2
fi
# A destination means Gradle (or another caller) needs a real library.
if [[ ${1:-} == --check || ( $# -eq 0 && -z ${ANDROID_NDK_HOME:-} ) ]]; then
    echo "Checking $triple without linking." >&2
    exec cargo check "${args[@]}"
fi
: "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME or use --check to type-check without linking}"

case "$(uname -s)" in
    Darwin) host=darwin-x86_64 ;; # The NDK ships universal binaries under this name.
    Linux) host=linux-x86_64 ;;
    *) echo "Select an NDK for a macOS or Linux host." >&2; exit 1 ;;
esac
bin="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$host/bin"
linker="$bin/${triple}33-clang"
if [[ ! -x "$linker" ]]; then
    echo "Android API 33 linker not found at $linker" >&2
    exit 1
fi
if [[ -z "${GLSLC:-}" ]] && ! command -v glslc >/dev/null; then
    export GLSLC="$ANDROID_NDK_HOME/shader-tools/$host/glslc"
    if [[ ! -x "$GLSLC" ]]; then
        echo "Set GLSLC to an executable glslc from the Vulkan SDK or NDK." >&2
        exit 1
    fi
fi

export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$linker"
# Match the app's flexible page size build. The packaged name is what
# System.loadLibrary("bci_jni") requests.
flags="-C link-arg=-Wl,-z,max-page-size=16384 -C link-arg=-Wl,-soname,libbci_jni.so"
export RUSTFLAGS="${RUSTFLAGS:-} $flags"
cargo build "${args[@]}" --release

lib="$target/$triple/release/libbci_ffi.so"
"$bin/llvm-nm" -D --defined-only "$lib" | python3 "$root/android_bridge/check_exports.py"
if ! "$bin/llvm-readelf" -dW "$lib" | grep -E '\(SONAME\).*\[libbci_jni\.so\]' >/dev/null; then
    echo "Expected the Android ELF SONAME to be libbci_jni.so" >&2
    exit 1
fi
"$bin/llvm-readelf" -lW "$lib" | awk '
    $1 == "LOAD" {
        loads++
        if ($NF !~ /^0x(4000|8000|[1-9a-fA-F][[:xdigit:]]{4,})$/) bad=1
    }
    END {
        if (!loads || bad) {
            print "Expected all ELF LOAD segments to be aligned to at least 16 KiB" > "/dev/stderr"
            exit 1
        }
    }'
stage="${1:-$target/jniLibs}/arm64-v8a"
mkdir -p "$stage"
install -m 755 "$lib" "$stage/libbci_jni.so"
printf 'Built %s\nStaged %s\n' "$lib" "$stage/libbci_jni.so"
