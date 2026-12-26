#!/usr/bin/env bash
# Build a host cdylib, check exact exported names and run actual C and JVM
# clients on the same temporary packs as the Rust ABI tests.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
export PATH="$HOME/.cargo/bin:$PATH"
bridge="$root/android_bridge"
clients="$root/crates/bci-ffi/tests/host"
target="${CARGO_TARGET_DIR:-$root/target}"
[[ "$target" = /* ]] || target="$PWD/$target"
args=(--manifest-path "$root/Cargo.toml" -p bci-ffi
      --target-dir "$target" --offline --locked)
cargo build "${args[@]}"

case "$(uname -s)" in
    Darwin)
        os=darwin
        library="$target/debug/libbci_ffi.dylib"
        list_symbols=(nm -gU)
        if [[ -z "${JAVA_HOME:-}" && -d /opt/homebrew/opt/openjdk/libexec/openjdk.jdk/Contents/Home ]]; then
            JAVA_HOME=/opt/homebrew/opt/openjdk/libexec/openjdk.jdk/Contents/Home
        fi
        JAVA_HOME=${JAVA_HOME:-$(/usr/libexec/java_home)}
        ;;
    Linux)
        os=linux
        library="$target/debug/libbci_ffi.so"
        list_symbols=(nm -D --defined-only)
        JAVA_HOME=${JAVA_HOME:-$(dirname "$(dirname "$(readlink -f "$(command -v javac)")")")}
        ;;
    *) echo "Host checks require Linux or macOS" >&2; exit 1 ;;
esac
tmp=$(mktemp -d "$target/clients.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
# macOS can strip DYLD_* when launching the client shell or a signed JVM.
# Resolve Homebrew's bare layer filename in a private copy of its manifest.
if [[ $os == darwin && ${BCI_VULKAN_VALIDATION:-} == 1 ]]; then
    layers=${VK_LAYER_PATH:-/opt/homebrew/share/vulkan/explicit_layer.d}
    manifest="$layers/VkLayer_khronos_validation.json"
    layer=libVkLayer_khronos_validation.dylib
    if [[ $layers == /opt/homebrew/* && -f $manifest && -f /opt/homebrew/lib/$layer ]]; then
        sed "s|\"$layer\"|\"/opt/homebrew/lib/$layer\"|" "$manifest" > "$tmp/${manifest##*/}"
        export VK_LAYER_PATH="$tmp"
    fi
fi
ln -s "$library" "$tmp/libbci_jni.${library##*.}"
"${list_symbols[@]}" "$library" | python3 "$bridge/check_exports.py" --java-out "$tmp/NativeBridge.java"
jvm_args=("$tmp/NativeBridge.java")
if [[ -n "${BCI_FFI_KOTLIN_CLASSPATH:-}" ]]; then
    echo "Using the Android app's compiled Kotlin classes"
    jvm_args=(-classpath "$BCI_FFI_KOTLIN_CLASSPATH")
fi
cc=${CC:-cc}
"$cc" -std=c11 -Wall -Wextra -Werror -I"$root/include" "$clients/client.c" \
    -L"$target/debug" -Wl,-rpath,"$target/debug" -lbci_ffi -o "$tmp/client"
"$JAVA_HOME/bin/javac" --release 17 -d "$tmp" -h "$tmp" "${jvm_args[@]}" "$clients/Client.java"
"$cc" -std=c11 -Wall -Wextra -Werror -shared -fPIC -I"$tmp" -I"$JAVA_HOME/include" \
    -I"$JAVA_HOME/include/$os" "$clients/descriptors.c" -o "$tmp/descriptors.so"

cat > "$tmp/run" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
dir=$(dirname "$0")
"$dir/client" "$@"
"$JAVA_HOME/bin/java" -ea -Xcheck:jni --enable-native-access=ALL-UNNAMED \
    -Djava.library.path="$dir" -cp "$dir${BCI_FFI_KOTLIN_CLASSPATH:+:$BCI_FFI_KOTLIN_CLASSPATH}" \
    org.bitexperiments.bci.Client "$dir/descriptors.so" "$@"
EOF
chmod +x "$tmp/run"
export JAVA_HOME BCI_FFI_CLIENT_RUNNER="$tmp/run"
cargo test "${args[@]}" --test abi -- --nocapture 2>&1 | tee "$tmp/abi.log"
# A failed Vulkan probe can fall back to CPU in the clients. Surface its diagnostics.
if grep -Fq '[Vulkan validation error]' "$tmp/abi.log"; then
    exit 1
fi
