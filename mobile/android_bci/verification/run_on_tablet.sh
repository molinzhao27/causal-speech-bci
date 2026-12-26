#!/usr/bin/env bash
# Stage only validated inputs. The host compares native JSON and probes with PyTorch.
set -euo pipefail
usage() {
  echo "       $0 --bringup --val-only --connect HOST:PORT --out DIR ... [--wave4] [--qwen-4b PACK]" >&2
  echo "       --bringup --help lists the individual idle, Pass-2 union, adaptive live and context options." >&2
  echo "Usage: $0 --val-only [--replay BINARY] --fixtures DIR --out REPORT_DIR [--serial SERIAL | --usb | --connect HOST:PORT] [--backend vulkan|cpu] [--only sirloin ...] [--case NAME]" >&2
  echo "       Direct --sirloin / --fettuccine / --qwen35 and --corpus options also pass through to verify_android_parity.py." >&2
  exit 2
}
script_dir=$(cd "$(dirname "$0")" && pwd -P)
adb_bin=${ADB:-adb}
python_bin=${PYTHON:-python3}
# Keep the single-backend capture interface. A bring-up run builds both
# binaries, verifies the APK and drives the full unplugged device matrix.
for option in "$@"; do
  if [[ $option == --bringup ]]; then
    exec "$python_bin" "$script_dir/tablet_bringup.py" "$@"
  fi
done
backend=vulkan
serial=""
wireless=""
usb=0
val_only=0
replay=""
out=""
args=()
seen_backend=0
value_required() {
  [[ $# -ge 2 && -n $2 && $2 != -* ]] || usage
}
while (($#)); do
  case "$1" in
    --val-only) val_only=1 ;;
    --fp16-activations|--coopmat|--force-virtual-subgroup16) args+=("$1") ;;
    --threads)
      value_required "$@"
      args+=("$1" "$2")
      shift ;;
    --usb) usb=1 ;;
    --serial|--connect|--wireless|--backend|--replay|--binary|--out)
      value_required "$@"
      case "$1" in
        --serial) [[ -z $serial ]] || usage; serial=$2 ;;
        --connect|--wireless) [[ -z $wireless ]] || usage; wireless=$2 ;;
        --backend) [[ $seen_backend == 0 ]] || usage; backend=$2; seen_backend=1 ;;
        --replay|--binary) [[ -z $replay ]] || usage; replay=$2 ;;
        --out) [[ -z $out ]] || usage; out=$2 ;;
      esac
      shift ;;
    --fixtures|--case|--sirloin|--fettuccine|--qwen35|--studio-pack|--studio-qwen35|--corpus|--golden|--checkpoint-dir|--checkpoint|--adapter|--kv-cache)
      value_required "$@"
      args+=("$1" "$2")
      shift ;;
    --only)
      value_required "$@"
      args+=("$1")
      while [[ $# -gt 1 && $2 != -* ]]; do
        case "$2" in
          sirloin|fettuccine|qwen35|studio) args+=("$2") ;;
          *) usage ;;
        esac
        shift
      done ;;
    --require-full-validation|--allow-pack-self-reference) args+=("$1") ;;
    *) usage ;;
  esac
  shift
done
[[ $val_only == 1 && -n $out && ${#args[@]} -gt 0 ]] || usage
replay=${replay:-"$script_dir/../target/aarch64-linux-android/release/bci_replay_rs"}
[[ -f $replay ]] || { echo "Missing Android replay binary at $replay. Build bci-cli for aarch64-linux-android or pass --replay." >&2; exit 2; }
[[ $backend == cpu || $backend == vulkan ]] || usage
[[ $out != *.json ]] || usage
if [[ -n $wireless ]]; then
  [[ -z $serial && $usb == 0 && $wireless == *:* && $wireless != -* ]] || usage
  "$adb_bin" connect "$wireless"
  serial=$wireless
elif [[ $usb == 1 ]]; then
  [[ -z $serial ]] || usage
  serial=$("$adb_bin" -d get-serialno)
elif [[ -z $serial ]]; then
  serial=$("$adb_bin" get-serialno)
fi
[[ -n $serial && $serial != unknown ]] || usage
device=("$adb_bin" -s "$serial")
[[ $("${device[@]}" get-state) == device ]] || { echo "Device unavailable: $serial" >&2; exit 1; }
mkdir -p "$out"
[[ ! -e $out/summary.json && ! -e $out/self-test ]] || { echo "Choose a fresh report directory" >&2; exit 2; }
"${device[@]}" shell getprop |
  awk -v serial="$serial" '!index(tolower($0), "serial") && !index($0, serial)' > "$out/getprop.txt"
if ! "${device[@]}" shell vulkaninfo > "$out/vulkaninfo.txt" 2>&1; then
  # Stock Android commonly exposes the Vulkan JSON command without vulkaninfo.
  "${device[@]}" shell cmd gpu vkjson > "$out/vkjson.txt" 2>&1 || {
    echo "Device has neither vulkaninfo nor cmd gpu vkjson. See captured diagnostics." >&2
  }
fi
capture_state() {
  "${device[@]}" shell dumpsys battery > "$out/battery-$1.txt" 2>&1 || true
  "${device[@]}" shell dumpsys thermalservice > "$out/thermal-$1.txt" 2>&1 || true
}
# stayon only works on external power. Preserve the user's original timeout
# even if setup, replay, a parity check or a signal interrupts the run.
old_timeout=$("${device[@]}" shell settings get system screen_off_timeout | tr -d '\r')
[[ $old_timeout == null || $old_timeout =~ ^[0-9]+$ ]] || { echo "Cannot read screen timeout" >&2; exit 1; }
finish() {
  capture_state after
  if [[ $old_timeout == null ]]; then
    "${device[@]}" shell settings delete system screen_off_timeout >/dev/null
  else
    "${device[@]}" shell settings put system screen_off_timeout "$old_timeout"
  fi
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
"${device[@]}" shell settings put system screen_off_timeout 2147483647
"${device[@]}" shell input keyevent KEYCODE_WAKEUP
capture_state before
"$python_bin" "$script_dir/verify_android_parity.py" --val-only --replay "$replay" \
  --backend "$backend" --out "$out" --adb "$adb_bin" --adb-serial "$serial" \
  --self-test --with-timing "${args[@]}"
