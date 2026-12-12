#!/bin/bash
# Exercise all packed kernels without a checkpoint or recorded neural data.
set -euo pipefail
if [[ ${1:-} != --val-only || $# -gt 2 || ( $# -eq 2 && $2 != --simulator ) ]]; then
  echo "Usage: $0 --val-only [--simulator]" >&2
  exit 2
fi
cd "$(dirname "$0")/.."
python=${PYTHON:-python3}
cli=Verification/build/Replay
scratch=$(mktemp -d)
simulator=
cleanup_sirloin_fixture() {
  if [[ -n $simulator ]]; then
    xcrun simctl shutdown "$simulator" >/dev/null 2>&1 || true
    xcrun simctl delete "$simulator"
  fi
  rm -rf "$scratch"
}
trap cleanup_sirloin_fixture EXIT

Verification/build.sh
Verification/check_public_apis.sh "$cli"
for arch in odd asymmetric wrapped; do
  fixture="$scratch/$arch"
  "$python" Verification/make_metal_fixture.py --val-only --arch "$arch" --bins 111 \
    --out "$fixture" --quant fp16 w8 w6 w4
  "$cli" --val-only --self-test "$fixture"/{fp16,w8,w6,w4}
  corpus="$fixture/iphone_benchmark_bundle.json"
  for quant in fp16 w8 w6 w4; do
    probe="$fixture/probe-$quant"
    "$cli" --val-only --v2d "$fixture/$quant" --corpus "$corpus" --probe-bins 0 \
      --max-tokens 8 --out "$probe"
    "$python" Verification/metal_parity.py --val-only --fixture-arch "$arch" \
      --corpus "$corpus" --probe "$probe" --check-beam8
  done
done
[[ ${2:-} == --simulator ]] || exit 0

# Only a new temporary simulated device is eligible. Do not select or erase
# an existing simulator, a paired phone or a user's installed app.
Verification/build_metal_ios.sh --replay-only
build="$PWD/Verification/build/ios-replay"
identifier=org.bitexperiments.SirloinMetalVerification
xcodebuild -project "$build/CausalBCIBench.xcodeproj" -scheme CausalBCIBench \
  -configuration Release -destination 'generic/platform=iOS Simulator' \
  -derivedDataPath "$build/DerivedData" ARCHS=arm64 PRODUCT_BUNDLE_IDENTIFIER="$identifier" \
  CODE_SIGNING_ALLOWED=NO build
app="$build/DerivedData/Build/Products/Release-iphonesimulator/CausalBCIBench.app"
test -f "$app/default.metallib"
simulator=$(xcrun simctl create "SIRLOIN-Verification-$(uuidgen)" \
  "${SIRLOIN_SIM_TYPE:-com.apple.CoreSimulator.SimDeviceType.iPhone-17-Pro}" \
  "${SIRLOIN_SIM_RUNTIME:-com.apple.CoreSimulator.SimRuntime.iOS-26-4}")
[[ -n $simulator ]]
xcrun simctl boot "$simulator"
xcrun simctl bootstatus "$simulator" >/dev/null
xcrun simctl install "$simulator" "$app"
container=$(xcrun simctl get_app_container "$simulator" "$identifier" data)
[[ -d $container/Documents ]]
directory="$container/Documents/Fixture"
"$python" Verification/stage_validation.py --val-only "$fixture/w8" "$fixture" "$directory"
modes=greedy,beam3,beam8
"$cli" --val-only --v2d "$fixture/w8" --corpus "$corpus" --skip-plans --modes "$modes" \
  --out "$scratch/mac.json" --steps-per-submission 4
xcrun simctl launch "$simulator" "$identifier" --autorun-v2d Fixture --val-only \
  --compute CPU_AND_NE --paced 0 --modes "$modes" --out validation.json --skip-plans --steps-per-submission 4
report="$container/Documents/validation.json"
deadline=$((SECONDS + 120))
while [[ ! -f $report.done ]]; do
  if (( SECONDS >= deadline )); then
    echo "Simulator replay did not produce a completion marker" >&2
    exit 1
  fi
  sleep 1
done
[[ $(cat "$report.done") == completed ]] || { cat "$report.done" >&2; exit 1; }
"$python" - "$scratch/mac.json" "$report" <<'PY'
import json
import sys
from pathlib import Path

mac, ios = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
for d in (mac, ios):
    if not (d["completed"] and d["split"] == "val" and d["is_architecture_stub"]
            and set(d["modes"]) == {"greedy", "beam3", "beam8"} and d["compute_units"] == "METAL"
            and d["kernels"]["steps_per_submission"] == 4 and len(d["trials"]) == 3):
        raise SystemExit("Incomplete or unexpected replay")
if mac["checkpoint_sha256"] != ios["checkpoint_sha256"] or mac["trials"] != ios["trials"]:
    raise SystemExit("Simulator and Mac outputs differ")
print("Matched all three validation paths on the Mac and iOS simulator")
PY
