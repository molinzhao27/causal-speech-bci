#!/usr/bin/env bash
set -euo pipefail
cd /Users/molin/Documents/BIT-Experiments

KIT="mobile/iphone_causal_bci"
BUNDLE="results/paper1/coreml_v2g_small_convft_w8"
OUT="${BUNDLE}/iphone19_3"
DEVICE="00008160-001E2C8108C1400A"
mkdir -p "${OUT}/reports"

echo "=== [$(date '+%H:%M:%S')] Querying iPhone19,3 device & SoC details ==="
xcrun devicectl list devices > "${OUT}/devicectl_list.txt" 2>&1 || true
xcrun devicectl device info details --device "${DEVICE}" > "${OUT}/device_details.txt" 2>&1 || true
cat "${OUT}/device_details.txt"

if ! xcrun devicectl list devices 2>&1 | grep -F "${DEVICE}" | grep -q "available"; then
  echo "ERROR: iPhone19,3 (${DEVICE}) is not available/connected. Unlock and connect via USB, then re-run this script." >&2
  exit 1
fi

run_one() {
  local name="$1" corpus="$2" cu="$3" paced="$4" modes="$5"
  local dst="${OUT}/reports/${name}.json"
  rm -f "${dst}"
  echo "=== [$(date '+%H:%M:%S')] iPhone19,3 SIRLOIN Small v2g Conv-FT W8: ${name} (${cu}, paced=${paced}) ==="
  "${KIT}/Verification/run_on_iphone.sh" --val-only "${BUNDLE}" "${corpus}" "${dst}" "${cu}" "${paced}" "${modes}"
}

# Strictly W8 ONLY, strictly --val-only:
run_one "v2g_small_convft_w8_64val_NE_unpaced" "${BUNDLE}/corpora/64val" CPU_AND_NE 0 greedy,beam3,pass2
run_one "v2g_small_convft_w8_4val_NE_paced"    "${BUNDLE}/corpora/4val"  CPU_AND_NE 1 greedy,beam3,pass2
run_one "v2g_small_convft_w8_16val_ALL_unpaced" "${BUNDLE}/corpora/16val" ALL       0 greedy,beam3,pass2

echo "=== [$(date '+%H:%M:%S')] iPhone19,3 SIRLOIN Small v2g Conv-FT W8 BENCHMARK COMPLETE ==="
