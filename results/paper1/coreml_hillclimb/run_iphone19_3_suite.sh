#!/usr/bin/env bash
set -uo pipefail
cd /Users/molin/Documents/BIT-Experiments
PY="/Users/molin/envs/bit-mac/bin/python"
KIT="mobile/iphone_causal_bci"
OUT="results/paper1/coreml_hillclimb/iphone19_3"
mkdir -p "${OUT}/corpora" "${OUT}/reports"

BASE_CKPT="checkpoints/pilot2_causal_l0_v2d_base_s42_final"
BASE_W8="results/paper1/coreml_hillclimb/base_final/bundles/final_ane_bc1s_matmul4d_w8"
BASE_W6M="results/paper1/coreml_hillclimb/base_final/bundles/final_ane_bc1s_matmul4d_w6_mixed"
BASE_W6L="results/paper1/coreml_hillclimb/base_final/bundles/final_ane_bc1s_matmul4d_w6_lut"
BASE_FP16="results/paper1/coreml_hillclimb/base_final/bundles/final_ane_bc1s_matmul4d_fp16"
SMALL_W8="results/paper1/coreml_hillclimb/small/bundles/r3_ane_bc1s_matmul4d_w8"

# Ensure 64-trial Base corpus exists (16-trial, 4-trial, and small 4-trial already materialized)
if [ ! -f "${OUT}/corpora/base_64val/iphone_benchmark_bundle.json" ]; then
  "${PY}" "${KIT}/Verification/export_val_replay.py" \
      --val-only --bundle "${BASE_W8}" --checkpoint-dir "${BASE_CKPT}" \
      --wer-trials 64 --out "${OUT}/corpora/base_64val"
fi

run_one() {
  local name="$1" bundle="$2" corpus="$3" cu="$4" paced="$5" modes="$6"
  local dst="${OUT}/reports/${name}.json"
  rm -f "${dst}"
  echo "=== [$(date '+%H:%M:%S')] iPhone19,3: ${name} (${cu}, paced=${paced}) ==="
  "${KIT}/Verification/run_on_iphone.sh" --val-only "${bundle}" "${corpus}" "${dst}" "${cu}" "${paced}" "${modes}" || echo "FAILED: ${name}"
}

# 1. Final 400-ep Base W8 (79.85 MB) — 64-trial NE unpaced (real-val WER + thermal + RAM), 16-trial ALL unpaced, 4-trial NE 320ms paced
run_one "base_final_w8_64val_NE_unpaced"    "${BASE_W8}"   "${OUT}/corpora/base_64val"  CPU_AND_NE 0 greedy,beam3,pass2
run_one "base_final_w8_16val_ALL_unpaced"   "${BASE_W8}"   "${OUT}/corpora/base_16val"  ALL        0 greedy,beam3,pass2
run_one "base_final_w8_4val_NE_paced"       "${BASE_W8}"   "${OUT}/corpora/base_4val"   CPU_AND_NE 1 greedy,beam3,pass2

# 2. Final 400-ep Base W6_MIXED (67.95 MB) & W6_LUT (60.96 MB) — 16-trial NE unpaced + 4-trial NE 320ms paced
run_one "base_final_w6m_16val_NE_unpaced"   "${BASE_W6M}"  "${OUT}/corpora/base_16val"  CPU_AND_NE 0 greedy,beam3,pass2
run_one "base_final_w6m_4val_NE_paced"      "${BASE_W6M}"  "${OUT}/corpora/base_4val"   CPU_AND_NE 1 greedy,beam3,pass2
run_one "base_final_w6l_16val_NE_unpaced"   "${BASE_W6L}"  "${OUT}/corpora/base_16val"  CPU_AND_NE 0 greedy,beam3,pass2

# 3. Final 400-ep Base FP16 (156.14 MB) — 16-trial NE unpaced + 4-trial NE 320ms paced
run_one "base_final_fp16_16val_NE_unpaced"  "${BASE_FP16}" "${OUT}/corpora/base_16val"  CPU_AND_NE 0 greedy,beam3,pass2
run_one "base_final_fp16_4val_NE_paced"     "${BASE_FP16}" "${OUT}/corpora/base_4val"   CPU_AND_NE 1 greedy,beam3,pass2

# 4. Small (244M) W8 (255.79 MB) — 4-trial NE 320ms paced + 4-trial ALL unpaced (NE unpaced already verified!)
run_one "small_r3_w8_4val_NE_paced_v2mem"   "${SMALL_W8}"  "${OUT}/corpora/small_4val"  CPU_AND_NE 1 greedy,beam3,pass2
run_one "small_r3_w8_4val_ALL_unpaced_v2mem" "${SMALL_W8}" "${OUT}/corpora/small_4val"  ALL        0 greedy,beam3,pass2

echo "=== [$(date '+%H:%M:%S')] iPhone19,3 SUITE COMPLETE ==="
