#!/usr/bin/env bash
set -uo pipefail
cd /Users/molin/Documents/BIT-Experiments
PY="/Users/molin/envs/bit-mac/bin/python"
KIT="mobile/iphone_causal_bci"
OUT="results/paper1/coreml_hillclimb/iphone19_3"
mkdir -p "${OUT}/corpora" "${OUT}/reports"

# 1. Materialize 16-trial and 4-trial corpora for Final 400-ep Base FP16
BASE_CKPT="checkpoints/pilot2_causal_l0_v2d_base_s42_final"
BASE_FP16="results/paper1/coreml_hillclimb/base_final/bundles/final_ane_bc1s_matmul4d_fp16"
for n in 16 4; do
  rm -rf "${OUT}/corpora/base_${n}val"
  "${PY}" "${KIT}/Verification/export_val_replay.py" \
      --val-only --bundle "${BASE_FP16}" --checkpoint-dir "${BASE_CKPT}" \
      --wer-trials "${n}" --out "${OUT}/corpora/base_${n}val"
done

# 2. Materialize 4-trial corpus for Small (244M) W8
SMALL_CKPT="checkpoints/pilot2_causal_l0_v2d_small_arch_hillclimb"
SMALL_W8="results/paper1/coreml_hillclimb/small/bundles/r3_ane_bc1s_matmul4d_w8"
rm -rf "${OUT}/corpora/small_4val"
"${PY}" "${KIT}/Verification/export_val_replay.py" \
    --val-only --bundle "${SMALL_W8}" --checkpoint-dir "${SMALL_CKPT}" \
    --wer-trials 4 --out "${OUT}/corpora/small_4val"

# 3. Physical iPhone19,3 runs (serialized on the single iPhone over USB; ZERO Mac GPU usage!)
run_one() {
  local name="$1" bundle="$2" corpus="$3" cu="$4" paced="$5" modes="$6"
  local dst="${OUT}/reports/${name}.json"
  rm -f "${dst}"
  echo "=== [$(date '+%H:%M:%S')] iPhone19,3: ${name} (${cu}, paced=${paced}, modes=${modes}) ==="
  "${KIT}/Verification/run_on_iphone.sh" --val-only "${bundle}" "${corpus}" "${dst}" "${cu}" "${paced}" "${modes}" || echo "FAILED: ${name}"
}

# Final 400-ep Base FP16 on iPhone19,3:
run_one "base_final_fp16_16val_NE_unpaced"  "${BASE_FP16}" "${OUT}/corpora/base_16val" CPU_AND_NE 0 greedy,beam3,pass2
run_one "base_final_fp16_16val_ALL_unpaced" "${BASE_FP16}" "${OUT}/corpora/base_16val" ALL        0 greedy,beam3,pass2
run_one "base_final_fp16_4val_NE_paced"     "${BASE_FP16}" "${OUT}/corpora/base_4val"  CPU_AND_NE 1 greedy,beam3,pass2

# Small (244M) W8 on iPhone19,3 (zero-jetsam test + A19 Pro ANE latency & compute plan!):
run_one "small_r3_w8_4val_NE_unpaced"       "${SMALL_W8}"  "${OUT}/corpora/small_4val" CPU_AND_NE 0 greedy,beam3,pass2
run_one "small_r3_w8_4val_ALL_unpaced"      "${SMALL_W8}"  "${OUT}/corpora/small_4val" ALL        0 greedy,beam3,pass2
run_one "small_r3_w8_4val_NE_paced"         "${SMALL_W8}"  "${OUT}/corpora/small_4val" CPU_AND_NE 1 greedy,beam3,pass2

echo "=== [$(date '+%H:%M:%S')] iPhone19,3 WAVE 1 COMPLETE ==="
