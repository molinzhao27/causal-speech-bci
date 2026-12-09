#!/usr/bin/env bash
set -uo pipefail
cd /Users/molin/Documents/BIT-Experiments
PY="/Users/molin/envs/bit-mac/bin/python"
KIT="mobile/iphone_causal_bci"
OUT="results/paper1/coreml_hillclimb/iphone19_3"

BASE_W8="results/paper1/coreml_hillclimb/base_final/bundles/final_ane_bc1s_matmul4d_w8"
SMALL_CKPT="checkpoints/pilot2_causal_l0_v2d_small_arch_hillclimb"
SMALL_W6M="results/paper1/coreml_hillclimb/small_v2quant/bundles/small_ane_bc1s_matmul4d_w6_mixed"
SMALL_W6L="results/paper1/coreml_hillclimb/small_v2quant/bundles/small_ane_bc1s_matmul4d_w6_lut"
SMALL_W4M="results/paper1/coreml_hillclimb/small_v2quant/bundles/small_ane_bc1s_matmul4d_w4_mixed"

# Ensure small_4val corpus matches small_v2quant manifest (same Small stub checkpoint!)
if [ ! -f "${OUT}/corpora/small_v2q_4val/iphone_benchmark_bundle.json" ]; then
  "${PY}" "${KIT}/Verification/export_val_replay.py" \
      --val-only --bundle "${SMALL_W6M}" --checkpoint-dir "${SMALL_CKPT}" \
      --wer-trials 4 --out "${OUT}/corpora/small_v2q_4val"
fi

run_one() {
  local name="$1" bundle="$2" corpus="$3" cu="$4" paced="$5" modes="$6"
  local dst="${OUT}/reports/${name}.json"
  rm -f "${dst}"
  echo "=== [$(date '+%H:%M:%S')] iPhone19,3 Wave2: ${name} (${cu}, paced=${paced}) ==="
  "${KIT}/Verification/run_on_iphone.sh" --val-only "${bundle}" "${corpus}" "${dst}" "${cu}" "${paced}" "${modes}" || echo "FAILED: ${name}"
}

run_one "base_final_w8_4val_NE_paced"       "${BASE_W8}"   "${OUT}/corpora/base_4val"       CPU_AND_NE 1 greedy,beam3,pass2
run_one "small_v2q_w6m_4val_NE_unpaced"     "${SMALL_W6M}" "${OUT}/corpora/small_v2q_4val"  CPU_AND_NE 0 greedy,beam3,pass2
run_one "small_v2q_w6m_4val_NE_paced"       "${SMALL_W6M}" "${OUT}/corpora/small_v2q_4val"  CPU_AND_NE 1 greedy,beam3,pass2
run_one "small_v2q_w6l_4val_NE_unpaced"     "${SMALL_W6L}" "${OUT}/corpora/small_v2q_4val"  CPU_AND_NE 0 greedy,beam3,pass2
run_one "small_v2q_w4m_4val_NE_unpaced"     "${SMALL_W4M}" "${OUT}/corpora/small_v2q_4val"  CPU_AND_NE 0 greedy,beam3,pass2

echo "=== [$(date '+%H:%M:%S')] iPhone19,3 WAVE 2 COMPLETE ==="
