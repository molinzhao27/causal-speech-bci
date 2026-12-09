#!/usr/bin/env bash
set -uo pipefail
cd /Users/molin/Documents/BIT-Experiments
PY="/Users/molin/envs/bit-mac/bin/python"
KIT="mobile/iphone_causal_bci"
OUT="results/paper1/coreml_hillclimb/iphone19_3"

CKPT="checkpoints/pilot2_causal_l0_v2d_small_s42_ep179"
SMALL_W8="results/paper1/coreml_hillclimb/small_trained/bundles/small_trained_ane_bc1s_matmul4d_w8"
SMALL_W6M="results/paper1/coreml_hillclimb/small_trained/bundles/small_trained_ane_bc1s_matmul4d_w6_mixed"

# Wait up to 3 min for w6_mixed export if still in progress
for i in $(seq 1 36); do
  [ -f "${SMALL_W6M}/bundle_manifest.json" ] && break
  sleep 5
done

# Export matching corpora for 4, 16, and 64 val trials
for n in 4 16 64; do
  CORP="${OUT}/corpora/small_trained_${n}val"
  if [ ! -f "${CORP}/iphone_benchmark_bundle.json" ]; then
    "${PY}" "${KIT}/Verification/export_val_replay.py" \
        --val-only --bundle "${SMALL_W8}" --checkpoint-dir "${CKPT}" \
        --wer-trials "${n}" --out "${CORP}"
  fi
done

run_one() {
  local name="$1" bundle="$2" corpus="$3" cu="$4" paced="$5" modes="$6"
  local dst="${OUT}/reports/${name}.json"
  rm -f "${dst}"
  echo "=== [$(date '+%H:%M:%S')] iPhone19,3 Wave3 (Trained SIRLOIN Small): ${name} (${cu}, paced=${paced}) ==="
  "${KIT}/Verification/run_on_iphone.sh" --val-only "${bundle}" "${corpus}" "${dst}" "${cu}" "${paced}" "${modes}" || echo "FAILED: ${name}"
}

run_one "small_trained_w8_16val_NE_unpaced"  "${SMALL_W8}"  "${OUT}/corpora/small_trained_16val" CPU_AND_NE 0 greedy,beam3,pass2
run_one "small_trained_w8_4val_NE_paced"     "${SMALL_W8}"  "${OUT}/corpora/small_trained_4val"  CPU_AND_NE 1 greedy,beam3,pass2
if [ -f "${SMALL_W6M}/bundle_manifest.json" ]; then
  run_one "small_trained_w6m_16val_NE_unpaced" "${SMALL_W6M}" "${OUT}/corpora/small_trained_16val" CPU_AND_NE 0 greedy,beam3,pass2
  run_one "small_trained_w6m_4val_NE_paced"    "${SMALL_W6M}" "${OUT}/corpora/small_trained_4val"  CPU_AND_NE 1 greedy,beam3,pass2
fi
run_one "small_trained_w8_64val_NE_unpaced"  "${SMALL_W8}"  "${OUT}/corpora/small_trained_64val" CPU_AND_NE 0 greedy,beam3,pass2

echo "=== [$(date '+%H:%M:%S')] iPhone19,3 WAVE 3 (TRAINED SIRLOIN SMALL) COMPLETE ==="
