#!/usr/bin/env bash
set -uo pipefail
cd /Users/molin/Documents/BIT-Experiments
PY="/Users/molin/envs/bit-mac/bin/python"
export PYTHONPATH="src:${PYTHONPATH:-}"

CKPT="checkpoints/pilot2_causal_l0_v2d_base_s42_final"
OUT_ROOT="results/paper1/coreml_hillclimb/base_final"
KIT="mobile/iphone_causal_bci"

# Full 535-trial confirmatory T15 val WER gate (--wer-trials 0 -> all 535 trials, full_gate_eligible=true!)
for quant in w8 w6_lut w6_mixed fp16; do
  BUNDLE="${OUT_ROOT}/bundles/final_ane_bc1s_matmul4d_${quant}"
  REPORT="${OUT_ROOT}/reports_535/final_ane_bc1s_matmul4d_${quant}_CPU_AND_NE_535val"
  echo "============================================================"
  echo "[$(date '+%H:%M:%S')] FULL 535-TRIAL GATE: FINAL BASE ${quant}"
  echo "============================================================"
  rm -rf "${REPORT}"
  "${PY}" scripts/bench_coreml_v2d.py \
      --bundle "${BUNDLE}" \
      --checkpoint-dir "${CKPT}" \
      --data data/processed/t15_b2t25_cache.h5 \
      --val-only \
      --iteration "base_final_${quant}_535val" \
      --compute-units CPU_AND_NE \
      --plan-units CPU_AND_NE \
      --stages sizes,plans,parity,wer \
      --wer-trials 0 \
      --modes greedy,beam3,pass2 \
      --out "${REPORT}" || echo "535 GATE NONZERO for ${quant}"
done

# Full 535-trial paired macOS Swift Replay E2E verification on w8 (and w6_lut)!
for quant in w8 w6_lut; do
  BUNDLE="${OUT_ROOT}/bundles/final_ane_bc1s_matmul4d_${quant}"
  PY_REPORT="${OUT_ROOT}/reports_535/final_ane_bc1s_matmul4d_${quant}_CPU_AND_NE_535val/report.json"
  SWIFT_DIR="${OUT_ROOT}/swift_verify/${quant}_535val"
  echo "============================================================"
  echo "[$(date '+%H:%M:%S')] FULL 535-TRIAL SWIFT E2E PARITY: BASE ${quant}"
  echo "============================================================"
  rm -rf "${SWIFT_DIR}"
  if [ -f "${PY_REPORT}" ]; then
    "${PY}" "${KIT}/Verification/export_val_replay.py" \
        --val-only --bundle "${BUNDLE}" --checkpoint-dir "${CKPT}" \
        --wer-trials 0 --out "${SWIFT_DIR}" && \
    "${KIT}/Verification/build/Replay" --val-only --v2d "${BUNDLE}" \
        --corpus "${SWIFT_DIR}/iphone_benchmark_bundle.json" \
        --compute CPU_AND_NE \
        --modes greedy,beam3,pass2 \
        --out "${SWIFT_DIR}/swift_report.json" \
        --python-report "${PY_REPORT}" || echo "SWIFT 535 NONZERO for ${quant}"
  fi
done
echo "[$(date '+%H:%M:%S')] FULL 535-TRIAL CONFIRMATORY GATE COMPLETE"
