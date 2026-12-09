#!/usr/bin/env bash
set -uo pipefail
cd /Users/molin/Documents/BIT-Experiments
PY="/Users/molin/envs/bit-mac/bin/python"
export PYTHONPATH="src:${PYTHONPATH:-}"

CKPT="checkpoints/pilot2_causal_l0_v2d_small_s42_ep179"
OUT_ROOT="results/paper1/coreml_hillclimb/small_trained"
KIT="mobile/iphone_causal_bci"
mkdir -p "${OUT_ROOT}/bundles" "${OUT_ROOT}/reports_535" "${OUT_ROOT}/swift_verify"

# Phase 1: Export all 4 trained SIRLOIN Small (244M) bundles first so physical iPhone can run in parallel
for quant in w8 w6_mixed w6_lut fp16; do
  BUNDLE="${OUT_ROOT}/bundles/small_trained_ane_bc1s_matmul4d_${quant}"
  echo "============================================================"
  echo "[$(date '+%H:%M:%S')] EXPORT TRAINED SIRLOIN SMALL (ep179) QUANT=${quant}"
  echo "============================================================"
  rm -rf "${BUNDLE}"
  "${PY}" scripts/export_causal_v2d_ane.py \
      --checkpoint-dir "${CKPT}" \
      --out "${BUNDLE}" \
      --val-only \
      --arch-variant ane_bc1s \
      --attn-impl matmul4d \
      --quant "${quant}" || echo "EXPORT FAILED for small_trained ${quant}"
done

# Phase 2: Full 535-trial confirmatory T15 val WER gate + plans + parity + latency
for quant in w8 w6_mixed w6_lut fp16; do
  BUNDLE="${OUT_ROOT}/bundles/small_trained_ane_bc1s_matmul4d_${quant}"
  REPORT="${OUT_ROOT}/reports_535/small_trained_ane_bc1s_matmul4d_${quant}_CPU_AND_NE_535val"
  echo "============================================================"
  echo "[$(date '+%H:%M:%S')] FULL 535-TRIAL GATE: TRAINED SIRLOIN SMALL ${quant}"
  echo "============================================================"
  rm -rf "${REPORT}"
  if [ -d "${BUNDLE}" ]; then
    "${PY}" scripts/bench_coreml_v2d.py \
        --bundle "${BUNDLE}" \
        --checkpoint-dir "${CKPT}" \
        --data data/processed/t15_b2t25_cache.h5 \
        --val-only \
        --iteration "sirloin_small_ep179_${quant}_535val" \
        --compute-units CPU_AND_NE \
        --plan-units CPU_AND_NE \
        --stages sizes,plans,parity,latency,wer \
        --warmup 5 \
        --iters 25 \
        --wer-trials 0 \
        --modes greedy,beam3,pass2 \
        --out "${REPORT}" || echo "535 GATE NONZERO for small_trained ${quant}"
  fi
done

# Phase 3: Full 535-trial paired macOS Swift Replay E2E verification on w8 and w6_mixed
for quant in w8 w6_mixed; do
  BUNDLE="${OUT_ROOT}/bundles/small_trained_ane_bc1s_matmul4d_${quant}"
  PY_REPORT="${OUT_ROOT}/reports_535/small_trained_ane_bc1s_matmul4d_${quant}_CPU_AND_NE_535val/report.json"
  SWIFT_DIR="${OUT_ROOT}/swift_verify/${quant}_535val"
  echo "============================================================"
  echo "[$(date '+%H:%M:%S')] FULL 535-TRIAL SWIFT E2E PARITY: TRAINED SIRLOIN SMALL ${quant}"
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
        --python-report "${PY_REPORT}" || echo "SWIFT 535 NONZERO for small_trained ${quant}"
  fi
done

echo "[$(date '+%H:%M:%S')] TRAINED SIRLOIN SMALL FULL 535-TRIAL PARETO + SWIFT COMPLETE"
