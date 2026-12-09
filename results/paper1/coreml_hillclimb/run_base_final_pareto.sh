#!/usr/bin/env bash
set -uo pipefail
cd /Users/molin/Documents/BIT-Experiments
PY="/Users/molin/envs/bit-mac/bin/python"
export PYTHONPATH="src:${PYTHONPATH:-}"

CKPT="checkpoints/pilot2_causal_l0_v2d_base_s42_final"
OUT_ROOT="results/paper1/coreml_hillclimb/base_final"
mkdir -p "${OUT_ROOT}"

# fp16 already ran in mac:227; now run 100%-ANE-safe per_channel / group-32 LUT recipes!
for quant in w8 w6_mixed w6_lut w4_mixed; do
  BUNDLE="${OUT_ROOT}/bundles/final_ane_bc1s_matmul4d_${quant}"
  REPORT="${OUT_ROOT}/reports/final_ane_bc1s_matmul4d_${quant}_CPU_AND_NE"
  echo "============================================================"
  echo "[$(date '+%H:%M:%S')] FINAL BASE 400-EP ANE-QUANT=${quant}"
  echo "============================================================"
  rm -rf "${BUNDLE}" "${REPORT}"
  if ! "${PY}" scripts/export_causal_v2d_ane.py \
      --checkpoint-dir "${CKPT}" \
      --out "${BUNDLE}" \
      --val-only \
      --arch-variant ane_bc1s \
      --attn-impl matmul4d \
      --quant "${quant}"; then
    echo "EXPORT FAILED for final base ${quant}"
    continue
  fi
  "${PY}" scripts/bench_coreml_v2d.py \
      --bundle "${BUNDLE}" \
      --checkpoint-dir "${CKPT}" \
      --data data/processed/t15_b2t25_cache.h5 \
      --val-only \
      --iteration "base_final_${quant}" \
      --compute-units CPU_AND_NE \
      --plan-units ALL,CPU_AND_NE \
      --stages sizes,plans,parity,latency,wer \
      --wer-trials 64 \
      --modes greedy,beam3,pass2 \
      --warmup 5 \
      --iters 25 \
      --out "${REPORT}" || echo "BENCH NONZERO for final base ${quant}"
done

# Paired macOS Swift Replay E2E verification on EXACT 64 trials matching Python (Fable I5!)
KIT="mobile/iphone_causal_bci"
for quant in w8 w6_mixed; do
  BUNDLE="${OUT_ROOT}/bundles/final_ane_bc1s_matmul4d_${quant}"
  PY_REPORT="${OUT_ROOT}/reports/final_ane_bc1s_matmul4d_${quant}_CPU_AND_NE/report.json"
  SWIFT_DIR="${OUT_ROOT}/swift_verify/${quant}_64val"
  echo "============================================================"
  echo "[$(date '+%H:%M:%S')] SWIFT E2E REPLAY VERIFY BASE ${quant} (64 trials exact)"
  echo "============================================================"
  rm -rf "${SWIFT_DIR}"
  if [ -f "${PY_REPORT}" ]; then
    "${PY}" "${KIT}/Verification/export_val_replay.py" \
        --val-only --bundle "${BUNDLE}" --checkpoint-dir "${CKPT}" \
        --wer-trials 64 --out "${SWIFT_DIR}" && \
    "${KIT}/Verification/build/Replay" --val-only --v2d "${BUNDLE}" \
        --corpus "${SWIFT_DIR}/iphone_benchmark_bundle.json" \
        --compute CPU_AND_NE \
        --modes greedy,beam3,pass2 \
        --out "${SWIFT_DIR}/swift_report.json" \
        --python-report "${PY_REPORT}" || echo "SWIFT VERIFY NONZERO for ${quant}"
  fi
done
echo "[$(date '+%H:%M:%S')] FINAL BASE ANE-QUANT + SWIFT COMPLETE"
