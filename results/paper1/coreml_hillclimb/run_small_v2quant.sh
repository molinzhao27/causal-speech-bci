#!/usr/bin/env bash
set -uo pipefail
cd /Users/molin/Documents/BIT-Experiments
PY="/Users/molin/envs/bit-mac/bin/python"
export PYTHONPATH="src:${PYTHONPATH:-}"

CKPT="checkpoints/pilot2_causal_l0_v2d_small_arch_hillclimb"
OUT_ROOT="results/paper1/coreml_hillclimb/small_v2quant"
mkdir -p "${OUT_ROOT}"

for quant in w8 w6_mixed w6_lut w4_mixed; do
  BUNDLE="${OUT_ROOT}/bundles/small_ane_bc1s_matmul4d_${quant}"
  REPORT="${OUT_ROOT}/reports/small_ane_bc1s_matmul4d_${quant}_CPU_AND_NE"
  echo "============================================================"
  echo "[$(date '+%H:%M:%S')] SMALL V2-QUANT QUANT=${quant}"
  echo "============================================================"
  rm -rf "${BUNDLE}" "${REPORT}"
  if ! "${PY}" scripts/export_causal_v2d_ane.py \
      --checkpoint-dir "${CKPT}" \
      --out "${BUNDLE}" \
      --val-only \
      --arch-variant ane_bc1s \
      --attn-impl matmul4d \
      --quant "${quant}"; then
    echo "EXPORT FAILED for small ${quant}"
    continue
  fi
  "${PY}" scripts/bench_coreml_v2d.py \
      --bundle "${BUNDLE}" \
      --checkpoint-dir "${CKPT}" \
      --data data/processed/t15_b2t25_cache.h5 \
      --val-only \
      --iteration "small_v2q_${quant}" \
      --compute-units CPU_AND_NE \
      --plan-units ALL,CPU_AND_NE \
      --stages sizes,plans,parity,latency \
      --warmup 5 \
      --iters 25 \
      --out "${REPORT}" || echo "BENCH NONZERO for small ${quant}"
done

# Swift Replay footprint & latency check on Small w8 and w6_mixed (4 trials)
KIT="mobile/iphone_causal_bci"
for quant in w8 w6_mixed; do
  BUNDLE="${OUT_ROOT}/bundles/small_ane_bc1s_matmul4d_${quant}"
  SWIFT_DIR="${OUT_ROOT}/swift_verify/${quant}_4val"
  echo "============================================================"
  echo "[$(date '+%H:%M:%S')] SWIFT E2E REPLAY SMALL ${quant}"
  echo "============================================================"
  rm -rf "${SWIFT_DIR}"
  if [ -d "${BUNDLE}" ]; then
    "${PY}" "${KIT}/Verification/export_val_replay.py" \
        --val-only --bundle "${BUNDLE}" --checkpoint-dir "${CKPT}" \
        --wer-trials 4 --out "${SWIFT_DIR}" && \
    "${KIT}/Verification/build/Replay" --val-only --v2d "${BUNDLE}" \
        --corpus "${SWIFT_DIR}/iphone_benchmark_bundle.json" \
        --compute CPU_AND_NE \
        --modes greedy,beam3,pass2 \
        --out "${SWIFT_DIR}/swift_report.json" || echo "SWIFT SMALL NONZERO for ${quant}"
  fi
done
echo "[$(date '+%H:%M:%S')] SMALL V2-QUANT + SWIFT COMPLETE"
