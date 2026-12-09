#!/usr/bin/env bash
set -uo pipefail
cd /Users/molin/Documents/BIT-Experiments
PY="/Users/molin/envs/bit-mac/bin/python"
export PYTHONPATH="src:${PYTHONPATH:-}"

CKPT="checkpoints/pilot2_causal_l0_v2d_base_s42_hillclimb"
OUT_ROOT="results/paper1/coreml_hillclimb/base"

for quant in w8 w6_lut w4_mixed w4_lut w4_linear; do
  BUNDLE="${OUT_ROOT}/bundles/r3_ane_bc1s_matmul4d_${quant}"
  REPORT="${OUT_ROOT}/reports/r3_ane_bc1s_matmul4d_${quant}_CPU_AND_NE"
  echo "============================================================"
  echo "[$(date '+%H:%M:%S')] BASE R3 QUANT=${quant}"
  echo "============================================================"
  rm -rf "${BUNDLE}" "${REPORT}"
  if ! "${PY}" scripts/export_causal_v2d_ane.py \
      --checkpoint-dir "${CKPT}" \
      --out "${BUNDLE}" \
      --val-only \
      --arch-variant ane_bc1s \
      --attn-impl matmul4d \
      --quant "${quant}"; then
    echo "EXPORT FAILED for base ${quant}"
    continue
  fi
  "${PY}" scripts/bench_coreml_v2d.py \
      --bundle "${BUNDLE}" \
      --checkpoint-dir "${CKPT}" \
      --data data/processed/t15_b2t25_cache.h5 \
      --val-only \
      --iteration "base_r3_${quant}" \
      --compute-units CPU_AND_NE \
      --plan-units ALL,CPU_AND_NE \
      --stages sizes,plans,parity,latency,wer \
      --wer-trials 64 \
      --modes greedy,beam3,pass2 \
      --warmup 5 \
      --iters 25 \
      --out "${REPORT}" || echo "BENCH NONZERO for base ${quant}"
done
echo "[$(date '+%H:%M:%S')] BASE R3 QUANT PARETO COMPLETE"
