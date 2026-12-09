#!/usr/bin/env bash
set -uo pipefail
cd /Users/molin/Documents/BIT-Experiments
PY="/Users/molin/envs/bit-mac/bin/python"
export PYTHONPATH="src:${PYTHONPATH:-}"

CKPT="checkpoints/pilot2_causal_l0_v2d_base_s42_hillclimb"
OUT_ROOT="results/paper1/coreml_hillclimb/base"

for spec in "r2c:ane_bc1s:matmul4d:fp16" "r2d:ane_bc1s:sdpa:fp16"; do
  IFS=':' read -r tag arch attn quant <<< "${spec}"
  BUNDLE="${OUT_ROOT}/bundles/${tag}_${arch}_${attn}_${quant}"
  echo "============================================================"
  echo "[$(date '+%H:%M:%S')] EXPORT ${spec}"
  echo "============================================================"
  rm -rf "${BUNDLE}"
  "${PY}" scripts/export_causal_v2d_ane.py \
      --checkpoint-dir "${CKPT}" \
      --out "${BUNDLE}" \
      --val-only \
      --arch-variant "${arch}" \
      --attn-impl "${attn}" \
      --quant "${quant}" || continue

  for CU in CPU_AND_NE ALL; do
    REPORT="${OUT_ROOT}/reports/${tag}_${arch}_${attn}_${quant}_${CU}"
    rm -rf "${REPORT}"
    echo "--- BENCH ${spec} compute_units=${CU} ---"
    "${PY}" scripts/bench_coreml_v2d.py \
        --bundle "${BUNDLE}" \
        --checkpoint-dir "${CKPT}" \
        --data data/processed/t15_b2t25_cache.h5 \
        --val-only \
        --iteration "base_${tag}_${CU}" \
        --compute-units "${CU}" \
        --plan-units ALL,CPU_AND_NE \
        --stages sizes,plans,parity,latency,wer \
        --wer-trials 16 \
        --modes greedy,beam3,pass2 \
        --warmup 5 \
        --iters 25 \
        --out "${REPORT}" || echo "BENCH NONZERO for ${spec} ${CU}"
  done
done
echo "[$(date '+%H:%M:%S')] R2C/R2D COMPLETE"
