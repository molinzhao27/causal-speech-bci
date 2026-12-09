#!/usr/bin/env bash
set -uo pipefail
cd /Users/molin/Documents/BIT-Experiments
PY="/Users/molin/envs/bit-mac/bin/python"
export PYTHONPATH="src:${PYTHONPATH:-}"

CKPT="checkpoints/pilot2_causal_l0_v2d_small_arch_hillclimb"
OUT_ROOT="results/paper1/coreml_hillclimb/small"
mkdir -p "${OUT_ROOT}"

# R1 Rank-3 MLState GPU baseline on Small FP16 + R2/R3 ANE BC1S matmul4d (FP16, W8, W6_LUT, W4_MIXED)
for spec in "r1:stateful_rank3:sdpa:fp16:ALL" "r2c:ane_bc1s:matmul4d:fp16:CPU_AND_NE" "r3:ane_bc1s:matmul4d:w8:CPU_AND_NE" "r3:ane_bc1s:matmul4d:w6_lut:CPU_AND_NE" "r3:ane_bc1s:matmul4d:w4_mixed:CPU_AND_NE"; do
  IFS=':' read -r tag arch attn quant cu <<< "${spec}"
  BUNDLE="${OUT_ROOT}/bundles/${tag}_${arch}_${attn}_${quant}"
  REPORT="${OUT_ROOT}/reports/${tag}_${arch}_${attn}_${quant}_${cu}"
  echo "============================================================"
  echo "[$(date '+%H:%M:%S')] SMALL ${spec}"
  echo "============================================================"
  rm -rf "${BUNDLE}" "${REPORT}"
  if ! "${PY}" scripts/export_causal_v2d_ane.py \
      --checkpoint-dir "${CKPT}" \
      --out "${BUNDLE}" \
      --val-only \
      --arch-variant "${arch}" \
      --attn-impl "${attn}" \
      --quant "${quant}"; then
    echo "EXPORT FAILED for small ${spec}"
    continue
  fi
  "${PY}" scripts/bench_coreml_v2d.py \
      --bundle "${BUNDLE}" \
      --checkpoint-dir "${CKPT}" \
      --data data/processed/t15_b2t25_cache.h5 \
      --val-only \
      --iteration "small_${tag}_${quant}" \
      --compute-units "${cu}" \
      --plan-units ALL,CPU_AND_NE \
      --stages sizes,plans,parity,latency \
      --warmup 5 \
      --iters 25 \
      --out "${REPORT}" || echo "BENCH NONZERO for small ${spec}"
done
echo "[$(date '+%H:%M:%S')] SMALL R1-R3 COMPLETE"
