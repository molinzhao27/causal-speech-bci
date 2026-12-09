#!/usr/bin/env bash
set -uo pipefail
cd /Users/molin/Documents/BIT-Experiments
PY="/Users/molin/envs/bit-mac/bin/python"
export PYTHONPATH="src:${PYTHONPATH:-}"

MODEL_TAG="${1:?model tag: base or small}"
CKPT="${2:?checkpoint dir}"
WER_TRIALS="${3:-24}"
VARIANTS="${4:-r0:baseline_rank3:sdpa:fp16 r1:stateful_rank3:sdpa:fp16 r2a:ane_bc1s:sdpa:fp16 r2b:ane_bc1s:matmul4d:fp16}"

OUT_ROOT="results/paper1/coreml_hillclimb/${MODEL_TAG}"
mkdir -p "${OUT_ROOT}"

for spec in ${VARIANTS}; do
  IFS=':' read -r tag arch attn quant <<< "${spec}"
  BUNDLE="${OUT_ROOT}/bundles/${tag}_${arch}_${attn}_${quant}"
  REPORT="${OUT_ROOT}/reports/${tag}_${arch}_${attn}_${quant}"
  echo "============================================================"
  echo "[$(date '+%H:%M:%S')] MODEL=${MODEL_TAG} TAG=${tag} ARCH=${arch} ATTN=${attn} QUANT=${quant}"
  echo "============================================================"
  rm -rf "${BUNDLE}" "${REPORT}"
  if ! "${PY}" scripts/export_causal_v2d_ane.py \
      --checkpoint-dir "${CKPT}" \
      --out "${BUNDLE}" \
      --val-only \
      --arch-variant "${arch}" \
      --attn-impl "${attn}" \
      --quant "${quant}"; then
    echo "EXPORT FAILED for ${spec}"
    continue
  fi
  STAGES="sizes,plans,parity,latency"
  if [ "${WER_TRIALS}" != "none" ]; then
    STAGES="${STAGES},wer"
  fi
  WER_ARGS=()
  if [ "${WER_TRIALS}" != "none" ]; then
    WER_ARGS=(--wer-trials "${WER_TRIALS}" --modes greedy,beam3,pass2)
  fi
  "${PY}" scripts/bench_coreml_v2d.py \
      --bundle "${BUNDLE}" \
      --checkpoint-dir "${CKPT}" \
      --data data/processed/t15_b2t25_cache.h5 \
      --val-only \
      --iteration "${MODEL_TAG}_${tag}" \
      --compute-units ALL \
      --plan-units ALL,CPU_AND_NE \
      --stages "${STAGES}" \
      "${WER_ARGS[@]}" \
      --warmup 5 \
      --iters 25 \
      --out "${REPORT}" || echo "BENCH RETURNED NONZERO for ${spec} (see ${REPORT}/report.json)"
done
echo "[$(date '+%H:%M:%S')] SWEEP COMPLETE: ${MODEL_TAG}"
