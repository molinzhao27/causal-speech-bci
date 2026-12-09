#!/usr/bin/env bash
set -euo pipefail
cd /Users/molin/Documents/BIT-Experiments
PY="/Users/molin/envs/bit-mac/bin/python"
export PYTHONPATH="src:${PYTHONPATH:-}"

CKPT="checkpoints/pilot2_causal_l0_v2g_rc5_all45_small_convft_s42"
BUNDLE="results/paper1/coreml_v2g_small_convft_w8"
REF_V2D_W8="results/paper1/coreml_hillclimb/small_trained/bundles/small_trained_ane_bc1s_matmul4d_w8"
KIT="mobile/iphone_causal_bci"

echo "============================================================"
echo "[$(date '+%H:%M:%S')] STEP 1: EXPORT SIRLOIN SMALL v2g Conv-FT (W8 ONLY, --val-only)"
echo "============================================================"
rm -rf "${BUNDLE}"
"${PY}" scripts/export_causal_v2d_ane.py \
    --checkpoint-dir "${CKPT}" \
    --out "${BUNDLE}" \
    --val-only \
    --arch-variant ane_bc1s \
    --attn-impl matmul4d \
    --quant w8

mkdir -p "${BUNDLE}/reports" "${BUNDLE}/corpora"

echo "============================================================"
echo "[$(date '+%H:%M:%S')] STEP 2: VERIFY v2g attn_cross_kv FOLDING (MIL OPS & weight.bin BYTES)"
echo "============================================================"
"${PY}" - "${BUNDLE}" "${REF_V2D_W8}" "${BUNDLE}/reports/v2g_folding_verification.json" <<'PYEOF'
import json
import sys
from pathlib import Path
import coremltools as ct

bundle = Path(sys.argv[1])
ref_v2d = Path(sys.argv[2])
out_path = Path(sys.argv[3])

def inspect_bundle(root: Path):
    info = {"bundle": str(root.resolve()), "packages": {}, "sidecars": {}}
    for pkg_name in ("CausalV2dEncoder.mlpackage", "WhisperV2dDecoder.mlpackage"):
        pkg = root / pkg_name
        files = {p.relative_to(pkg).as_posix(): p.stat().st_size for p in pkg.rglob("*") if p.is_file()}
        weight_bytes = sum(sz for rel, sz in files.items() if rel.endswith("weights/weight.bin"))
        mlmodel_bytes = sum(sz for rel, sz in files.items() if rel.endswith("model.mlmodel"))
        total_bytes = sum(files.values())
        spec = ct.utils.load_spec(str(pkg))
        fn_ops = {}
        for fn_name, fn in spec.mlProgram.functions.items():
            op_count = sum(len(block.operations) for block in fn.block_specializations.values())
            fn_ops[fn_name] = op_count
        info["packages"][pkg_name] = {
            "total_bytes": total_bytes,
            "total_mb": total_bytes / 1e6,
            "weight_bin_bytes": weight_bytes,
            "weight_bin_mb": weight_bytes / 1e6,
            "model_mlmodel_bytes": mlmodel_bytes,
            "mil_op_counts": fn_ops,
        }
    for sc in ("bundle_manifest.json", "day_affines.bin", "sink_states.npz", "tokenizer_meta.json"):
        p = root / sc
        if p.is_file():
            info["sidecars"][sc] = p.stat().st_size
    info["packages_total_bytes"] = sum(v["total_bytes"] for v in info["packages"].values())
    info["packages_total_mb"] = info["packages_total_bytes"] / 1e6
    info["combined_bundle_bytes"] = info["packages_total_bytes"] + sum(info["sidecars"].values())
    info["combined_bundle_mb"] = info["combined_bundle_bytes"] / 1e6
    return info

v2g_info = inspect_bundle(bundle)
result = {"v2g_small_convft_w8": v2g_info}

if ref_v2d.is_dir():
    v2d_info = inspect_bundle(ref_v2d)
    result["ref_v2d_small_ep179_w8"] = v2d_info
    diffs = {}
    for pkg_name in ("CausalV2dEncoder.mlpackage", "WhisperV2dDecoder.mlpackage"):
        a = v2g_info["packages"][pkg_name]
        b = v2d_info["packages"][pkg_name]
        diffs[pkg_name] = {
            "weight_bin_bytes_delta": a["weight_bin_bytes"] - b["weight_bin_bytes"],
            "total_bytes_delta": a["total_bytes"] - b["total_bytes"],
            "mil_op_deltas": {k: a["mil_op_counts"].get(k, 0) - b["mil_op_counts"].get(k, 0)
                              for k in sorted(set(a["mil_op_counts"]) | set(b["mil_op_counts"]))},
        }
    result["delta_v2g_minus_v2d"] = diffs

out_path.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result.get("delta_v2g_minus_v2d", result), indent=2))
PYEOF

echo "============================================================"
echo "[$(date '+%H:%M:%S')] STEP 3: MAC CPU_AND_NE BENCHMARK (64 VAL TRIALS, --val-only)"
echo "============================================================"
"${PY}" scripts/bench_coreml_v2d.py \
    --bundle "${BUNDLE}" \
    --checkpoint-dir "${CKPT}" \
    --data data/processed/t15_b2t25_cache.h5 \
    --val-only \
    --iteration "sirloin_small_v2g_convft_w8_NE_64val" \
    --compute-units CPU_AND_NE \
    --plan-units ALL,CPU_AND_NE \
    --stages sizes,plans,parity,latency,wer \
    --warmup 5 \
    --iters 25 \
    --wer-trials 64 \
    --modes greedy,beam3,pass2 \
    --out "${BUNDLE}/reports/mac_CPU_AND_NE_64val"

echo "============================================================"
echo "[$(date '+%H:%M:%S')] STEP 4: MAC ALL (GPU/ANE) BENCHMARK (16 VAL TRIALS, pass2_bidir GPU CHECK)"
echo "============================================================"
"${PY}" scripts/bench_coreml_v2d.py \
    --bundle "${BUNDLE}" \
    --checkpoint-dir "${CKPT}" \
    --data data/processed/t15_b2t25_cache.h5 \
    --val-only \
    --iteration "sirloin_small_v2g_convft_w8_ALL_16val" \
    --compute-units ALL \
    --plan-units ALL \
    --stages parity,latency,wer \
    --warmup 5 \
    --iters 25 \
    --wer-trials 16 \
    --modes greedy,beam3,pass2 \
    --out "${BUNDLE}/reports/mac_ALL_16val"

echo "============================================================"
echo "[$(date '+%H:%M:%S')] STEP 5: EXPORT VALIDATION CORPORA FOR SWIFT & iPhone19,3 (4, 16, 64, 713 VAL)"
echo "============================================================"
for spec in "4:4val" "16:16val" "64:64val" "0:713val"; do
    n="${spec%%:*}"
    label="${spec##*:}"
    CORP="${BUNDLE}/corpora/${label}"
    rm -rf "${CORP}"
    "${PY}" "${KIT}/Verification/export_val_replay.py" \
        --val-only \
        --bundle "${BUNDLE}" \
        --checkpoint-dir "${CKPT}" \
        --wer-trials "${n}" \
        --out "${CORP}"
done

echo "============================================================"
echo "[$(date '+%H:%M:%S')] STEP 6: MAC SWIFT E2E REPLAY PARITY (64val CPU_AND_NE + 16val ALL)"
echo "============================================================"
mkdir -p "${BUNDLE}/reports/swift_CPU_AND_NE_64val" "${BUNDLE}/reports/swift_ALL_16val"
"${KIT}/Verification/build/Replay" --val-only --v2d "${BUNDLE}" \
    --corpus "${BUNDLE}/corpora/64val/iphone_benchmark_bundle.json" \
    --compute CPU_AND_NE \
    --modes greedy,beam3,pass2 \
    --out "${BUNDLE}/reports/swift_CPU_AND_NE_64val/swift_report.json" \
    --python-report "${BUNDLE}/reports/mac_CPU_AND_NE_64val/report.json"

"${KIT}/Verification/build/Replay" --val-only --v2d "${BUNDLE}" \
    --corpus "${BUNDLE}/corpora/16val/iphone_benchmark_bundle.json" \
    --compute ALL \
    --modes greedy,beam3,pass2 \
    --out "${BUNDLE}/reports/swift_ALL_16val/swift_report.json" \
    --python-report "${BUNDLE}/reports/mac_ALL_16val/report.json"

echo "============================================================"
echo "[$(date '+%H:%M:%S')] STEP 7: HONEST CO-RESIDENT vs STAGED-RELOAD RSS PROFILE (MAC)"
echo "============================================================"
"${PY}" - "${BUNDLE}" "${BUNDLE}/reports/mac_rss_profile.json" <<'PYEOF'
import gc
import json
import subprocess
import sys
from pathlib import Path

bundle = str(Path(sys.argv[1]).resolve())
out_path = Path(sys.argv[2])

probe_code = r"""
import gc, json, os, resource, sys, tempfile
from pathlib import Path
import coremltools as ct

bundle = Path(sys.argv[1])
mode = sys.argv[2]
cu = ct.ComputeUnit[sys.argv[3]]

def rss_mb():
    try:
        import psutil
        p = psutil.Process(os.getpid())
        return {
            "rss_mb": p.memory_info().rss / (1024 * 1024),
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024),
        }
    except Exception:
        return {"peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)}

res = {"mode": mode, "compute_units": sys.argv[3], "baseline": rss_mb()}
with tempfile.TemporaryDirectory() as tmp:
    enc_c = str(Path(tmp) / "CausalV2dEncoder.mlmodelc")
    dec_c = str(Path(tmp) / "WhisperV2dDecoder.mlmodelc")
    ct.utils.compile_model(str(bundle / "CausalV2dEncoder.mlpackage"), destination_path=enc_c)
    ct.utils.compile_model(str(bundle / "WhisperV2dDecoder.mlpackage"), destination_path=dec_c)
    res["after_compile"] = rss_mb()

    if mode == "coresident":
        e1 = ct.models.CompiledMLModel(enc_c, compute_units=cu, function_name="causal_step")
        e2 = ct.models.CompiledMLModel(enc_c, compute_units=cu, function_name="pass2_bidir")
        res["after_encoder_load"] = rss_mb()
        d1 = ct.models.CompiledMLModel(dec_c, compute_units=cu, function_name="ingest_cross_chunk")
        d2 = ct.models.CompiledMLModel(dec_c, compute_units=cu, function_name="prefill")
        d3 = ct.models.CompiledMLModel(dec_c, compute_units=cu, function_name="decode_step_b1")
        d4 = ct.models.CompiledMLModel(dec_c, compute_units=cu, function_name="decode_step_b3")
        res["after_coresident_load"] = rss_mb()
        del e1, e2, d1, d2, d3, d4
    elif mode == "staged_reload":
        e1 = ct.models.CompiledMLModel(enc_c, compute_units=cu, function_name="causal_step")
        res["stage1_encoder_causal"] = rss_mb()
        del e1; gc.collect()
        d1 = ct.models.CompiledMLModel(dec_c, compute_units=cu, function_name="ingest_cross_chunk")
        d2 = ct.models.CompiledMLModel(dec_c, compute_units=cu, function_name="prefill")
        d3 = ct.models.CompiledMLModel(dec_c, compute_units=cu, function_name="decode_step_b1")
        res["stage2_decoder_b1"] = rss_mb()
        del d1, d2, d3; gc.collect()
        e2 = ct.models.CompiledMLModel(enc_c, compute_units=cu, function_name="pass2_bidir")
        res["stage3_pass2_bidir"] = rss_mb()
        del e2; gc.collect()
    gc.collect()
    res["after_unload"] = rss_mb()

print(json.dumps(res))
"""

profiles = {}
for mode, cu in (("coresident", "CPU_AND_NE"), ("staged_reload", "CPU_AND_NE"), ("coresident", "ALL")):
    out = subprocess.check_output([sys.executable, "-c", probe_code, bundle, mode, cu], text=True)
    profiles[f"{mode}_{cu}"] = json.loads(out.strip().splitlines()[-1])

out_path.write_text(json.dumps(profiles, indent=2) + "\n")
print(json.dumps(profiles, indent=2))
PYEOF

echo "[$(date '+%H:%M:%S')] SIRLOIN SMALL v2g Conv-FT W8 EXPORT + MAC VERIFICATION COMPLETE"
