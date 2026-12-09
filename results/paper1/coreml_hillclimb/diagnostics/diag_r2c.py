#!/usr/bin/env python3
"""Export r2c (static FIFO ane_bc1s + matmul4d) for Base and test BOTH multifunction & standalone unifunction on ALL / CPU_AND_NE / CPU_AND_GPU."""
import json, tempfile
from pathlib import Path
import numpy as np
import torch
import coremltools as ct
import sys
sys.path.insert(0, "scripts")
from export_causal_v2d_ane import load_checkpoint
from bit_experiments.coreml_ane_v2d import build_functions, convert_function, export_bundle
from bit_experiments.coreml_ane_profiler import profile_compute_plan

CKPT = Path("checkpoints/pilot2_causal_l0_v2d_base_s42_hillclimb")
OUT = Path("results/paper1/coreml_hillclimb/base/bundles/r2c_ane_bc1s_matmul4d_fp16")

print("=== Step 1: Export r2c Base (static FIFO, ane_bc1s, matmul4d, fp16) ===")
if OUT.exists():
    import shutil
    shutil.rmtree(OUT)
model, tok_meta, prov = load_checkpoint(CKPT)
export_bundle(model, OUT, tok_meta, prov, arch_variant="ane_bc1s", attn_impl="matmul4d", quant="fp16")
print("Exported:", OUT)

print("\n=== Step 2: Check Multifunction ComputePlan & Direct Load (ALL / CPU_AND_NE / CPU_AND_GPU) ===")
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    for pkg, fns in [("CausalV2dEncoder.mlpackage", ["causal_step", "pass2_bidir"]),
                     ("WhisperV2dDecoder.mlpackage", ["ingest_cross_chunk", "prefill", "decode_step_b1", "decode_step_b3"])]:
        p = str(OUT / pkg)
        comp = str(td / (Path(pkg).stem + ".mlmodelc"))
        ct.utils.compile_model(p, destination_path=comp)
        for unit in ("ALL", "CPU_AND_NE", "CPU_AND_GPU"):
            for fn in fns:
                try:
                    plan = profile_compute_plan(p, compute_units=unit, function_name=fn)
                    pstr = f"ANE={plan['ane_cost_pct']:.1f}% GPU={plan['gpu_cost_pct']:.1f}% CPU={plan['cpu_cost_pct']:.1f}% ops={plan['op_counts']}"
                except Exception as e:
                    pstr = f"PLAN_ERR: {str(e).strip().splitlines()[0][:100]}"
                try:
                    cm = ct.models.CompiledMLModel(comp, compute_units=ct.ComputeUnit[unit], function_name=fn)
                    lstr = "LOAD_OK"
                except Exception as e:
                    lstr = f"LOAD_ERR: {str(e).strip().splitlines()[0][:100]}"
                print(f"  [MULTI] {pkg}:{fn} ({unit}): {pstr} | {lstr}")

print("\n=== Step 3: Check Standalone Unifunction causal_step & decode_step_b1 (ALL / CPU_AND_NE) ===")
funcs = build_functions(model, "ane_bc1s", "matmul4d")
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    for fn in ("causal_step", "ingest_cross_chunk", "prefill", "decode_step_b1", "decode_step_b3"):
        func, ex = funcs[fn]
        ml = convert_function(func, ex)
        p = str(td / f"{fn}.mlpackage")
        ml.save(p)
        comp = str(td / f"{fn}.mlmodelc")
        ct.utils.compile_model(p, destination_path=comp)
        for unit in ("ALL", "CPU_AND_NE"):
            try:
                plan = profile_compute_plan(p, compute_units=unit)
                pstr = f"ANE={plan['ane_cost_pct']:.1f}% GPU={plan['gpu_cost_pct']:.1f}% CPU={plan['cpu_cost_pct']:.1f}% ops={plan['op_counts']}"
                top = [(x['op_type'], round(x['cost_weight']*100, 2)) for x in plan.get('top_non_ane_ops', [])[:4]]
            except Exception as e:
                pstr = f"PLAN_ERR: {str(e).strip().splitlines()[0][:100]}"
                top = []
            try:
                cm = ct.models.CompiledMLModel(comp, compute_units=ct.ComputeUnit[unit])
                st = cm.make_state()
                lstr = "LOAD+STATE_OK"
            except Exception as e:
                lstr = f"LOAD_ERR: {str(e).strip().splitlines()[0][:100]}"
            print(f"  [SINGLE] {fn} ({unit}): {pstr} {top} | {lstr}")
