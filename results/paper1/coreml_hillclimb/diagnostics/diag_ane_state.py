#!/usr/bin/env python3
"""Minimal diagnostic for macOS 27.3 / Core ML 9.0 MLState + MultiFunction on ALL vs CPU_AND_NE."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
import coremltools as ct
from bit_experiments.coreml_ane_profiler import profile_compute_plan


class DynamicSliceState(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(64, 64, 1)
        self.register_buffer("cache", torch.zeros(1, 64, 1, 128))

    def forward(self, x, offset):
        y = self.conv(x)
        c = self.cache.clone()
        s = offset[0]
        c[:, :, :, s:s + 4] = y
        self.cache[:] = c
        return c.sum(dim=-1, keepdim=True)


class FifoConcatState(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(64, 64, 1)
        self.register_buffer("cache", torch.zeros(1, 64, 1, 128))

    def forward(self, x):
        y = self.conv(x)
        # Keep 4 static sinks at [0..3], shift neural slots [4..127] left by 4, append y at end
        sinks = self.cache[:, :, :, :4]
        shifted = self.cache[:, :, :, 8:]
        nxt = torch.cat((sinks, shifted, y), dim=3)
        self.cache[:] = nxt
        return nxt.sum(dim=-1, keepdim=True)


class StaticSliceUpdateState(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(64, 64, 1)
        self.register_buffer("cache", torch.zeros(1, 64, 1, 128))

    def forward(self, x, mask):
        y = self.conv(x)
        # Pure elementwise masked update (zero dynamic slice_update)
        nxt = self.cache * (1.0 - mask) + y * mask
        self.cache[:] = nxt
        return nxt.sum(dim=-1, keepdim=True)


def test_variant(name, mod, inputs_meta, ex_args, multi=False):
    print(f"\n=== {name} (multi={multi}) ===")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        traced = torch.jit.trace(mod.eval(), ex_args, check_trace=False)
        ml = ct.convert(
            traced,
            inputs=inputs_meta,
            states=[ct.StateType(name="cache", wrapped_type=ct.TensorType(shape=(1, 64, 1, 128), dtype=np.float16))],
            outputs=[ct.TensorType(name="out", dtype=np.float16)],
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
            convert_to="mlprogram",
        )
        p1 = str(td / "single.mlpackage")
        ml.save(p1)
        target_pkg = p1
        fn_name = None
        if multi:
            desc = ct.utils.MultiFunctionDescriptor()
            desc.add_function(p1, "main", "step_a")
            desc.add_function(p1, "main", "step_b")
            desc.default_function_name = "step_a"
            p2 = str(td / "multi.mlpackage")
            ct.utils.save_multifunction(desc, p2)
            target_pkg = p2
            fn_name = "step_a"
        for unit in ("ALL", "CPU_AND_NE"):
            try:
                plan = profile_compute_plan(target_pkg, compute_units=unit, function_name=fn_name)
                print(f"  plan[{unit}]: ANE={plan.get('ane_cost_pct'):.1f}% GPU={plan.get('gpu_cost_pct'):.1f}% CPU={plan.get('cpu_cost_pct'):.1f}% ops={plan.get('op_counts')}")
            except Exception as e:
                print(f"  plan[{unit}]: ERROR {str(e).splitlines()[0][:140]}")
            try:
                comp = str(td / f"c_{unit}.mlmodelc")
                ct.utils.compile_model(target_pkg, destination_path=comp)
                kw = {"function_name": fn_name} if fn_name else {}
                cm = ct.models.CompiledMLModel(comp, compute_units=ct.ComputeUnit[unit], **kw)
                st = cm.make_state()
                feed = {t.name: np.zeros(t.shape.shape, dtype=np.int32 if t.dtype == np.int32 else np.float16) for t in inputs_meta}
                out = cm.predict(feed, state=st)
                print(f"  run[{unit}]: OK out_shape={out['out'].shape}")
            except Exception as e:
                print(f"  run[{unit}]: ERROR {str(e).splitlines()[0][:140]}")


def inspect_r2b():
    print("\n=== Inspect r2b CausalV2dEncoder / WhisperV2dDecoder direct load ===")
    base = Path("results/paper1/coreml_hillclimb/base/bundles/r2b_ane_bc1s_matmul4d_fp16")
    with tempfile.TemporaryDirectory() as td:
        for pkg, fns in [("CausalV2dEncoder.mlpackage", ["causal_step", "pass2_bidir"]),
                         ("WhisperV2dDecoder.mlpackage", ["ingest_cross_chunk", "prefill", "decode_step_b1", "decode_step_b3"])]:
            comp = str(Path(td) / (Path(pkg).stem + ".mlmodelc"))
            ct.utils.compile_model(str(base / pkg), destination_path=comp)
            for unit in ("ALL", "CPU_AND_NE"):
                for fn in fns:
                    try:
                        cm = ct.models.CompiledMLModel(comp, compute_units=ct.ComputeUnit[unit], function_name=fn)
                        print(f"  {pkg}:{fn} [{unit}] load OK")
                    except Exception as e:
                        print(f"  {pkg}:{fn} [{unit}] load ERR: {str(e).strip()[:160]}")


if __name__ == "__main__":
    x4 = torch.zeros(1, 64, 1, 4)
    x1 = torch.zeros(1, 64, 1, 1)
    off = torch.tensor([4], dtype=torch.int32)
    mask = torch.zeros(1, 1, 1, 128)
    for multi in (False, True):
        test_variant("DynamicSliceState", DynamicSliceState(),
                     [ct.TensorType(name="x", shape=(1, 64, 1, 4), dtype=np.float16),
                      ct.TensorType(name="offset", shape=(1,), dtype=np.int32)],
                     (x4, off), multi=multi)
        test_variant("FifoConcatState", FifoConcatState(),
                     [ct.TensorType(name="x", shape=(1, 64, 1, 4), dtype=np.float16)],
                     (x4,), multi=multi)
        test_variant("MaskedWhereState", StaticSliceUpdateState(),
                     [ct.TensorType(name="x", shape=(1, 64, 1, 1), dtype=np.float16),
                      ct.TensorType(name="mask", shape=(1, 1, 1, 128), dtype=np.float16)],
                     (x1, mask), multi=multi)
    inspect_r2b()
