#!/usr/bin/env python3
"""5-second test: confirm 64-byte aligned last dim (64) on smooth_halo/unet_halos fixes 0x1D, AND test all 6 r2c functions!"""
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
import coremltools as ct
from bit_experiments.coreml_ane_profiler import profile_compute_plan


class BigTrunk(nn.Module):
    def __init__(self, c=512):
        super().__init__()
        self.layers = nn.Sequential(*[nn.Sequential(nn.Conv2d(c, c, 1), nn.GELU()) for _ in range(4)])

    def forward(self, x):
        return self.layers(x)


class M1_AlignedHalos(nn.Module):
    """Same as M1_Enc4States_MULTI, except smooth_halo=(1,8,6,64) and unet_halos=(1,78,2,64) (last dim=64 = 128B!)."""
    def __init__(self):
        super().__init__()
        self.trunk = BigTrunk(512)
        self.register_buffer("smooth_halo", torch.zeros(1, 8, 6, 64))
        self.register_buffer("unet_halos", torch.zeros(1, 78, 2, 64))
        self.register_buffer("enc_k_cache", torch.zeros(6, 8, 2560, 64))
        self.register_buffer("enc_v_cache", torch.zeros(6, 8, 2560, 64))

    def forward(self, x):
        sh = self.smooth_halo.transpose(2, 3).reshape(1, 512, 1, 6)
        s_in = torch.cat((sh, x), dim=3)
        y = self.trunk(s_in[:, :, :, 6:])
        k = y.reshape(1, 8, 64, 16).transpose(2, 3).repeat(6, 1, 1, 1)
        self.enc_k_cache[:, :, 4:2560, :] = torch.cat((self.enc_k_cache[:, :, 20:2560, :], k), dim=2)
        self.enc_v_cache[:, :, 4:2560, :] = torch.cat((self.enc_v_cache[:, :, 20:2560, :], k), dim=2)
        next_sh = s_in[:, :, :, -6:].reshape(1, 8, 64, 6).transpose(2, 3)
        self.smooth_halo[:] = next_sh + self.smooth_halo * 0.0
        self.unet_halos[:] = self.unet_halos + self.unet_halos * 0.0
        return y


def test_m1():
    enc_st = [
        ct.StateType(name="smooth_halo", wrapped_type=ct.TensorType(shape=(1, 8, 6, 64), dtype=np.float16)),
        ct.StateType(name="unet_halos", wrapped_type=ct.TensorType(shape=(1, 78, 2, 64), dtype=np.float16)),
        ct.StateType(name="enc_k_cache", wrapped_type=ct.TensorType(shape=(6, 8, 2560, 64), dtype=np.float16)),
        ct.StateType(name="enc_v_cache", wrapped_type=ct.TensorType(shape=(6, 8, 2560, 64), dtype=np.float16)),
    ]
    with tempfile.TemporaryDirectory() as td:
        traced = torch.jit.trace(M1_AlignedHalos().eval(), (torch.zeros(1, 512, 1, 16),), check_trace=False)
        ml = ct.convert(
            traced,
            inputs=[ct.TensorType(name="x", shape=(1, 512, 1, 16), dtype=np.float16)],
            states=enc_st,
            outputs=[ct.TensorType(name="out", dtype=np.float16)],
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
            convert_to="mlprogram",
        )
        p = str(Path(td) / "m.mlpackage")
        c = str(Path(td) / "m.mlmodelc")
        ml.save(p)
        ct.utils.compile_model(p, destination_path=c)
        for u in ("ALL", "CPU_AND_NE"):
            plan = profile_compute_plan(p, compute_units=u)
            cm = ct.models.CompiledMLModel(c, compute_units=ct.ComputeUnit[u])
            st = cm.make_state()
            try:
                cm.predict({"x": np.zeros((1, 512, 1, 16), np.float16)}, state=st)
                print(f"M1_AlignedHalos ({u}): ANE={plan['ane_cost_pct']:.1f}% | RUN_OK")
            except Exception as e:
                print(f"M1_AlignedHalos ({u}): ANE={plan['ane_cost_pct']:.1f}% | ERR: {str(e).replace(chr(10), ' ')[-160:]}")


def test_r2c_each_fn():
    print("\n=== Test each of the 6 r2c functions individually on CPU_AND_NE ===")
    base = Path("results/paper1/coreml_hillclimb/base/bundles/r2c_ane_bc1s_matmul4d_fp16")
    import json
    m = json.loads((base / "bundle_manifest.json").read_text())
    with tempfile.TemporaryDirectory() as td:
        for pkg in ("CausalV2dEncoder.mlpackage", "WhisperV2dDecoder.mlpackage"):
            comp = str(Path(td) / (Path(pkg).stem + ".mlmodelc"))
            ct.utils.compile_model(str(base / pkg), destination_path=comp)
            for fn, meta in m["functions"].items():
                if meta["package"] != pkg:
                    continue
                cm = ct.models.CompiledMLModel(comp, compute_units=ct.ComputeUnit.CPU_AND_NE, function_name=fn)
                st = cm.make_state() if meta["states"] else None
                feed = {k: np.zeros(v["shape"], np.int32 if v["dtype"] == "int32" else np.float16) for k, v in meta["inputs"].items()}
                try:
                    out = cm.predict(feed, state=st) if st is not None else cm.predict(feed)
                    print(f"  r2c {fn:20s} (CPU_AND_NE): RUN_OK keys={list(out.keys())}")
                except Exception as e:
                    print(f"  r2c {fn:20s} (CPU_AND_NE): ERR {str(e).replace(chr(10), ' ')[-160:]}")


if __name__ == "__main__":
    test_m1()
    test_r2c_each_fn()
