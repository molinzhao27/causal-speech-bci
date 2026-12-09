#!/usr/bin/env python3
"""10-second probe: exact in-place MLState patterns that hit 100% ANE on ALL & CPU_AND_NE."""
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


def check(label, mod, inputs, states, ex_args, multi=False):
    with tempfile.TemporaryDirectory() as td:
        traced = torch.jit.trace(mod.eval(), ex_args, check_trace=False)
        ml = ct.convert(
            traced, inputs=inputs, states=states,
            outputs=[ct.TensorType(name="out", dtype=np.float16)],
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16, convert_to="mlprogram",
        )
        p = str(Path(td) / "m.mlpackage")
        ml.save(p)
        fn_name = None
        if multi:
            desc = ct.utils.MultiFunctionDescriptor()
            desc.add_function(p, "main", "fn_a")
            desc.add_function(p, "main", "fn_b")
            desc.default_function_name = "fn_a"
            p = str(Path(td) / "multi.mlpackage")
            ct.utils.save_multifunction(desc, p)
            fn_name = "fn_a"
        c = str(Path(td) / "m.mlmodelc")
        ct.utils.compile_model(p, destination_path=c)
        res = []
        for u in ("ALL", "CPU_AND_NE"):
            try:
                plan = profile_compute_plan(p, compute_units=u, function_name=fn_name)
                ps = f"ANE={plan['ane_cost_pct']:.1f}%/GPU={plan['gpu_cost_pct']:.0f}%/CPU={plan['cpu_cost_pct']:.1f}%"
            except Exception as e:
                ps = "P_ERR"
            try:
                kw = {"function_name": fn_name} if fn_name else {}
                cm = ct.models.CompiledMLModel(c, compute_units=ct.ComputeUnit[u], **kw)
                st = cm.make_state()
                feed = {t.name: np.zeros(t.shape.shape, dtype=np.int32 if t.dtype == np.int32 else np.float16) for t in inputs}
                cm.predict(feed, state=st)
                ls = "RUN_OK"
            except Exception as e:
                ls = "ERR:" + str(e).replace("\n", " ")[-35:]
            res.append(f"{u}=[{ps}|{ls}]")
        print(f"{label:34s} | " + "  ".join(res))


class P1_DirectDynSliceDim2(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = BigTrunk(512)
        self.register_buffer("st", torch.zeros(6, 8, 2560, 64))

    def forward(self, x, offset):
        y = self.trunk(x)
        k = y.reshape(1, 8, 64, 16).transpose(2, 3).expand(6, 8, 16, 64)
        s = offset[0]
        self.st[:, :, s:s + 16, :] = k
        return y


class P2_Big4D_MaskBlend_Direct(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = BigTrunk(512)
        self.register_buffer("st", torch.zeros(6, 8, 2560, 64))

    def forward(self, x, mask):
        y = self.trunk(x)
        k = y.reshape(1, 8, 64, 16).transpose(2, 3).expand(6, 8, 16, 64)
        # broadcast single-slot write or full write
        nxt = self.st * (1.0 - mask) + k[:, :, :1, :] * mask
        self.st[:] = nxt
        return y


class P3_Big4D_SliceAssignConcat(nn.Module):
    """Assign concat to [:, :, 4:2560, :] in-place (instead of self.st[:] = ...)."""
    def __init__(self):
        super().__init__()
        self.trunk = BigTrunk(512)
        self.register_buffer("st", torch.zeros(6, 8, 2560, 64))

    def forward(self, x):
        y = self.trunk(x)
        k = y.reshape(1, 8, 64, 16).transpose(2, 3).expand(6, 8, 16, 64)
        self.st[:, :, 4:2560, :] = torch.cat((self.st[:, :, 20:2560, :], k), dim=2)
        return y


class P4_Big4D_TwoStaticSlices(nn.Module):
    """Shift via two in-place static slice assigns: st[:,:,4:2544,:]=st[:,:,20:2560,:]; st[:,:,2544:2560,:]=k."""
    def __init__(self):
        super().__init__()
        self.trunk = BigTrunk(512)
        self.register_buffer("st", torch.zeros(6, 8, 2560, 64))

    def forward(self, x):
        y = self.trunk(x)
        k = y.reshape(1, 8, 64, 16).transpose(2, 3).expand(6, 8, 16, 64)
        self.st[:, :, 4:2544, :] = self.st[:, :, 20:2560, :]
        self.st[:, :, 2544:2560, :] = k
        return y


class P5_SelfCache_DynSliceDim2(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = BigTrunk(512)
        self.register_buffer("st", torch.zeros(48, 3, 128, 64))

    def forward(self, x, pos):
        y = self.trunk(x)  # (1, 512, 1, 1)
        k = y.reshape(8, 1, 1, 64).expand(48, 1, 1, 64)
        s = pos[0]
        self.st[:, 0:1, s:s + 1, :] = k
        return y


class P6_SelfCache_MaskBlend(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = BigTrunk(512)
        self.register_buffer("st", torch.zeros(48, 3, 128, 64))

    def forward(self, x, mask):
        y = self.trunk(x)  # (1, 512, 1, 1)
        k = y.reshape(8, 1, 1, 64).expand(48, 3, 1, 64)
        nxt = self.st * (1.0 - mask) + k * mask
        self.st[:, :, 0:128, :] = nxt
        return y


class P7_MultiState_Dim2_And_Halo(nn.Module):
    """Test 2 states: big (6,8,2560,64) + halo (1, 512, 6, 1) both updated via static slice_update!"""
    def __init__(self):
        super().__init__()
        self.trunk = BigTrunk(512)
        self.register_buffer("st", torch.zeros(6, 8, 2560, 64))
        self.register_buffer("halo", torch.zeros(1, 512, 6, 1))

    def forward(self, x):
        y = self.trunk(x)  # (1, 512, 1, 16)
        k = y.reshape(1, 8, 64, 16).transpose(2, 3).expand(6, 8, 16, 64)
        self.st[:, :, 4:2544, :] = self.st[:, :, 20:2560, :]
        self.st[:, :, 2544:2560, :] = k
        self.halo[:, :, 0:6, :] = y[:, :, :, -6:].transpose(2, 3)
        return y


if __name__ == "__main__":
    x16 = torch.zeros(1, 512, 1, 16)
    x1 = torch.zeros(1, 512, 1, 1)
    off = torch.tensor([4], dtype=torch.int32)
    m2560 = torch.zeros(1, 1, 2560, 1)
    m128 = torch.zeros(1, 1, 128, 1)
    st_big = [ct.StateType(name="st", wrapped_type=ct.TensorType(shape=(6, 8, 2560, 64), dtype=np.float16))]
    st_self = [ct.StateType(name="st", wrapped_type=ct.TensorType(shape=(48, 3, 128, 64), dtype=np.float16))]
    st_both = st_big + [ct.StateType(name="halo", wrapped_type=ct.TensorType(shape=(1, 512, 6, 1), dtype=np.float16))]

    check("P1_DirectDynSliceDim2", P1_DirectDynSliceDim2(),
          [ct.TensorType(name="x", shape=(1, 512, 1, 16), dtype=np.float16), ct.TensorType(name="offset", shape=(1,), dtype=np.int32)],
          st_big, (x16, off))
    check("P2_Big4D_MaskBlend_Direct", P2_Big4D_MaskBlend_Direct(),
          [ct.TensorType(name="x", shape=(1, 512, 1, 16), dtype=np.float16), ct.TensorType(name="mask", shape=(1, 1, 2560, 1), dtype=np.float16)],
          st_big, (x16, m2560))
    check("P3_Big4D_SliceAssignConcat", P3_Big4D_SliceAssignConcat(),
          [ct.TensorType(name="x", shape=(1, 512, 1, 16), dtype=np.float16)], st_big, (x16,))
    check("P4_Big4D_TwoStaticSlices", P4_Big4D_TwoStaticSlices(),
          [ct.TensorType(name="x", shape=(1, 512, 1, 16), dtype=np.float16)], st_big, (x16,))
    check("P4_Big4D_TwoStaticSlices_MULTI", P4_Big4D_TwoStaticSlices(),
          [ct.TensorType(name="x", shape=(1, 512, 1, 16), dtype=np.float16)], st_big, (x16,), multi=True)
    check("P5_SelfCache_DynSliceDim2", P5_SelfCache_DynSliceDim2(),
          [ct.TensorType(name="x", shape=(1, 512, 1, 1), dtype=np.float16), ct.TensorType(name="pos", shape=(1,), dtype=np.int32)],
          st_self, (x1, off))
    check("P6_SelfCache_MaskBlend", P6_SelfCache_MaskBlend(),
          [ct.TensorType(name="x", shape=(1, 512, 1, 1), dtype=np.float16), ct.TensorType(name="mask", shape=(1, 1, 128, 1), dtype=np.float16)],
          st_self, (x1, m128))
    check("P7_MultiState_Dim2_And_Halo", P7_MultiState_Dim2_And_Halo(),
          [ct.TensorType(name="x", shape=(1, 512, 1, 16), dtype=np.float16)], st_both, (x16,), multi=True)
