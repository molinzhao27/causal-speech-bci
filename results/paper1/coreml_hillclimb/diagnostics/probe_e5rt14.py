#!/usr/bin/env python3
"""15-second binary search for Core ML E5RT error -14 on ANE + MLState."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
import coremltools as ct
from bit_experiments.coreml_ane_profiler import profile_compute_plan


def check(label, mod, inputs, states, ex_args):
    with tempfile.TemporaryDirectory() as td:
        traced = torch.jit.trace(mod.eval(), ex_args, check_trace=False)
        ml = ct.convert(
            traced,
            inputs=inputs,
            states=states,
            outputs=[ct.TensorType(name="out", dtype=np.float16)],
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
            convert_to="mlprogram",
        )
        p = str(Path(td) / "m.mlpackage")
        c = str(Path(td) / "m.mlmodelc")
        ml.save(p)
        ct.utils.compile_model(p, destination_path=c)
        res = []
        for u in ("ALL", "CPU_AND_NE", "CPU_AND_GPU"):
            try:
                plan = profile_compute_plan(p, compute_units=u)
                ps = f"ANE={plan['ane_cost_pct']:.0f}%/GPU={plan['gpu_cost_pct']:.0f}%/CPU={plan['cpu_cost_pct']:.0f}%"
            except Exception as e:
                ps = "P_ERR:" + str(e).replace("\n", " ")[:45]
            try:
                cm = ct.models.CompiledMLModel(c, compute_units=ct.ComputeUnit[u])
                if states:
                    cm.make_state()
                ls = "OK"
            except Exception as e:
                ls = "ERR:" + str(e).replace("\n", " ")[-35:]
            res.append(f"{u}=[{ps}|{ls}]")
        print(f"{label:32s} | " + "  ".join(res))


# Make a model large enough that ANE is definitely selected (4x Conv2d 512x512)
class BigTrunk(nn.Module):
    def __init__(self, c=512):
        super().__init__()
        self.layers = nn.Sequential(*[nn.Sequential(nn.Conv2d(c, c, 1), nn.GELU()) for _ in range(4)])

    def forward(self, x):
        return self.layers(x)


class T1_WriteOnlyNoRead(nn.Module):
    """Test: write_state without read_state on ANE-sized model."""
    def __init__(self):
        super().__init__()
        self.trunk = BigTrunk(512)
        self.register_buffer("st", torch.zeros(1, 512, 1, 128))

    def forward(self, x):
        y = self.trunk(x)
        nxt = torch.cat((torch.zeros(1, 512, 1, 96), y), dim=3)
        self.st[:] = nxt
        return y


class T2_ReadThenConcatWrite(nn.Module):
    """Test: read_state -> concat -> write_state on ANE-sized model."""
    def __init__(self):
        super().__init__()
        self.trunk = BigTrunk(512)
        self.register_buffer("st", torch.zeros(1, 512, 1, 128))

    def forward(self, x):
        y = self.trunk(x)
        nxt = torch.cat((self.st[:, :, :, 32:], y), dim=3)
        self.st[:] = nxt
        return nxt[:, :, :, -32:]


class T3_ReadThenStaticSliceWrite(nn.Module):
    """Test: read_state -> static slice_update [0:32] -> write_state on ANE-sized model."""
    def __init__(self):
        super().__init__()
        self.trunk = BigTrunk(512)
        self.register_buffer("st", torch.zeros(1, 512, 1, 128))

    def forward(self, x):
        y = self.trunk(x)
        self.st[:, :, :, 0:32] = y
        return self.st[:, :, :, 0:32]


class T4_ReadThenDynSliceWrite(nn.Module):
    """Test: read_state -> dynamic slice_update [pos:pos+1] -> write_state on ANE-sized model."""
    def __init__(self):
        super().__init__()
        self.trunk = BigTrunk(512)
        self.register_buffer("st", torch.zeros(1, 512, 1, 128))

    def forward(self, x, pos):
        y = self.trunk(x)
        s = pos[0]
        self.st[:, :, :, s:s + 1] = y
        return self.st.sum(dim=3, keepdim=True)


class T5_ReadThenMaskAddWrite(nn.Module):
    """Test: read_state -> masked blend (st*(1-m) + y*m) -> write_state on ANE-sized model."""
    def __init__(self):
        super().__init__()
        self.trunk = BigTrunk(512)
        self.register_buffer("st", torch.zeros(1, 512, 1, 128))

    def forward(self, x, mask):
        y = self.trunk(x)
        nxt = self.st * (1.0 - mask) + y * mask
        self.st[:] = nxt
        return nxt.sum(dim=3, keepdim=True)


class T6_TwoStatesLargeConcat(nn.Module):
    """Test: 4D state shape (6, 8, 2560, 64) like enc_k_cache with concat."""
    def __init__(self):
        super().__init__()
        self.trunk = BigTrunk(512)
        self.register_buffer("st", torch.zeros(6, 8, 2560, 64))

    def forward(self, x):
        y = self.trunk(x)  # (1, 512, 1, 16)
        k = y.reshape(1, 8, 64, 16).transpose(2, 3).expand(6, 8, 16, 64)
        nxt = torch.cat((self.st[:, :, :4, :], self.st[:, :, 20:, :], k), dim=2)
        self.st[:] = nxt
        return y


class T7_TwoStatesLargeStaticSlice(nn.Module):
    """Test: 4D state shape (6, 8, 2560, 64) with in-place static slice_update [0:16]."""
    def __init__(self):
        super().__init__()
        self.trunk = BigTrunk(512)
        self.register_buffer("st", torch.zeros(6, 8, 2560, 64))

    def forward(self, x):
        y = self.trunk(x)
        k = y.reshape(1, 8, 64, 16).transpose(2, 3).expand(6, 8, 16, 64)
        self.st[:, :, 0:16, :] = k
        return y


class T8_ExplicitCacheNoMLState(nn.Module):
    """Control: explicit tensor I/O (NO MLState) on (6, 8, 2560, 64) with concat."""
    def __init__(self):
        super().__init__()
        self.trunk = BigTrunk(512)

    def forward(self, x, st):
        y = self.trunk(x)
        k = y.reshape(1, 8, 64, 16).transpose(2, 3).expand(6, 8, 16, 64)
        nxt = torch.cat((st[:, :, :4, :], st[:, :, 20:, :], k), dim=2)
        return nxt.sum(dim=2, keepdim=True)


if __name__ == "__main__":
    x32 = torch.zeros(1, 512, 1, 32)
    x16 = torch.zeros(1, 512, 1, 16)
    x1 = torch.zeros(1, 512, 1, 1)
    pos = torch.tensor([5], dtype=torch.int32)
    mask = torch.zeros(1, 1, 1, 128)
    st_small = [ct.StateType(name="st", wrapped_type=ct.TensorType(shape=(1, 512, 1, 128), dtype=np.float16))]
    st_big = [ct.StateType(name="st", wrapped_type=ct.TensorType(shape=(6, 8, 2560, 64), dtype=np.float16))]

    check("T1_WriteOnlyNoRead", T1_WriteOnlyNoRead(), [ct.TensorType(name="x", shape=(1, 512, 1, 32), dtype=np.float16)], st_small, (x32,))
    check("T2_ReadThenConcatWrite", T2_ReadThenConcatWrite(), [ct.TensorType(name="x", shape=(1, 512, 1, 32), dtype=np.float16)], st_small, (x32,))
    check("T3_ReadThenStaticSlice", T3_ReadThenStaticSliceWrite(), [ct.TensorType(name="x", shape=(1, 512, 1, 32), dtype=np.float16)], st_small, (x32,))
    check("T4_ReadThenDynSlice", T4_ReadThenDynSliceWrite(),
          [ct.TensorType(name="x", shape=(1, 512, 1, 1), dtype=np.float16), ct.TensorType(name="pos", shape=(1,), dtype=np.int32)],
          st_small, (x1, pos))
    check("T5_ReadThenMaskAdd", T5_ReadThenMaskAddWrite(),
          [ct.TensorType(name="x", shape=(1, 512, 1, 1), dtype=np.float16), ct.TensorType(name="mask", shape=(1, 1, 1, 128), dtype=np.float16)],
          st_small, (x1, mask))
    check("T6_Big4D_Concat", T6_TwoStatesLargeConcat(), [ct.TensorType(name="x", shape=(1, 512, 1, 16), dtype=np.float16)], st_big, (x16,))
    check("T7_Big4D_StaticSlice", T7_TwoStatesLargeStaticSlice(), [ct.TensorType(name="x", shape=(1, 512, 1, 16), dtype=np.float16)], st_big, (x16,))
    check("T8_ExplicitCacheNoState", T8_ExplicitCacheNoMLState(),
          [ct.TensorType(name="x", shape=(1, 512, 1, 16), dtype=np.float16), ct.TensorType(name="st", shape=(6, 8, 2560, 64), dtype=np.float16)],
          [], (x16, torch.zeros(6, 8, 2560, 64)))
