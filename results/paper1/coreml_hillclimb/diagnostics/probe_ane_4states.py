#!/usr/bin/env python3
"""8-second verification of P3 (single sub-slice assign) + P2 (zero-mul add) on MultiFunction + 4 states!"""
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
        print(f"{label:38s} | " + "  ".join(res))


class M1_Enc4States_SubSliceAndElem(nn.Module):
    """Exact 4-state encoder pattern: enc_k/v via [:,:,4:2560,:] = cat(...); halos via elem add(0*old)."""
    def __init__(self):
        super().__init__()
        self.trunk = BigTrunk(512)
        self.register_buffer("smooth_halo", torch.zeros(1, 512, 1, 6))
        self.register_buffer("unet_halos", torch.zeros(1, 4992, 1, 2))
        self.register_buffer("enc_k_cache", torch.zeros(6, 8, 2560, 64))
        self.register_buffer("enc_v_cache", torch.zeros(6, 8, 2560, 64))

    def forward(self, x):
        s_in = torch.cat((self.smooth_halo, x), dim=3)
        y = self.trunk(s_in[:, :, :, 6:])
        k = y.reshape(1, 8, 64, 16).transpose(2, 3).repeat(6, 1, 1, 1)
        self.enc_k_cache[:, :, 4:2560, :] = torch.cat((self.enc_k_cache[:, :, 20:2560, :], k), dim=2)
        self.enc_v_cache[:, :, 4:2560, :] = torch.cat((self.enc_v_cache[:, :, 20:2560, :], k), dim=2)
        self.smooth_halo[:] = s_in[:, :, :, -6:] + self.smooth_halo * 0.0
        self.unet_halos[:] = self.unet_halos + self.unet_halos * 0.0
        return y


class M2_Dec4States_SelfFifoElem(nn.Module):
    """Exact 4-state decoder pattern: cross_k/v read-only, self_k/v FIFO via elem add(0*old)."""
    def __init__(self):
        super().__init__()
        self.trunk = BigTrunk(512)
        self.register_buffer("cross_k_cache", torch.zeros(6, 8, 2560, 64))
        self.register_buffer("cross_v_cache", torch.zeros(6, 8, 2560, 64))
        self.register_buffer("self_k_cache", torch.zeros(48, 3, 128, 64))
        self.register_buffer("self_v_cache", torch.zeros(48, 3, 128, 64))

    def forward(self, x):
        y = self.trunk(x)  # (1, 512, 1, 1)
        k = y.reshape(8, 1, 1, 64).repeat(6, 3, 1, 1)
        nxt_k = torch.cat((self.self_k_cache[:, :, 1:128, :], k), dim=2)
        nxt_v = torch.cat((self.self_v_cache[:, :, 1:128, :], k), dim=2)
        self.self_k_cache[:] = nxt_k + self.self_k_cache * 0.0
        self.self_v_cache[:] = nxt_v + self.self_v_cache * 0.0
        return y + self.cross_k_cache[:1, :8, :1, :].reshape(1, 512, 1, 1) + self.cross_v_cache[:1, :8, :1, :].reshape(1, 512, 1, 1)


class M3_Dec4States_SelfSubSlice(nn.Module):
    """Alternative: self_k/v has 129 slots (1 dummy anchor at 0, FIFO in [1:129]) so sub-slice [:,:,1:129,:] = cat(...)!"""
    def __init__(self):
        super().__init__()
        self.trunk = BigTrunk(512)
        self.register_buffer("cross_k_cache", torch.zeros(6, 8, 2560, 64))
        self.register_buffer("cross_v_cache", torch.zeros(6, 8, 2560, 64))
        self.register_buffer("self_k_cache", torch.zeros(48, 3, 129, 64))
        self.register_buffer("self_v_cache", torch.zeros(48, 3, 129, 64))

    def forward(self, x):
        y = self.trunk(x)
        k = y.reshape(8, 1, 1, 64).repeat(6, 3, 1, 1)
        self.self_k_cache[:, :, 1:129, :] = torch.cat((self.self_k_cache[:, :, 2:129, :], k), dim=2)
        self.self_v_cache[:, :, 1:129, :] = torch.cat((self.self_v_cache[:, :, 2:129, :], k), dim=2)
        return y + self.cross_k_cache[:1, :8, :1, :].reshape(1, 512, 1, 1) + self.cross_v_cache[:1, :8, :1, :].reshape(1, 512, 1, 1)


class M4_IngestCross_SubSlice(nn.Module):
    """Exact ingest_cross_chunk pattern: cross_k/v updated via [:,:,4:2560,:] = cat(...)."""
    def __init__(self):
        super().__init__()
        self.register_buffer("cross_k_cache", torch.zeros(6, 8, 2560, 64))
        self.register_buffer("cross_v_cache", torch.zeros(6, 8, 2560, 64))
        self.register_buffer("self_k_cache", torch.zeros(48, 3, 128, 64))
        self.register_buffer("self_v_cache", torch.zeros(48, 3, 128, 64))

    def forward(self, ck, cv):
        self.cross_k_cache[:, :, 4:2560, :] = torch.cat((self.cross_k_cache[:, :, 20:2560, :], ck), dim=2)
        self.cross_v_cache[:, :, 4:2560, :] = torch.cat((self.cross_v_cache[:, :, 20:2560, :], cv), dim=2)
        return ck[:, :, :1, :1] + self.self_k_cache[:1, :1, :1, :1] + self.self_v_cache[:1, :1, :1, :1]


if __name__ == "__main__":
    enc_st = [
        ct.StateType(name="smooth_halo", wrapped_type=ct.TensorType(shape=(1, 512, 1, 6), dtype=np.float16)),
        ct.StateType(name="unet_halos", wrapped_type=ct.TensorType(shape=(1, 4992, 1, 2), dtype=np.float16)),
        ct.StateType(name="enc_k_cache", wrapped_type=ct.TensorType(shape=(6, 8, 2560, 64), dtype=np.float16)),
        ct.StateType(name="enc_v_cache", wrapped_type=ct.TensorType(shape=(6, 8, 2560, 64), dtype=np.float16)),
    ]
    dec_st = [
        ct.StateType(name="cross_k_cache", wrapped_type=ct.TensorType(shape=(6, 8, 2560, 64), dtype=np.float16)),
        ct.StateType(name="cross_v_cache", wrapped_type=ct.TensorType(shape=(6, 8, 2560, 64), dtype=np.float16)),
        ct.StateType(name="self_k_cache", wrapped_type=ct.TensorType(shape=(48, 3, 128, 64), dtype=np.float16)),
        ct.StateType(name="self_v_cache", wrapped_type=ct.TensorType(shape=(48, 3, 128, 64), dtype=np.float16)),
    ]
    dec_st129 = dec_st[:2] + [
        ct.StateType(name="self_k_cache", wrapped_type=ct.TensorType(shape=(48, 3, 129, 64), dtype=np.float16)),
        ct.StateType(name="self_v_cache", wrapped_type=ct.TensorType(shape=(48, 3, 129, 64), dtype=np.float16)),
    ]
    x16 = torch.zeros(1, 512, 1, 16)
    x1 = torch.zeros(1, 512, 1, 1)
    ck = torch.zeros(6, 8, 16, 64)
    check("M1_Enc4States_MULTI", M1_Enc4States_SubSliceAndElem(), [ct.TensorType(name="x", shape=(1, 512, 1, 16), dtype=np.float16)], enc_st, (x16,), multi=True)
    check("M2_Dec4States_Elem_MULTI", M2_Dec4States_SelfFifoElem(), [ct.TensorType(name="x", shape=(1, 512, 1, 1), dtype=np.float16)], dec_st, (x1,), multi=True)
    check("M3_Dec4States_SubSlice129_MULTI", M3_Dec4States_SelfSubSlice(), [ct.TensorType(name="x", shape=(1, 512, 1, 1), dtype=np.float16)], dec_st129, (x1,), multi=True)
    check("M4_IngestCross_SubSlice_MULTI", M4_IngestCross_SubSlice(),
          [ct.TensorType(name="ck", shape=(6, 8, 16, 64), dtype=np.float16), ct.TensorType(name="cv", shape=(6, 8, 16, 64), dtype=np.float16)],
          dec_st, (ck, ck), multi=True)
