#!/usr/bin/env python3
"""30-second A/B test of LayerNorm precision & ANE placement on real Base Causal-v2d encoder."""
import sys, time, tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
import h5py
import coremltools as ct
sys.path.insert(0, "scripts")
from export_causal_v2d_ane import load_checkpoint
import bit_experiments.coreml_ane_v2d as v2d
from bit_experiments.coreml_ane_profiler import profile_compute_plan, historical_validation

CKPT = Path("checkpoints/pilot2_causal_l0_v2d_base_s42_hillclimb")
DATA = Path("data/processed/t15_b2t25_cache.h5")

model, tok_meta, prov = load_checkpoint(CKPT)
info = __import__("json").loads((CKPT / "run.json").read_text())
with h5py.File(DATA, "r") as cache:
    val, indices = historical_validation(cache, info["manifest"])
    idx = indices[0]
    raw_np, day = val.spikes(idx).numpy(), int(val.days[idx])

# Reference PyTorch pass2_bidir hidden
with torch.no_grad():
    ref_enc = v2d.Encoder(model, bc=True, impl="matmul4d").eval()
    t = len(raw_np)
    sp = np.zeros((1, 512, 1, 1536), np.float32)
    sp[0, :, 0, :t] = raw_np.T
    vm = np.zeros((1, 1, 1, 1536), np.float32)
    vm[0, 0, 0, :t] = 1.0
    am = np.full((1, 1, 1, 1540), -10000.0, np.float32)
    am[0, 0, 0, :t + 4] = 0.0
    blocks, bias = v2d.day_affine(model, day)
    _, _, ref_h = ref_enc(torch.from_numpy(sp), torch.from_numpy(vm), blocks, bias, torch.from_numpy(am))
    ref_h = ref_h.numpy()[:, :t + 4, :]


class NativeTransposeLN(nn.Module):
    """Uses native nn.LayerNorm (lowers to ios18.layer_norm) with permute."""
    def __init__(self, norm):
        super().__init__()
        self.ln = norm

    def forward(self, x):
        return self.ln(x.transpose(1, 3)).transpose(1, 3)


class SimpleSingleRsqrtLN(nn.Module):
    """Single-rsqrt FP16 LayerNorm on dim=1 with 1/4 pre-scale (no double division)."""
    def __init__(self, norm):
        super().__init__()
        self.weight = nn.Parameter(norm.weight.detach().reshape(1, -1, 1, 1))
        self.bias = nn.Parameter(norm.bias.detach().reshape(1, -1, 1, 1))
        self.eps = norm.eps

    def forward(self, x):
        s = x * 0.25
        d = s - s.mean(1, keepdim=True)
        v = (d * d).mean(1, keepdim=True)
        return d * torch.rsqrt(v + (self.eps * 0.0625)) * self.weight + self.bias


class NativeGroupNorm1(nn.Module):
    """nn.GroupNorm(1, C) is mathematically IDENTICAL to LayerNorm across dim=1 on (1, C, 1, S)! Wait: GroupNorm normalizes across (C, H, W), NOT per-frame! Skip GroupNorm; test InstanceNorm or MIL layer_norm."""
    pass


# Also test a custom PyTorch->MIL op for native ios18.layer_norm directly on axes=[1]!
class DirectAxis1LN(nn.Module):
    """Standard torch.nn.functional.layer_norm after transpose(1,3) — check if MIL folds or runs on ANE."""
    def __init__(self, norm):
        super().__init__()
        self.weight = nn.Parameter(norm.weight.detach())
        self.bias = nn.Parameter(norm.bias.detach())
        self.eps = norm.eps

    def forward(self, x):
        # (1, C, 1, S) -> (1, 1, S, C) -> layer_norm(C) -> (1, C, 1, S)
        y = torch.nn.functional.layer_norm(x.permute(0, 2, 3, 1), (self.weight.shape[0],), self.weight, self.bias, self.eps)
        return y.permute(0, 3, 1, 2)


orig_ln = v2d.LayerNormANE
for name, cls in [("orig_LayerNormANE", orig_ln), ("SimpleSingleRsqrtLN", SimpleSingleRsqrtLN), ("NativeTransposeLN", NativeTransposeLN), ("DirectAxis1LN", DirectAxis1LN)]:
    v2d.LayerNormANE = cls
    funcs = v2d.build_functions(model, "ane_bc1s", "matmul4d")
    func, ex = funcs["pass2_bidir"]
    ml = v2d.convert_function(func, ex)
    with tempfile.TemporaryDirectory() as td:
        p = str(Path(td) / "p2.mlpackage")
        c = str(Path(td) / "p2.mlmodelc")
        ml.save(p)
        ct.utils.compile_model(p, destination_path=c)
        plan = profile_compute_plan(p, compute_units="CPU_AND_NE")
        cm = ct.models.CompiledMLModel(c, compute_units=ct.ComputeUnit.CPU_AND_NE)
        feed = {
            "spikes": sp.astype(np.float16),
            "valid_mask": vm.astype(np.float16),
            "day_blocks": blocks.numpy().astype(np.float16),
            "day_bias": bias.numpy().astype(np.float16),
            "attn_mask": am.astype(np.float16),
        }
        out = cm.predict(feed)["encoder_hidden"][:, :t + 4, :].astype(np.float32)
        diff = np.abs(out - ref_h).max()
        cos = float(np.dot(out.ravel(), ref_h.ravel()) / (np.linalg.norm(out.ravel()) * np.linalg.norm(ref_h.ravel())))
        # Time 15 iters
        for _ in range(3):
            cm.predict(feed)
        ts = []
        for _ in range(15):
            t0 = time.perf_counter()
            cm.predict(feed)
            ts.append((time.perf_counter() - t0) * 1000)
        print(f"{name:22s} | ANE={plan['ane_cost_pct']:5.1f}% ops={plan['op_counts']} | max_diff={diff:.5f} cos={cos:.7f} | p50={np.median(ts):.2f}ms")
v2d.LayerNormANE = orig_ln
