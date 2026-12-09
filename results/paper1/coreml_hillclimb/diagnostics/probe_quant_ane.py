#!/usr/bin/env python3
"""15-second exact ANE hardware compatibility probe for coremltools 9.0 fine-grained quantization on Conv2d + MLState."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
import coremltools as ct
import coremltools.optimize.coreml as opt
from bit_experiments.coreml_ane_profiler import profile_compute_plan


class BigTrunkState(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(*[nn.Sequential(nn.Conv2d(512, 512, 1), nn.GELU()) for _ in range(4)])
        self.register_buffer("st", torch.zeros(6, 8, 2560, 64))

    def forward(self, x):
        y = self.layers(x)
        k = y.reshape(1, 8, 64, 16).transpose(2, 3).repeat(6, 1, 1, 1)
        self.st[:, :, 4:2560, :] = torch.cat((self.st[:, :, 20:2560, :], k), dim=2)
        return y


def test_cfg(label, ml_base, cfg_fn):
    with tempfile.TemporaryDirectory() as td:
        try:
            ml_q = cfg_fn(ml_base)
            p = str(Path(td) / "q.mlpackage")
            c = str(Path(td) / "q.mlmodelc")
            ml_q.save(p)
            ct.utils.compile_model(p, destination_path=c)
            plan = profile_compute_plan(p, compute_units="CPU_AND_NE")
            cm = ct.models.CompiledMLModel(c, compute_units=ct.ComputeUnit.CPU_AND_NE)
            st = cm.make_state()
            cm.predict({"x": np.zeros((1, 512, 1, 16), np.float16)}, state=st)
            print(f"{label:42s} | ANE={plan['ane_cost_pct']:5.1f}% ops={plan['op_counts']} | RUN_OK")
        except Exception as e:
            print(f"{label:42s} | ERR: {str(e).replace(chr(10), ' ')[:110]}")


if __name__ == "__main__":
    torch.manual_seed(42)
    mod = BigTrunkState().eval()
    traced = torch.jit.trace(mod, (torch.zeros(1, 512, 1, 16),), check_trace=False)
    ml_base = ct.convert(
        traced,
        inputs=[ct.TensorType(name="x", shape=(1, 512, 1, 16), dtype=np.float16)],
        states=[ct.StateType(name="st", wrapped_type=ct.TensorType(shape=(6, 8, 2560, 64), dtype=np.float16))],
        outputs=[ct.TensorType(name="out", dtype=np.float16)],
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
        convert_to="mlprogram",
        skip_model_load=True,
    )
    # Test standard linear & palettizer configs
    test_cfg("FP16_base", ml_base, lambda m: m)
    test_cfg("W8_linear_per_channel", ml_base, lambda m: opt.linear_quantize_weights(
        m, opt.OptimizationConfig(global_config=opt.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=0))))
    test_cfg("W8_linear_per_block32", ml_base, lambda m: opt.linear_quantize_weights(
        m, opt.OptimizationConfig(global_config=opt.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_block", block_size=32, weight_threshold=0))))
    test_cfg("W4_linear_per_channel", ml_base, lambda m: opt.linear_quantize_weights(
        m, opt.OptimizationConfig(global_config=opt.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int4", granularity="per_channel", weight_threshold=0))))
    test_cfg("W4_linear_per_block32", ml_base, lambda m: opt.linear_quantize_weights(
        m, opt.OptimizationConfig(global_config=opt.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int4", granularity="per_block", block_size=32, weight_threshold=0))))
    for bits in (6, 4):
        for gs in (32, 16, 8, 1):
            test_cfg(f"W{bits}_LUT_group{gs}_axis0_noscale", ml_base, lambda m, b=bits, g=gs: opt.palettize_weights(
                m, opt.OptimizationConfig(global_config=opt.OpPalettizerConfig(mode="kmeans", nbits=b, granularity="per_grouped_channel", group_size=g, channel_axis=0, num_kmeans_workers=1, weight_threshold=0))))
        test_cfg(f"W{bits}_LUT_group32_axis0_channelscale", ml_base, lambda m, b=bits: opt.palettize_weights(
            m, opt.OptimizationConfig(global_config=opt.OpPalettizerConfig(mode="kmeans", nbits=b, granularity="per_grouped_channel", group_size=32, channel_axis=0, enable_per_channel_scale=True, num_kmeans_workers=1, weight_threshold=0))))
