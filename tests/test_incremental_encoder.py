"""Independent prefix replay checks for the incremental encoder."""
import numpy as np
import pytest
import torch

from test_causal_l0_v2 import cw, export, TINY_WIDTHS, TINY_IN_CHANNELS, _make_tiny_backbone


def fixture(mode, dtype, capacity=336):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    return cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=capacity, encoder_layers=6),
        widths=(32, 32, 32, 32), in_channels=TINY_IN_CHANNELS, max_source_positions=capacity,
        prefix_sink_bins=4 if mode == "block" else 0, unet_causal_mode=mode,
        ctc_tap="adapter" if mode == "block" else "encoder",
    ).to(dtype).eval()


@pytest.mark.parametrize("mode", ["frame", "block"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@torch.inference_mode()
def test_incremental_prefixes(mode, dtype):
    model = fixture(mode, dtype)
    raw = torch.randn(1, 320, model.in_channels, dtype=dtype)
    state = model.init_incremental_state(max_neural_bins=320)
    parts = [state.sink_hidden]
    peak = 0
    for end in range(16, 321, 16):
        h, logits, state = model.encode_chunk_incremental(raw[:, end-16:end], state)
        parts.append(h)
        full = model.encode([raw[0, :end]], apply_jitter=False, strict_quantum=True)
        peak = max(peak, (torch.cat(parts, 1) - full.last_hidden_state).abs().max().item())
        ref = model.ctc_log_probs(full)[0][:, -16:]
        torch.testing.assert_close(logits.float().log_softmax(-1), ref, atol=1e-3, rtol=0)
    print(mode, dtype, "maximum hidden error", peak)
    assert peak < (1e-12 if dtype == torch.float64 else 1e-5)
    with pytest.raises(ValueError, match="capacity"):
        model.encode_chunk_incremental(raw[:, :16], state)


@pytest.mark.parametrize("mode", ["frame", "block"])
@torch.inference_mode()
def test_fixed_coreml_steps(tmp_path, mode):
    ct = pytest.importorskip("coremltools")
    model = fixture(mode, torch.float32, capacity=400)
    export.export_incremental(model, tmp_path, 384)
    ml = ct.models.MLModel(str(tmp_path / "CausalEncoderStep.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY)
    state = model.init_incremental_state(max_neural_bins=384)
    inputs = {name: np.zeros(tuple(desc.type.multiArrayType.shape), np.float16)
              for desc in ml.get_spec().description.input for name in [desc.name]}
    peak = 0
    for i in range(24):
        x = torch.randn(1, 16, model.in_channels).half().float()
        inputs.update({k: v.numpy().astype(np.float16) for k, v in export.step_features(
            model, x, inputs["enc_k_cache"].shape[2], 16*i, 16).items()})
        result = ml.predict(inputs)
        if i == 0 and mode == "block":
            seeded = dict(inputs, enc_k_cache=state.enc_k_cache.numpy().astype(np.float16),
                          enc_v_cache=state.enc_v_cache.numpy().astype(np.float16))
            np.testing.assert_array_equal(result["chunk_hidden"], ml.predict(seeded)["chunk_hidden"])
        h, logits, state = model.encode_chunk_incremental(x, state)
        peak = max(peak, np.abs(result["chunk_hidden"] - h.numpy()).max().item())
        np.testing.assert_allclose(result["ctc_blank_prob"], logits.softmax(-1)[:, :, 0], atol=.02)
        start = i*16 + model.prefix_sink_bins
        for name in ("k", "v"):
            inputs[f"enc_{name}_cache"][:, :, start:start+16] = result["new_" + name]
        for name in list(inputs):
            if "next_" + name in result:
                inputs[name] = result["next_" + name]
    print(mode, "Core ML maximum hidden error", peak)
    assert peak < .15


@pytest.mark.parametrize("mode", ["frame", "block"])
@torch.inference_mode()
def test_fp64_exact_acceptance(mode):
    model = fixture(mode, torch.float64)
    raw = torch.randn(1, 320, model.in_channels, dtype=torch.float64)
    state = model.init_incremental_state(max_neural_bins=320)
    parts = [state.sink_hidden]
    peak = 0.0
    for end in range(16, 321, 16):
        h, _, state = model.encode_chunk_incremental(raw[:, end-16:end], state)
        parts.append(h)
        full = model.encode([raw[0, :end]], apply_jitter=False, strict_quantum=True)
        peak = max(peak, (torch.cat(parts, 1) - full.last_hidden_state).abs().max().item())
    assert peak < 1e-12
