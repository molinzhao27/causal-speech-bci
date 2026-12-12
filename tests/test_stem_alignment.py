"""Tests for single-GELU neural entry, Layer-0 StemAligner CORAL loss, and freeze_lora_ffn."""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import coreml_ane_v2d as v2d
import train_causal_fettuccine as tcf


def _tiny_whisper(d_model: int = 32, n_layers: int = 2, n_heads: int = 4) -> WhisperForConditionalGeneration:
    cfg = WhisperConfig(
        vocab_size=256,
        num_mel_bins=80,
        encoder_layers=n_layers,
        decoder_layers=n_layers,
        encoder_attention_heads=n_heads,
        decoder_attention_heads=n_heads,
        encoder_ffn_dim=d_model * 2,
        decoder_ffn_dim=d_model * 2,
        d_model=d_model,
        max_source_positions=128,
        max_target_positions=64,
        eos_token_id=2,
        bos_token_id=1,
        pad_token_id=0,
        decoder_start_token_id=1,
    )
    torch.manual_seed(17)
    return WhisperForConditionalGeneration(cfg)


def _tiny_causal(neural_entry_mode: str = "single_gelu", audio_rehearsal: bool = False, in_channels: int = 16):
    backbone = _tiny_whisper()
    return cw.CausalFettuccineWhisper(
        backbone,
        in_channels=in_channels,
        widths=(32, 16),
        chunk_bins=16,
        lookahead_bins=0,
        stop_mode="nocaptions",
        wait_token_id=3,
        max_source_positions=128,
        causal_unet=True,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln_stationary",
        lora_rank=4,
        lora_ffn_rank=4,
        lora_targets="attn_ffn_cross_all",
        lora_dropout=0.0,
        unfreeze_encoder_ln=True,
        dual_mask_bidir_prob=0.1,
        neural_entry_mode=neural_entry_mode,
        audio_rehearsal=audio_rehearsal,
    )


def test_single_gelu_removes_double_gelu_floor_and_matches_incremental():
    model = _tiny_causal(neural_entry_mode="single_gelu").eval()
    # Drive adapter output strongly negative so GELU(x) hits [-0.170, -0.08),
    # which is mathematically unreachable under double_gelu (floor -0.073515).
    with torch.no_grad():
        model.adapter.project.weight.zero_()
        model.adapter.project.bias.fill_(-0.75)
    x = torch.randn(1, 32, 16)
    model.train()
    enc = model.encode([x[0]], apply_jitter=False)
    stem_min = float(enc.stem_embeds.min().item())
    assert stem_min < -0.10, f"Expected single_gelu stem_embeds < -0.10, got {stem_min}"

    # Verify exact batch vs incremental parity under single_gelu
    model.eval()
    with torch.no_grad():
        batch_out = model.encode([x[0]], apply_jitter=False).last_hidden_state
        state = model.init_incremental_state(max_neural_bins=64, device=x.device, dtype=x.dtype)
        chunks = []
        for lo in (0, 16):
            h, _, state = model.encode_chunk_incremental(x[:, lo:lo + 16], state)
            chunks.append(h)
        inc_out = torch.cat(chunks, dim=1)
    assert float((batch_out[:, 4:] - inc_out).abs().max()) < 1e-5


def test_single_gelu_zero_future_jacobian_fp64():
    model = _tiny_causal(neural_entry_mode="single_gelu").double().eval()
    x = torch.randn(32, 16, dtype=torch.float64, requires_grad=True)
    enc = model.encode([x], apply_jitter=False)
    # Differentiate prefix frames [0..16) (after 4 prefix sinks) w.r.t. future frames [16..32)
    target = enc.last_hidden_state[0, 4:20].sum()
    grad = torch.autograd.grad(target, x)[0]
    future_max = float(grad[16:].abs().max().item())
    assert future_max == 0.0, f"Future Jacobian leak detected: {future_max}"


def test_single_gelu_coreml_encoder_parity():
    model = _tiny_causal(neural_entry_mode="single_gelu", in_channels=128).eval()
    with torch.no_grad():
        model.adapter.project.bias.fill_(-0.75)
    enc_wrapper = v2d.Encoder(model, bc=False, impl="sdpa").eval()
    assert enc_wrapper.single_gelu is True
    x = torch.randn(1, 32, 128)
    with torch.no_grad():
        ref = model.encode([x[0]], apply_jitter=False, bidirectional=True).last_hidden_state
        valid = torch.ones(1, 1, 1, 32)
        blocks = torch.eye(128).unsqueeze(0)
        bias = torch.zeros(1, 128, 1, 1)
        attn_mask = torch.zeros(1, 1, 1, 36)
        _, _, h = enc_wrapper(x, valid, blocks, bias, attn_mask)
    assert float((ref - h).abs().max()) < 1e-4


def test_freeze_lora_ffn_preserves_learned_parameters():
    model = _tiny_causal(neural_entry_mode="single_gelu")
    model.freeze_lora_ffn = True
    model.set_lora(True)
    ffn_grads, attn_grads = [], []
    for name, mod in model.whisper.model.named_modules():
        if isinstance(mod, cw.LoRAProjection):
            if name.endswith((".fc1", ".fc2")):
                ffn_grads.extend([mod.a.weight.requires_grad, mod.b.weight.requires_grad])
            else:
                attn_grads.extend([mod.a.weight.requires_grad, mod.b.weight.requires_grad])
    assert ffn_grads and not any(ffn_grads), "Expected all fc1/fc2 LoRA weights frozen"
    assert attn_grads and all(attn_grads), "Expected all attn/cross LoRA weights trainable"
    learned_names = {n for n, _ in cw.learned_parameters(model)}
    assert any(".fc1.a.weight" in n for n in learned_names), "Frozen FFN LoRA must remain in checkpoint state"


def test_stem_aligner_prewarm_and_gradient(tmp_path: Path):
    model = _tiny_causal(neural_entry_mode="single_gelu", audio_rehearsal=True)
    model.train()
    # Build tiny synthetic mel cache
    cache_path = tmp_path / "mels.h5"
    with h5py.File(cache_path, "w") as f:
        rng = np.random.default_rng(7)
        frames = rng.standard_normal((120, 80)).astype(np.float16)
        f.create_dataset("log_mel", data=frames)
        f.create_dataset("offsets", data=np.array([0, 40, 80, 120], dtype=np.int64))
        dt = h5py.string_dtype(encoding="utf-8")
        f.create_dataset("sentence", data=np.array(["hello world", "test speech", "neural voice"], dtype=dt))
        f.attrs["sample_rate"] = 16000
        f.attrs["n_mels"] = 80
    class _DummyTok:
        def __call__(self, texts, add_special_tokens=False):
            return type("Tok", (), {"input_ids": [[4, 5, 6] for _ in texts]})()
    class _Args:
        audio_rehearsal_ctc_weight = 0.0
        audio_rehearsal_stretch_range = "1.0,1.0"
        audio_rehearsal_noise_sd = 0.0
        audio_rehearsal_pre_pad_max = 0
        audio_rehearsal_post_pad_max = 0
        audio_rehearsal_specaug_freq = 0
        audio_rehearsal_specaug_time = 0
        audio_rehearsal_causal_stem = True
        micro_batch_size = 2

    with h5py.File(cache_path, "r") as f:
        audio = tcf.AudioRehearsal(f, _DummyTok(), eos_id=2, args=_Args())
        aligner = tcf.StemAligner(torch.device("cpu"))
        aligner.prewarm(audio, model, seed=42, max_utts=3)
        assert aligner.mean is not None and aligner.mean.shape == (32,)
        assert aligner.cov is not None and aligner.cov.shape == (32, 32)
        assert torch.isfinite(aligner.mean).all() and torch.isfinite(aligner.cov).all()

        x = torch.randn(32, 16)
        enc = model.encode([x], apply_jitter=False)
        loss = aligner.loss(enc.stem_embeds, [{"spikes": x, "active_bins": (4, 28), "is_silent": False}])
        assert float(loss.item()) > 0.0 and torch.isfinite(loss)
        loss.backward()
        assert model.adapter.project.weight.grad is not None
        assert float(model.adapter.project.weight.grad.abs().sum()) > 0.0
        assert all(p.grad is None for p in model.audio_stem.parameters())


def test_architecture_options_omits_default_double_gelu():
    assert "neural_entry_mode" not in cw.architecture_options({})
    assert "neural_entry_mode" not in cw.architecture_options({"neural_entry_mode": "double_gelu"})
    assert cw.architecture_options({"neural_entry_mode": "single_gelu"})["neural_entry_mode"] == "single_gelu"


def test_stem_aligner_bf16_autocast_update_and_loss():
    aligner = tcf.StemAligner(torch.device("cpu"))
    init = torch.randn(2, 16, 32, dtype=torch.float32)
    aligner.update(init, [16, 12])
    assert aligner.mean.dtype == torch.float32
    assert aligner.std.dtype == torch.float32
    assert aligner.cov.dtype == torch.float32
    # Simulate CUDA/CPU bf16 autocast during training update() and loss()
    bf16_embeds = torch.randn(2, 16, 32, dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        aligner.update(bf16_embeds.detach(), [14, 10])
        assert aligner.mean.dtype == torch.float32
        assert aligner.std.dtype == torch.float32
        assert aligner.cov.dtype == torch.float32
        loss = aligner.loss(bf16_embeds, [
            {"spikes": torch.zeros(16, 4), "active_bins": (0, 14), "is_silent": False},
            {"spikes": torch.zeros(16, 4), "active_bins": (0, 10), "is_silent": False},
        ])
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert bf16_embeds.grad is not None and torch.isfinite(bf16_embeds.grad).all()
