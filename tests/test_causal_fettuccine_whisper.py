"""Comprehensive CPU unit tests for CausalFettuccineWhisper (Paper 1 Gate 1)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch
from torch import nn
from transformers import WhisperConfig, WhisperForConditionalGeneration
from transformers.models.whisper import modeling_whisper as mw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments.causal_fettuccine_whisper import (  # noqa: E402
    CTC_BLANK_ID,
    CTC_SPACE_ID,
    CTC_VOCAB_SIZE,
    QUANTUM_BINS,
    VALID_LOOKAHEAD_BINS,
    WHISPER_WAIT_ID,
    CausalConv1d,
    CausalDecode,
    CausalFettuccineWhisper,
    CausalNeuralAdapter,
    CausalTable11Augment,
    ChannelGroupNorm,
    StreamingDecodeBatch,
    encode_ctc_text,
    encode_ctc_words,
    learned_state,
    load_causal_model,
    restore,
    whisper_sinusoids,
)
from bit_experiments.fettuccine_data import learned_state as fett_learned_state  # noqa: E402
from bit_experiments.fettuccine_whisper import AdamWTwoStage, FettuccineWhisper  # noqa: E402
from bit_experiments.textmetrics import normalize  # noqa: E402

TINY_WIDTHS = (16, 8, 8, 8)
TINY_IN_CHANNELS = 16
TINY_VOCAB = 128
TINY_EOS = 100
TINY_WAIT = 105
TINY_PAD = 101
TINY_PROMPT = (102, 103, 104)


def _make_tiny_backbone(
    *,
    vocab_size: int = TINY_VOCAB,
    eos_token_id: int = TINY_EOS,
    pad_token_id: int = TINY_PAD,
    max_source_positions: int = 64,
    max_target_positions: int = 64,
    d_model: int = 16,
    encoder_layers: int = 2,
    decoder_layers: int = 2,
    heads: int = 4,
    attn_implementation: str = "sdpa",
) -> WhisperForConditionalGeneration:
    cfg = WhisperConfig(
        vocab_size=vocab_size,
        num_mel_bins=d_model,
        d_model=d_model,
        encoder_layers=encoder_layers,
        decoder_layers=decoder_layers,
        encoder_attention_heads=heads,
        decoder_attention_heads=heads,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        max_source_positions=max_source_positions,
        max_target_positions=max_target_positions,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        decoder_start_token_id=TINY_PROMPT[0],
        bos_token_id=TINY_PROMPT[0],
    )
    cfg._attn_implementation = attn_implementation
    torch.manual_seed(0)
    backbone = WhisperForConditionalGeneration(cfg)
    backbone.generation_config.suppress_tokens = []
    backbone.generation_config.begin_suppress_tokens = []
    backbone.generation_config.alignment_heads = None
    return backbone


def _make_tiny_model(
    *,
    lookahead_bins: int | None = 0,
    stop_mode: str = "eos",
    wait_token_id: int = TINY_WAIT,
    max_source_positions: int = 128,
    causal_unet: bool = True,
    attn_implementation: str = "sdpa",
    orig_max_source_positions: int = 64,
) -> CausalFettuccineWhisper:
    backbone = _make_tiny_backbone(
        max_source_positions=orig_max_source_positions,
        attn_implementation=attn_implementation,
    )
    torch.manual_seed(1)
    return CausalFettuccineWhisper(
        backbone,
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        chunk_bins=QUANTUM_BINS,
        lookahead_bins=lookahead_bins,
        stop_mode=stop_mode,
        wait_token_id=wait_token_id,
        max_source_positions=max_source_positions,
        causal_unet=causal_unet,
    )


def test_locked_constants_and_contraction_safe_ctc():
    assert QUANTUM_BINS == 16
    assert CTC_BLANK_ID == 0
    assert CTC_SPACE_ID == 1
    assert CTC_VOCAB_SIZE == 28
    assert WHISPER_WAIT_ID == 50361
    assert VALID_LOOKAHEAD_BINS == (0, 16, 32, 64, None)

    ids, owners = encode_ctc_words("don't stop")
    norm_words = normalize("don't stop").split()
    assert norm_words == ["don't", "stop"]
    # "dont" (4 letters, owner 0), " " (owner -1), "stop" (4 letters, owner 1)
    assert len(ids) == len(owners) == 9
    assert ids[4] == CTC_SPACE_ID
    assert owners == [0, 0, 0, 0, -1, 1, 1, 1, 1]
    assert len({o for o in owners if o >= 0}) == len(norm_words)
    assert encode_ctc_text("don't stop") == ids
    assert all(1 <= tok < CTC_VOCAB_SIZE for tok in ids)

    # Hyphenated word and punctuation preserve normalized word-count parity
    ids_h, owners_h = encode_ctc_words("Well-known, I'll go!")
    assert len({o for o in owners_h if o >= 0}) == len(normalize("Well-known, I'll go!").split()) == 3
    assert encode_ctc_words("") == ([], [])
    assert encode_ctc_words("   !!!  ") == ([], [])
    assert encode_ctc_text("") == []


def test_causal_table11_augment_causality_and_jitter_mask():
    aug = CausalTable11Augment(jitter_steps=10)
    assert torch.equal(aug.grid, torch.arange(-6, 1).float())

    # Eval mode: strict per-bin causality (zero future taps)
    aug.eval()
    torch.manual_seed(7)
    x = torch.randn(2, 48, TINY_IN_CHANNELS)
    x[0, 32:] = -100.0
    x_pert = x.clone()
    x_pert[0, 20:32] += 1000.0
    x_pert[1, 25:] += 1000.0
    y_ref = aug(x)
    y_pert = aug(x_pert)
    assert torch.equal(y_ref[0, :20], y_pert[0, :20])
    assert torch.equal(y_ref[1, :25], y_pert[1, :25])
    assert (y_ref[0, 32:] == -100.0).all()

    # Train mode: nonnegative shifts only, jitter_mask disables shift on False rows
    aug.train()
    x_batch = torch.randn(4, 48, TINY_IN_CHANNELS)
    x_batch[0, 32:] = -100.0
    x_batch[2, 40:] = -100.0
    jmask = torch.tensor([True, False, True, False])
    shifts_seen = []
    for s in range(10):
        torch.manual_seed(100 + s)
        _, shifts = aug(x_batch, apply_jitter=True, jitter_mask=jmask, return_shifts=True)
        assert (shifts >= 0).all()
        assert (shifts <= aug.jitter_steps).all()
        assert shifts[1].item() == 0
        assert shifts[3].item() == 0
        shifts_seen.extend([shifts[0].item(), shifts[2].item()])
    assert max(shifts_seen) > 0  # nonnegative shifts actually fire on True rows

    # apply_jitter=False forces all shifts to 0
    torch.manual_seed(42)
    _, zero_shifts = aug(x_batch, apply_jitter=False, return_shifts=True)
    assert (zero_shifts == 0).all()

    # Train mode seeded future-perturbation invariance (+1000.0)
    x_pert_tr = x_batch.clone()
    x_pert_tr[0, 16:32] += 1000.0
    x_pert_tr[1, 24:] += 1000.0
    x_pert_tr[2, 32:40] += 1000.0
    x_pert_tr[3, 16:] += 1000.0

    torch.manual_seed(999)
    y1 = aug(x_batch, apply_jitter=True, jitter_mask=jmask)
    torch.manual_seed(999)
    y2 = aug(x_pert_tr, apply_jitter=True, jitter_mask=jmask)
    assert torch.allclose(y1[0, :16], y2[0, :16], atol=1e-5)
    assert torch.allclose(y1[1, :24], y2[1, :24], atol=1e-5)
    assert torch.allclose(y1[2, :32], y2[2, :32], atol=1e-5)
    assert torch.allclose(y1[3, :16], y2[3, :16], atol=1e-5)


def test_channel_group_norm_and_adapter_key_parity():
    gn = ChannelGroupNorm(4, 16)
    ref_gn = nn.GroupNorm(4, 16)
    assert set(gn.state_dict().keys()) == set(ref_gn.state_dict().keys())

    x = torch.randn(2, 16, 32)
    x_pert = x.clone()
    x_pert[:, :, 12:] += 1000.0
    assert torch.equal(gn(x)[:, :, :12], gn(x_pert)[:, :, :12])

    # CausalConv1d strictly causal vs non-causal ablation
    c_causal = CausalConv1d(8, 8, 3, causal=True)
    c_sym = CausalConv1d(8, 8, 3, causal=False)
    inp = torch.randn(1, 8, 16)
    inp_p = inp.clone()
    inp_p[:, :, 8:] += 1000.0
    assert torch.equal(c_causal(inp)[:, :, :8], c_causal(inp_p)[:, :, :8])
    assert not torch.allclose(c_sym(inp)[:, :, :8], c_sym(inp_p)[:, :, :8], atol=1e-3)

    # State dict parity with FettuccineWhisper adapter + restore(allow_missing_ctc)
    fett = FettuccineWhisper(_make_tiny_backbone(), widths=TINY_WIDTHS, in_channels=TINY_IN_CHANNELS)
    causal = _make_tiny_model()
    assert set(causal.adapter.state_dict().keys()) == set(fett.adapter.state_dict().keys())
    for k in causal.adapter.state_dict():
        assert causal.adapter.state_dict()[k].shape == fett.adapter.state_dict()[k].shape

    f_state = fett_learned_state(fett)
    with pytest.raises(ValueError):
        restore(causal, f_state, allow_missing_ctc=False)
    restore(causal, f_state, allow_missing_ctc=True)
    for k, v in f_state.items():
        assert torch.equal(dict(causal.named_parameters())[k].detach().cpu(), v)


@pytest.mark.parametrize("attn_impl", ["sdpa", "eager"])
def test_future_perturbation_invariance_eval_and_seeded_train(attn_impl):
    model = _make_tiny_model(lookahead_bins=0, attn_implementation=attn_impl)

    torch.manual_seed(11)
    x0 = torch.randn(64, TINY_IN_CHANNELS)
    x1 = torch.randn(96, TINY_IN_CHANNELS)

    x0_pert = x0.clone()
    x0_pert[32:] += 1000.0
    x1_pert = x1.clone()
    x1_pert[48:] += 1000.0

    # 1. eval() mode: +1000.0 perturbation on variable-length padded batch (same-shape tight tolerance)
    model.eval()
    enc_ref = model.encode([x0, x1], apply_jitter=False)
    enc_pert = model.encode([x0_pert, x1_pert], apply_jitter=False)
    assert torch.allclose(enc_ref.last_hidden_state[0, :32], enc_pert.last_hidden_state[0, :32], atol=1e-6)
    assert torch.allclose(enc_ref.last_hidden_state[1, :48], enc_pert.last_hidden_state[1, :48], atol=1e-6)
    # Padded tail of shorter trial is strictly zeroed
    assert (enc_ref.last_hidden_state[0, 64:] == 0.0).all()

    # Exact prefix truncation equivalence on 16*m prefixes in eval() mode
    # (fp32 cross-batch im2col/GEMM tiling can drift ~2e-5 on Accelerate; verify exactness in fp64 too!)
    for m in (1, 2, 3):
        cut = 16 * m
        enc_prefix = model.encode([x1[:cut]], apply_jitter=False, strict_quantum=True)
        assert torch.allclose(enc_prefix.last_hidden_state[0], enc_ref.last_hidden_state[1, :cut], atol=5e-5)
        lp_pref, _ = model.ctc_log_probs(enc_prefix)
        lp_full, _ = model.ctc_log_probs(enc_ref)
        assert torch.allclose(lp_pref[0], lp_full[1, :cut], atol=5e-5)

    # 1b. float64 bit-exact prefix truncation check (rules out any real leak vs fp32 BLAS drift)
    model64 = _make_tiny_model(lookahead_bins=0, attn_implementation=attn_impl).double().eval()
    enc64_full = model64.encode([x0.double(), x1.double()], apply_jitter=False)
    enc64_pref = model64.encode([x1[:48].double()], apply_jitter=False, strict_quantum=True)
    assert torch.allclose(enc64_pref.last_hidden_state[0], enc64_full.last_hidden_state[1, :48], atol=1e-12)

    # 2. Seeded train() mode with padded variable-length batch & mixed jitter_mask
    model.train()
    jmask = torch.tensor([True, False])
    torch.manual_seed(2026)
    enc_tr_ref = model.encode([x0, x1], apply_jitter=True, jitter_mask=jmask)
    torch.manual_seed(2026)
    enc_tr_pert = model.encode([x0_pert, x1_pert], apply_jitter=True, jitter_mask=jmask)
    assert torch.allclose(enc_tr_ref.last_hidden_state[0, :32], enc_tr_pert.last_hidden_state[0, :32], atol=1e-6)
    assert torch.allclose(enc_tr_ref.last_hidden_state[1, :48], enc_tr_pert.last_hidden_state[1, :48], atol=1e-6)
    assert (enc_tr_ref.last_hidden_state[0, 64:] == 0.0).all()

    # 2b. Seeded train() cross-row batch isolation: perturbing row 1 by +1000 never affects row 0
    torch.manual_seed(3030)
    enc_iso_a = model.encode([x0, x1], apply_jitter=True, jitter_mask=jmask)
    torch.manual_seed(3030)
    enc_iso_b = model.encode([x0, x1 + 1000.0], apply_jitter=True, jitter_mask=jmask)
    assert torch.allclose(enc_iso_a.last_hidden_state[0, :64], enc_iso_b.last_hidden_state[0, :64], atol=1e-6)

    # Also test train() with jitter_mask=None (both rows may jitter causally)
    torch.manual_seed(777)
    enc_tr_ref2 = model.encode([x0, x1], apply_jitter=True)
    torch.manual_seed(777)
    enc_tr_pert2 = model.encode([x0_pert, x1_pert], apply_jitter=True)
    assert torch.allclose(enc_tr_ref2.last_hidden_state[0, :32], enc_tr_pert2.last_hidden_state[0, :32], atol=1e-5)
    assert torch.allclose(enc_tr_ref2.last_hidden_state[1, :48], enc_tr_pert2.last_hidden_state[1, :48], atol=1e-5)


def test_strict_quantum_enforcement():
    model = _make_tiny_model().eval()
    good = [torch.randn(16, TINY_IN_CHANNELS), torch.randn(48, TINY_IN_CHANNELS)]
    out = model.encode(good, strict_quantum=True)
    assert out.last_hidden_state.shape[:2] == (2, 48)

    with pytest.raises(ValueError, match="multiples? of 16"):
        model.encode([torch.randn(30, TINY_IN_CHANNELS)], strict_quantum=True)

    with pytest.raises(ValueError, match="multiples? of 16"):
        model.encode([torch.randn(32, TINY_IN_CHANNELS), torch.randn(33, TINY_IN_CHANNELS)], strict_quantum=True)

    # Non-multiple of 16 succeeds when strict_quantum=False (final/full-trial boundary)
    out_final = model.encode([torch.randn(37, TINY_IN_CHANNELS)], strict_quantum=False)
    assert out_final.last_hidden_state.shape[:2] == (1, 37)
    assert out_final.valid_lengths.tolist() == [37]


@pytest.mark.parametrize("attn_impl", ["sdpa", "eager"])
@pytest.mark.parametrize("len_a", [32, 37])
def test_batch_padding_invariance_encode_forward_greedy_streaming(attn_impl, len_a):
    model = _make_tiny_model(attn_implementation=attn_impl).eval()
    torch.manual_seed(23)
    trial_a = torch.randn(len_a, TINY_IN_CHANNELS)
    trial_b = torch.randn(len_a * 3, TINY_IN_CHANNELS)

    # 1. Encoder outputs
    enc_single = model.encode([trial_a], apply_jitter=False)
    enc_batch = model.encode([trial_a, trial_b], apply_jitter=False)
    assert torch.allclose(enc_single.last_hidden_state[0], enc_batch.last_hidden_state[0, :len_a], atol=1e-5)
    assert (enc_batch.last_hidden_state[0, len_a:] == 0.0).all()

    # 2. Teacher-forced decoder logits (verifies cross-attention mask hook)
    dec_in_1 = torch.tensor([list(TINY_PROMPT) + [5, 6]], dtype=torch.long)
    dec_in_2 = dec_in_1.repeat(2, 1)
    logits_1 = model([trial_a], dec_in_1, apply_jitter=False)
    logits_2 = model([trial_a, trial_b], dec_in_2, apply_jitter=False)
    assert torch.allclose(logits_1[0], logits_2[0], atol=1e-5)

    # 3. Greedy decoding
    g1 = model.greedy([trial_a], TINY_PROMPT, max_tokens=6)
    g2 = model.greedy([trial_a, trial_b], TINY_PROMPT, max_tokens=6)
    assert g1[0].tokens == g2[0].tokens
    assert g1[0].complete == g2[0].complete
    if math.isfinite(g1[0].mean_logprob):
        assert abs(g1[0].mean_logprob - g2[0].mean_logprob) < 1e-5

    # 4. streaming_greedy with AlignAtt peaks & valid_mass
    s1 = model.streaming_greedy(enc_single, TINY_PROMPT, [[]], max_tokens=5, return_attn_peaks=True)
    s2 = model.streaming_greedy(enc_batch, TINY_PROMPT, [[], []], max_tokens=5, return_attn_peaks=True)
    assert s1.tokens[0] == s2.tokens[0]
    assert s1.attn_peaks_bins[0] == s2.attn_peaks_bins[0]
    for m1, m2 in zip(s1.attn_valid_mass[0], s2.attn_valid_mass[0], strict=True):
        assert abs(m1 - m2) < 1e-5
        assert m2 == pytest.approx(1.0, abs=1e-5)


def test_extended_sinusoids_bit_exact_and_dynamic_extension():
    # Verify whisper_sinusoids matches HF sinusoids bit-for-bit
    assert torch.equal(whisper_sinusoids(128, 32), mw.sinusoids(128, 32))

    backbone = _make_tiny_backbone(max_source_positions=64, d_model=16)
    orig_weight = backbone.model.encoder.embed_positions.weight.detach().clone()
    model = CausalFettuccineWhisper(
        backbone,
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        max_source_positions=128,
        wait_token_id=TINY_WAIT,
    ).eval()

    ext_weight = model.whisper.model.encoder.embed_positions.weight
    assert ext_weight.shape == (128, 16)
    assert not ext_weight.requires_grad
    assert torch.equal(ext_weight[:64], orig_weight)
    assert torch.equal(ext_weight[64:], whisper_sinusoids(128, 16)[64:])

    # Trial > orig_len (96 > 64)
    out_96 = model.encode([torch.randn(96, TINY_IN_CHANNELS)], strict_quantum=True)
    assert out_96.last_hidden_state.shape == (1, 96, 16)
    assert out_96.window_offsets.tolist() == [0]
    assert list(out_96.keys()) == ["last_hidden_state"]

    # Trial > max_source_positions (160 > 128) triggers dynamic extension while preserving 0..63 bit-exact
    out_160 = model.encode([torch.randn(160, TINY_IN_CHANNELS)], strict_quantum=True)
    assert out_160.last_hidden_state.shape == (1, 160, 16)
    assert out_160.window_offsets.tolist() == [0]
    dyn_weight = model.whisper.model.encoder.embed_positions.weight
    assert dyn_weight.shape[0] >= 160
    assert not dyn_weight.requires_grad
    assert torch.equal(dyn_weight[:64], orig_weight)


def test_frozen_decoder_zero_nan_grads_and_mixed_silent_ctc():
    model = _make_tiny_model()
    for cond in ("fettuccine_finetune", "lora_only", "zero_shot", "shift_scale", "so512"):
        model.configure(cond)
        assert all(not p.requires_grad for p in model.whisper.model.decoder.parameters())
        assert all(not p.requires_grad for p in model.whisper.proj_out.parameters())

    model.configure("fettuccine_finetune")
    model.train()
    opt = AdamWTwoStage(model, epochs=10, lora_start_epoch=0)
    opt.zero_grad(set_to_none=True)

    # Variable-length batch with mixed active + silent CTC targets
    trials = [torch.randn(32, TINY_IN_CHANNELS), torch.randn(64, TINY_IN_CHANNELS)]
    targets = [[5, 6, TINY_EOS], [TINY_EOS]]
    ctc_targets = [encode_ctc_text("don't stop"), []]

    loss, parts = model.loss_with_parts(
        trials,
        targets,
        TINY_PROMPT,
        ctc_targets=ctc_targets,
        lambda_ctc=0.3,
        silence_ctc_weight=0.2,
        jitter_mask=[True, False],
    )
    assert torch.isfinite(loss)
    assert parts["ce"] > 0.0 and parts["ctc"] > 0.0
    loss.backward()

    # WhisperDecoder & proj_out must remain 100% frozen with no gradients
    assert all(not p.requires_grad and p.grad is None for p in model.whisper.model.decoder.parameters())
    assert all(not p.requires_grad and p.grad is None for p in model.whisper.proj_out.parameters())

    # Adapter, encoder LoRA, and ctc_head must receive finite non-zero gradients
    adapter_grads = [p.grad for p in model.adapter.parameters() if p.grad is not None]
    ctc_grads = [p.grad for p in model.ctc_head.parameters() if p.grad is not None]
    lora_grads = [
        p.grad
        for n, p in model.named_parameters()
        if n.endswith((".a.weight", ".b.weight")) and p.grad is not None
    ]
    assert adapter_grads and ctc_grads and lora_grads
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    assert any(g.abs().sum().item() > 0 for g in adapter_grads)
    assert any(g.abs().sum().item() > 0 for g in ctc_grads)
    assert any(g.abs().sum().item() > 0 for g in lora_grads)

    # All-silent batch must also work with zero NaN and respect silence_ctc_weight
    model.zero_grad(set_to_none=True)
    enc = model.encode(trials, apply_jitter=False)
    ctc_silent_w02 = model.ctc_loss_from_encoder(enc, [[], []], silence_ctc_weight=0.2)
    ctc_silent_w10 = model.ctc_loss_from_encoder(enc, [[], []], silence_ctc_weight=1.0)
    assert torch.isfinite(ctc_silent_w02)
    assert ctc_silent_w02.item() == pytest.approx(0.2 * ctc_silent_w10.item(), rel=1e-5)
    ctc_silent_w02.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_transformers_v5_style_encoder_layer_compatibility():
    model = _make_tiny_model()

    class _V5StyleLayer(nn.Module):
        def __init__(self, inner: nn.Module):
            super().__init__()
            self.inner = inner

        def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
            out = self.inner(hidden_states, attention_mask=attention_mask, layer_head_mask=None)
            return out[0] if isinstance(out, tuple) else out

    # Replace encoder layers with v5-style signature (no layer_head_mask, bare Tensor output)
    model.whisper.model.encoder.layers = nn.ModuleList(
        [_V5StyleLayer(layer) for layer in model.whisper.model.encoder.layers]
    )
    model._enc_layer_has_head_mask = False

    trials = [torch.randn(32, TINY_IN_CHANNELS), torch.randn(48, TINY_IN_CHANNELS)]
    loss = model.loss(trials, [[5, TINY_EOS], [6, 7, TINY_EOS]], TINY_PROMPT)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_stop_modes_eos_and_nocaptions_and_alignatt_fallback():
    # Helper: bias decoder lm_head (proj_out) to force exact argmax token logits
    model = _make_tiny_model(stop_mode="nocaptions", wait_token_id=TINY_WAIT).eval()
    # Add realistic Whisper-like suppression lists containing both eos and wait_id
    model.whisper.generation_config.suppress_tokens = [TINY_EOS, TINY_WAIT]
    model.whisper.generation_config.begin_suppress_tokens = [TINY_EOS, TINY_WAIT]

    # Attach bias via hook on proj_out to control logits cleanly without unfreezing decoder
    bias = torch.zeros(TINY_VOCAB)

    def _bias_hook(_mod, _args, output):
        return output + bias.to(device=output.device, dtype=output.dtype)

    handle = model.whisper.proj_out.register_forward_hook(_bias_hook)
    try:
        trials = [torch.randn(32, TINY_IN_CHANNELS), torch.randn(48, TINY_IN_CHANNELS)]
        enc = model.encode(trials, apply_jitter=False)

        # Case 1: Bias TINY_WAIT strongly (+50), TINY_EOS moderately (+20), lexical token 7 (+5)
        bias.zero_()
        bias[TINY_WAIT] = 50.0
        bias[TINY_EOS] = 20.0
        bias[7] = 5.0

        # 1a. allow_wait=False (stop_mode=eos or final=True flush) with allow_empty_start=False:
        #     TINY_WAIT is masked AND TINY_EOS is in begin_suppress -> emits lexical 7 at step 0,
        #     then TINY_EOS at step 1 (since TINY_EOS is NOT suppressed after step 0? Wait:
        #     suppress_tokens has TINY_EOS when allow_empty_start=False! Verify behavior when
        #     only begin_suppress has TINY_EOS like real Whisper.)
        model.whisper.generation_config.suppress_tokens = [TINY_WAIT]
        res_no_empty = model.greedy(trials, TINY_PROMPT, max_tokens=4, allow_empty_start=False, allow_wait=False)
        assert isinstance(res_no_empty[0], CausalDecode)
        assert res_no_empty[0].tokens == [7]
        assert res_no_empty[0].complete is True
        assert res_no_empty[0].waited is False

        # 1b. allow_wait=False, allow_empty_start=True (eos mode on silent crop):
        #     TINY_WAIT is masked, TINY_EOS is stripped from begin_suppress -> immediate empty EOS!
        res_empty = model.greedy(trials, TINY_PROMPT, max_tokens=4, allow_empty_start=True, allow_wait=False)
        assert res_empty[0].tokens == []
        assert res_empty[0].complete is True
        assert res_empty[0].waited is False
        assert res_empty[0].no_speech_prob > 0.99

        # 1c. allow_wait=True (nocaptions mode on non-final chunk):
        #     BOTH TINY_WAIT and TINY_EOS stripped from suppress_tokens & begin_suppress_tokens!
        model.whisper.generation_config.suppress_tokens = [TINY_EOS, TINY_WAIT]
        model.whisper.generation_config.begin_suppress_tokens = [TINY_EOS, TINY_WAIT]
        res_wait = model.streaming_greedy(
            enc,
            TINY_PROMPT,
            [[], [5, 6]],  # test both c_len==0 and c_len>0!
            max_tokens=6,
            allow_empty_start=True,
            allow_wait=True,
            return_attn_peaks=True,
        )
        assert isinstance(res_wait, StreamingDecodeBatch)
        assert res_wait.tokens == [[], [5, 6]]
        assert res_wait.waited == [True, True]
        assert res_wait.ended == [False, False]
        assert res_wait.stop_tokens == [TINY_WAIT, TINY_WAIT]
        assert all(lp <= 0.0 and math.isfinite(lp) for lp in res_wait.stop_logprobs)

        # 1d. Bias TINY_EOS > TINY_WAIT while allow_wait=True -> stops with ended=True, waited=False!
        bias[TINY_EOS] = 60.0
        res_eos = model.streaming_greedy(
            enc,
            TINY_PROMPT,
            [[], [5]],
            max_tokens=6,
            allow_empty_start=True,
            allow_wait=True,
        )
        assert res_eos.ended == [True, True]
        assert res_eos.waited == [False, False]
        assert res_eos.stop_tokens == [TINY_EOS, TINY_EOS]

        # 1e. Lexical token wins for 2 steps via AlignAtt check (verify fallback on tiny 2-layer model)
        bias.zero_()
        bias[9] = 40.0
        res_align = model.streaming_greedy(
            enc,
            TINY_PROMPT,
            [[], [4]],
            max_tokens=3,
            allow_empty_start=True,
            allow_wait=False,
            return_attn_peaks=True,
        )
        assert len(res_align.tokens[0]) == 3
        assert len(res_align.tokens[1]) == 3
        assert len(res_align.attn_peaks_bins[0]) == 3
        assert len(res_align.attn_valid_mass[0]) == 3
        assert all(0.0 <= p < 32.0 for p in res_align.attn_peaks_bins[0])
        assert all(0.0 <= p < 48.0 for p in res_align.attn_peaks_bins[1][1:])
        assert all(m == pytest.approx(1.0, abs=1e-5) for m in res_align.attn_valid_mass[0])
    finally:
        handle.remove()


def test_score_tails_from_encoder_exact_vs_unbatched():
    model = _make_tiny_model().eval()
    torch.manual_seed(31)
    trials = [torch.randn(32, TINY_IN_CHANNELS), torch.randn(64, TINY_IN_CHANNELS)]
    enc = model.encode(trials, apply_jitter=False)

    # Empty call returns []
    assert model.score_tails_from_encoder(enc, [], TINY_PROMPT, [], [], []) == []

    row_indices = [0, 0, 1, 1]
    committed_batch = [[], [5, 6], [7], [7, 8]]
    tail_batch = [[10, 11, 12], [], [13, 14], [15]]
    stop_tokens = [TINY_EOS, TINY_WAIT, TINY_EOS, TINY_WAIT]

    batched_scores = model.score_tails_from_encoder(
        enc,
        row_indices,
        TINY_PROMPT,
        committed_batch,
        tail_batch,
        stop_tokens,
    )
    assert len(batched_scores) == 4

    # Independently compute unbatched 1-by-1 teacher-forced mean log-prob for each candidate
    for idx, (row_i, comm, tail, stop_tok) in enumerate(
        zip(row_indices, committed_batch, tail_batch, stop_tokens, strict=True)
    ):
        prefix = list(TINY_PROMPT) + list(comm)
        target = list(tail) + [stop_tok]
        dec_in = torch.tensor([prefix + target[:-1]], dtype=torch.long)
        with torch.no_grad():
            logits = model([trials[row_i]], dec_in, apply_jitter=False).float()
        lp = logits.log_softmax(dim=-1)[0]
        start = len(prefix) - 1
        expected = sum(lp[start + j, tok].item() for j, tok in enumerate(target)) / len(target)
        assert batched_scores[idx] == pytest.approx(expected, abs=1e-5)


def test_learned_state_restore_and_load_causal_model_roundtrip(tmp_path: Path):
    model = _make_tiny_model(lookahead_bins=16, stop_mode="nocaptions", max_source_positions=128)
    state = learned_state(model)
    assert any(k.startswith("adapter.") for k in state)
    assert any(k.startswith("ctc_head.") for k in state)
    assert any(k.endswith(".a.weight") for k in state)
    assert any(k.endswith(".b.weight") for k in state)
    assert not any("decoder" in k for k in state)

    # Round-trip save & load via load_causal_model (patching tokenizer load to avoid network)
    bb_dir = tmp_path / "backbone"
    bb_dir.mkdir(parents=True)
    raw_backbone = _make_tiny_backbone(max_source_positions=64)
    raw_backbone.save_pretrained(bb_dir)
    (tmp_path / "run.json").write_text(
        json.dumps(
            {
                "dataset": "brandman_2024_text",
                "in_channels": TINY_IN_CHANNELS,
                "widths": list(TINY_WIDTHS),
                "chunk_bins": QUANTUM_BINS,
                "lookahead_bins": 16,
                "stop_mode": "nocaptions",
                "wait_token_id": TINY_WAIT,
                "max_source_positions": 128,
                "causal_unet": True,
            }
        )
    )

    from unittest.mock import patch

    dummy_tok = object()
    with patch(
        "bit_experiments.causal_fettuccine_whisper.WhisperTokenizerFast.from_pretrained",
        return_value=dummy_tok,
    ):
        reloaded, tok = load_causal_model(tmp_path)

    assert tok is dummy_tok
    assert reloaded.dataset == "brandman_2024_text"
    assert reloaded.lookahead_bins == 16
    assert reloaded.stop_mode == "nocaptions"
    assert reloaded.wait_token_id == TINY_WAIT
    assert reloaded.max_source_positions == 128

    restore(reloaded, state)
    model.eval()
    reloaded.eval()
    x = [torch.randn(32, TINY_IN_CHANNELS)]
    assert torch.allclose(model.encode(x).last_hidden_state, reloaded.encode(x).last_hidden_state, atol=1e-6)


def test_bfloat16_autocast_forward_backward_streaming_and_tail_scoring():
    model = _make_tiny_model(lookahead_bins=0, stop_mode="nocaptions", wait_token_id=TINY_WAIT)
    model.train()
    trials = [torch.randn(32, TINY_IN_CHANNELS), torch.randn(48, TINY_IN_CHANNELS)]
    targets = [[5, 6, TINY_WAIT], [7, TINY_EOS]]
    ctc_targets = [encode_ctc_text("don't stop"), []]

    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, parts = model.loss_with_parts(
            trials,
            targets,
            TINY_PROMPT,
            ctc_targets=ctc_targets,
            lambda_ctc=0.3,
            silence_ctc_weight=0.2,
            jitter_mask=[False, True],
        )
    assert torch.isfinite(loss)
    assert math.isfinite(parts["ce"]) and math.isfinite(parts["ctc"])
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert all(p.grad is None for p in model.whisper.model.decoder.parameters())

    model.eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        enc = model.encode(trials, apply_jitter=False, strict_quantum=True)
        stream = model.streaming_greedy(
            enc,
            TINY_PROMPT,
            [[], [5]],
            max_tokens=4,
            allow_empty_start=True,
            allow_wait=True,
            return_attn_peaks=True,
        )
        scores = model.score_tails_from_encoder(
            enc,
            [0, 1],
            TINY_PROMPT,
            [[], [5]],
            [[6, 7], []],
            [TINY_WAIT, TINY_EOS],
        )
    assert all(math.isfinite(s) for s in scores)
    assert stream.attn_peaks_bins is not None and stream.attn_valid_mass is not None


def test_mid_sequence_wait_mixed_batch_and_max_tokens_reached():
    model = _make_tiny_model(stop_mode="nocaptions", wait_token_id=TINY_WAIT).eval()
    model.whisper.generation_config.suppress_tokens = [TINY_EOS, TINY_WAIT]
    model.whisper.generation_config.begin_suppress_tokens = [TINY_EOS, TINY_WAIT]

    step_counter = {"n": 0}

    def _step_hook(_mod, _args, output):
        # Row 0: step 0 -> token 7, step 1 -> TINY_WAIT (waits mid-sequence!)
        # Row 1: step 0 -> token 8, step 1 -> token 9, step 2 -> TINY_EOS
        out = output.clone()
        s = step_counter["n"]
        step_counter["n"] += 1
        out[:] = -10.0
        if s == 0:
            out[0, -1, 7] = 10.0
            out[1, -1, 8] = 10.0
        elif s == 1:
            out[0, -1, TINY_WAIT] = 10.0
            out[1, -1, 9] = 10.0
        else:
            out[0, -1, 11] = 10.0
            out[1, -1, TINY_EOS] = 10.0
        return out

    handle = model.whisper.proj_out.register_forward_hook(_step_hook)
    try:
        trials = [torch.randn(32, TINY_IN_CHANNELS), torch.randn(48, TINY_IN_CHANNELS)]
        enc = model.encode(trials, apply_jitter=False)
        res = model.streaming_greedy(
            enc,
            TINY_PROMPT,
            [[], []],
            max_tokens=6,
            allow_empty_start=True,
            allow_wait=True,
            return_attn_peaks=True,
        )
        assert res.tokens == [[7], [8, 9]]
        assert res.waited == [True, False]
        assert res.ended == [False, True]
        assert res.stop_tokens == [TINY_WAIT, TINY_EOS]
        assert all(lp < 0.0 and math.isfinite(lp) for lp in res.stop_logprobs)
        assert len(res.attn_peaks_bins[0]) == 1
        assert len(res.attn_peaks_bins[1]) == 2

        # Edge case: committed already at max_tokens (max_new == 0)
        res_full = model.streaming_greedy(
            enc,
            TINY_PROMPT,
            [[1, 2, 3], [4, 5, 6]],
            max_tokens=3,
            allow_wait=True,
            return_attn_peaks=True,
        )
        assert res_full.tokens == [[1, 2, 3], [4, 5, 6]]
        assert res_full.ended == [False, False]
        assert res_full.waited == [False, False]
        assert res_full.attn_peaks_bins == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    finally:
        handle.remove()


def test_lookahead_validation_and_recal_ortho_causality():
    backbone = _make_tiny_backbone()
    with pytest.raises(ValueError, match="lookahead_bins"):
        CausalFettuccineWhisper(backbone, widths=TINY_WIDTHS, in_channels=TINY_IN_CHANNELS, lookahead_bins=8)
    with pytest.raises(ValueError, match="stop_mode"):
        CausalFettuccineWhisper(backbone, widths=TINY_WIDTHS, in_channels=TINY_IN_CHANNELS, stop_mode="bad")

    # Lookahead=None preserves batch-padding invariance while using full-trial bidirectional encoder
    m_bidir = _make_tiny_model(lookahead_bins=None).eval()
    a = torch.randn(32, TINY_IN_CHANNELS)
    b = torch.randn(96, TINY_IN_CHANNELS)
    e1 = m_bidir.encode([a], apply_jitter=False)
    e2 = m_bidir.encode([a, b], apply_jitter=False)
    assert torch.allclose(e1.last_hidden_state[0], e2.last_hidden_state[0, :32], atol=1e-5)

    # 128-channel ortho4x128 recalibration stays 100% causal and keeps WhisperDecoder frozen
    bb128 = _make_tiny_backbone()
    m128 = CausalFettuccineWhisper(bb128, widths=TINY_WIDTHS, in_channels=128, lookahead_bins=0)
    m128.configure("ortho4x128", adapt_augment="off")
    assert all(not p.requires_grad for p in m128.whisper.model.decoder.parameters())
    m128.eval()
    x = torch.randn(64, 128)
    x_p = x.clone()
    x_p[32:] += 1000.0
    assert torch.allclose(
        m128.encode([x]).last_hidden_state[0, :32],
        m128.encode([x_p]).last_hidden_state[0, :32],
        atol=1e-5,
    )

