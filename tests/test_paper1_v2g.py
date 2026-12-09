"""Focused CPU regression suite for Paper 1 SIRLOIN v2g and causal speedup_rc5."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from transformers import WhisperConfig, WhisperForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

import train_causal_fettuccine as causal_cli  # noqa: E402
from bit_experiments import causal_fettuccine_whisper as cw  # noqa: E402
from bit_experiments import coreml_ane_v2d as ane  # noqa: E402
from bit_experiments import fettuccine_data as fd  # noqa: E402
from bit_experiments import fettuccine_whisper as fw  # noqa: E402
from bit_experiments import word_augmentations as wa  # noqa: E402
from test_causal_fettuccine_train import make_tiny_whisper  # noqa: E402
from test_causal_fettuccine_whisper import (  # noqa: E402
    TINY_EOS,
    TINY_IN_CHANNELS,
    TINY_PAD,
    TINY_PROMPT,
    TINY_WAIT,
    TINY_WIDTHS,
    _make_tiny_backbone,
)
from test_paper1_training_speedups import _make_variable_length_cache_and_alignments  # noqa: E402


@pytest.fixture(autouse=True)
def single_cpu_thread():
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


class _DummyCharTokenizer:
    def __init__(self, mapping: dict[int, str]):
        self.mapping = mapping

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return "".join(self.mapping.get(int(t), "") for t in token_ids)


# ------------------------------------------------------------------ 1. Exact fp64 L=0 Causality


def test_v2g_exact_fp64_causality_and_zero_future_jacobian():
    torch.manual_seed(17)
    ch = 128
    backbone = _make_tiny_backbone(max_source_positions=128, encoder_layers=3, decoder_layers=2)
    model = cw.CausalFettuccineWhisper(
        backbone,
        widths=TINY_WIDTHS,
        in_channels=ch,
        chunk_bins=16,
        lookahead_bins=0,
        stop_mode="nocaptions",
        wait_token_id=TINY_WAIT,
        max_source_positions=128,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln",
        lora_rank=4,
        lora_targets="attn_cross_kv",
        aux_phoneme_ctc_weight=0.15,
        inter_ctc_layer=2,
        inter_ctc_weight=0.15,
        day_input_mode="shift_scale_ortho",
        day_ids=(0, 1),
        rezero_masks_after_day_input=True,
        encoder_dropout=0.2,
        encoder_layerdrop=0.4,
    ).double()

    # Populate non-zero LoRAs on BOTH encoder self-attn and decoder cross-attn K/V, plus day_input.
    with torch.no_grad():
        for mod in model.whisper.model.modules():
            if isinstance(mod, fw.LoRAProjection):
                mod.a.weight.normal_(std=0.08)
                mod.b.weight.normal_(std=0.08)
        for day_map in model.day_input.maps.values():
            day_map.bias.normal_(std=0.2)
            day_map.delta_gain.normal_(std=0.1)

    model.eval()
    sink = model.prefix_sink_bins
    n_bins = 48
    x0 = torch.randn(n_bins, ch, dtype=torch.float64)
    x_alt = torch.randn(n_bins, ch, dtype=torch.float64)

    # Batch>=2 vectorized path AND batch=1 _encode_chunks incremental path must agree and have 0.0 future leak.
    for t_cut in (8, 16, 23, 32, 39):
        x_pert = x0.clone()
        x_pert[t_cut:] = x_alt[t_cut:] * 50.0 + 25.0

        enc_vec_a = model.encode([x0, x_alt], apply_jitter=False, day_ids=[0, 1])
        enc_vec_b = model.encode([x_pert, x_alt], apply_jitter=False, day_ids=[0, 1])
        assert (
            enc_vec_a.last_hidden_state[0, : sink + t_cut] - enc_vec_b.last_hidden_state[0, : sink + t_cut]
        ).abs().max().item() == 0.0
        assert (enc_vec_a.inter_hidden[0, :t_cut] - enc_vec_b.inter_hidden[0, :t_cut]).abs().max().item() == 0.0

        enc_inc_a = model.encode([x0], apply_jitter=False, day_ids=[0])
        enc_inc_b = model.encode([x_pert], apply_jitter=False, day_ids=[0])
        assert (
            enc_inc_a.last_hidden_state[0, : sink + t_cut] - enc_inc_b.last_hidden_state[0, : sink + t_cut]
        ).abs().max().item() == 0.0
        assert (enc_inc_a.inter_hidden[0, :t_cut] - enc_inc_b.inter_hidden[0, :t_cut]).abs().max().item() == 0.0
        torch.testing.assert_close(
            enc_inc_a.inter_hidden[0], enc_vec_a.inter_hidden[0], rtol=1e-12, atol=1e-12
        )

    # Exact fp64 future Jacobian == 0.00000000 for last_hidden_state, inter_hidden, and cross-KV LoRA decoder prefix.
    dec_ids = torch.tensor([[TINY_PROMPT[0], TINY_PROMPT[1], 5, 6], [TINY_PROMPT[0], TINY_PROMPT[1], 7, 8]])
    for probe_t in (0, 7, 15, 24, 31):
        xg = x0.clone().requires_grad_(True)
        enc_g = model.encode([xg, x_alt], apply_jitter=False, day_ids=[0, 1])
        (enc_g.last_hidden_state[0, sink + probe_t].sum() + enc_g.inter_hidden[0, probe_t].sum()).backward()
        assert xg.grad is not None
        assert xg.grad[probe_t + 1 :].abs().max().item() == 0.0

    crop_bins = 24
    xg_dec = x0.clone().requires_grad_(True)
    enc_full = model.encode([xg_dec, x_alt], apply_jitter=False, day_ids=[0, 1])
    cropped = causal_cli.slice_encoder_prefixes(model, enc_full, [0, 1], [crop_bins, 32])
    dec_h = cw.forward_whisper_decoder_hidden(model, cropped, dec_ids, allow_fast=True)
    model.whisper.proj_out(dec_h[0]).sum().backward()
    assert xg_dec.grad is not None
    assert xg_dec.grad[crop_bins:].abs().max().item() == 0.0

    # Training-mode causality check with active encoder_dropout + encoder_layerdrop across stochastic-depth draws.
    model.configure("fettuccine_finetune", "off")
    model.train()
    for seed in range(6):
        torch.manual_seed(100 + seed)
        xg_tr = x0.clone().requires_grad_(True)
        enc_tr = model.encode([xg_tr, x_alt], apply_jitter=False, day_ids=[0, 1])
        (enc_tr.last_hidden_state[0, sink + 19].sum() + enc_tr.inter_hidden[0, 19].sum()).backward()
        assert xg_tr.grad is not None
        assert xg_tr.grad[20:].abs().max().item() == 0.0


# ------------------------------------------------------------------ 2. Cross-Attn K/V LoRA & Core ML W8


def test_attn_cross_kv_lora_freeze_state_and_optimizer(tmp_path):
    backbone = _make_tiny_backbone(max_source_positions=128, encoder_layers=2, decoder_layers=2)
    model = cw.CausalFettuccineWhisper(
        backbone,
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        lora_rank=4,
        lora_targets="attn_cross_kv",
        unet_causal_mode="frame_ln",
        prefix_sink_bins=4,
    )

    for layer in model.whisper.model.encoder.layers:
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            assert isinstance(getattr(layer.self_attn, name), cw.CausalLoRAProjection)
        for name in ("fc1", "fc2"):
            assert isinstance(getattr(layer, name), nn.Linear)

    for layer in model.whisper.model.decoder.layers:
        for name in ("k_proj", "v_proj"):
            proj = getattr(layer.encoder_attn, name)
            assert isinstance(proj, cw.CausalLoRAProjection)
            assert not proj.base.weight.requires_grad
        for name in ("q_proj", "out_proj"):
            proj = getattr(layer.encoder_attn, name)
            assert isinstance(proj, nn.Linear)
            assert not any(p.requires_grad for p in proj.parameters())
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            proj = getattr(layer.self_attn, name)
            assert isinstance(proj, nn.Linear)
            assert not any(p.requires_grad for p in proj.parameters())
        for name in ("fc1", "fc2"):
            proj = getattr(layer, name)
            assert isinstance(proj, nn.Linear)
            assert not any(p.requires_grad for p in proj.parameters())

    # Every trainable parameter in WhisperDecoder MUST be an encoder_attn.{k,v}_proj.{a,b}.weight LoRA tensor.
    dec_trainable = [n for n, p in model.whisper.model.decoder.named_parameters() if p.requires_grad]
    assert len(dec_trainable) == 2 * 2 * 2  # 2 layers * {k_proj, v_proj} * {a, b}
    assert all(
        (".encoder_attn.k_proj." in n or ".encoder_attn.v_proj." in n) and n.endswith((".a.weight", ".b.weight"))
        for n in dec_trainable
    )

    opt = causal_cli.CausalGroupAdamW(
        model,
        epochs=6,
        lora_start_epoch=2,
        lr_adapter=1e-3,
        lr_lora=5e-4,
        lr_min=1e-6,
        warmup_epochs=1,
        weight_decay=0.05,
        fused=False,
    )
    trials = [torch.randn(32, TINY_IN_CHANNELS), torch.randn(32, TINY_IN_CHANNELS)]
    targets = [[5, 6, TINY_EOS], [7, TINY_EOS]]

    # Stage 1 (epoch 0): cross-KV LoRAs are frozen.
    opt.set_epoch(0)
    assert not any(p.requires_grad for _, p in model.whisper.model.decoder.named_parameters())
    kv_before = {
        k: v.clone() for k, v in cw.learned_state(model).items() if "decoder.layers." in k
    }
    assert len(kv_before) == 8
    opt.zero_grad(set_to_none=True)
    model.loss(trials, targets, TINY_PROMPT, ctc_targets=[[2, 3], [4]]).backward()
    assert all(p.grad is None for _, p in model.whisper.model.decoder.named_parameters())
    opt.step()
    for k, before in kv_before.items():
        torch.testing.assert_close(cw.learned_state(model)[k], before, rtol=0.0, atol=0.0)

    # Stage 2 (epoch 2): cross-KV LoRAs unfreeze and update while non-LoRA decoder stays frozen.
    opt.set_epoch(2)
    model.train()
    assert not model.whisper.model.decoder.training
    for layer in model.whisper.model.decoder.layers:
        assert layer.encoder_attn.k_proj.training
        assert layer.encoder_attn.v_proj.training
    # Seed non-zero .b so both .a and .b move on a single gradient step, then verify non-LoRA grads stay None.
    with torch.no_grad():
        for layer in model.whisper.model.decoder.layers:
            layer.encoder_attn.k_proj.b.weight.normal_(std=0.05)
            layer.encoder_attn.v_proj.b.weight.normal_(std=0.05)
    kv_stage2 = {k: v.clone() for k, v in cw.learned_state(model).items() if "decoder.layers." in k}
    opt.zero_grad(set_to_none=True)
    model.loss(trials, targets, TINY_PROMPT, ctc_targets=[[2, 3], [4]]).backward()
    for n, p in model.whisper.model.decoder.named_parameters():
        if n.endswith((".a.weight", ".b.weight")):
            assert p.grad is not None and p.grad.abs().max().item() > 0.0
        else:
            assert not p.requires_grad and p.grad is None
    opt.step()
    assert any(not torch.equal(cw.learned_state(model)[k], before) for k, before in kv_stage2.items())

    # Round-trip save and restore into fresh attn_cross_kv model.
    saved = cw.learned_state(model)
    fresh = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=128, encoder_layers=2, decoder_layers=2),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        lora_rank=4,
        lora_targets="attn_cross_kv",
        unet_causal_mode="frame_ln",
        prefix_sink_bins=4,
    )
    cw.restore(fresh, saved)
    for k, v in saved.items():
        torch.testing.assert_close(cw.learned_state(fresh)[k], v, rtol=0.0, atol=0.0)


def _make_ane_fixture(*, lora_targets: str = "attn", inter_ctc_layer: int = 0, inter_ctc_weight: float = 0.0):
    torch.manual_seed(41)
    cfg = WhisperConfig(
        d_model=32,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=128,
        decoder_ffn_dim=128,
        vocab_size=256,
        max_source_positions=68,
        max_target_positions=128,
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=2,
        bos_token_id=2,
    )
    model = cw.CausalFettuccineWhisper(
        WhisperForConditionalGeneration(cfg),
        widths=(16, 12, 8, 4),
        in_channels=128,
        prefix_sink_bins=4,
        dual_mask_bidir_prob=0.15,
        max_source_positions=68,
        unet_causal_mode="frame_ln",
        lora_rank=8,
        lora_targets=lora_targets,
        day_input_mode="shift_scale_ortho",
        day_ids=(2,),
        inter_ctc_layer=inter_ctc_layer,
        inter_ctc_weight=inter_ctc_weight,
    )
    model.configure("zero_shot", "off")
    with torch.no_grad():
        model.mode_embedding.weight.normal_(std=0.1)
        for layer in model.whisper.model.encoder.layers:
            for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.out_proj):
                proj.b.weight.normal_(std=0.02)
        adapter = model.day_input.maps["2"]
        adapter.bias.normal_(std=0.1)
        adapter.delta_gain.normal_(std=0.05)
    return model.eval()


def _mil_op_types(spec, fn_name: str) -> list[str]:
    block = next(iter(spec.mlProgram.functions[fn_name].block_specializations.values()))
    return [op.type for op in block.operations]


def _weight_bin_bytes(pkg_dir: Path) -> int:
    return sum(p.stat().st_size for p in pkg_dir.rglob("weight.bin"))


def test_attn_cross_kv_and_inter_ctc_coreml_folding_zero_extra_ops_and_bytes(tmp_path):
    ct = pytest.importorskip("coremltools")
    m_base = _make_ane_fixture(lora_targets="attn")
    m_v2g = _make_ane_fixture(lora_targets="attn_cross_kv", inter_ctc_layer=1, inter_ctc_weight=0.15)

    # Set substantial non-zero cross-KV LoRAs and InterCTC weights on m_v2g.
    with torch.no_grad():
        for layer in m_v2g.whisper.model.decoder.layers:
            for proj in (layer.encoder_attn.k_proj, layer.encoder_attn.v_proj):
                proj.a.weight.normal_(std=0.25)
                proj.b.weight.normal_(std=0.25)
        for p in m_v2g.inter_ctc_head.parameters():
            p.normal_(std=0.3)

    # 1. Exact folded weight equality in ane.Encoder & complete omission of inter_ctc_head.
    ane_enc = ane.Encoder(m_v2g, True, "matmul4d").eval()
    assert not any("inter_ctc" in name for name, _ in ane_enc.named_parameters())
    for l_idx, layer in enumerate(m_v2g.whisper.model.decoder.layers):
        for proj_attr, folded_list in (("k_proj", ane_enc.cross_k), ("v_proj", ane_enc.cross_v)):
            src = getattr(layer.encoder_attn, proj_attr)
            expected_w = (src.base.weight.detach().float() + src.b.weight.detach().float() @ src.a.weight.detach().float())[
                ..., None, None
            ]
            torch.testing.assert_close(folded_list[l_idx].weight.detach().float(), expected_w, rtol=1e-6, atol=1e-6)

    # 2. Export W8 Core ML bundles for base vs v2g: assert 0 new MIL ops and 0 extra weight bytes.
    out_base = tmp_path / "w8_base"
    out_v2g = tmp_path / "w8_v2g"
    ane.export_bundle(
        m_base, out_base, {}, {"is_architecture_stub": True}, quant="w8", pass2_bins=32, prefill_len=8, cache_size=32
    )
    ane.export_bundle(
        m_v2g, out_v2g, {}, {"is_architecture_stub": True}, quant="w8", pass2_bins=32, prefill_len=8, cache_size=32
    )

    for pkg in (ane.ENCODER, ane.DECODER):
        spec_base = ct.utils.load_spec(str(out_base / pkg))
        spec_v2g = ct.utils.load_spec(str(out_v2g / pkg))
        assert set(spec_base.mlProgram.functions) == set(spec_v2g.mlProgram.functions)
        for fn_name in spec_base.mlProgram.functions:
            assert _mil_op_types(spec_v2g, fn_name) == _mil_op_types(spec_base, fn_name)
        assert _weight_bin_bytes(out_v2g / pkg) == _weight_bin_bytes(out_base / pkg)

    # 3. Numerical parity between PyTorch m_v2g and CoreMLV2dRuntime (and proof cross-KV LoRA changes output).
    out_fp16 = tmp_path / "fp16_v2g"
    ane.export_bundle(
        m_v2g,
        out_fp16,
        {},
        {"is_architecture_stub": True},
        quant="fp16",
        pass2_bins=32,
        prefill_len=8,
        cache_size=32,
    )
    try:
        runtime = ane.CoreMLV2dRuntime(out_fp16, compute_units="CPU_ONLY", cpu_state_io=True)
    except Exception as exc:  # pragma: no cover - headless macOS fallback
        pytest.skip(f"Core ML CPU runtime unavailable: {exc}")

    torch.manual_seed(99)
    trial = torch.randn(32, m_v2g.in_channels)
    runtime.reset(2)
    for chunk in trial.split(16):
        runtime.causal_step(chunk.numpy())
    ane_logits = torch.from_numpy(runtime.prefill([2, 5, 6])).float()

    with torch.no_grad():
        pt_enc = m_v2g.encode([trial], apply_jitter=False, day_ids=[2])
        pt_h = cw.forward_whisper_decoder_hidden(m_v2g, pt_enc, torch.tensor([[2, 5, 6]]), allow_fast=True)
        pt_logits = m_v2g.whisper.proj_out(pt_h[:, -1, :]).squeeze(0).float()

        base_enc = m_base.encode([trial], apply_jitter=False, day_ids=[2])
        base_h = cw.forward_whisper_decoder_hidden(m_base, base_enc, torch.tensor([[2, 5, 6]]), allow_fast=True)
        base_logits = m_base.whisper.proj_out(base_h[:, -1, :]).squeeze(0).float()

    assert (ane_logits - pt_logits).abs().max().item() < 3e-3
    assert (pt_logits - base_logits).abs().max().item() > 0.05


# ------------------------------------------------------------------ 3. PrefixBeamScorer Partial vs Terminal


def test_prefix_beam_scorer_partial_vs_terminal_and_ctc_forward():
    def _one_hot_frame(cid: int, sharp: float = 9.0) -> torch.Tensor:
        logits = torch.zeros(cw.CTC_VOCAB_SIZE, dtype=torch.float32)
        logits[cid] = sharp
        return F.log_softmax(logits, dim=-1)

    h_id = cw.encode_ctc_text("h")[0]
    i_id = cw.encode_ctc_text("i")[0]
    t_id = cw.encode_ctc_text("t")[0]
    o_id = cw.encode_ctc_text("o")[0]

    # Prefix frames 0..4 emit "hi"; trailing frames 5..9 emit " to".
    prefix_frames = torch.stack([
        _one_hot_frame(h_id),
        _one_hot_frame(cw.CTC_BLANK_ID, 4.0),
        _one_hot_frame(i_id),
        _one_hot_frame(cw.CTC_BLANK_ID, 4.0),
    ])
    full_frames = torch.cat([
        prefix_frames,
        torch.stack([
            _one_hot_frame(cw.CTC_SPACE_ID),
            _one_hot_frame(t_id),
            _one_hot_frame(o_id),
        ]),
    ], dim=0)

    tok = _DummyCharTokenizer({1: " hi", 2: " to", 3: " wrld"})
    scorer_early = cw.PrefixBeamScorer(tok, prefix_frames, ctc_weight=1.0, lexicon=set(), lexicon_penalty=0.0)
    scorer_late = cw.PrefixBeamScorer(tok, full_frames, ctc_weight=1.0, lexicon=set(), lexicon_penalty=0.0)

    # 1. Partial prefix "hi" is NOT penalized when trailing frames emit " to"; terminal=True IS penalized.
    partial_early = scorer_early.score([(1,)], terminal=False)[0]
    partial_late = scorer_late.score([(1,)], terminal=False)[0]
    terminal_late = scorer_late.score([(1,)], terminal=True)[0]
    terminal_full_hyp = scorer_late.score([(1, 2)], terminal=True)[0]
    assert partial_late >= partial_early - 1e-6
    assert partial_late > -0.25
    assert terminal_late < partial_late - 3.0
    assert terminal_full_hyp > terminal_late + 3.0

    # 2. Exact match of full_lp against -F.ctc_loss AND monotonic non-decrease of prefix_lp over T.
    torch.manual_seed(23)
    rand_frames = F.log_softmax(torch.randn(14, cw.CTC_VOCAB_SIZE, dtype=torch.float32), dim=-1)
    targets = [
        cw.encode_ctc_text("a"),
        cw.encode_ctc_text("hi to"),
        cw.encode_ctc_text("all"),  # repeated 'l' requires blank transition!
    ]
    prev_partials = [-math.inf] * len(targets)
    for t_len in range(1, rand_frames.size(0) + 1):
        sub = rand_frames[:t_len]
        p_lps, f_lps = cw._ctc_prefix_and_full_logprobs(sub, targets)
        for idx, p_val in enumerate(p_lps):
            assert p_val >= prev_partials[idx] - 1e-5
        prev_partials = p_lps
    for tgt, full_lp in zip(targets, f_lps, strict=True):
        ref_nll = F.ctc_loss(
            rand_frames.unsqueeze(1),
            torch.tensor(tgt, dtype=torch.long),
            torch.tensor([rand_frames.size(0)], dtype=torch.long),
            torch.tensor([len(tgt)], dtype=torch.long),
            blank=cw.CTC_BLANK_ID,
            reduction="sum",
            zero_infinity=False,
        )
        assert full_lp == pytest.approx(-float(ref_nll.item()), rel=1e-5, abs=1e-5)

    # 3. Repeated-letter blank requirement ("aa" with -inf blank on 2 frames -> -inf).
    a_id = cw.encode_ctc_text("a")[0]
    no_blank = torch.full((2, cw.CTC_VOCAB_SIZE), -torch.inf, dtype=torch.float32)
    no_blank[:, a_id] = 0.0
    p_rep, f_rep = cw._ctc_prefix_and_full_logprobs(no_blank, [[a_id, a_id]])
    assert p_rep[0] == -math.inf and f_rep[0] == -math.inf

    # 4. Separate partial vs terminal lexicon penalty on incomplete trailing word.
    lex_scorer = cw.PrefixBeamScorer(tok, full_frames, ctc_weight=0.0, lexicon={"hi"}, lexicon_penalty=1.5)
    p_scores = lex_scorer.score([(1, 3), (3, 1)], terminal=False)
    t_scores = lex_scorer.score([(1, 3), (3, 1)], terminal=True)
    # "hi wrld": partial penalizes only completed words before last ("hi" in lexicon -> 0.0); terminal penalizes "wrld" (-1.5).
    assert p_scores[0] == pytest.approx(0.0)
    assert t_scores[0] == pytest.approx(-1.5)
    # "wrld hi": "wrld" is completed non-final word -> penalized in both partial and terminal (-1.5).
    assert p_scores[1] == pytest.approx(-1.5)
    assert t_scores[1] == pytest.approx(-1.5)


# ------------------------------------------------------------------ 4. KD Overhaul


def test_kd_hidden_lag_zero_and_trim_teacher_flush(monkeypatch):
    # 1. _active_kd_window with lag=0 and flush trimming on a 1,464-bin trial + 48-bin flush = 1,512 > 1,500 teacher cap.
    raw_long = torch.randn(1464, 8)
    view_map: dict = {}
    out_spikes, intervals, stride = causal_cli.prepare_full_view(
        raw_long,
        [(320, 28800)],
        capacity=2556,
        preonset_cap=0,
        flush_bins=48,
        jitter_max=0,
        mapping=view_map,
    )
    assert stride == 1
    assert len(out_spikes) == 1512
    assert view_map["flush_pad_bins"] == 48
    ex_long = dict(
        spikes=out_spikes,
        active_bins=(intervals[0][0] // 20, -(-intervals[-1][1] // 20)),
        flush_pad_bins=view_map["flush_pad_bins"],
    )
    # Legacy (kd_trim_teacher_flush=False): 1512 > 1500 drops hidden KD completely.
    assert causal_cli._active_kd_window(ex_long, 1500, 0, kd_trim_teacher_flush=False) == (0, 0)
    # Trimmed (kd_trim_teacher_flush=True): t_len=1464 <= 1500 preserves full [16, 1440) active window at lag=0!
    assert causal_cli._active_kd_window(ex_long, 1500, 0, kd_trim_teacher_flush=True) == (16, 1440)
    # And when active_bins reaches t_len (1464), lag=0 keeps exact upper bound 1464 with zero off-by-one.
    ex_edge = dict(spikes=out_spikes, active_bins=(16, 1464), flush_pad_bins=48)
    assert causal_cli._active_kd_window(ex_edge, 1500, 0, kd_trim_teacher_flush=True) == (16, 1464)

    # 2. Verify train_dual_view_batch strips trailing flush zeros from teacher.encode inputs and aligns s_win/t_win at lag=0.
    ch = 128
    model = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=128, encoder_layers=2),
        widths=TINY_WIDTHS,
        in_channels=ch,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln",
        stop_mode="nocaptions",
        wait_token_id=TINY_WAIT,
    )
    teacher = fw.FettuccineWhisper(
        _make_tiny_backbone(max_source_positions=96, encoder_layers=2),
        widths=TINY_WIDTHS,
        in_channels=ch,
        day_input_mode="shift_scale_ortho",
        day_ids=(0,),
    ).eval().requires_grad_(False)
    with torch.no_grad():
        teacher.day_input.maps["0"].bias.fill_(2.5)

    rng = np.random.default_rng(7)
    ex = causal_cli.make_dual_view_example(
        torch.randn(80, ch),
        "hello world",
        [5, 6],
        [(0, 1, "hello"), (1, 2, "world")],
        [(320, 800), (840, 1400)],
        capacity=128,
        preonset_cap=0,
        jitter_max=0,
        rng=rng,
        flush_bins=32,  # 80 + 32 = 112 > teacher capacity 96 unless trimmed!
        quantum_bins=16,
        prespeech_crop_prob=0.0,
        eos_id=TINY_EOS,
        wait_id=TINY_WAIT,
        word_end_margin_ms=400.0,
    )
    ex["day_id"] = 0
    assert len(ex["spikes"]) == 112 and ex["flush_pad_bins"] == 32

    seen_teacher_lens: list[int] = []
    orig_t_encode = teacher.encode

    def _spy_teacher_encode(xs, **kw):
        seen_teacher_lens.extend(len(x) for x in xs)
        return orig_t_encode(xs, **kw)

    monkeypatch.setattr(teacher, "encode", _spy_teacher_encode)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.0
    )  # lr=0 so weights stay fixed for exact cosine check
    stats = causal_cli.train_dual_view_batch(
        model,
        opt,
        [ex],
        TINY_PROMPT,
        micro_batch=1,
        device=torch.device("cpu"),
        crop_weight=0.0,
        lambda_ctc=0.0,
        silence_ctc_weight=0.2,
        teacher=teacher,
        kd_hidden_weight=1.0,
        kd_hidden_lag_bins=0,
        kd_trim_teacher_flush=True,
    )
    assert seen_teacher_lens == [80]
    assert stats["kd_hidden_loss"] > 0.0

    # Exact manual lag=0 verification against student [sink + s : sink + e] and teacher [s : e] on unpadded 80 bins.
    model.train()
    torch.manual_seed(0)
    # Disable random dropout/augment so model.encode is deterministic in train() for exact frame alignment check.
    model.configure("fettuccine_finetune", "off")
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = 0.0
    stats_det = causal_cli.train_dual_view_batch(
        model,
        opt,
        [ex],
        TINY_PROMPT,
        micro_batch=1,
        device=torch.device("cpu"),
        crop_weight=0.0,
        lambda_ctc=0.0,
        silence_ctc_weight=0.2,
        teacher=teacher,
        kd_hidden_weight=1.0,
        kd_hidden_lag_bins=0,
        kd_trim_teacher_flush=True,
    )
    with torch.no_grad():
        s_enc = model.encode([ex["spikes"]], apply_jitter=False, day_ids=[0])
        t_enc = orig_t_encode([ex["spikes"][:80]], day_ids=[0])
        a_s, a_e = ex["active_bins"]
        sink = model.prefix_sink_bins
        ref_cos = (
            1.0
            - F.cosine_similarity(
                s_enc.last_hidden_state[0, sink + a_s : sink + a_e].float(),
                t_enc.last_hidden_state[0, a_s:a_e].float(),
                dim=-1,
            )
        ).mean()
    assert stats_det["kd_hidden_loss"] == pytest.approx(float(ref_cos.item()), rel=1e-6, abs=1e-6)


def test_kd_dec_hidden_weight_reuses_decoder_forward_and_checks_d_model(monkeypatch):
    # Match real Whisper where pad_token_id == eos_token_id (e.g. 50256) so pad==eos <EOS> inclusion is verified too!
    s_bb = _make_tiny_backbone(max_source_positions=128, encoder_layers=2, decoder_layers=2)
    s_bb.config.pad_token_id = TINY_EOS
    model = cw.CausalFettuccineWhisper(
        s_bb,
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln",
        stop_mode="nocaptions",
        wait_token_id=TINY_WAIT,
    )
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = 0.0
    model.configure("fettuccine_finetune", "off")

    teacher = fw.FettuccineWhisper(
        _make_tiny_backbone(max_source_positions=128, encoder_layers=2, decoder_layers=2),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
    ).eval().requires_grad_(False)

    x0 = torch.randn(48, TINY_IN_CHANNELS)
    x1 = torch.randn(48, TINY_IN_CHANNELS)
    examples = [
        dict(
            spikes=x0,
            target=[5, 6, TINY_EOS],
            crop_target=[],
            crop_bins=0,
            ctc_target=[2, 3],
            active_bins=(4, 36),
            is_silent=False,
            time_rescaled=False,
        ),
        dict(
            spikes=x1,
            target=[7, TINY_WAIT],  # WAIT token must be excluded from dec-hidden KD!
            crop_target=[],
            crop_bins=0,
            ctc_target=[4],
            active_bins=(4, 36),
            is_silent=False,
            time_rescaled=False,
        ),
    ]

    dec_calls = {"student": 0, "teacher": 0}
    orig_fwd = cw.forward_whisper_decoder_hidden

    def _spy_dec_fwd(owner, *args, **kwargs):
        if owner is model:
            dec_calls["student"] += 1
        elif owner is teacher:
            dec_calls["teacher"] += 1
        return orig_fwd(owner, *args, **kwargs)

    monkeypatch.setattr(cw, "forward_whisper_decoder_hidden", _spy_dec_fwd)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0)
    stats = causal_cli.train_dual_view_batch(
        model,
        opt,
        examples,
        TINY_PROMPT,
        micro_batch=2,
        device=torch.device("cpu"),
        crop_weight=0.0,
        lambda_ctc=0.0,
        silence_ctc_weight=0.2,
        teacher=teacher,
        kd_logit_weight=0.5,
        kd_dec_hidden_weight=0.3,
        kd_logit_mode="full_vocab",
    )
    # Zero extra decoder forward passes: exactly 1 student decoder call and 1 teacher decoder call!
    assert dec_calls == {"student": 1, "teacher": 1}

    # Exact reference cosine check: row 0 contributes [5, 6, TINY_EOS] (3 tokens including EOS!),
    # row 1 contributes [7] (1 token, excluding TINY_WAIT and -100) -> 4 supervised tokens total!
    staged = causal_cli.decoder_targets([ex["target"] for ex in examples], TINY_PROMPT, TINY_EOS, 32)
    ids, labels = staged.unbind(0)
    sup_mask = causal_cli._kd_supervised_mask(labels, TINY_EOS, TINY_EOS, TINY_WAIT, include_eos=True)
    assert int(sup_mask.sum().item()) == 4
    with torch.no_grad():
        s_enc = model.encode([x0, x1], apply_jitter=False)
        t_enc = teacher.encode([x0, x1])
        s_dh = orig_fwd(model, s_enc, ids, allow_fast=True)
        t_dh = orig_fwd(teacher, t_enc, ids, allow_fast=True)
        ref_dec_kd = (1.0 - F.cosine_similarity(s_dh[sup_mask].float(), t_dh[sup_mask].float(), dim=-1)).sum() / 4.0
    assert stats["kd_dec_hidden_loss"] == pytest.approx(float(ref_dec_kd.item()), rel=1e-6, abs=1e-6)

    # Mismatched teacher/student d_model raises clear upfront ValueError for hidden or dec-hidden KD,
    # while logit-only KD across sizes remains permitted.
    big_cfg = WhisperConfig(
        vocab_size=256,
        d_model=48,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=96,
        decoder_ffn_dim=96,
        max_source_positions=128,
        max_target_positions=64,
        pad_token_id=TINY_PAD,
        eos_token_id=TINY_EOS,
        bos_token_id=1,
        decoder_start_token_id=1,
    )
    big_teacher = fw.FettuccineWhisper(
        WhisperForConditionalGeneration(big_cfg),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
    ).eval().requires_grad_(False)
    with pytest.raises(ValueError, match="matching teacher and student d_model"):
        causal_cli.train_dual_view_batch(
            model,
            opt,
            examples,
            TINY_PROMPT,
            micro_batch=2,
            device=torch.device("cpu"),
            crop_weight=0.0,
            lambda_ctc=0.0,
            silence_ctc_weight=0.2,
            teacher=big_teacher,
            kd_dec_hidden_weight=0.2,
        )
    with pytest.raises(ValueError, match="matching teacher and student d_model"):
        causal_cli.train_dual_view_batch(
            model,
            opt,
            examples,
            TINY_PROMPT,
            micro_batch=2,
            device=torch.device("cpu"),
            crop_weight=0.0,
            lambda_ctc=0.0,
            silence_ctc_weight=0.2,
            teacher=big_teacher,
            kd_hidden_weight=0.2,
        )
    logit_only = causal_cli.train_dual_view_batch(
        model,
        opt,
        examples,
        TINY_PROMPT,
        micro_batch=2,
        device=torch.device("cpu"),
        crop_weight=0.0,
        lambda_ctc=0.0,
        silence_ctc_weight=0.2,
        teacher=big_teacher,
        kd_logit_weight=0.5,
        kd_logit_mode="top_k_tail",
        kd_top_k=8,
    )
    assert logit_only["kd_logit_loss"] > 0.0


def test_kd_logit_modes_full_vocab_top_k_tail_and_legacy_compat():
    torch.manual_seed(31)
    eos_id = 20  # Tokens 0..20 (21 tokens including EOS); tokens 21..29 are post-EOS special tokens.
    vocab = 30
    n_tok = 5
    temp = 2.0
    t_logits = torch.randn(n_tok, vocab, dtype=torch.float32)
    # Give <EOS> substantial teacher probability mass so <EOS> inclusion is exercised.
    t_logits[:, eos_id] = 3.0
    s_base = torch.randn(n_tok, vocab, dtype=torch.float32)

    with pytest.raises(ValueError, match="--kd-top-k > 0"):
        causal_cli._kd_logit_kl_loss(s_base, t_logits, temp=temp, lexical=n_tok, top_k=0, mode="top_k_tail", eos_id=eos_id)

    # 1. full_vocab: exact KL over 0..eos_id, non-zero gradient at eos_id, exact 0.0 gradient on > eos_id.
    s_full = s_base.clone().requires_grad_(True)
    loss_full = causal_cli._kd_logit_kl_loss(
        s_full, t_logits, temp=temp, lexical=n_tok, mode="full_vocab", eos_id=eos_id
    )
    ref_full = (
        F.kl_div(
            F.log_softmax(s_base[:, : eos_id + 1] / temp, dim=-1),
            F.softmax(t_logits[:, : eos_id + 1] / temp, dim=-1),
            reduction="sum",
        )
        * (temp ** 2)
        / n_tok
    )
    assert float(loss_full.item()) == pytest.approx(float(ref_full.item()), rel=1e-6, abs=1e-6)
    loss_full.backward()
    assert s_full.grad is not None
    assert s_full.grad[:, eos_id].abs().max().item() > 1e-4
    assert s_full.grad[:, eos_id + 1 :].abs().max().item() == 0.0

    # 2. top_k_tail: exact gradient on out-of-top-k tokens <= eos_id (fixing legacy_top_k blind spot!), 0.0 on > eos_id.
    k = 4
    _, top_idx = torch.topk(t_logits[:, : eos_id + 1], k=k, dim=-1)
    s_tail = s_base.clone()
    # Inflate an out-of-top-k token on row 0 so student leaks mass outside teacher's top-k.
    out_of_top = next(j for j in range(eos_id) if j not in set(top_idx[0].tolist()))
    s_tail[0, out_of_top] = 8.0
    s_tail_g = s_tail.clone().requires_grad_(True)
    loss_tail = causal_cli._kd_logit_kl_loss(
        s_tail_g, t_logits, temp=temp, lexical=n_tok, top_k=k, mode="top_k_tail", eos_id=eos_id
    )
    loss_tail.backward()
    assert s_tail_g.grad is not None
    # Positive dL/ds[out_of_top] pushes spurious out-of-top-k student logit DOWN; > eos_id gets exact 0.0!
    assert float(s_tail_g.grad[0, out_of_top].item()) > 0.05
    assert s_tail_g.grad[:, eos_id + 1 :].abs().max().item() == 0.0

    # Contrast with legacy_top_k: out-of-top-k token receives ZERO gradient (the blind spot v2g fixes).
    s_leg_g = s_tail.clone().requires_grad_(True)
    loss_leg = causal_cli._kd_logit_kl_loss(
        s_leg_g[:, :eos_id], t_logits[:, :eos_id], temp=temp, lexical=n_tok, top_k=k, mode="legacy_top_k", eos_id=eos_id
    )
    loss_leg.backward()
    _, leg_idx = torch.topk(t_logits[0, :eos_id], k=k, dim=-1)
    leg_out = next(j for j in range(eos_id) if j not in set(leg_idx.tolist()))
    assert float(s_leg_g.grad[0, leg_out].item()) == 0.0

    # Precomputed (tv, ti, t_lse) path matches direct teacher_logits path in top_k_tail.
    t_sub = t_logits[:, : eos_id + 1] / temp
    t_lse = torch.logsumexp(t_sub, dim=-1, keepdim=True)
    tv, ti = torch.topk(t_sub, k=k, dim=-1)
    loss_tail_pre = causal_cli._kd_logit_kl_loss(
        s_tail, None, temp=temp, lexical=n_tok, top_k=k, precomputed_teacher_topk=(tv, ti, t_lse), mode="top_k_tail", eos_id=eos_id
    )
    assert float(loss_tail_pre.item()) == pytest.approx(float(loss_tail.item()), rel=1e-6, abs=1e-6)

    # When top_k == eos_id (20 top buckets + 1 singleton tail bucket = all 21 tokens), top_k_tail equals full_vocab!
    loss_tail_exact = causal_cli._kd_logit_kl_loss(
        s_base, t_logits, temp=temp, lexical=n_tok, top_k=eos_id, mode="top_k_tail", eos_id=eos_id
    )
    assert float(loss_tail_exact.item()) == pytest.approx(float(ref_full.item()), rel=1e-5, abs=1e-5)


# ------------------------------------------------------------------ 5. Anti-Memorization, Regularization & Bug Fixes


def test_causal_group_adamw_lr_day_and_freeze_day_stage1():
    ch = 128
    model = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=128, encoder_layers=2),
        widths=TINY_WIDTHS,
        in_channels=ch,
        day_input_mode="shift_scale_ortho",
        day_ids=(0, 1),
        unet_causal_mode="frame_ln",
    )
    opt = causal_cli.CausalGroupAdamW(
        model,
        epochs=10,
        lora_start_epoch=3,
        lr_adapter=6e-4,
        lr_lora=2e-4,
        lr_day=6e-5,
        freeze_day_stage1=True,
        lr_min=1e-6,
        warmup_epochs=2,
        weight_decay=0.05,
        fused=False,
    )
    assert opt.has_day_group
    trials = [torch.randn(32, ch), torch.randn(32, ch)]
    targets = [[5, 6, TINY_EOS], [7, TINY_EOS]]

    day_snap = {k: v.clone() for k, v in cw.learned_state(model).items() if k.startswith("day_input.")}
    assert day_snap

    # Stage 1 (epochs 0..2): day_input is frozen (day_lr == 0.0, requires_grad == False, zero parameter drift).
    for ep in (0, 1, 2):
        opt.set_epoch(ep)
        assert opt.day_lr == 0.0
        assert all(not p.requires_grad for p in model.day_input.parameters())
        opt.zero_grad(set_to_none=True)
        model.loss(trials, targets, TINY_PROMPT, ctc_targets=[[2, 3], [4]], day_ids=[0, 1]).backward()
        assert all(p.grad is None for p in model.day_input.parameters())
        opt.step()
    for k, before in day_snap.items():
        torch.testing.assert_close(cw.learned_state(model)[k], before, rtol=0.0, atol=0.0)

    # Stage 2 (epoch 3 = warmup 1/2 -> 3e-5; epoch 4 = warmup 2/2 -> 6e-5 = 0.1x adapter peak).
    opt.set_epoch(3)
    assert opt.day_lr == pytest.approx(3e-5)
    assert all(p.requires_grad for p in model.day_input.parameters())
    opt.zero_grad(set_to_none=True)
    model.loss(trials, targets, TINY_PROMPT, ctc_targets=[[2, 3], [4]], day_ids=[0, 1]).backward()
    opt.step()
    assert any(not torch.equal(cw.learned_state(model)[k], before) for k, before in day_snap.items())

    opt.set_epoch(4)
    assert opt.day_lr == pytest.approx(6e-5)

    # Without freeze_day_stage1: day_input trains from epoch 0 at its dedicated 0.1x peak LR schedule.
    opt_unfrozen = causal_cli.CausalGroupAdamW(
        model,
        epochs=10,
        lora_start_epoch=3,
        lr_adapter=6e-4,
        lr_lora=2e-4,
        lr_day=6e-5,
        freeze_day_stage1=False,
        lr_min=1e-6,
        warmup_epochs=2,
        weight_decay=0.05,
        fused=False,
    )
    opt_unfrozen.set_epoch(0)
    assert opt_unfrozen.day_lr == pytest.approx(3e-5)
    assert all(p.requires_grad for p in model.day_input.parameters())
    opt_unfrozen.set_epoch(1)
    assert opt_unfrozen.day_lr == pytest.approx(6e-5)


def test_rezero_masks_after_day_input_prevents_day_bias_leak(monkeypatch):
    ch = 128

    def _build(rezero: bool):
        m = cw.CausalFettuccineWhisper(
            _make_tiny_backbone(max_source_positions=128, encoder_layers=2),
            widths=TINY_WIDTHS,
            in_channels=ch,
            day_input_mode="shift_scale_ortho",
            day_ids=(0,),
            rezero_masks_after_day_input=rezero,
            unet_causal_mode="frame_ln",
        )
        m.augment = cw.CausalTable11Augment(
            channel_gain_sd=0.0,
            channel_offset_sd=0.0,
            white_noise_sd=0.0,
            jitter_steps=0,
            mask_channel_prob=1.0,
            max_channel_masks=1,
            max_masked_channels=4,
            mask_time_prob=1.0,
            max_time_masks=1,
            max_masked_timesteps=6,
        )
        with torch.no_grad():
            m.day_input.maps["0"].bias.fill_(3.25)
        m.configure("fettuccine_finetune", "on")
        m.train()
        return m

    x = torch.ones(32, ch)
    for rezero in (False, True):
        m = _build(rezero)
        captured: dict[str, torch.Tensor] = {}
        orig_aug = m.augment.forward
        orig_adapter = m.adapter.forward

        def _spy_aug(*args, **kwargs):
            if kwargs.get("return_zero_mask"):
                out, zm = orig_aug(*args, **kwargs)
                captured["zero_mask"] = zm
                return out, zm
            out, zm = orig_aug(*args, return_zero_mask=True, **kwargs)
            captured["zero_mask"] = zm
            return out

        def _spy_adapter(raw, lengths=None):
            captured["raw_into_adapter"] = raw.detach().clone()
            return orig_adapter(raw, lengths=lengths)

        monkeypatch.setattr(m.augment, "forward", _spy_aug)
        monkeypatch.setattr(m.adapter, "forward", _spy_adapter)
        torch.manual_seed(12)
        m.encode([x], apply_jitter=False, day_ids=[0])
        zm = captured["zero_mask"].expand_as(captured["raw_into_adapter"])
        assert bool(zm.any())
        masked_vals = captured["raw_into_adapter"][zm]
        if rezero:
            assert masked_vals.abs().max().item() == 0.0
        else:
            assert masked_vals.abs().max().item() == pytest.approx(3.25)


def test_inter_ctc_head_gradients_target_early_layers_only():
    model = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=128, encoder_layers=3),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        unet_causal_mode="frame_ln",
        prefix_sink_bins=4,
        aux_phoneme_ctc_weight=0.15,
        inter_ctc_layer=2,  # 1-indexed -> taps encoder layer index 1; layer index 2 is downstream!
        inter_ctc_weight=0.15,
    )
    with torch.no_grad():
        for layer in model.whisper.model.encoder.layers:
            layer.self_attn.q_proj.b.weight.normal_(std=0.05)

    # Pure inter_phoneme_loss_from_encoder gradient check: layers 0 & 1 get gradient, layer 2 gets None/0!
    model.zero_grad(set_to_none=True)
    enc = model.encode([torch.randn(32, TINY_IN_CHANNELS), torch.randn(32, TINY_IN_CHANNELS)], apply_jitter=False)
    inter_loss = model.inter_phoneme_loss_from_encoder(enc, [[3, 4], [5]], silence_ctc_weight=0.2)
    inter_loss.backward()
    assert model.inter_ctc_head[1].weight.grad is not None and model.inter_ctc_head[1].weight.grad.abs().max().item() > 0.0
    assert model.whisper.model.encoder.layers[0].self_attn.q_proj.a.weight.grad.abs().max().item() > 0.0
    assert model.whisper.model.encoder.layers[1].self_attn.q_proj.a.weight.grad.abs().max().item() > 0.0
    l2_grad = model.whisper.model.encoder.layers[2].self_attn.q_proj.a.weight.grad
    assert l2_grad is None or l2_grad.abs().max().item() == 0.0

    # Verify both train_dual_view_batch and train_causal_batch record inter_ctc_loss and update inter_ctc_head.
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    dv_examples = [
        dict(
            spikes=torch.randn(32, TINY_IN_CHANNELS),
            target=[5, TINY_EOS],
            crop_target=[],
            crop_bins=0,
            ctc_target=[2, 3],
            phoneme_target=[3, 4],
            active_bins=(0, 32),
            is_silent=False,
            time_rescaled=False,
            jitter=False,
        )
        for _ in range(2)
    ]
    w_before = model.inter_ctc_head[1].weight.detach().clone()
    dv_stats = causal_cli.train_dual_view_batch(
        model,
        opt,
        dv_examples,
        TINY_PROMPT,
        micro_batch=2,
        device=torch.device("cpu"),
        crop_weight=0.0,
        lambda_ctc=0.3,
        silence_ctc_weight=0.2,
    )
    assert dv_stats["inter_ctc_loss"] > 0.0
    assert not torch.equal(model.inter_ctc_head[1].weight, w_before)

    cb_stats = causal_cli.train_causal_batch(
        model,
        opt,
        dv_examples,
        TINY_PROMPT,
        micro_batch=2,
        device=torch.device("cpu"),
        lambda_ctc=0.3,
        silence_ctc_weight=0.2,
    )
    assert cb_stats["inter_ctc_loss"] > 0.0


def test_mega_bucket_shuffles_tail_batch_and_scales_ctc_norm(tmp_path, monkeypatch):
    # 6 training trials with batch_size=4, length_bucket_mult=2 -> 1 mega-bucket of 6 trials:
    # sorted into a 4-trial shorter batch and a 2-trial partial tail batch of longest trials.
    cache_path, align_npz = _make_variable_length_cache_and_alignments(tmp_path, in_channels=16, n_train=6, all_days=True)
    hf_dir = tmp_path / "hf_mega"
    make_tiny_whisper(hf_dir)

    seen_batch_sizes_per_epoch: list[list[int]] = []
    seen_ctc_scales: list[float] = []
    orig_train_dv = causal_cli.train_dual_view_batch

    def _spy_train_dv(model, optimizer, examples, *args, **kwargs):
        seen_batch_sizes_per_epoch[-1].append(len(examples))
        b_denoms = kwargs.get("bucket_denoms") or {}
        if "ctc_scale" in b_denoms:
            seen_ctc_scales.append(float(b_denoms["ctc_scale"]))
        return orig_train_dv(model, optimizer, examples, *args, **kwargs)

    orig_resolve = causal_cli._resolve_causal_epoch_stats

    def _on_epoch_start(*args, **kwargs):
        res = orig_resolve(*args, **kwargs)
        seen_batch_sizes_per_epoch.append([])
        return res

    seen_batch_sizes_per_epoch.append([])
    monkeypatch.setattr(causal_cli, "train_dual_view_batch", _spy_train_dv)
    monkeypatch.setattr(causal_cli, "_resolve_causal_epoch_stats", _on_epoch_start)
    monkeypatch.setitem(causal_cli.align_mod.HISTORICAL_MAX_DAY, ("brandman_2024_text", 16), 1)

    args = causal_cli.parser().parse_args([
        "--cache", str(cache_path),
        "--alignments", str(align_npz),
        "--out", str(tmp_path / "run_mega"),
        "--hf-model", str(hf_dir),
        "--all-days",
        "--stop-token", "eos",
        "--unet-causal-mode", "frame_ln",
        "--full-jitter-max", "1",
        "--batch-size", "4",
        "--micro-batch-size", "4",
        "--length-bucket-mult", "2",
        "--bucket-token-norm", "mega",
        "--bucket-ctc-norm", "mega",
        "--prefetch-batches", "0",
        "--max-epochs", "10",
        "--eval-every", "10",
        "--device", "cpu",
        "--val-only",
    ])
    causal_cli.run(args)
    epoch_orders = [sizes for sizes in seen_batch_sizes_per_epoch if sizes]
    assert len(epoch_orders) == 10
    assert all(sorted(sizes) == [2, 4] for sizes in epoch_orders)
    # Partial tail batch (size 2, longest trials) MUST appear at step 0 in some epochs and step 1 in others!
    first_step_sizes = {sizes[0] for sizes in epoch_orders}
    assert first_step_sizes == {2, 4}
    assert any(abs(s - 1.0) > 1e-3 for s in seen_ctc_scales)

    # Exact gradient-scale check for bucket_denoms["ctc_scale"] / ["phoneme_ctc_scale"].
    model = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=128, encoder_layers=2),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        unet_causal_mode="frame_ln",
        aux_phoneme_ctc_weight=0.2,
        inter_ctc_layer=1,
        inter_ctc_weight=0.2,
    )
    model.eval()  # deterministic forward
    ex = dict(
        spikes=torch.randn(32, TINY_IN_CHANNELS),
        target=[5, TINY_EOS],
        crop_target=[],
        crop_bins=0,
        ctc_target=[2, 3],
        phoneme_target=[3, 4],
        active_bins=(0, 32),
        is_silent=False,
        time_rescaled=False,
    )

    def _measure_ctc_losses(scale: float) -> dict:
        m_copy = copy.deepcopy(model)
        for mod in m_copy.modules():
            if isinstance(mod, nn.Dropout):
                mod.p = 0.0
        m_copy.configure("fettuccine_finetune", "off")
        opt_z = torch.optim.AdamW([p for p in m_copy.parameters() if p.requires_grad], lr=0.0)
        return causal_cli.train_dual_view_batch(
            m_copy,
            opt_z,
            [ex],
            TINY_PROMPT,
            micro_batch=1,
            device=torch.device("cpu"),
            crop_weight=0.0,
            lambda_ctc=0.3,
            silence_ctc_weight=0.2,
            bucket_denoms={"ctc_scale": scale, "phoneme_ctc_scale": scale},
        )

    s1 = _measure_ctc_losses(1.0)
    s_third = _measure_ctc_losses(1.0 / 3.0)
    assert s_third["ctc_loss"] == pytest.approx(s1["ctc_loss"] / 3.0, rel=1e-6, abs=1e-6)
    assert s_third["phoneme_ctc_loss"] == pytest.approx(s1["phoneme_ctc_loss"] / 3.0, rel=1e-6, abs=1e-6)
    assert s_third["inter_ctc_loss"] == pytest.approx(s1["inter_ctc_loss"] / 3.0, rel=1e-6, abs=1e-6)


def test_async_rclone_syncer_never_overwrites_newer_live_sync_meta(tmp_path, monkeypatch):
    out = tmp_path / "run_sync"
    out.mkdir()
    remote = tmp_path / "remote"
    remote.mkdir()

    run_info = dict(model_kind="causal_fettuccine_whisper", dataset="brandman_2024_text", in_channels=16, settings={})
    fd.write_json(out / "run.json", run_info)
    ep0_state = dict(model={}, optimizer={}, best={"wer": 0.5}, history=[dict(epoch=0, global_step=2, steps=2)])
    fd.save_checkpoint(out / "LAST.pt", ep0_state)
    causal_cli.write_sync_meta(out, ep0_state)

    ep0_entered = threading.Event()
    allow_ep0_finish = threading.Event()

    def _fake_rclone_run(cmd, *args, **kwargs):
        # cmd = [rclone_bin, subcmd, ...]
        subcmd = cmd[1]
        if subcmd in ("cat", "lsjson", "lsf"):
            return subprocess.CompletedProcess(cmd, 3, stdout="", stderr="not found")
        src_str = cmd[2]
        if subcmd == "copyto" and src_str.endswith("LAST.pt") and not ep0_entered.is_set():
            ep0_entered.set()
            assert allow_ep0_finish.wait(timeout=5.0)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(causal_cli.subprocess, "run", _fake_rclone_run)
    syncer = causal_cli.AsyncCausalRcloneSyncer(str(remote), rclone_bin="fake-rclone")
    try:
        syncer.submit(out, include_best=False)
        assert ep0_entered.wait(timeout=5.0)

        # While Epoch-0 snapshot upload is still in flight, main thread advances live out/ to Epoch 2!
        ep2_state = dict(
            model={},
            optimizer={},
            best={"wer": 0.25},
            history=[dict(epoch=0, global_step=2), dict(epoch=1, global_step=4), dict(epoch=2, global_step=6)],
        )
        fd.save_checkpoint(out / "LAST.pt", ep2_state)
        causal_cli.write_sync_meta(out, ep2_state)
        assert json.loads((out / "sync_meta.json").read_text())["epoch"] == 2

        allow_ep0_finish.set()
        assert syncer.flush()
    finally:
        syncer.shutdown_no_throw()

    # Live sync_meta.json MUST still report epoch 2 (not clobbered by stale Epoch-0 snapshot worker).
    live_meta = json.loads((out / "sync_meta.json").read_text())
    assert live_meta["epoch"] == 2
    assert live_meta["global_step"] == 6


def test_day_input_frozen_table_inference_mode_autograd_safe():
    day_align = wa.DayInputAlignment(128, day_ids=(0, 1), mode="shift_scale_ortho")
    with torch.no_grad():
        for m in day_align.maps.values():
            m.bias.normal_(std=0.2)
            m.delta_gain.normal_(std=0.1)
    day_align.eval().requires_grad_(False)

    # Populate _frozen_affine_cache INSIDE torch.inference_mode() (e.g. validation or teacher pass).
    x_probe = torch.randn(2, 16, 128)
    with torch.inference_mode():
        _ = day_align(x_probe, [0, 1])
    assert day_align._frozen_affine_cache is not None
    _, (_, _, dw, eb) = day_align._frozen_affine_cache
    assert not dw.is_inference() and not eb.is_inference()

    # Subsequent autograd forward/backward (e.g. Stage 1 freeze_day_stage1 where input x requires grad!) must succeed.
    x_train = torch.randn(2, 16, 128, requires_grad=True)
    y = day_align(x_train, [0, 1])
    y.square().sum().backward()
    assert x_train.grad is not None and torch.isfinite(x_train.grad).all()


# ------------------------------------------------------------------ 6. Causal speedup_rc5 & Backwards Compat


def test_conditional_save_last_skips_non_eval_epochs_and_flag_overrides(tmp_path, monkeypatch):
    cache_path, align_npz = _make_variable_length_cache_and_alignments(tmp_path, in_channels=16, n_train=6)
    hf_dir = tmp_path / "hf_last"
    make_tiny_whisper(hf_dir)
    orig_save = fd.save_checkpoint

    def _run_and_count_last_saves(out_dir: Path, extra_flags: list[str]) -> int:
        last_saves = 0

        def _spy_save(path: Path, state: dict):
            nonlocal last_saves
            if Path(path).name == "LAST.pt":
                last_saves += 1
            return orig_save(path, state)

        monkeypatch.setattr(fd, "save_checkpoint", _spy_save)
        args = causal_cli.parser().parse_args([
            "--cache", str(cache_path),
            "--alignments", str(align_npz),
            "--out", str(out_dir),
            "--hf-model", str(hf_dir),
            "--pretrain-max-day", "1",
            "--batch-size", "4",
            "--micro-batch-size", "4",
            "--prefetch-batches", "0",
            "--max-epochs", "4",
            "--eval-every", "4",
            "--device", "cpu",
            "--val-only",
            *extra_flags,
        ])
        causal_cli.run(args)
        return last_saves

    # Default: saves Epoch 0 (initial bootstrap) + Epoch 3 (eval/final), skipping Epochs 1 & 2 -> 2 writes.
    assert _run_and_count_last_saves(tmp_path / "default_last", []) == 2
    # --save-last-every-epoch: saves all 4 epochs (0, 1, 2, 3) -> 4 writes.
    assert _run_and_count_last_saves(tmp_path / "every_last", ["--save-last-every-epoch"]) == 4


def test_fast_whisper_decoder_cross_mask_none_equal_len_and_bool_padded_fp64(monkeypatch):
    model = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=128, encoder_layers=2, decoder_layers=2),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln",
    ).double().eval()

    dec_ids = torch.tensor([[TINY_PROMPT[0], TINY_PROMPT[1], 5, 6], [TINY_PROMPT[0], TINY_PROMPT[1], 7, 8]])
    orig_sdpa = F.scaled_dot_product_attention
    cross_masks_seen: list[torch.Tensor | None] = []

    def _spy_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
        if not is_causal and q.size(2) == dec_ids.size(1) and k.size(2) != dec_ids.size(1):
            cross_masks_seen.append(attn_mask)
        return orig_sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)

    monkeypatch.setattr(F, "scaled_dot_product_attention", _spy_sdpa)

    # 1. Equal-length batch -> attn_mask=None on every decoder cross-attention call, < 1e-13 fp64 parity vs hook path.
    enc_eq = model.encode(
        [torch.randn(32, TINY_IN_CHANNELS, dtype=torch.float64), torch.randn(32, TINY_IN_CHANNELS, dtype=torch.float64)],
        apply_jitter=False,
    )
    cross_masks_seen.clear()
    fast_eq = cw.forward_whisper_decoder_hidden(model, enc_eq, dec_ids, allow_fast=True)
    fast_eq_masks = list(cross_masks_seen)
    ref_eq = cw.forward_whisper_decoder_hidden(model, enc_eq, dec_ids, allow_fast=False)
    assert len(fast_eq_masks) == 2 and all(m is None for m in fast_eq_masks)
    assert (fast_eq - ref_eq).abs().max().item() < 1e-13

    # 2. Variable-length batch -> torch.bool attn_mask on cross-attention, < 1e-13 fp64 parity vs hook path.
    enc_var = model.encode(
        [torch.randn(16, TINY_IN_CHANNELS, dtype=torch.float64), torch.randn(32, TINY_IN_CHANNELS, dtype=torch.float64)],
        apply_jitter=False,
    )
    cross_masks_seen.clear()
    fast_var = cw.forward_whisper_decoder_hidden(model, enc_var, dec_ids, allow_fast=True)
    fast_var_masks = list(cross_masks_seen)
    ref_var = cw.forward_whisper_decoder_hidden(model, enc_var, dec_ids, allow_fast=False)
    assert len(fast_var_masks) == 2 and all(m is not None and m.dtype == torch.bool for m in fast_var_masks)
    assert (fast_var - ref_var).abs().max().item() < 1e-13


def test_bidir_crop_source_slices_to_max_crop_bins_with_fp64_parity(monkeypatch):
    model = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=128, encoder_layers=2, decoder_layers=2),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln",
        dual_mask_bidir_prob=1.0,  # Force bidir=True on every step!
        stop_mode="nocaptions",
        wait_token_id=TINY_WAIT,
    ).double()
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = 0.0
    model.configure("fettuccine_finetune", "off")

    x0 = torch.randn(96, TINY_IN_CHANNELS, dtype=torch.float64)
    x1 = torch.randn(96, TINY_IN_CHANNELS, dtype=torch.float64)
    examples = [
        dict(
            spikes=x0,
            target=[5, 6, TINY_EOS],
            crop_target=[5, TINY_WAIT],
            crop_bins=16,
            ctc_target=[2, 3],
            active_bins=(0, 96),
            is_silent=False,
            time_rescaled=False,
        ),
        dict(
            spikes=x1,
            target=[7, TINY_EOS],
            crop_target=[TINY_WAIT],
            crop_bins=32,
            ctc_target=[4],
            active_bins=(0, 96),
            is_silent=False,
            time_rescaled=False,
        ),
    ]

    encode_calls: list[tuple[bool, list[int]]] = []
    orig_encode = model.encode

    def _spy_encode(xs, *args, **kwargs):
        encode_calls.append((bool(kwargs.get("bidirectional", False)), [len(x) for x in xs]))
        return orig_encode(xs, *args, **kwargs)

    monkeypatch.setattr(model, "encode", _spy_encode)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0)
    stats = causal_cli.train_dual_view_batch(
        model,
        opt,
        examples,
        TINY_PROMPT,
        micro_batch=2,
        device=torch.device("cpu"),
        crop_weight=0.5,
        lambda_ctc=0.3,
        silence_ctc_weight=0.2,
    )
    assert encode_calls == [(True, [96, 96]), (False, [32, 32])]

    # Exact fp64 parity between sliced 32-bin causal encode and full 96-bin causal encode sliced to [16, 32]!
    with torch.no_grad():
        full_causal = orig_encode([x0, x1], apply_jitter=False, bidirectional=False)
        sliced_causal = orig_encode([x0[:32], x1[:32]], apply_jitter=False, bidirectional=False)
        crops_from_full = causal_cli.slice_encoder_prefixes(model, full_causal, [0, 1], [16, 32])
        crops_from_sliced = causal_cli.slice_encoder_prefixes(model, sliced_causal, [0, 1], [16, 32])
    assert (crops_from_full.last_hidden_state - crops_from_sliced.last_hidden_state).abs().max().item() < 1e-13
    assert stats["crop_ce_loss"] > 0.0


def test_length_sorted_predict_full_val_and_evaluate_val_prefixes_preserve_order(tmp_path, monkeypatch):
    import h5py

    cache_path = tmp_path / "val_order.h5"
    rng = np.random.default_rng(71)
    # Deliberately unsorted validation lengths (long, short, very long, medium) with >=6 words & >=60-bin pre-onset donor!
    val_lens = [256, 144, 320, 192]
    val_days = [0, 0, 0, 0]
    sentences = [
        "one two three four five six",
        "alpha beta gamma delta epsilon zeta",
        "red orange yellow green blue indigo",
        "north south east west up down",
    ]
    with h5py.File(cache_path, "w") as f:
        f.attrs["dataset"] = "brandman_2024_text"
        for sname in ("train", "val"):
            g = f.create_group(sname)
            g["day_idx"] = np.asarray(val_days, dtype=np.int64)
            g["block"] = np.arange(len(val_lens), dtype=np.int64)
            g["trial_num"] = np.arange(len(val_lens), dtype=np.int64)
            g["day"] = [json.dumps([2024, 1, 1]) for _ in val_lens]
            g["sentence"] = sentences
            offsets = np.r_[0, np.cumsum(val_lens)]
            g["offsets"] = offsets
            g["spikes"] = rng.normal(size=(int(offsets[-1]), TINY_IN_CHANNELS)).astype("f4")

    val_intervals = {}
    for i, n_b in enumerate(val_lens):
        dur_ms = n_b * 20
        step = (dur_ms - 1400) // 6
        val_intervals[i] = [(1280 + w * step, 1280 + w * step + step - 20) for w in range(6)]

    hf_dir = tmp_path / "hf_val_sort"
    make_tiny_whisper(hf_dir)
    tokenizer = fd.load_tokenizer(hf_dir)
    backbone = WhisperForConditionalGeneration.from_pretrained(hf_dir, local_files_only=True)
    model = cw.CausalFettuccineWhisper(
        backbone,
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        unet_causal_mode="frame_ln",
        stop_mode="nocaptions",
        wait_token_id=TINY_WAIT,
    ).eval()

    with h5py.File(cache_path, "r") as f:
        val_split = fd.CacheSplit(f, "val")
        val_ids = [0, 1, 2, 3]

        # Reference unsorted micro_batch=1 results.
        ref_rows = causal_cli.predict_full_val(
            model, tokenizer, val_split, val_ids, 1, torch.device("cpu"), 16, final_flush_pad_bins=8
        )
        ref_pref = causal_cli.evaluate_val_prefixes(
            model,
            tokenizer,
            val_split,
            val_ids,
            val_intervals,
            micro_batch=1,
            device=torch.device("cpu"),
            max_tokens=16,
            stop_mode="nocaptions",
            word_end_margin_ms=400.0,
            conversational=True,
            max_day=1,
        )

        greedy_batch_max_lens: list[int] = []
        orig_greedy = model.greedy

        def _spy_greedy(xs, *args, **kwargs):
            lens = [len(x) for x in xs]
            assert lens == sorted(lens)
            greedy_batch_max_lens.append(max(lens))
            return orig_greedy(xs, *args, **kwargs)

        monkeypatch.setattr(model, "greedy", _spy_greedy)
        sorted_rows = causal_cli.predict_full_val(
            model, tokenizer, val_split, val_ids, 2, torch.device("cpu"), 16, final_flush_pad_bins=8
        )
        assert greedy_batch_max_lens == sorted(greedy_batch_max_lens)
        assert [r["trial_id"] for r in sorted_rows] == val_ids
        assert sorted_rows == ref_rows

        sorted_pref = causal_cli.evaluate_val_prefixes(
            model,
            tokenizer,
            val_split,
            val_ids,
            val_intervals,
            micro_batch=3,
            device=torch.device("cpu"),
            max_tokens=16,
            stop_mode="nocaptions",
            word_end_margin_ms=400.0,
            conversational=True,
            max_day=1,
        )
        assert sorted_pref == ref_pref


def test_sparse_conversation_kd_eliminates_dense_proj_out_and_matches_dense_fp64(monkeypatch):
    model = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=128, encoder_layers=2, decoder_layers=2),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln",
        stop_mode="nocaptions",
        wait_token_id=TINY_WAIT,
    ).double()
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = 0.0
    model.configure("fettuccine_finetune", "off")

    teacher = fw.FettuccineWhisper(
        _make_tiny_backbone(max_source_positions=128, encoder_layers=2, decoder_layers=2),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
    ).double().eval().requires_grad_(False)

    s0 = torch.randn(48, TINY_IN_CHANNELS, dtype=torch.float64)
    s1 = torch.randn(48, TINY_IN_CHANNELS, dtype=torch.float64)
    s2 = torch.randn(32, TINY_IN_CHANNELS, dtype=torch.float64)
    # Include a standard row with TWO kd_sources so distinct_rows == False branch is exercised too!
    chunk = [
        dict(
            spikes=s0,
            target=[5, 6, TINY_EOS],
            crop_target=[],
            crop_bins=0,
            ctc_target=[2, 3],
            standard=True,
            kd_sources={0: s0, 1: s1},
            kd_spans=[(0, 4, 24, 4)],
            is_silent=False,
            time_rescaled=False,
        ),
        dict(
            spikes=torch.randn(64, TINY_IN_CHANNELS, dtype=torch.float64),
            target=[TINY_WAIT],
            crop_target=[],
            crop_bins=0,
            ctc_target=[],
            standard=False,
            kd_sources={2: s2},
            kd_spans=[(2, 4, 20, 4)],
            is_silent=True,
            time_rescaled=False,
        ),
    ]

    enc = model.encode([ex["spikes"] for ex in chunk], apply_jitter=False)
    staged = causal_cli.decoder_targets([ex["target"] for ex in chunk], TINY_PROMPT, TINY_PAD, 32)
    dense_logits, labels, ids = causal_cli.teacher_forced(model, enc, [], TINY_PROMPT, staged=staged)
    valid_logits, _, _, _, valid_dec_h = causal_cli._teacher_forced_sparse(
        model, enc, [], TINY_PROMPT, staged=staged, return_dec_hidden=True
    )
    frames = sum(n for ex in chunk for _, _, _, n in causal_cli.kd_windows(ex, 4, 128))

    h_dense, s_dense, d_dense = causal_cli.conversation_kd(
        chunk,
        enc,
        dense_logits,
        labels,
        ids,
        teacher,
        model,
        4,
        0.5,
        0.4,
        2.0,
        frames,
        lexical=3,
        kd_logit_mode="top_k_tail",
        kd_top_k=6,
        kd_dec_hidden_weight=0.25,
        denom_dec_tokens=3,
        return_dec_hidden=True,
    )
    h_sparse, s_sparse, d_sparse = causal_cli.conversation_kd(
        chunk,
        enc,
        enc.last_hidden_state.new_zeros((2, 1, 1)),
        labels,
        ids,
        teacher,
        model,
        4,
        0.5,
        0.4,
        2.0,
        frames,
        lexical=3,
        kd_logit_mode="top_k_tail",
        kd_top_k=6,
        kd_dec_hidden_weight=0.25,
        denom_dec_tokens=3,
        valid_logits=valid_logits,
        valid_dec_hidden=valid_dec_h,
        return_dec_hidden=True,
    )
    assert (h_sparse - h_dense).abs().item() < 1e-12
    assert (s_sparse - s_dense).abs().item() < 1e-12
    assert (d_sparse - d_dense).abs().item() < 1e-12

    # Spy on model.whisper.proj_out during train_dual_view_batch: NEVER called with 3D [B, L, D] tensor!
    proj_ndims: list[int] = []
    orig_proj = model.whisper.proj_out.forward

    def _spy_proj(h):
        proj_ndims.append(h.ndim)
        return orig_proj(h)

    monkeypatch.setattr(model.whisper.proj_out, "forward", _spy_proj)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0)
    causal_cli.train_dual_view_batch(
        model,
        opt,
        chunk,
        TINY_PROMPT,
        micro_batch=2,
        device=torch.device("cpu"),
        crop_weight=0.0,
        lambda_ctc=0.0,
        silence_ctc_weight=0.2,
        teacher=teacher,
        kd_hidden_weight=0.5,
        kd_hidden_lag_bins=4,
        kd_logit_weight=0.4,
        kd_dec_hidden_weight=0.25,
        kd_logit_mode="top_k_tail",
        kd_top_k=6,
    )
    assert proj_ndims == [2]


def test_v2g_defaults_preserve_legacy_run_json_and_run_id(tmp_path):
    cache_path, align_npz = _make_variable_length_cache_and_alignments(tmp_path, in_channels=16, n_train=4)
    hf_dir = tmp_path / "hf_legacy_id"
    make_tiny_whisper(hf_dir)
    out = tmp_path / "legacy_default_run"
    args = causal_cli.parser().parse_args([
        "--cache", str(cache_path),
        "--alignments", str(align_npz),
        "--out", str(out),
        "--hf-model", str(hf_dir),
        "--pretrain-max-day", "1",
        "--batch-size", "4",
        "--micro-batch-size", "4",
        "--prefetch-batches", "0",
        "--max-epochs", "1",
        "--eval-every", "1",
        "--device", "cpu",
        "--val-only",
    ])
    causal_cli.run(args)
    run_info = fd.read_run_info(out)
    v2g_keys = {
        "encoder_dropout",
        "encoder_layerdrop",
        "rezero_masks_after_day_input",
        "inter_ctc_layer",
        "inter_ctc_weight",
        "kd_dec_hidden_weight",
        "kd_logit_mode",
        "kd_trim_teacher_flush",
        "lr_day",
        "freeze_day_stage1",
        "bucket_ctc_norm",
        "save_last_every_epoch",
    }
    assert v2g_keys.isdisjoint(run_info)
    assert v2g_keys.isdisjoint(run_info.get("settings", {}))
    assert "config" not in run_info

    # Toggling runtime-only --save-last-every-epoch produces the exact same run_id hash.
    out2 = tmp_path / "legacy_every_epoch_run"
    args2 = causal_cli.parser().parse_args([
        "--cache", str(cache_path),
        "--alignments", str(align_npz),
        "--out", str(out2),
        "--hf-model", str(hf_dir),
        "--pretrain-max-day", "1",
        "--batch-size", "4",
        "--micro-batch-size", "4",
        "--prefetch-batches", "0",
        "--max-epochs", "1",
        "--eval-every", "1",
        "--save-last-every-epoch",
        "--device", "cpu",
        "--val-only",
    ])
    causal_cli.run(args2)
    info1 = {k: v for k, v in fd.read_run_info(out).items() if k != "versions"}
    info2 = {k: v for k, v in fd.read_run_info(out2).items() if k != "versions"}
    id1 = hashlib.sha256(json.dumps(info1, sort_keys=True).encode()).hexdigest()
    id2 = hashlib.sha256(json.dumps(info2, sort_keys=True).encode()).hexdigest()
    assert id1 == id2
