#!/usr/bin/env python3
"""Synthetic T15-geometry parity and throughput benchmark for PyTorch 2.9.1+cu128 + torch.compile.

Strictly val-only / synthetic (zero BIT-test or real dataset access, single seed s42).
Benchmarks ``fettuccine_data.compile_for_training(model)`` vs eager BF16 (fp32 on CPU) across:
  (a) FettuccineWhisper Small  (d=768, 12L, T=2560, dynamic=False adapter/encoder, dynamic=True decoder)
  (b) FettuccineWhisper Medium (d=1024, 24L, T=2560, dynamic=False adapter/encoder, dynamic=True decoder)
  (c) CausalFettuccineWhisper Small (d=768, 12L, variable lengths 320..960, length-bucket-mult=16, dynamic=True)

Enforces Carbon T2-B1 guard: refuses BF16 + torch.compile on pre-Ampere GPUs (sm < 8.0, e.g. Turing 2080 Ti).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import WhisperConfig, WhisperForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import fettuccine_data as fd
from bit_experiments import fettuccine_whisper as fw


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_vram_gb(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    return round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 4)


def _reset_vram_stats(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _reset_compile_state(device: torch.device) -> None:
    dynamo = getattr(torch, "_dynamo", None)
    if dynamo is not None and hasattr(dynamo, "reset"):
        dynamo.reset()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _make_whisper_config(
    *,
    d_model: int,
    layers: int,
    heads: int,
    ffn_dim: int,
    vocab_size: int,
    max_source_positions: int,
    max_target_positions: int,
) -> WhisperConfig:
    cfg = WhisperConfig(
        vocab_size=vocab_size,
        num_mel_bins=80,
        encoder_layers=layers,
        encoder_attention_heads=heads,
        decoder_layers=layers,
        decoder_attention_heads=heads,
        encoder_ffn_dim=ffn_dim,
        decoder_ffn_dim=ffn_dim,
        d_model=d_model,
        max_source_positions=max_source_positions,
        max_target_positions=max_target_positions,
        pad_token_id=vocab_size - 2,
        bos_token_id=vocab_size - 1,
        eos_token_id=vocab_size - 2,
        decoder_start_token_id=vocab_size - 1,
        dropout=0.0,
        attention_dropout=0.0,
        activation_dropout=0.0,
    )
    cfg._attn_implementation = "sdpa"
    return cfg


def _seed_lora_b(model: torch.nn.Module, seed: int, std: float = 0.02) -> None:
    """Give LoRA B projections small deterministic nonzero weights so both A and B receive gradients."""
    gen = torch.Generator(device="cpu").manual_seed(seed + 1009)
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, (fw.LoRAProjection, cw.LoRAProjection)):
                w = torch.randn(mod.b.weight.shape, generator=gen, dtype=torch.float32) * std
                mod.b.weight.copy_(w.to(device=mod.b.weight.device, dtype=mod.b.weight.dtype))


def _trainable_named_params(model: torch.nn.Module) -> list[tuple[str, torch.nn.Parameter]]:
    return [(fd.clean_param_name(name), p) for name, p in model.named_parameters() if p.requires_grad]


def _make_offline_model(
    *,
    size: str,
    tiny: bool,
    seed: int,
    device: torch.device,
) -> tuple[fw.FettuccineWhisper, dict[str, Any]]:
    torch.manual_seed(seed)
    if tiny:
        if size == "small":
            d_model, layers, heads, ffn_dim = 64, 2, 4, 128
            widths = (64, 32, 16, 8)
        else:
            d_model, layers, heads, ffn_dim = 96, 3, 4, 192
            widths = (96, 48, 24, 12)
        vocab_size, base_src_pos, extend_pos, max_tgt = 256, 48, 64, 32
        in_channels = 512
        lora_rank = 4
    else:
        if size == "small":
            d_model, layers, heads, ffn_dim = 768, 12, 12, 3072
            widths = (768, 384, 192, 96)
        elif size == "medium":
            d_model, layers, heads, ffn_dim = 1024, 24, 16, 4096
            widths = (1024, 512, 256, 128)
        else:
            raise ValueError(f"Unsupported offline size: {size}")
        vocab_size, base_src_pos, extend_pos, max_tgt = 51864, 1500, 2560, 448
        in_channels = 512
        lora_rank = 16

    cfg = _make_whisper_config(
        d_model=d_model,
        layers=layers,
        heads=heads,
        ffn_dim=ffn_dim,
        vocab_size=vocab_size,
        max_source_positions=base_src_pos,
        max_target_positions=max_tgt,
    )
    backbone = WhisperForConditionalGeneration(cfg)
    model = fw.FettuccineWhisper(
        backbone,
        widths=widths,
        adapt_augment="off",
        in_channels=in_channels,
        lora_rank=lora_rank,
        lora_dropout=0.0,
        label_smoothing=0.05,
        aux_ctc_type="phoneme41",
        aux_ctc_weight=0.25,
        day_input_mode="shift_scale_ortho",
        day_ids=list(range(45)),
        day_identity_dropout=0.0,
        dataset_preset="t15",
        extend_encoder_positions=extend_pos,
        single_gelu=(size == "small"),
    )
    model.set_lora(True)
    _seed_lora_b(model, seed)
    model.to(device)
    meta = {
        "family": "FettuccineWhisper",
        "variant": size,
        "d_model": d_model,
        "layers": layers,
        "heads": heads,
        "in_channels": in_channels,
        "static_T": extend_pos,
        "widths": list(widths),
        "lora_rank": lora_rank,
        "single_gelu": size == "small",
        "vocab_size": vocab_size,
        "eos_token_id": int(cfg.eos_token_id),
        "prompt": [int(cfg.decoder_start_token_id), 10, 11],
        "expected_encoder_dynamic": False,
        "expected_decoder_dynamic": True,
    }
    return model, meta


def _make_causal_model(
    *,
    tiny: bool,
    seed: int,
    device: torch.device,
) -> tuple[cw.CausalFettuccineWhisper, dict[str, Any]]:
    torch.manual_seed(seed)
    if tiny:
        d_model, layers, heads, ffn_dim = 64, 2, 4, 128
        widths = (64, 32, 16, 8)
        vocab_size, max_src_pos, max_tgt = 256, 128, 32
        in_channels = 512
        lora_rank = 4
        len_lo, len_hi = 32, 96
    else:
        d_model, layers, heads, ffn_dim = 768, 12, 12, 3072
        widths = (768, 384, 192, 96)
        vocab_size, max_src_pos, max_tgt = 51864, 2560, 448
        in_channels = 512
        lora_rank = 16
        len_lo, len_hi = 320, 960

    cfg = _make_whisper_config(
        d_model=d_model,
        layers=layers,
        heads=heads,
        ffn_dim=ffn_dim,
        vocab_size=vocab_size,
        max_source_positions=max_src_pos,
        max_target_positions=max_tgt,
    )
    backbone = WhisperForConditionalGeneration(cfg)
    model = cw.CausalFettuccineWhisper(
        backbone,
        widths=widths,
        adapt_augment="off",
        in_channels=in_channels,
        chunk_bins=16,
        lookahead_bins=0,
        max_source_positions=max_src_pos,
        causal_unet=True,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln",
        lora_rank=lora_rank,
        lora_targets="attn",
        lora_dropout=0.0,
        aux_phoneme_ctc_weight=0.25,
        dataset_preset="t15",
        day_input_mode="shift_scale_ortho",
        day_ids=list(range(45)),
        day_identity_dropout=0.0,
        neural_entry_mode="single_gelu",
    )
    model.set_lora(True)
    _seed_lora_b(model, seed)
    model.to(device)
    meta = {
        "family": "CausalFettuccineWhisper",
        "variant": "small_varlen",
        "d_model": d_model,
        "layers": layers,
        "heads": heads,
        "in_channels": in_channels,
        "max_source_positions": max_src_pos,
        "varlen_range": [len_lo, len_hi],
        "widths": list(widths),
        "lora_rank": lora_rank,
        "unet_causal_mode": "frame_ln",
        "prefix_sink_bins": 4,
        "vocab_size": vocab_size,
        "eos_token_id": int(cfg.eos_token_id),
        "prompt": [int(cfg.decoder_start_token_id), 10, 11],
        "expected_encoder_dynamic": True,
        "expected_decoder_dynamic": True,
    }
    return model, meta


def _make_synthetic_offline_batches(
    *,
    num_batches: int,
    batch_size: int,
    in_channels: int,
    static_T: int,
    vocab_size: int,
    eos_id: int,
    seed: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed + 17)
    batches: list[dict[str, Any]] = []
    min_len = max(16, static_T // 4)
    max_len = min(static_T, max(min_len + 1, int(static_T * 0.85)))
    for _ in range(num_batches):
        trials = []
        targets = []
        ctc_targets = []
        day_ids = []
        for _b in range(batch_size):
            t_len = int(rng.integers(min_len, max_len + 1))
            x = torch.randn((t_len, in_channels), generator=gen, dtype=torch.float32).to(device)
            trials.append(x)
            n_tok = int(rng.integers(6, 16))
            toks = rng.integers(20, min(vocab_size - 10, 4000), size=n_tok).tolist() + [eos_id]
            targets.append(toks)
            n_ph = int(rng.integers(4, min(14, max(5, t_len // 4))))
            ctc_targets.append(rng.integers(1, 41, size=n_ph).tolist())
            day_ids.append(int(rng.integers(0, 45)))
        batches.append({
            "trials": trials,
            "targets": targets,
            "ctc_targets": ctc_targets,
            "day_ids": day_ids,
        })
    return batches


def _make_synthetic_causal_batches(
    *,
    num_batches: int,
    batch_size: int,
    length_bucket_mult: int,
    in_channels: int,
    len_lo: int,
    len_hi: int,
    vocab_size: int,
    eos_id: int,
    seed: int,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build synthetic variable-length T15 trials and batch via fd.iter_length_bucketed_batches."""
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed + 31)
    # Build enough pool items to span at least one full mega-bucket of size batch_size * mult.
    pool_size = max(num_batches * batch_size, batch_size * max(length_bucket_mult, 1))
    pool = []
    for _ in range(pool_size):
        t_len = int(rng.integers(len_lo, len_hi + 1))
        x = torch.randn((t_len, in_channels), generator=gen, dtype=torch.float32)
        n_tok = int(rng.integers(6, 16))
        toks = rng.integers(20, min(vocab_size - 10, 4000), size=n_tok).tolist() + [eos_id]
        n_char = int(rng.integers(4, min(14, max(5, t_len // 4))))
        char_ctc = rng.integers(1, 28, size=n_char).tolist()
        n_ph = int(rng.integers(4, min(14, max(5, t_len // 4))))
        ph_ctc = rng.integers(1, 41, size=n_ph).tolist()
        pool.append({
            "trial": x,
            "target": toks,
            "ctc": char_ctc,
            "phoneme": ph_ctc,
            "day_id": int(rng.integers(0, 45)),
            "length": t_len,
        })

    bucket_rng = np.random.default_rng(seed + 99)
    bucketed = list(
        fd.iter_length_bucketed_batches(
            pool,
            batch_size=batch_size,
            mult=length_bucket_mult,
            bucket_rng=bucket_rng,
            key_fn=lambda row: row["length"],
        )
    )
    # Cycle cleanly if num_batches > len(bucketed), preserving bucketed order.
    selected = [bucketed[i % len(bucketed)] for i in range(num_batches)]
    batches: list[dict[str, Any]] = []
    pad_waste_ratios = []
    max_lens = []
    for grp in selected:
        lens = [r["length"] for r in grp]
        max_l = max(lens)
        max_lens.append(max_l)
        pad_waste_ratios.append(1.0 - (sum(lens) / float(max_l * len(lens))))
        batches.append({
            "trials": [r["trial"].to(device) for r in grp],
            "targets": [r["target"] for r in grp],
            "ctc_targets": [r["ctc"] for r in grp],
            "phoneme_targets": [r["phoneme"] for r in grp],
            "day_ids": [r["day_id"] for r in grp],
        })
    stats = {
        "length_bucket_mult": int(length_bucket_mult),
        "pool_size": int(pool_size),
        "mean_padding_waste": round(float(statistics.mean(pad_waste_ratios)), 4),
        "distinct_batch_max_lengths": len(set(max_lens)),
        "sample_batch_max_lengths": max_lens[: min(8, len(max_lens))],
    }
    return batches, stats


def _forward_loss(model: torch.nn.Module, batch: dict[str, Any], prompt: list[int], device: torch.device) -> torch.Tensor:
    with fd.autocast(device):
        if isinstance(model, fw.FettuccineWhisper):
            return model.loss(
                batch["trials"],
                batch["targets"],
                prompt,
                day_ids=batch["day_ids"],
                ctc_targets=batch["ctc_targets"],
            )
        loss, _parts = model.loss_with_parts(
            batch["trials"],
            batch["targets"],
            prompt,
            ctc_targets=batch["ctc_targets"],
            phoneme_targets=batch["phoneme_targets"],
            day_ids=batch["day_ids"],
            apply_jitter=False,
            sync_parts=False,
        )
        return loss


def _verify_compiled_hooks(model: torch.nn.Module) -> dict[str, bool]:
    raw = getattr(model, "_orig_mod", model)
    if isinstance(raw, fw.FettuccineWhisper):
        hooks = {
            "_compiled_adapter_fn": "_compiled_adapter_fn" in raw.__dict__,
            "_compiled_fast_encoder": "_compiled_fast_encoder" in raw.__dict__,
            "_compiled_fast_decoder": "_compiled_fast_decoder" in raw.__dict__,
        }
    else:
        hooks = {
            "_compiled_adapter_fn": "_compiled_adapter_fn" in raw.__dict__,
            "_compiled_fast_enc_stack": "_compiled_fast_enc_stack" in raw.__dict__,
            "_compiled_fast_decoder": "_compiled_fast_decoder" in raw.__dict__,
        }
    clean_keys = all("_orig_mod" not in k for k in raw.state_dict().keys())
    hooks["clean_state_dict_keys"] = clean_keys
    return hooks


def _set_dropouts_eval(model: torch.nn.Module) -> list[tuple[torch.nn.Module, bool]]:
    saved: list[tuple[torch.nn.Module, bool]] = []
    for mod in model.modules():
        if isinstance(mod, (torch.nn.Dropout, torch.nn.Dropout1d, torch.nn.Dropout2d, torch.nn.Dropout3d)):
            saved.append((mod, mod.training))
            mod.eval()
    return saved


def _restore_dropouts(saved: list[tuple[torch.nn.Module, bool]]) -> None:
    for mod, was_training in saved:
        mod.train(was_training)


def _compare_parity(
    eager_model: torch.nn.Module,
    comp_model: torch.nn.Module,
    batch: dict[str, Any],
    prompt: list[int],
    device: torch.device,
) -> dict[str, Any]:
    eager_model.train()
    comp_model.train()
    saved_e = _set_dropouts_eval(eager_model)
    saved_c = _set_dropouts_eval(comp_model)
    eager_model.zero_grad(set_to_none=True)
    comp_model.zero_grad(set_to_none=True)

    try:
        _sync(device)
        eager_loss = _forward_loss(eager_model, batch, prompt, device)
        eager_loss.backward()
        _sync(device)

        comp_loss = _forward_loss(comp_model, batch, prompt, device)
        comp_loss.backward()
        _sync(device)
    finally:
        _restore_dropouts(saved_e)
        _restore_dropouts(saved_c)

    e_val = float(eager_loss.detach().float().item())
    c_val = float(comp_loss.detach().float().item())
    loss_finite = math.isfinite(e_val) and math.isfinite(c_val)
    loss_abs = abs(e_val - c_val)
    loss_rel = loss_abs / max(abs(e_val), 1e-8)

    eager_params = dict(_trainable_named_params(eager_model))
    comp_params = dict(_trainable_named_params(comp_model))
    if set(eager_params.keys()) != set(comp_params.keys()):
        raise RuntimeError("Trainable parameter key mismatch between eager and compiled models!")

    max_grad_abs = 0.0
    max_grad_rel = 0.0
    cos_sims: list[float] = []
    n_grad_params = 0
    all_grads_finite = True
    worst_param = ""

    for name, p_e in eager_params.items():
        p_c = comp_params[name]
        g_e, g_c = p_e.grad, p_c.grad
        if g_e is None and g_c is None:
            continue
        if (g_e is None) != (g_c is None):
            raise RuntimeError(f"Gradient presence mismatch on {name}")
        n_grad_params += 1
        ge_f = g_e.detach().float()
        gc_f = g_c.detach().float()
        if not (torch.isfinite(ge_f).all() and torch.isfinite(gc_f).all()):
            all_grads_finite = False
            continue
        diff = (ge_f - gc_f).abs()
        abs_err = float(diff.max().item())
        denom = float(ge_f.abs().max().item())
        rel_err = abs_err / max(denom, 1e-6)
        if abs_err > max_grad_abs:
            max_grad_abs = abs_err
            worst_param = name
        if rel_err > max_grad_rel:
            max_grad_rel = rel_err
        ge_norm = float(ge_f.norm().item())
        gc_norm = float(gc_f.norm().item())
        if ge_norm > 1e-7 and gc_norm > 1e-7:
            cos = float(F.cosine_similarity(ge_f.reshape(1, -1), gc_f.reshape(1, -1)).item())
            cos_sims.append(cos)

    min_cos = min(cos_sims) if cos_sims else 1.0
    med_cos = statistics.median(cos_sims) if cos_sims else 1.0

    # Strict parity assertions (fp32 on CPU vs bf16 on CUDA).
    if device.type == "cuda":
        loss_tol_abs, loss_tol_rel, cos_tol = 5e-2, 2e-2, 0.99
    else:
        loss_tol_abs, loss_tol_rel, cos_tol = 1e-4, 1e-4, 0.9999

    passed = (
        loss_finite
        and all_grads_finite
        and n_grad_params > 0
        and (loss_abs <= loss_tol_abs or loss_rel <= loss_tol_rel)
        and min_cos >= cos_tol
    )

    eager_model.zero_grad(set_to_none=True)
    comp_model.zero_grad(set_to_none=True)

    return {
        "passed": bool(passed),
        "loss_finite": bool(loss_finite),
        "all_grads_finite": bool(all_grads_finite),
        "eager_loss": round(e_val, 6),
        "compiled_loss": round(c_val, 6),
        "loss_abs_diff": float(f"{loss_abs:.3e}"),
        "loss_rel_diff": float(f"{loss_rel:.3e}"),
        "n_grad_params": int(n_grad_params),
        "max_grad_abs_diff": float(f"{max_grad_abs:.3e}"),
        "max_grad_rel_diff": float(f"{max_grad_rel:.3e}"),
        "worst_grad_param": worst_param,
        "median_grad_cos_sim": round(float(med_cos), 6),
        "min_grad_cos_sim": round(float(min_cos), 6),
        "tolerances": {
            "loss_abs": loss_tol_abs,
            "loss_rel": loss_tol_rel,
            "min_cos_sim": cos_tol,
        },
    }


def _make_optimizer(model: torch.nn.Module, device: torch.device) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    kwargs: dict[str, Any] = {"lr": 1e-4, "weight_decay": 0.01}
    if device.type == "cuda":
        kwargs["fused"] = True
    return torch.optim.AdamW(params, **kwargs)


def _time_steps(
    model: torch.nn.Module,
    batches: list[dict[str, Any]],
    prompt: list[int],
    device: torch.device,
    *,
    warmup_steps: int,
    bench_steps: int,
) -> dict[str, Any]:
    model.train()
    opt = _make_optimizer(model, device)

    _reset_vram_stats(device)
    t_warm0 = time.perf_counter()
    for step in range(warmup_steps):
        batch = batches[step % len(batches)]
        opt.zero_grad(set_to_none=True)
        loss = _forward_loss(model, batch, prompt, device)
        loss.backward()
        opt.step()
    _sync(device)
    warmup_s = time.perf_counter() - t_warm0

    step_times_ms: list[float] = []
    for step in range(bench_steps):
        batch = batches[(warmup_steps + step) % len(batches)]
        _sync(device)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = _forward_loss(model, batch, prompt, device)
        loss.backward()
        opt.step()
        _sync(device)
        step_times_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_gb = _peak_vram_gb(device)
    med_ms = statistics.median(step_times_ms)
    mean_ms = statistics.mean(step_times_ms)
    sorted_ms = sorted(step_times_ms)
    p90_ms = sorted_ms[min(len(sorted_ms) - 1, int(math.ceil(0.9 * len(sorted_ms))) - 1)]
    bsz = len(batches[0]["trials"])
    return {
        "warmup_total_s": round(warmup_s, 4),
        "median_step_ms": round(med_ms, 3),
        "mean_step_ms": round(mean_ms, 3),
        "p90_step_ms": round(p90_ms, 3),
        "samples_per_sec": round((bsz * 1000.0) / max(med_ms, 1e-6), 2),
        "peak_vram_gb": peak_gb,
        "step_times_ms": [round(x, 3) for x in step_times_ms],
    }


def _benchmark_one(
    name: str,
    model_builder,
    batch_builder,
    *,
    device: torch.device,
    compile_backend: str | None,
    warmup_steps: int,
    bench_steps: int,
) -> dict[str, Any]:
    _reset_compile_state(device)
    eager_model, meta = model_builder()
    batches, batch_meta = batch_builder(meta)
    prompt = meta["prompt"]

    comp_model = copy.deepcopy(eager_model)
    fd.compile_for_training(comp_model, backend=compile_backend)
    hooks = _verify_compiled_hooks(comp_model)
    if not all(hooks.values()):
        raise RuntimeError(f"[{name}] Missing compiled hooks or dirty state_dict: {hooks}")

    parity = _compare_parity(eager_model, comp_model, batches[0], prompt, device)
    if not parity["passed"]:
        raise RuntimeError(f"[{name}] Eager vs compiled parity FAILED: {json.dumps(parity)}")

    eager_timing = _time_steps(
        eager_model, batches, prompt, device, warmup_steps=warmup_steps, bench_steps=bench_steps
    )
    # Free eager model before steady-state compiled timing to keep peak VRAM clean.
    del eager_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    comp_timing = _time_steps(
        comp_model, batches, prompt, device, warmup_steps=warmup_steps, bench_steps=bench_steps
    )
    speedup = eager_timing["median_step_ms"] / max(comp_timing["median_step_ms"], 1e-6)

    del comp_model, batches
    _reset_compile_state(device)

    return {
        "name": name,
        "model": meta,
        "batch_meta": batch_meta,
        "compiled_hooks": hooks,
        "parity": parity,
        "eager": eager_timing,
        "compiled": comp_timing,
        "speedup": round(speedup, 4),
    }


def _render_markdown(report: dict[str, Any]) -> str:
    env = report["environment"]
    lines = [
        "# PyTorch 2.9.1 + `torch.compile` Benchmark (Synthetic T15 Geometry, Seed 42)",
        "",
        f"- **Timestamp (UTC):** {report['timestamp_utc']}",
        f"- **Scope:** `{report['scope']}` (`--val-only`, seed `{report['seed']}`, tiny=`{report['tiny']}`)",
        f"- **Host / Device:** `{env['hostname']}` / `{env['device_label']}` (`dtype={env['autocast_dtype']}`, `backend={env['compile_backend']}`)",
        f"- **Software:** `torch={env['torch_version']}` (`{env['torch_file']}`), `triton={env['triton_version']}`, `transformers={env['transformers_version']}`, `peft={env['peft_version']}`, `python={env['python_version']}`",
        "",
        "## Speedup & Memory Summary",
        "",
        "| Benchmark | Dynamic Policy (Enc / Dec) | Eager (ms/step) | Compiled (ms/step) | Speedup | Compile Warmup (s) | Peak VRAM Eager / Comp (GB) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for res in report["benchmarks"]:
        m = res["model"]
        dyn = f"`{m['expected_encoder_dynamic']}` / `{m['expected_decoder_dynamic']}`"
        e_vram = res["eager"]["peak_vram_gb"]
        c_vram = res["compiled"]["peak_vram_gb"]
        vram_s = f"{e_vram:.2f} / {c_vram:.2f}" if (e_vram is not None and c_vram is not None) else "CPU"
        lines.append(
            f"| `{res['name']}` | {dyn} | {res['eager']['median_step_ms']:.2f} | "
            f"{res['compiled']['median_step_ms']:.2f} | **{res['speedup']:.2f}x** | "
            f"{res['compiled']['warmup_total_s']:.2f} | {vram_s} |"
        )

    lines.extend([
        "",
        "## Eager vs Compiled Parity Verification",
        "",
        "| Benchmark | Pass | Eager Loss | Compiled Loss | Loss Abs / Rel Diff | Max Grad Abs Diff | Min / Med Grad Cos Sim | Grad Params |",
        "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for res in report["benchmarks"]:
        p = res["parity"]
        status = "PASS" if p["passed"] else "FAIL"
        lines.append(
            f"| `{res['name']}` | **{status}** | {p['eager_loss']:.6f} | {p['compiled_loss']:.6f} | "
            f"{p['loss_abs_diff']:.2e} / {p['loss_rel_diff']:.2e} | {p['max_grad_abs_diff']:.2e} | "
            f"{p['min_grad_cos_sim']:.6f} / {p['median_grad_cos_sim']:.6f} | {p['n_grad_params']} |"
        )

    lines.append("")
    return "\n".join(lines)


def _check_hardware_guard(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "hostname": platform.node(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torch_file": torch.__file__,
        "transformers_version": transformers.__version__,
    }
    try:
        import peft  # type: ignore
        info["peft_version"] = getattr(peft, "__version__", "unknown")
    except Exception:
        info["peft_version"] = "unavailable"
    try:
        import triton  # type: ignore
        info["triton_version"] = getattr(triton, "__version__", "unknown")
    except Exception:
        info["triton_version"] = "unavailable"

    if device.type == "cuda":
        major, minor = torch.cuda.get_device_capability(device)
        gpu_name = torch.cuda.get_device_name(device)
        total_gb = round(torch.cuda.get_device_properties(device).total_memory / (1024 ** 3), 2)
        info.update({
            "gpu_name": gpu_name,
            "compute_capability": f"sm_{major}{minor}",
            "vram_gb": total_gb,
            "cuda_version": torch.version.cuda,
            "device_label": f"{gpu_name} (sm_{major}{minor}, {total_gb} GB)",
            "autocast_dtype": "bfloat16",
        })
        # Carbon T2-B1 hard guard: NEVER run BF16 + torch.compile on Turing (sm_75, e.g. RTX 2080 Ti).
        if major < 8:
            raise RuntimeError(
                f"Carbon T2-B1 guard triggered: GPU {gpu_name} has compute capability sm_{major}{minor} (< sm_80). "
                "Refusing BF16 + torch.compile on pre-Ampere hardware!"
            )
    else:
        info.update({
            "gpu_name": None,
            "compute_capability": None,
            "vram_gb": None,
            "cuda_version": None,
            "device_label": f"CPU ({platform.machine()})",
            "autocast_dtype": "float32",
        })
    return info


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--tiny", action="store_true", help="Fast tiny-model CPU/GPU smoke test mode.")
    ap.add_argument("--val-only", action="store_true", default=True, help="Strictly synthetic/val-only (always enforced).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--length-bucket-mult", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=0, help="0 = auto (4 on GPU, 2 on --tiny).")
    ap.add_argument("--warmup-steps", type=int, default=0, help="0 = auto (3 on GPU, 1 on --tiny).")
    ap.add_argument("--bench-steps", type=int, default=0, help="0 = auto (10 on GPU, 2 on --tiny).")
    ap.add_argument("--compile-backend", choices=("auto", "inductor", "aot_eager", "eager"), default="auto")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "paper1" / "wer2_pt291_bench")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is unavailable")

    if args.compile_backend == "auto":
        compile_backend = None if device.type == "cuda" else "aot_eager"
    elif args.compile_backend == "inductor":
        compile_backend = None
    else:
        compile_backend = args.compile_backend

    batch_size = args.batch_size or (2 if args.tiny else 4)
    warmup_steps = args.warmup_steps or (1 if args.tiny else 4)
    bench_steps = args.bench_steps or (2 if args.tiny else 10)
    num_batches = warmup_steps + bench_steps

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    env_info = _check_hardware_guard(device)
    env_info["compile_backend"] = compile_backend or "inductor"

    print(
        f"[bench_pt291_compile] device={env_info['device_label']} "
        f"torch={env_info['torch_version']} triton={env_info['triton_version']} "
        f"backend={env_info['compile_backend']} tiny={args.tiny} seed={args.seed}"
    )

    benchmarks: list[dict[str, Any]] = []

    # (a) FettuccineWhisper Small (d=768, 12L, T=2560)
    benchmarks.append(
        _benchmark_one(
            "fettuccine_small_2560",
            lambda: _make_offline_model(size="small", tiny=args.tiny, seed=args.seed, device=device),
            lambda meta: (
                _make_synthetic_offline_batches(
                    num_batches=num_batches,
                    batch_size=batch_size,
                    in_channels=meta["in_channels"],
                    static_T=meta["static_T"],
                    vocab_size=meta["vocab_size"],
                    eos_id=meta["eos_token_id"],
                    seed=args.seed,
                    device=device,
                ),
                {"batch_size": batch_size, "static_T": meta["static_T"]},
            ),
            device=device,
            compile_backend=compile_backend,
            warmup_steps=warmup_steps,
            bench_steps=bench_steps,
        )
    )

    # (b) FettuccineWhisper Medium (d=1024, 24L, T=2560)
    # Use microbatch=2 for Medium on 16GB-class Ampere GPUs (e.g. RTX A4000) to avoid OOM while exercising full 24L T=2560.
    med_bsz = batch_size
    if device.type == "cuda" and not args.tiny and env_info["vram_gb"] is not None and env_info["vram_gb"] < 22.0:
        med_bsz = min(batch_size, 2)
    benchmarks.append(
        _benchmark_one(
            "fettuccine_medium_2560",
            lambda: _make_offline_model(size="medium", tiny=args.tiny, seed=args.seed, device=device),
            lambda meta: (
                _make_synthetic_offline_batches(
                    num_batches=num_batches,
                    batch_size=med_bsz,
                    in_channels=meta["in_channels"],
                    static_T=meta["static_T"],
                    vocab_size=meta["vocab_size"],
                    eos_id=meta["eos_token_id"],
                    seed=args.seed + 1,
                    device=device,
                ),
                {"batch_size": med_bsz, "static_T": meta["static_T"]},
            ),
            device=device,
            compile_backend=compile_backend,
            warmup_steps=warmup_steps,
            bench_steps=bench_steps,
        )
    )

    # (c) CausalFettuccineWhisper Small (d=768, 12L, variable lengths 320..960, length-bucket-mult=16)
    benchmarks.append(
        _benchmark_one(
            "causal_small_varlen",
            lambda: _make_causal_model(tiny=args.tiny, seed=args.seed, device=device),
            lambda meta: _make_synthetic_causal_batches(
                num_batches=num_batches,
                batch_size=batch_size,
                length_bucket_mult=args.length_bucket_mult,
                in_channels=meta["in_channels"],
                len_lo=meta["varlen_range"][0],
                len_hi=meta["varlen_range"][1],
                vocab_size=meta["vocab_size"],
                eos_id=meta["eos_token_id"],
                seed=args.seed + 2,
                device=device,
            ),
            device=device,
            compile_backend=compile_backend,
            warmup_steps=warmup_steps,
            bench_steps=bench_steps,
        )
    )

    report = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scope": "synthetic_t15_val_only",
        "val_only": True,
        "seed": int(args.seed),
        "tiny": bool(args.tiny),
        "length_bucket_mult": int(args.length_bucket_mult),
        "warmup_steps": int(warmup_steps),
        "bench_steps": int(bench_steps),
        "environment": env_info,
        "all_parity_passed": all(b["parity"]["passed"] for b in benchmarks),
        "benchmarks": benchmarks,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = "bench_pt291_compile_tiny" if args.tiny else "bench_pt291_compile"
    json_path = args.out_dir / f"{stem}.json"
    md_path = args.out_dir / f"{stem}.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    md_text = _render_markdown(report)
    md_path.write_text(md_text)

    print(md_text)
    print(f"Wrote {json_path} and {md_path}")
    return 0 if report["all_parity_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
