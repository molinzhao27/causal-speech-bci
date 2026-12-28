#!/usr/bin/env python3
"""Track 4.4: Zero-Label Unsupervised Block Adaptation on T15 days 39-44 (and days 0-38 control).

Strictly --val-only (BIT-test is never accessed or scored) and strictly ZERO validation labels
during all adaptation steps (references are read ONLY after decoding for metric computation).

Compares three zero-label adaptation families on frozen SIRLOIN (`soup3`):
  1. Target-block shrinkage moment matching (`InputRecalibration.match_moments`) across
     alpha in {0.25, 0.50, 0.75, 1.0}, in BOTH:
       - causal past-turn-only mode (strictly earlier unlabeled val turns 0..t-1 of that day/block)
       - offline unlabeled target-block mode (all unlabeled val turns of that day/block)
  2. Online causal turn-gated scaling (`causal_online_scaler.TurnGatedFixedMixScaler` +
     online CTC non-blank `detector_states`), strictly causal control.
  3. Confidence-gated unsupervised `ortho4x128` and `shift_scale_ortho4x128` self-training
     (reusing `unsupervised_lie_recal.Gate`), updating ONLY `model.pre_adapter` with strong
     L2 anchor to identity on high-confidence pseudo-labels, in BOTH causal and offline modes.

Exports `days39_44_adapted_candidates.json` (C32 candidates and forced C/bg scores by default,
with bidirectional F8 available only via --no-causal-only) ready for LM rescoring and Agent 1's combiner, plus `unsup_adapt_summary.json`
and `unsup_adapt_summary.md`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from bit_experiments.causal_online_scaler import TurnGatedFixedMixScaler, detector_states
from bit_experiments.textmetrics import normalize, word_errors


FLUSH_BINS = 24
BG_BINS = 64


def flush(xs: Sequence[torch.Tensor], capacity: int) -> list[torch.Tensor]:
    return [F.pad(x, (0, 0, 0, FLUSH_BINS))[:capacity] for x in xs]


def _select_encoder_rows(enc_out: Any, row_indices: Sequence[int], device: torch.device):
    idx_t = torch.tensor(list(row_indices), dtype=torch.long, device=device)
    sub = type(enc_out)(last_hidden_state=enc_out.last_hidden_state.index_select(0, idx_t))
    for tensor_attr in ("valid_lengths", "encoder_attention_mask", "window_offsets", "adapter_out", "ctc_logits", "inter_hidden"):
        val = getattr(enc_out, tensor_attr, None)
        if val is not None:
            sub.__dict__[tensor_attr] = val.index_select(0, idx_t)
    valid_cpu = getattr(enc_out, "valid_lengths_cpu", None)
    if valid_cpu is not None:
        sub.__dict__["valid_lengths_cpu"] = [valid_cpu[i] for i in row_indices]
    return sub


def vector_encode(model: Any, xs: Sequence[torch.Tensor], days: Sequence[int], *, bidirectional: bool = False):
    singleton = len(xs) == 1
    enc = model.encode(
        list(xs) + [xs[0][:1]] if singleton else list(xs),
        apply_jitter=False,
        day_ids=list(days) + [days[0]] if singleton else list(days),
        bidirectional=bidirectional,
    )
    return _select_encoder_rows(enc, [0], xs[0].device) if singleton else enc


def valid_hidden(encoder: Any, i: int, start: int = 0) -> torch.Tensor:
    return encoder.last_hidden_state[i : i + 1, start : encoder.valid_lengths_cpu[i]]


def native_beam(model: Any, tokenizer: Any, encoder: Any, width: int, limit: int, *, keep: int = 0):
    committed = [[] for _ in range(encoder.last_hidden_state.shape[0])]
    if width == 1:
        return model.streaming_greedy(encoder, tokenizer.prefix_tokens, committed, limit)
    return model.streaming_beam(
        encoder, tokenizer.prefix_tokens, committed, limit, beam_size=width, length_penalty=0.2, save_nbest=keep
    )


def eos_paths(decoded: Any, i: int, eos: int) -> list[tuple[int, ...]]:
    finished = decoded.nbest[i]
    if not finished or any(int(c["stop_token"]) != eos for c in finished):
        raise ValueError("Expected at least one EOS-finished beam path")
    return [tuple(c["tokens"]) for c in finished]


def text_of(tokenizer: Any, path: Sequence[int]) -> str:
    return normalize(tokenizer.decode(list(path), skip_special_tokens=True))


class ProjectedDecoder:
    """One unpadded encoder view with cached cross-attention KV and exact allowed-vocab forced scoring."""

    def __init__(self, model: Any, hidden: torch.Tensor):
        from transformers.cache_utils import DynamicCache

        self.hidden = hidden
        self.whisper = model.whisper
        self.decoder = self.whisper.model.decoder
        self.eos = int(self.whisper.config.eos_token_id)
        gen = self.whisper.generation_config
        self.forbidden = [t for t in (gen.suppress_tokens or ()) if 0 <= t < self.eos]
        self.initial = [t for t in (gen.begin_suppress_tokens or ()) if 0 <= t < self.eos]
        self.cross = DynamicCache()
        for i, layer in enumerate(self.decoder.layers):
            attn = layer.encoder_attn
            shape = (1, hidden.shape[1], attn.num_heads, attn.head_dim)
            key = attn.k_proj(hidden).reshape(shape).transpose(1, 2).contiguous()
            value = attn.v_proj(hidden).reshape(shape).transpose(1, 2).contiguous()
            self.cross.update(key, value, i)

    def decode(self, ids: torch.Tensor, self_cache: Any) -> torch.Tensor:
        from transformers.cache_utils import EncoderDecoderCache

        cache = EncoderDecoderCache(self_cache, self.cross)
        return self.decoder(
            input_ids=ids,
            encoder_hidden_states=self.hidden.expand(len(ids), -1, -1),
            past_key_values=cache,
            use_cache=True,
        ).last_hidden_state

    def sequence_scores(self, paths: Sequence[Sequence[int]], prompt: Sequence[int]) -> list[float]:
        from transformers.cache_utils import DynamicCache

        scores: list[float] = []
        eos = self.eos
        for start in range(0, len(paths), 4):
            batch = paths[start : start + 4]
            length = max(map(len, batch))
            ids = torch.tensor(
                [list(prompt) + list(p) + [eos] * (length - len(p)) for p in batch],
                device=self.hidden.device,
            )
            state = self.decode(ids, DynamicCache())[:, len(prompt) - 1 :]
            targets = torch.tensor(
                [list(p) + [eos] + [-100] * (length - len(p)) for p in batch],
                device=ids.device,
            )
            logits = self.whisper.proj_out(state)[..., : eos + 1].float().clone()
            if self.forbidden:
                logits[..., self.forbidden] = -torch.inf
            if self.initial:
                logits[:, 0, self.initial] = -torch.inf
            logp = logits.log_softmax(-1)
            nll = F.nll_loss(logp.transpose(1, 2), targets, ignore_index=-100, reduction="none")
            scores.extend((-nll.sum(1)).tolist())
        return scores


def _import_adapt_deps():
    """Lazy-import Whisper/SIRLOIN modules so pure helpers and --mode rescore-lms
    remain decoupled from transformers version requirements."""
    from bit_experiments import causal_fettuccine_whisper as cw
    from bit_experiments import fettuccine_data as fd
    from bit_experiments.fettuccine_whisper import InputRecalibration
    from bit_experiments.unsupervised_lie_recal import Gate

    return {
        "cw": cw,
        "fd": fd,
        "InputRecalibration": InputRecalibration,
        "Gate": Gate,
        "FLUSH_BINS": FLUSH_BINS,
        "flush": flush,
        "vector_encode": vector_encode,
        "BG_BINS": BG_BINS,
        "ProjectedDecoder": ProjectedDecoder,
        "eos_paths": eos_paths,
        "native_beam": native_beam,
        "text_of": text_of,
        "valid_hidden": valid_hidden,
    }


# ---------------------------------------------------------------------------
# Pure, unit-testable moment-matching & shrinkage utilities (ZERO labels)
# ---------------------------------------------------------------------------

def compute_frame_moments(trials: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-channel mean and population std across a list of [T, C] neural tensors."""
    if not trials:
        raise ValueError("Expected at least one neural trial tensor")
    cat = torch.cat([t.detach().to(dtype=torch.float64, device="cpu") for t in trials], dim=0)
    mean = cat.mean(dim=0)
    var = cat.var(dim=0, unbiased=False).clamp_min(0.0)
    return mean.to(torch.float32), var.sqrt().to(torch.float32)


BlockMoment = dict[int, torch.Tensor]


def build_train_references(
    train: Any, val: Any, days: Sequence[int],
) -> dict[int, tuple[BlockMoment, BlockMoment]]:
    """Snapshot frame-weighted train moments strictly before each validation block.

    Sweep train once in (day, block) order. A day with no eligible local
    block uses all earlier days. Never concatenate the multi-day fallback.
    """
    order = np.lexsort((train.blocks, train.days))
    cursor = 0
    history_n = 0
    history_sum = history_sq = 0
    references = {}
    for day in sorted(set(days)):
        local_n = 0
        local_sum = local_sq = 0
        means, stds = {}, {}
        for block in sorted({int(val.blocks[i]) for i in val.indices([day])}):
            while cursor < len(order):
                i = int(order[cursor])
                key = int(train.days[i]), int(train.blocks[i])
                if key >= (day, block):
                    break
                x = train.spikes(i).detach().cpu().double()
                total, squares = x.sum(0), x.square().sum(0)
                history_n += len(x)
                history_sum = history_sum + total
                history_sq = history_sq + squares
                if key[0] == day:
                    local_n += len(x)
                    local_sum = local_sum + total
                    local_sq = local_sq + squares
                cursor += 1
            if local_n:
                n, total, squares = local_n, local_sum, local_sq
            elif history_n:
                n, total, squares = history_n, history_sum, history_sq
            else:
                raise ValueError(f"No earlier training data for day {day}, block {block}")
            mean = total / n
            means[block] = mean.float()
            stds[block] = (squares / n - mean.square()).clamp_min(0).sqrt().float()
        references[day] = means, stds
    return references


def _block_reference(mean, std, block):
    """Resolve block snapshots or a fixed reference for single-reference callers."""
    if isinstance(mean, dict):
        return mean[int(block)], std[int(block)]
    return mean, std


def apply_shrinkage_moment_match(
    recal: Any,
    source_mean: torch.Tensor,
    source_std: torch.Tensor,
    ref_mean: torch.Tensor,
    ref_std: torch.Tensor,
    alpha: float,
) -> None:
    """Configure `InputRecalibration('closed_form_shift_scale')` with exact shrinkage alpha in [0, 1].

    Uses `recal.match_moments(source, target, k, shrinkage)` directly:
      - alpha == 0 -> exact identity (delta_gain = 0, bias = 0)
      - alpha == 1 -> exact target moment matching (shrinkage = 0)
      - 0 < alpha < 1 -> k = 1, shrinkage = (1 - alpha) / alpha so k / (k + shrinkage) == alpha.
    """
    if not (0.0 <= alpha <= 1.0) or not math.isfinite(alpha):
        raise ValueError(f"Expected alpha in [0, 1], got {alpha}")
    dev = recal.delta_gain.device
    src = (source_mean.to(device=dev, dtype=torch.float32), source_std.to(device=dev, dtype=torch.float32))
    tgt = (ref_mean.to(device=dev, dtype=torch.float32), ref_std.to(device=dev, dtype=torch.float32))
    if alpha == 0.0:
        recal.match_moments(src, tgt, k=0, shrinkage=1.0)
    elif alpha == 1.0:
        recal.match_moments(src, tgt, k=1, shrinkage=0.0)
    else:
        shrinkage = (1.0 - alpha) / alpha
        recal.match_moments(src, tgt, k=1, shrinkage=shrinkage)


def compute_shrinkage_affine(
    source_mean: torch.Tensor,
    source_std: torch.Tensor,
    ref_mean: torch.Tensor,
    ref_std: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact closed-form (gain, bias) matching `InputRecalibration.match_moments`."""
    if not (0.0 <= alpha <= 1.0) or not math.isfinite(alpha):
        raise ValueError(f"Expected alpha in [0, 1], got {alpha}")
    if alpha == 0.0:
        return torch.ones_like(ref_mean, dtype=torch.float32), torch.zeros_like(ref_mean, dtype=torch.float32)
    m = source_mean.to(torch.float32)
    s = source_std.to(torch.float32)
    rm = ref_mean.to(torch.float32)
    rs = ref_std.to(torch.float32)
    var = alpha * s.square() + (1.0 - alpha) * rs.square()
    gain = torch.where(var > 1e-12, rs / var.clamp_min(1e-12).sqrt(), torch.ones_like(rs))
    bias = rm - gain * (alpha * m + (1.0 - alpha) * rm)
    return gain, bias


def transform_with_shrinkage_moments(
    raw: torch.Tensor,
    source_mean: torch.Tensor,
    source_std: torch.Tensor,
    ref_mean: torch.Tensor,
    ref_std: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Pure functional shrinkage moment match matching `InputRecalibration.match_moments` bit-for-bit."""
    gain, bias = compute_shrinkage_affine(source_mean, source_std, ref_mean, ref_std, alpha)
    dt = torch.float64 if raw.dtype == torch.float64 else torch.float32
    y = raw.to(dt) * gain.to(device=raw.device, dtype=dt) + bias.to(device=raw.device, dtype=dt)
    return y.to(raw.dtype)


def _past_day_transform(trials, days, ref_mean, ref_std, *, alpha, tau_mu, tau_sigma):
    """One chronological pass. Reference moments must be from training only.

    Supply one fixed reference pair or dictionaries indexed by recording day.
    All statistics are updated *after* emitting the current turn.
    """
    previous = None
    count = 0
    result = []
    for raw, day in zip(trials, days, strict=True):
        day = int(day)
        if previous is not None and day < previous:
            raise ValueError("Expected chronological recording days")
        if day != previous:
            previous, count = day, 0
            rm, rs = (v[day] if isinstance(v, dict) else v for v in (ref_mean, ref_std))
            rm, rs = rm.detach().cpu().double(), rs.detach().cpu().double()
            total, squares = torch.zeros_like(rm), torch.zeros_like(rm)
        if not count:
            result.append(raw.clone())
        else:
            mean = total / count
            var = (squares / count - mean.square()).clamp_min(0)
            if alpha is not None:
                result.append(transform_with_shrinkage_moments(raw, mean, var.sqrt(), rm, rs, alpha))
            else:
                # RMS diagonal Mahalanobis distance across prior frames and
                # channels. D is about one under the reference distribution.
                ref_var = rs.square()
                distance = ((var + (mean - rm).square()) / ref_var.clamp_min(1e-12)).mean().sqrt()
                gate = ((distance - 1.05) / 0.60).clamp(0, 1)
                mu = rm + gate * count / (count + tau_mu) * (mean - rm)
                v = ref_var + gate * count / (count + tau_sigma) * (var - ref_var)
                gain = torch.where(ref_var > 1e-12, rs / v.clamp_min(1e-12).sqrt(), 1.)
                result.append(raw * gain.to(raw) + (rm - mu * gain).to(raw))
        frames = raw.detach().cpu().double()
        total += frames.sum(0)
        squares += frames.square().sum(0)
        count += len(raw)
    return result


def mm_causal_day(trials, days, ref_mean, ref_std, *, alpha=0.75):
    """Day-cumulative fixed-shrinkage input transform for Whisper or CTC."""
    return _past_day_transform(trials, days, ref_mean, ref_std, alpha=alpha, tau_mu=0, tau_sigma=0)


def causal_day_hierarchical_adapt(trials, days, ref_mean, ref_std, *, tau_mu=250, tau_sigma=1500):
    """Apply drift-gated, count-shrunk moments from earlier turns of the same day."""
    if min(tau_mu, tau_sigma) <= 0:
        raise ValueError("Expected positive moment shrinkage counts")
    return _past_day_transform(trials, days, ref_mean, ref_std, alpha=None, tau_mu=tau_mu, tau_sigma=tau_sigma)


def chronological_order(
    trial_indices: Sequence[int],
    blocks: Sequence[int] | np.ndarray,
    phys_trials: Sequence[int] | np.ndarray,
) -> list[int]:
    """Order validation trials within a day chronologically by (block, physical_trial, val_id)."""
    return sorted(trial_indices, key=lambda idx: (int(blocks[idx]), int(phys_trials[idx]), int(idx)))


# ---------------------------------------------------------------------------
# Model loading & C32 + F8 decoding with exact allowed-vocab forced scores
# ---------------------------------------------------------------------------

def load_soup3_model(
    checkpoint_dir: Path,
    device: torch.device,
    ckpt_name: str = "BEST.pt",
    backbone_dir: Path | None = None,
):
    deps = _import_adapt_deps()
    cw, fd = deps["cw"], deps["fd"]
    ckpt_path = checkpoint_dir / ckpt_name
    if not ckpt_path.exists():
        for fallback in ("BEST.pt", "FINAL_EMA.pt", "SOUP.pt", "LAST.pt"):
            if (checkpoint_dir / fallback).exists():
                ckpt_path = checkpoint_dir / fallback
                break
    info = fd.read_run_info(checkpoint_dir)
    ckpt, sha = fd.load_checkpoint(ckpt_path)
    state = ckpt["model"] if "model" in ckpt else ckpt["ema"]

    # Resolve backbone path cleanly (soup3 run.json may reference an archived /workspace path)
    resolved_backbone = backbone_dir
    if resolved_backbone is None:
        for cand in (
            checkpoint_dir / "backbone",
            checkpoint_dir.parent / "t15_all45_small_frontier_s42" / "backbone",
        ):
            if cand.is_dir():
                resolved_backbone = cand
                break

    if resolved_backbone is not None and resolved_backbone.is_dir():
        from transformers import WhisperForConditionalGeneration

        backbone = WhisperForConditionalGeneration.from_pretrained(resolved_backbone, local_files_only=True)
        tokenizer = cw.load_tokenizer(resolved_backbone)
        config = {**info.get("settings", {}), **info, **info.get("config", {})}
        widths = config.get("adapter_widths", config.get("widths", cw.WIDTHS))
        if isinstance(widths, str):
            widths = widths.split(",")
        widths = tuple(map(int, widths))
        model = cw.CausalFettuccineWhisper(
            backbone,
            widths=widths,
            adapt_augment=str(info.get("adapt_augment", "auto")),
            in_channels=int(info["in_channels"]),
            chunk_bins=int(info.get("chunk_bins", cw.QUANTUM_BINS)),
            lookahead_bins=info.get("lookahead_bins", 0),
            stop_mode=str(info.get("stop_mode", "eos")),
            wait_token_id=int(info.get("wait_token_id", cw.WHISPER_WAIT_ID)),
            max_source_positions=int(info.get("max_source_positions", 2560)),
            causal_unet=bool(info.get("causal_unet", True)),
            audio_rehearsal=False,
            day_ids=(
                info.get("manifest", {}).get("past", []) + info["extra_day_ids"]
                if info.get("extra_day_ids")
                else info.get("manifest", {}).get("past")
            ),
            **cw.architecture_options(config),
        )
        model.dataset = info["dataset"]
    else:
        model, tokenizer = cw.load_causal_model(checkpoint_dir)

    cw.restore(model, state)
    del ckpt, state
    model.configure("zero_shot", adapt_augment="off")
    model.to(device).eval()
    return model, tokenizer, info, sha


@torch.no_grad()
def decode_and_score_trials(
    model: Any,
    tokenizer: Any,
    raw_spikes: Sequence[torch.Tensor],
    days: Sequence[int],
    background: Any,
    *,
    c_beam: int = 32,
    f_beam: int = 8,
    max_tokens: int = 48,
    batch_size: int = 4,
    causal_only: bool = True,
) -> list[dict[str, Any]]:
    """Decode C paths and optionally run the explicitly bidirectional comparison.

    Strictly ZERO reference access inside this function!
    """
    deps = _import_adapt_deps()
    fd, flush, vector_encode = deps["fd"], deps["flush"], deps["vector_encode"]
    ProjectedDecoder, eos_paths, native_beam, text_of, valid_hidden = (
        deps["ProjectedDecoder"], deps["eos_paths"], deps["native_beam"], deps["text_of"], deps["valid_hidden"]
    )
    capacity = model.neural_capacity or 2556
    eos = int(model.whisper.config.eos_token_id)
    prompt = tokenizer.prefix_tokens
    device = next(model.parameters()).device
    outputs: list[dict[str, Any]] = []

    for start in range(0, len(raw_spikes), batch_size):
        chunk_raw = [x.to(device) for x in raw_spikes[start : start + batch_size]]
        chunk_days = [int(d) for d in days[start : start + batch_size]]
        xs = flush(chunk_raw, capacity)

        with fd.autocast(device):
            enc_c = vector_encode(model, xs, chunk_days, bidirectional=False)
            beam_c = native_beam(model, tokenizer, enc_c, c_beam, max_tokens, keep=c_beam)
            if not causal_only:
                enc_f = vector_encode(model, xs, chunk_days, bidirectional=True)
                beam_f = native_beam(model, tokenizer, enc_f, f_beam, max_tokens, keep=f_beam)
            ctc_lp, ctc_lens = model.ctc_log_probs(enc_c)

        for i in range(len(xs)):
            c_paths = eos_paths(beam_c, i, eos)
            f_paths = [] if causal_only else eos_paths(beam_f, i, eos)
            all_paths = list(dict.fromkeys(c_paths + f_paths))
            path_to_idx = {p: idx for idx, p in enumerate(all_paths)}

            with fd.autocast(device):
                dec_c = ProjectedDecoder(model, valid_hidden(enc_c, i))
                forced_c = dec_c.sequence_scores(all_paths, prompt)
                forced_f = []
                if not causal_only:
                    dec_f = ProjectedDecoder(model, valid_hidden(enc_f, i))
                    forced_f = dec_f.sequence_scores(all_paths, prompt)
                forced_bg = background.sequence_scores(all_paths, prompt)

            # Non-blank CTC confidence for downstream unsupervised gating (strictly reference-free)
            valid_t = int(ctc_lens[i].item())
            lp_i = ctc_lp[i, :valid_t]
            probs_i = lp_i.exp()
            non_blank = lp_i.argmax(-1) != 0
            if non_blank.any():
                ent = (probs_i * lp_i).sum(-1)
                ctc_conf = float(ent[non_blank].mean().item())
            else:
                ctc_conf = float("-inf")
            ctc_active = non_blank[: len(chunk_raw[i])].cpu().numpy().astype(bool)

            texts = [text_of(tokenizer, p) for p in all_paths]
            outputs.append(
                {
                    "tokens": [list(p) for p in all_paths],
                    "texts": texts,
                    "beam_C32": [path_to_idx[p] for p in c_paths],
                    "beam_F8": [path_to_idx[p] for p in f_paths],
                    "forced_C": [round(float(x), 5) for x in forced_c],
                    "forced_F": [round(float(x), 5) for x in forced_f],
                    "forced_bg": [round(float(x), 5) for x in forced_bg],
                    "c32_top1_text": texts[path_to_idx[c_paths[0]]] if c_paths else "",
                    "f8_top1_text": texts[path_to_idx[f_paths[0]]] if f_paths else "",
                    "ctc_confidence": ctc_conf,
                    "ctc_active_len": int(len(ctc_active)),
                    "_ctc_active": ctc_active,
                }
            )
    return outputs


def strip_private_fields(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]


# ---------------------------------------------------------------------------
# Arm 1: Target-block shrinkage moment matching (causal & offline)
# ---------------------------------------------------------------------------

def run_moment_matching_arm(
    model: Any,
    tokenizer: Any,
    day_trials_raw: Sequence[torch.Tensor],
    day_id: int,
    day_blocks: Sequence[int],
    ref_mean: torch.Tensor | BlockMoment,
    ref_std: torch.Tensor | BlockMoment,
    background: Any,
    *,
    alpha: float,
    mode: str,
    group_by_block: bool,
    c_beam: int,
    f_beam: int,
    max_tokens: int,
    causal_only: bool = True,
) -> list[dict[str, Any]]:
    """Run shrinkage moment matching on one day's chronologically ordered unlabeled trials."""
    if mode not in ("causal", "offline"):
        raise ValueError(f"Unknown moment matching mode {mode}")
    model.configure("closed_form_shift_scale", adapt_augment="off")
    model.eval()
    device = next(model.parameters()).device

    if mode == "offline":
        # Pool unlabeled source frames as before, but always use the target
        # block's eligible train reference even for day-wide matching.
        by_blk: dict[int, list[int]] = defaultdict(list)
        for idx, b in enumerate(day_blocks):
            by_blk[int(b)].append(idx)
        day_moments = compute_frame_moments(day_trials_raw)
        res = [None] * len(day_trials_raw)
        for block, idxs in by_blk.items():
            inputs = [day_trials_raw[j] for j in idxs]
            source = compute_frame_moments(inputs) if group_by_block and len(idxs) >= 3 else day_moments
            target = _block_reference(ref_mean, ref_std, block)
            apply_shrinkage_moment_match(model.pre_adapter, *source, *target, alpha)
            sub_out = decode_and_score_trials(
                model, tokenizer, inputs, [day_id] * len(inputs),
                background, c_beam=c_beam, f_beam=f_beam, causal_only=causal_only, max_tokens=max_tokens,
            )
            for j, row in zip(idxs, sub_out, strict=True):
                res[j] = row
    else:
        # Strictly causal: trial t uses ONLY unlabeled turns 0..t-1 (within block if group_by_block else within day)
        res = []
        past_by_key: dict[int, list[torch.Tensor]] = defaultdict(list)
        for idx, raw in enumerate(day_trials_raw):
            key = int(day_blocks[idx]) if group_by_block else -1
            past = past_by_key[key]
            target = _block_reference(ref_mean, ref_std, day_blocks[idx])
            if not past:
                apply_shrinkage_moment_match(model.pre_adapter, *target, *target, 0.0)
            else:
                src_mean, src_std = compute_frame_moments(past)
                # Effective shrinkage also scales smoothly with count of past turns if desired,
                # here using exact requested alpha for clear ablation against offline alpha
                apply_shrinkage_moment_match(model.pre_adapter, src_mean, src_std, *target, alpha)
            sub_out = decode_and_score_trials(
                model, tokenizer, [raw], [day_id],
                background, c_beam=c_beam, f_beam=f_beam, causal_only=causal_only, max_tokens=max_tokens, batch_size=1,
            )
            res.append(sub_out[0])
            past_by_key[key].append(raw)

    model.configure("zero_shot", adapt_augment="off")
    model.to(device).eval()
    return res


# ---------------------------------------------------------------------------
# Arm 2: Online Causal Turn-Gated Scaling (`causal_online_scaler.py`)
# ---------------------------------------------------------------------------

def run_online_turn_gated_arm(
    model: Any,
    tokenizer: Any,
    day_trials_raw: Sequence[torch.Tensor],
    day_id: int,
    ref_mean: torch.Tensor | BlockMoment,
    ref_std: torch.Tensor | BlockMoment,
    background: Any,
    *,
    day_blocks: Sequence[int],
    max_turns: int = 10,
    min_class_bins: int = 100,
    c_beam: int,
    f_beam: int,
    max_tokens: int,
    causal_only: bool = True,
) -> list[dict[str, Any]]:
    """Strictly causal online turn-gated scaler using past finalized turns only."""
    model.configure("zero_shot", adapt_augment="off")
    model.eval()
    res = []
    completed = []
    previous_block = None
    for raw, block in zip(day_trials_raw, day_blocks, strict=True):
        if block != previous_block:
            mean, std = _block_reference(ref_mean, ref_std, block)
            ref_mean_np = mean.detach().cpu().double().numpy()
            ref_std_np = std.detach().cpu().double().numpy()
            scaler = TurnGatedFixedMixScaler(
                n_channels=len(ref_mean_np), max_turns=max_turns, min_class_bins=min_class_bins,
                prior=(ref_mean_np, np.square(ref_std_np)),
            )
            # Rebase cold-start and sparse classes on the new prior without
            # losing day history or rerunning any past detector decisions.
            for frames, states in completed:
                scaler.finalize_turn(frames, states)
            previous_block = block
        raw_np = raw.detach().cpu().numpy().astype(np.float64)
        # Transform using frozen past-turn moments, then map back into /train day_input scale
        z = scaler.transform(raw_np)
        adapted_np = (ref_mean_np + ref_std_np * z).astype(np.float32)
        adapted_t = torch.from_numpy(adapted_np)
        out = decode_and_score_trials(
            model, tokenizer, [adapted_t], [day_id],
            background, c_beam=c_beam, f_beam=f_beam, causal_only=causal_only, max_tokens=max_tokens, batch_size=1,
        )[0]
        # Update scaler strictly AFTER decoding using online CTC non-blank activity
        states = detector_states(out["_ctc_active"], 4)
        scaler.finalize_turn(raw_np, states)
        completed.append((raw_np, states))
        res.append(out)
    return res


# ---------------------------------------------------------------------------
# Arm 3: Confidence-Gated Unsupervised ortho4x128 / shift_scale_ortho4x128 Self-Training
# ---------------------------------------------------------------------------

def _candidate_indices(row, causal_only):
    if not causal_only:
        return range(len(row["texts"]))
    if row.get("beam_F8") or row.get("f8_top1_text"):
        raise ValueError("F8 proposals are forbidden in causal-only mode")
    # Compact acoustic-only rows may omit beam metadata. Archived pools
    # always carry explicit path indices, including duplicate token paths.
    return dict.fromkeys(row.get("beam_C32", range(len(row["texts"]))))


def _acoustic_scores(row, *, causal_only, w_pass2, gamma_bg):
    groups: dict[str, list[tuple[float, float]]] = {}
    if causal_only:
        w_pass2 = 0.0
    for idx in _candidate_indices(row, causal_only):
        text = row["texts"][idx]
        if not text:
            continue
        a = row["forced_C"][idx]
        if w_pass2:
            a = (1.0 - w_pass2) * a + w_pass2 * row["forced_F"][idx]
        groups.setdefault(text, []).append((a, row["forced_bg"][idx]))
    scores = {}
    for text, pairs in groups.items():
        peak, bg = max(pairs, key=lambda pair: pair[0])
        scores[text] = peak + math.log(sum(math.exp(x - peak) for x, _ in pairs)) - gamma_bg * bg
    return scores


def _lm_score(text, scores, allow_missing_lm_penalty):
    if text in scores:
        if not math.isfinite(scores[text]):
            raise ValueError(f"Nonfinite LM score for candidate {text!r}")
        return scores[text]
    if not allow_missing_lm_penalty:
        raise KeyError(f"Missing LM score for candidate {text!r}")
    return -12.0 * max(1, len(text.split()))


def pick_unsupervised_pseudo_labels(
    decoded_rows: Sequence[dict[str, Any]],
    *,
    lm_scores_by_text: dict[str, float] | None = None,
    causal_only: bool = True,
    allow_missing_lm_penalty: bool = False,
    w_pass2: float = 0.25,
    gamma_bg: float = 0.22,
    lam_lm: float = 0.60,
    beta_word: float = -1.0,
) -> tuple[list[str], list[float]]:
    """Select top-1 unsupervised pseudo-labels and observable confidence scores (ZERO references!).

    Confidence combines posterior mass of the winning text with non-blank CTC confidence.
    """
    pseudo_texts: list[str] = []
    confidences: list[float] = []
    for row in decoded_rows:
        acoustic = _acoustic_scores(row, causal_only=causal_only, w_pass2=w_pass2, gamma_bg=gamma_bg)
        if not acoustic:
            pseudo_texts.append("")
            confidences.append(float("-inf"))
            continue

        scored: list[tuple[str, float]] = []
        for text, score in acoustic.items():
            if lm_scores_by_text is not None:
                lm = _lm_score(text, lm_scores_by_text, allow_missing_lm_penalty)
                score += lam_lm * lm + beta_word * len(text.split())
            scored.append((text, score))
        scored.sort(key=lambda kv: kv[1], reverse=True)
        best_text, best_score = scored[0]
        # Posterior probability of winning hypothesis
        masses = [math.exp(max(s - best_score, -80.0)) for _, s in scored]
        p_top1 = 1.0 / sum(masses)
        # Combine log(p_top1) and CTC frame confidence
        ctc_c = row.get("ctc_confidence", 0.0)
        conf = math.log(max(p_top1, 1e-6)) + (0.5 * ctc_c if math.isfinite(ctc_c) else -5.0)
        pseudo_texts.append(best_text)
        confidences.append(conf)
    return pseudo_texts, confidences


def fit_pre_adapter_unsup(
    model: Any,
    tokenizer: Any,
    support_spikes: Sequence[torch.Tensor],
    support_texts: Sequence[str],
    support_weights: Sequence[float],
    day_id: int,
    *,
    condition: str,
    steps: int = 20,
    lr: float = 1e-3,
    l2_anchor: float = 1e-2,
    batch_size: int = 4,
    seed: int = 42,
    init_shift_scale: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> dict[str, float]:
    """Optimize ONLY `model.pre_adapter` on confidence-gated pseudo-labels with strong L2 anchor to identity.

    All backbone weights (adapter, whisper encoder/decoder, LoRA, CTC heads, day_input) stay 100% frozen!
    """
    deps = _import_adapt_deps()
    cw, fd, flush = deps["cw"], deps["fd"], deps["flush"]
    device = next(model.parameters()).device
    model.configure(condition, adapt_augment="off")
    model.to(device)
    if init_shift_scale is not None and hasattr(model.pre_adapter, "delta_gain"):
        with torch.no_grad():
            model.pre_adapter.delta_gain.copy_(init_shift_scale[0].to(device))
            model.pre_adapter.bias.copy_(init_shift_scale[1].to(device))

    # Strict parameter freeze verification: ONLY pre_adapter parameters are trainable!
    trainable = [p for p in model.parameters() if p.requires_grad]
    pre_params = set(model.pre_adapter.parameters())
    assert trainable and all(p in pre_params for p in trainable), "Only model.pre_adapter may be trainable!"

    valid_items = [(x, t, float(w)) for x, t, w in zip(support_spikes, support_texts, support_weights, strict=True) if t.strip()]
    if not valid_items or steps <= 0:
        model.eval()
        return {"steps": 0, "n_support": len(valid_items), "final_loss": 0.0, "param_l2": 0.0}

    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    prompt = list(tokenizer.prefix_tokens)
    capacity = model.neural_capacity or 2556
    need_phonemes = (getattr(model, "phoneme_ctc_head", None) is not None) or (
        getattr(model, "inter_ctc_head", None) is not None
    )
    phoneme_enc = fd.phoneme_ctc_encoder() if need_phonemes else None
    model.train()  # note: configure() keeps adapter, whisper, ctc_head in eval() and augment off!

    final_loss = 0.0
    for _step in range(steps):
        pick = rng.choice(len(valid_items), size=min(batch_size, len(valid_items)), replace=False)
        xs = flush([valid_items[int(i)][0].to(device) for i in pick], capacity)
        texts = [valid_items[int(i)][1] for i in pick]
        targets = fd.tokenize(texts, tokenizer)
        ctc_targets = [cw.encode_ctc_text(t) for t in texts]
        phoneme_targets = [phoneme_enc(t) for t in texts] if phoneme_enc is not None else None
        opt.zero_grad(set_to_none=True)
        with fd.autocast(device):
            loss, _parts = model.loss_with_parts(
                xs,
                targets,
                prompt,
                ctc_targets=ctc_targets,
                phoneme_targets=phoneme_targets,
                day_ids=[day_id] * len(xs),
                lambda_ctc=0.3,
                apply_jitter=False,
            )
            anchor_pen = sum(p.float().square().sum() for p in trainable)
            total_loss = loss + l2_anchor * anchor_pen
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        final_loss = float(total_loss.detach().item())

    model.eval()
    param_l2 = float(math.sqrt(sum(float(p.detach().float().square().sum().item()) for p in trainable)))
    return {"steps": steps, "n_support": len(valid_items), "final_loss": round(final_loss, 4), "param_l2": round(param_l2, 4)}


def run_unsup_ortho_arm(
    model: Any,
    tokenizer: Any,
    day_trials_raw: Sequence[torch.Tensor],
    day_id: int,
    base_decoded: Sequence[dict[str, Any]],
    ref_mean: torch.Tensor | BlockMoment,
    ref_std: torch.Tensor | BlockMoment,
    background: Any,
    *,
    day_blocks: Sequence[int],
    causal_only: bool = True,
    allow_missing_lm_penalty: bool = False,
    condition: str,
    mode: str,
    gate_fraction: float,
    steps: int,
    lr: float,
    l2_anchor: float,
    warm_mm_alpha: float | None,
    lm_scores_by_text: dict[str, float] | None,
    c_beam: int,
    f_beam: int,
    max_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run confidence-gated unsupervised ortho4x128 / shift_scale_ortho4x128 self-training."""
    deps = _import_adapt_deps()
    Gate = deps["Gate"]
    if mode not in ("causal", "offline"):
        raise ValueError(f"Unknown mode {mode}")
    device = next(model.parameters()).device
    gate = Gate(mode="top", score="entropy", fraction=gate_fraction)
    pseudo_texts, confs = pick_unsupervised_pseudo_labels(
        base_decoded, lm_scores_by_text=lm_scores_by_text, causal_only=causal_only,
        allow_missing_lm_penalty=allow_missing_lm_penalty,
    )

    if mode == "offline":
        if warm_mm_alpha is not None and warm_mm_alpha > 0.0:
            src_mean, src_std = compute_frame_moments(day_trials_raw)
            inputs = [
                transform_with_shrinkage_moments(
                    x, src_mean, src_std, *_block_reference(ref_mean, ref_std, block), warm_mm_alpha
                )
                for x, block in zip(day_trials_raw, day_blocks, strict=True)
            ]
        else:
            inputs = list(day_trials_raw)

        gated_scores = [c if t.strip() else float("-inf") for c, t in zip(confs, pseudo_texts, strict=True)]
        sel_ids, sel_w = gate.select(gated_scores)
        fit_stats = fit_pre_adapter_unsup(
            model,
            tokenizer,
            [inputs[int(i)] for i in sel_ids],
            [pseudo_texts[int(i)] for i in sel_ids],
            sel_w.tolist(),
            day_id,
            condition=condition,
            steps=steps,
            lr=lr,
            l2_anchor=l2_anchor,
            seed=42 + day_id,
        )
        res = decode_and_score_trials(
            model, tokenizer, inputs, [day_id] * len(inputs),
            background, c_beam=c_beam, f_beam=f_beam, causal_only=causal_only, max_tokens=max_tokens,
        )
    else:
        # Strictly causal: to decode turn t, adapt ONLY on strictly earlier unlabeled turns 0..t-1!
        res = []
        fit_logs = []
        for idx, raw in enumerate(day_trials_raw):
            if idx < 2:
                # Too few past turns for rotation self-training; keep identity
                model.configure("zero_shot", adapt_augment="off")
                model.to(device).eval()
                out = decode_and_score_trials(
                    model, tokenizer, [raw], [day_id],
                    background, c_beam=c_beam, f_beam=f_beam, causal_only=causal_only, max_tokens=max_tokens, batch_size=1,
                )[0]
                res.append(out)
                continue

            past_raw = list(day_trials_raw[:idx])
            if warm_mm_alpha is not None and warm_mm_alpha > 0.0:
                src_mean, src_std = compute_frame_moments(past_raw)
                target = _block_reference(ref_mean, ref_std, day_blocks[idx])
                past_in = [transform_with_shrinkage_moments(x, src_mean, src_std, *target, warm_mm_alpha) for x in past_raw]
                cur_in = transform_with_shrinkage_moments(raw, src_mean, src_std, *target, warm_mm_alpha)
            else:
                past_in = past_raw
                cur_in = raw

            past_texts = pseudo_texts[:idx]
            past_confs = [c if t.strip() else float("-inf") for c, t in zip(confs[:idx], past_texts, strict=True)]
            sel_ids, sel_w = gate.select(past_confs)
            fstat = fit_pre_adapter_unsup(
                model,
                tokenizer,
                [past_in[int(i)] for i in sel_ids],
                [past_texts[int(i)] for i in sel_ids],
                sel_w.tolist(),
                day_id,
                condition=condition,
                steps=steps,
                lr=lr,
                l2_anchor=l2_anchor,
                seed=1000 * day_id + idx,
            )
            fit_logs.append(fstat)
            out = decode_and_score_trials(
                model, tokenizer, [cur_in], [day_id],
                background, c_beam=c_beam, f_beam=f_beam, causal_only=causal_only, max_tokens=max_tokens, batch_size=1,
            )[0]
            res.append(out)
        fit_stats = {
            "causal_updates": len(fit_logs),
            "mean_param_l2": round(float(np.mean([f["param_l2"] for f in fit_logs])) if fit_logs else 0.0, 4),
        }

    model.configure("zero_shot", adapt_augment="off")
    model.to(device).eval()
    return res, fit_stats


# ---------------------------------------------------------------------------
# Scoring helpers (strictly post-hoc after decoding)
# ---------------------------------------------------------------------------

def score_arm_predictions(
    arm_rows_by_id: dict[int, dict[str, Any]],
    refs_by_id: dict[int, str],
    days_by_id: dict[int, int],
    *,
    lm_scores_by_text: dict[str, float] | None = None,
    causal_only: bool = True,
    allow_missing_lm_penalty: bool = False,
    w_pass2: float = 0.25,
    gamma_bg: float = 0.22,
    lam_lm: float = 0.60,
    beta_word: float = -1.0,
) -> dict[str, Any]:
    """Score top-1, acoustic MAP, oracle and LM WER on the permitted candidate pool."""
    ids = sorted(arm_rows_by_id.keys())
    tot_words = 0
    ed_c32 = ed_f8 = ed_ac = ed_oracle = ed_lm_map = ed_lm_mbr = 0
    by_day: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    missing_lm_texts = 0

    for tid in ids:
        row = arm_rows_by_id[tid]
        ref = normalize(refs_by_id[tid])
        day = days_by_id[tid]
        n_w = len(ref.split())
        tot_words += n_w
        by_day[day]["words"] += n_w
        by_day[day]["trials"] += 1

        e_c = word_errors(ref, row["c32_top1_text"])[0]
        ed_c32 += e_c
        if not causal_only:
            ed_f8 += word_errors(ref, row["f8_top1_text"])[0]
        by_day[day]["c32_edits"] += e_c

        acoustic = _acoustic_scores(row, causal_only=causal_only, w_pass2=w_pass2, gamma_bg=gamma_bg)
        if not acoustic:
            ed_ac += n_w
            ed_oracle += n_w
            ed_lm_map += n_w
            ed_lm_mbr += n_w
            continue

        texts = list(acoustic)
        text_eds = [word_errors(ref, t)[0] for t in texts]
        orc = min(text_eds)
        ed_oracle += orc
        by_day[day]["oracle_edits"] += orc

        ac_scores = list(acoustic.values())
        lm_scores = []
        if lm_scores_by_text is not None:
            for t, ac_val in acoustic.items():
                lm_val = _lm_score(t, lm_scores_by_text, allow_missing_lm_penalty)
                missing_lm_texts += int(t not in lm_scores_by_text)
                lm_scores.append(ac_val + lam_lm * lm_val + beta_word * len(t.split()))

        e_ac = text_eds[int(np.argmax(ac_scores))]
        ed_ac += e_ac
        by_day[day]["ac_map_edits"] += e_ac

        if lm_scores_by_text is not None:
            sc_arr = np.array(lm_scores, dtype=np.float64)
            e_map = text_eds[int(np.argmax(sc_arr))]
            ed_lm_map += e_map
            by_day[day]["lm_map_edits"] += e_map

            # Word-edit MBR at T=1.0
            toks = [t.split() for t in texts]
            k = len(toks)
            dmat = np.zeros((k, k), dtype=np.float64)
            for i in range(k):
                for j in range(i + 1, k):
                    # Exact word Levenshtein
                    a_tok, b_tok = toks[i], toks[j]
                    prev_r = list(range(len(b_tok) + 1))
                    for x in a_tok:
                        cur_r = [prev_r[0] + 1]
                        for jj, y in enumerate(b_tok, 1):
                            cur_r.append(min(cur_r[-1] + 1, prev_r[jj] + 1, prev_r[jj - 1] + (x != y)))
                        prev_r = cur_r
                    dmat[i, j] = dmat[j, i] = prev_r[-1]
            mass = np.exp(np.maximum(sc_arr - sc_arr.max(), -80.0))
            mass /= mass.sum()
            risks = dmat @ mass
            best_mbr = min(range(k), key=lambda idx: (float(risks[idx]), float(-sc_arr[idx]), idx))
            e_mbr = text_eds[best_mbr]
            ed_lm_mbr += e_mbr
            by_day[day]["lm_mbr_edits"] += e_mbr

    out = {
        "trials": len(ids),
        "words": tot_words,
        "c32_top1_edits": ed_c32,
        "c32_top1_wer_pct": round(100.0 * ed_c32 / max(tot_words, 1), 3),
        "f8_top1_edits": None if causal_only else ed_f8,
        "f8_top1_wer_pct": None if causal_only else round(100.0 * ed_f8 / max(tot_words, 1), 3),
        "ac_map_edits": ed_ac,
        "ac_map_wer_pct": round(100.0 * ed_ac / max(tot_words, 1), 3),
        "oracle_edits": ed_oracle,
        "oracle_wer_pct": round(100.0 * ed_oracle / max(tot_words, 1), 3),
        "by_day": {str(d): dict(v) for d, v in sorted(by_day.items())},
    }
    if lm_scores_by_text is not None:
        out.update(
            {
                "lm_map_edits": ed_lm_map,
                "lm_map_wer_pct": round(100.0 * ed_lm_map / max(tot_words, 1), 3),
                "lm_mbr_edits": ed_lm_mbr,
                "lm_mbr_wer_pct": round(100.0 * ed_lm_mbr / max(tot_words, 1), 3),
                "missing_lm_texts": missing_lm_texts,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Rescoring stage (invoked under bit-lm5 to score ALL newly adapted candidates!)
# ---------------------------------------------------------------------------

def rescore_adapted_candidates_with_lms(
    adapted_json: Path,
    multilm_dir: Path,
    *,
    models_spec: str,
    device: str,
    batch_size: int,
    causal_only: bool = True,
    allow_missing_lm_penalty: bool = False,
) -> dict[str, Any]:
    """Score every unique candidate text in `days39_44_adapted_candidates.json` using BF16 LMs,
    updating exact end-to-end LM-rescored MAP & MBR WER for every adaptation arm."""
    import eval_surprisal_multilm as mlm

    payload = json.loads(adapted_json.read_text())
    unique_texts = sorted(
        {
            t
            for arm_trials in payload["arms"].values()
            for row in arm_trials.values()
            for idx in _candidate_indices(row, causal_only)
            if (t := row["texts"][idx])
        }
    )
    print(f"[rescore-adapted] {len(unique_texts)} unique texts across {len(payload['arms'])} adaptation arms", flush=True)

    # Start from any existing Wave-4 caches to avoid re-scoring already cached texts
    cache_dir = multilm_dir / "lm_caches"
    specs = mlm.parse_model_specs(models_spec.split(","))
    lm_text_scores: dict[str, dict[str, float]] = {}
    penalized: dict[str, list[str]] = {}

    for key, primary_id in specs:
        existing: dict[str, float] = {}
        wave4_cache = cache_dir / f"{key}.json"
        if wave4_cache.exists():
            existing = dict(json.loads(wave4_cache.read_text()).get("text_scores", {}))
        missing = [t for t in unique_texts if t not in existing]
        print(f"[rescore-adapted] {key}: {len(existing)} cached, {len(missing)} new texts to score", flush=True)
        if missing:
            candidates_ids = [primary_id, *mlm.FALLBACK_MODELS.get(key, ())]
            for mid in candidates_ids:
                try:
                    tmp_cache = cache_dir / f"{key}_adapted_extra.json"
                    res = mlm.score_hf_model_on_wave4(
                        key, mid, missing, ["the"], tmp_cache, device_str=device, batch_size=batch_size
                    )
                    existing.update(res["text_scores"])
                    break
                except Exception as exc:
                    print(f"[rescore-adapted] WARNING: {key}={mid} failed: {exc}", flush=True)
        penalized[key] = [t for t in unique_texts if t not in existing]
        if penalized[key] and not allow_missing_lm_penalty:
            raise KeyError(f"Missing LM score for {key} candidate {penalized[key][0]!r}")
        lm_text_scores[key] = {t: existing[t] for t in unique_texts if t in existing}

    # Build cross-family equal-weight ensemble score across all successfully scored LMs
    if len(lm_text_scores) >= 2:
        keys = sorted(lm_text_scores.keys())
        lm_text_scores["crossfamily_mean"] = {
            t: float(np.mean([_lm_score(t, lm_text_scores[k], allow_missing_lm_penalty) for k in keys]))
            for t in unique_texts
        }

    refs_by_id = {int(k): v for k, v in payload["references"].items()}
    days_by_id = {int(k): int(v) for k, v in payload["days"].items()}

    lm_eval_table: dict[str, dict[str, Any]] = {}
    for arm_name, arm_trials in payload["arms"].items():
        arm_by_id = {int(k): v for k, v in arm_trials.items()}
        lm_eval_table[arm_name] = {}
        for lm_key, tscores in lm_text_scores.items():
            lm_eval_table[arm_name][lm_key] = score_arm_predictions(
                arm_by_id, refs_by_id, days_by_id, lm_scores_by_text=tscores,
                causal_only=causal_only, allow_missing_lm_penalty=allow_missing_lm_penalty,
            )

    payload["lm_scores"] = {k: {t: round(v, 5) for t, v in d.items()} for k, d in lm_text_scores.items()}
    payload["lm_rescored_summary"] = lm_eval_table
    payload["lm_rescore_settings"] = dict(
        causal_only=causal_only, allow_missing_lm_penalty=allow_missing_lm_penalty, penalized_texts=penalized,
    )
    tmp = adapted_json.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, adapted_json)

    # Also write updated markdown report
    md_path = adapted_json.parent / "unsup_adapt_lm_rescored.md"
    lines = [
        "# Track 4.4: Zero-Label Unsupervised Block Adaptation (`days 39–44`) — End-to-End LM Rescored",
        "",
        f"- LMs evaluated `{sorted(lm_text_scores.keys())}`",
        "- C-only proposals and scores." if causal_only else "- Bidirectional F8 proposals and scores enabled.",
        f"- Missing LM scores penalized at −12 per word, by model `{ {k: len(v) for k, v in penalized.items()} }`"
        if any(penalized.values()) else "- Complete LM coverage.",
        "",
        "| Arm | Setting | C32 Top-1 | Oracle | Best LM Key | LM MAP Edits (WER) | LM MBR Edits (WER) | Day 39 | Day 41 | Day 43 |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for arm_name, by_lm in lm_eval_table.items():
        mode_tag = "Causal (past turns)" if "causal" in arm_name or "online" in arm_name else ("Baseline" if arm_name == "baseline_zero_shot" else "Offline (unlabeled block)")
        best_lm = min(by_lm.keys(), key=lambda k: by_lm[k]["lm_mbr_edits"])
        st = by_lm[best_lm]
        d39 = st["by_day"].get("39", {}).get("lm_mbr_edits", "—")
        d41 = st["by_day"].get("41", {}).get("lm_mbr_edits", "—")
        d43 = st["by_day"].get("43", {}).get("lm_mbr_edits", "—")
        lines.append(
            f"| `{arm_name}` | {mode_tag} | {st['c32_top1_edits']} ({st['c32_top1_wer_pct']:.2f}%) | "
            f"{st['oracle_edits']} ({st['oracle_wer_pct']:.2f}%) | `{best_lm}` | "
            f"{st['lm_map_edits']} ({st['lm_map_wer_pct']:.2f}%) | **{st['lm_mbr_edits']}** ({st['lm_mbr_wer_pct']:.2f}%) | "
            f"{d39} | {d41} | {d43} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines))
    return lm_eval_table


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

def select_pseudo_source(
    arms_output: dict[str, dict[int, dict[str, Any]]],
    base_by_id: dict[int, dict[str, Any]],
    mode: str,
    warm_a: float | None,
) -> dict[int, dict[str, Any]]:
    """Resolve the unsupervised pseudo-label source arm cleanly even when `warm_a is None`."""
    if warm_a is None:
        return base_by_id
    return arms_output.get(f"mm_{mode}_a{warm_a:g}", base_by_id)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val-only", action="store_true", required=True, help="Required: strictly lock BIT-test")
    p.add_argument("--mode", choices=("adapt", "rescore-lms"), default="adapt")
    p.add_argument("--cache", type=Path, default=ROOT / "data/processed/t15_b2t25_cache.h5")
    p.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=ROOT / "checkpoints/sirloin_v3_stationary_s2conv_t15aug_14ep_small_soup3",
    )
    p.add_argument("--ckpt-name", default="BEST.pt")
    p.add_argument("--backbone-dir", type=Path, default=None, help="Optional Whisper backbone directory override")
    p.add_argument("--wave4-json", type=Path, default=ROOT / "results/paper1/wave4_accuracy_ablations.json")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results/paper1/wer2_multilm_adapt")
    p.add_argument("--target-days", default="39,40,41,42,43,44")
    p.add_argument("--verify-days0-38", action="store_true", help="Verify best causal & offline arms on days 0-38 (zero regression check)")
    p.add_argument("--alphas", default="0.25,0.5,0.75,1.0")
    p.add_argument("--c-beam", type=int, default=32)
    p.add_argument("--f-beam", type=int, default=8)
    p.add_argument("--causal-only", action=argparse.BooleanOptionalAction, default=True,
                   help="Use only C hypotheses and scores. --no-causal-only enables bidirectional F8.")
    p.add_argument("--allow-missing-lm-penalty", action="store_true",
                   help="Explicitly substitute -12 per word for missing LM scores (default: raise).")
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--rescore-models", default="qwen35_2b=Qwen/Qwen3.5-2B-Base,qwen35_9b=Qwen/Qwen3.5-9B-Base,opt_6_7b=facebook/opt-6.7b,llama31_8b=NousResearch/Meta-Llama-3.1-8B,olmo2_7b=allenai/OLMo-2-1124-7B")
    p.add_argument("--batch-size", type=int, default=128)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.val_only:
        raise ValueError("BIT-test is strictly locked; --val-only is required")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    adapted_json = args.out_dir / "days39_44_adapted_candidates.json"
    scoring = dict(causal_only=args.causal_only, allow_missing_lm_penalty=args.allow_missing_lm_penalty)

    if args.mode == "rescore-lms":
        rescore_adapted_candidates_with_lms(
            adapted_json, args.out_dir, models_spec=args.rescore_models, device=args.device, batch_size=args.batch_size,
            **scoring,
        )
        return 0

    import h5py
    deps = _import_adapt_deps()
    fd, BG_BINS, ProjectedDecoder, vector_encode, valid_hidden = (
        deps["fd"], deps["BG_BINS"], deps["ProjectedDecoder"], deps["vector_encode"], deps["valid_hidden"]
    )

    target_days = sorted(int(x) for x in args.target_days.split(",") if x.strip())
    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    device = torch.device(args.device)

    search = dict(c_beam=args.c_beam, f_beam=args.f_beam, max_tokens=args.max_tokens, causal_only=args.causal_only)
    # Wave-4 Qwen2B LM lookup (ONLY text -> logprob, zero references!) for unsupervised pseudo-label ranking
    w8_text_lookup: dict[str, float] = {}
    if not args.wave4_json.is_file():
        raise ValueError("Causal adaptation requires Wave-4 physical trial metadata")
    w4 = json.loads(args.wave4_json.read_text())
    with h5py.File(args.cache, "r") as f:
        train = fd.CacheSplit(f, "train")
        val = fd.CacheSplit(f, "val")
        physical = fd.verified_t15_val_trials(val, w4)
        print(f"[adapt] Loading checkpoint from {args.checkpoint_dir} on {device}...", flush=True)
        model, tokenizer, info, ckpt_sha = load_soup3_model(
            args.checkpoint_dir, device, ckpt_name=args.ckpt_name, backbone_dir=args.backbone_dir
        )

        val.preload()
        for r, n in zip(w4["ledger"]["trials"], w4["nbest"]["trials"], strict=True):
            for j, lp in zip(n["lm_text"], n["w8"]["period"], strict=True):
                txt = r["text"][j]
                if txt:
                    w8_text_lookup[txt] = float(lp)

        bg_day = int(min(train.days.tolist()))

        # Compute frozen silence background decoder once (64 zero bins on earliest train day)
        with torch.no_grad(), fd.autocast(device):
            zeros = torch.zeros((BG_BINS, model.in_channels), device=device)
            bg_enc = vector_encode(model, [zeros], [bg_day], bidirectional=False)
            background = ProjectedDecoder(model, valid_hidden(bg_enc, 0))

        all_val_days = sorted(set(int(d) for d in val.days.tolist()))
        reference_days = target_days + ([d for d in all_val_days if d < 39] if args.verify_days0_38 else [])
        train_moments = build_train_references(train, val, reference_days)

        # Prepare target-day validation trials in exact chronological order
        target_by_day: dict[int, list[int]] = {}
        for d in target_days:
            v_idx = val.indices([d])
            target_by_day[d] = chronological_order(v_idx, val.blocks, physical)

        target_ids = [i for d in target_days for i in target_by_day[d]]
        days_target = {i: int(val.days[i]) for i in target_ids}

        arms_output: dict[str, dict[int, dict[str, Any]]] = {}
        arm_meta: dict[str, dict[str, Any]] = {}

        # 0. Baseline zero-shot (frozen soup3)
        print(f"[adapt] Running baseline_zero_shot on days {target_days} ({len(target_ids)} trials)...", flush=True)
        base_by_id: dict[int, dict[str, Any]] = {}
        for d in target_days:
            ids_d = target_by_day[d]
            raw_d = [val.spikes(i) for i in ids_d]
            out_d = decode_and_score_trials(
                model, tokenizer, raw_d, [d] * len(ids_d), background,
                **search,
            )
            for i, row in zip(ids_d, out_d, strict=True):
                # Validate baseline coverage before running expensive adaptation arms.
                for idx in _candidate_indices(row, args.causal_only):
                    text = row["texts"][idx]
                    if text:
                        _lm_score(text, w8_text_lookup, args.allow_missing_lm_penalty)
                base_by_id[i] = row
        arms_output["baseline_zero_shot"] = base_by_id
        arm_meta["baseline_zero_shot"] = {"setting": "baseline"}

        # 1. Arm 1: Target-block shrinkage moment matching (causal past-turn & offline unlabeled block)
        for mode, group_by_block in (("causal", True), ("causal", False), ("offline", True)):
            for alpha in alphas:
                suffix = "" if group_by_block else "_day"
                arm_name = f"mm_{mode}{suffix}_a{alpha:g}"
                print(f"[adapt] Running {arm_name}...", flush=True)
                out_map: dict[int, dict[str, Any]] = {}
                for d in target_days:
                    ids_d = target_by_day[d]
                    raw_d = [val.spikes(i) for i in ids_d]
                    blk_d = [int(val.blocks[i]) for i in ids_d]
                    ref_m, ref_s = train_moments[d]
                    out_d = run_moment_matching_arm(
                        model, tokenizer, raw_d, d, blk_d, ref_m, ref_s, background,
                        alpha=alpha, mode=mode, group_by_block=group_by_block,
                        **search,
                    )
                    for i, row in zip(ids_d, out_d, strict=True):
                        out_map[i] = row
                arms_output[arm_name] = out_map
                arm_meta[arm_name] = {"setting": mode, "alpha": alpha, "group_by_block": group_by_block}

        # Also test day-level offline moment matching at alpha=0.5 & 0.75 (in case multi-block days share drift)
        for alpha in (0.5, 0.75):
            arm_name = f"mm_offline_day_a{alpha:g}"
            print(f"[adapt] Running {arm_name}...", flush=True)
            out_map = {}
            for d in target_days:
                ids_d = target_by_day[d]
                raw_d = [val.spikes(i) for i in ids_d]
                blk_d = [int(val.blocks[i]) for i in ids_d]
                ref_m, ref_s = train_moments[d]
                out_d = run_moment_matching_arm(
                    model, tokenizer, raw_d, d, blk_d, ref_m, ref_s, background,
                    alpha=alpha, mode="offline", group_by_block=False,
                    **search,
                )
                for i, row in zip(ids_d, out_d, strict=True):
                    out_map[i] = row
            arms_output[arm_name] = out_map
            arm_meta[arm_name] = {"setting": "offline", "alpha": alpha, "group_by_block": False}

        # 2. Arm 2: Online causal turn-gated scaling (`causal_online_scaler.py`)
        print("[adapt] Running online_turn_gated_scaler (strictly causal)...", flush=True)
        online_map: dict[int, dict[str, Any]] = {}
        for d in target_days:
            ids_d = target_by_day[d]
            raw_d = [val.spikes(i) for i in ids_d]
            ref_m, ref_s = train_moments[d]
            out_d = run_online_turn_gated_arm(
                model, tokenizer, raw_d, d, ref_m, ref_s, background,
                day_blocks=[int(val.blocks[i]) for i in ids_d],
                **search,
            )
            for i, row in zip(ids_d, out_d, strict=True):
                online_map[i] = row
        arms_output["online_turn_gated_scaler"] = online_map
        arm_meta["online_turn_gated_scaler"] = {"setting": "causal"}

        # 3. Arm 3: Confidence-gated unsupervised ortho4x128 / shift_scale_ortho4x128 self-training
        ortho_specs = [
            ("unsup_ortho4x128_offline", "ortho4x128", "offline", 0.6, 20, 1e-3, 1e-2, None),
            ("unsup_ss_ortho4x128_offline", "shift_scale_ortho4x128", "offline", 0.6, 20, 1e-3, 1e-2, None),
            ("mm0.5_plus_unsup_ortho4x128_offline", "ortho4x128", "offline", 0.6, 20, 1e-3, 1e-2, 0.5),
            ("unsup_ss_ortho4x128_causal", "shift_scale_ortho4x128", "causal", 0.75, 15, 1e-3, 2e-2, None),
        ]
        for arm_name, cond, mode, frac, steps, lr, l2, warm_a in ortho_specs:
            print(f"[adapt] Running {arm_name} ({cond}, {mode})...", flush=True)
            out_map = {}
            fit_by_day = {}
            for d in target_days:
                ids_d = target_by_day[d]
                raw_d = [val.spikes(i) for i in ids_d]
                ref_m, ref_s = train_moments[d]
                # Use moment-matched decoded pseudo-labels if warm_a is set, else frozen baseline
                pseudo_src = select_pseudo_source(arms_output, base_by_id, mode, warm_a)
                pseudo_rows = [pseudo_src[i] for i in ids_d]
                out_d, fstats = run_unsup_ortho_arm(
                    model, tokenizer, raw_d, d, pseudo_rows, ref_m, ref_s, background,
                    condition=cond, mode=mode, gate_fraction=frac, steps=steps, lr=lr, l2_anchor=l2,
                    day_blocks=[int(val.blocks[i]) for i in ids_d],
                    warm_mm_alpha=warm_a, lm_scores_by_text=w8_text_lookup,
                    allow_missing_lm_penalty=args.allow_missing_lm_penalty,
                    **search,
                )
                fit_by_day[str(d)] = fstats
                for i, row in zip(ids_d, out_d, strict=True):
                    out_map[i] = row
            arms_output[arm_name] = out_map
            arm_meta[arm_name] = {
                "setting": mode, "condition": cond, "gate_fraction": frac,
                "steps": steps, "lr": lr, "l2_anchor": l2, "warm_mm_alpha": warm_a,
                "fit_by_day": fit_by_day,
            }

        # Score all target-day arms (post-hoc)
        refs_target = {i: val.reference(i) for i in target_ids}
        summary_arms = {}
        for arm_name, arm_by_id in arms_output.items():
            st = score_arm_predictions(
                arm_by_id, refs_target, days_target, lm_scores_by_text=w8_text_lookup, **scoring,
            )
            summary_arms[arm_name] = {**arm_meta[arm_name], **st}

        # Pick best causal arm and best offline arm (by C32 top-1 + oracle) for zero-regression check on days 0-38
        days0_38_check = {}
        if args.verify_days0_38:
            early_days = [d for d in all_val_days if d < 39]
            early_ids = [i for d in early_days for i in chronological_order(val.indices([d]), val.blocks, physical)]
            refs_early = {i: val.reference(i) for i in early_ids}
            days_early = {i: int(val.days[i]) for i in early_ids}

            best_causal_arm = min(
                [k for k in arms_output if k.startswith("mm_causal_")],
                key=lambda k: (summary_arms[k]["c32_top1_edits"], summary_arms[k]["oracle_edits"]),
            )
            best_offline_arm = min(
                [k for k in arms_output if k.startswith("mm_offline_a")],
                key=lambda k: (summary_arms[k]["c32_top1_edits"], summary_arms[k]["oracle_edits"]),
            )
            print(
                f"[adapt] Zero-regression check on days 0-38 ({len(early_ids)} trials) for "
                f"baseline, {best_causal_arm}, {best_offline_arm} (C8 fast check)...",
                flush=True,
            )
            for tag, mode, alpha in [
                ("baseline_zero_shot", "baseline", 0.0),
                (best_causal_arm, "causal", arm_meta[best_causal_arm]["alpha"]),
                (best_offline_arm, "offline", arm_meta[best_offline_arm]["alpha"]),
            ]:
                out_early: dict[int, dict[str, Any]] = {}
                for d in early_days:
                    ids_d = chronological_order(val.indices([d]), val.blocks, physical)
                    raw_d = [val.spikes(i) for i in ids_d]
                    blk_d = [int(val.blocks[i]) for i in ids_d]
                    ref_m, ref_s = train_moments[d]
                    if mode == "baseline":
                        out_d = decode_and_score_trials(
                            model, tokenizer, raw_d, [d] * len(ids_d), background,
                            c_beam=8, f_beam=8, max_tokens=args.max_tokens, causal_only=args.causal_only,
                        )
                    else:
                        out_d = run_moment_matching_arm(
                            model, tokenizer, raw_d, d, blk_d, ref_m, ref_s, background,
                            alpha=alpha, mode=mode, group_by_block=arm_meta[tag]["group_by_block"],
                            c_beam=8, f_beam=8, max_tokens=args.max_tokens, causal_only=args.causal_only,
                        )
                    for i, row in zip(ids_d, out_d, strict=True):
                        out_early[i] = row
                days0_38_check[tag] = score_arm_predictions(
                    out_early, refs_early, days_early, lm_scores_by_text=w8_text_lookup, **scoring,
                )

    # Save full adapted days 39-44 candidate pools for downstream LM rescoring & Agent 1's combiner
    adapted_payload = {
        "schema_version": 1,
        "val_only": True,
        **scoring,
        "train_reference": "strictly earlier same-day blocks, else strictly earlier days",
        "checkpoint_dir": str(args.checkpoint_dir),
        "checkpoint_sha256": ckpt_sha,
        "target_days": target_days,
        "c_beam": args.c_beam,
        "f_beam": 0 if args.causal_only else args.f_beam,
        "references": {str(k): v for k, v in refs_target.items()},
        "days": {str(k): v for k, v in days_target.items()},
        "arms": {
            arm_name: {str(tid): {k: v for k, v in row.items() if not k.startswith("_")} for tid, row in arm_by_id.items()}
            for arm_name, arm_by_id in arms_output.items()
        },
    }
    tmp = adapted_json.with_suffix(".tmp")
    tmp.write_text(json.dumps(adapted_payload))
    os.replace(tmp, adapted_json)

    summary_payload = {
        "val_only": True,
        **scoring,
        "train_reference": "strictly earlier same-day blocks, else strictly earlier days",
        "checkpoint_dir": str(args.checkpoint_dir),
        "checkpoint_sha256": ckpt_sha,
        "target_days": target_days,
        "arms": summary_arms,
        "days0_38_zero_regression_check": days0_38_check,
    }
    (args.out_dir / "unsup_adapt_summary.json").write_text(json.dumps(summary_payload, indent=2))
    write_adapt_markdown(summary_payload, args.out_dir / "unsup_adapt_summary.md")

    print("\n=== Track 4.4 Unsupervised Adaptation Summary (days 39-44) ===", flush=True)
    for name, st in summary_arms.items():
        print(
            f"  {name:38s} [{st['setting']:8s}]: C32={st['c32_top1_edits']:2d} ({st['c32_top1_wer_pct']:.2f}%) | "
            f"acMAP={st['ac_map_edits']:2d} | Oracle={st['oracle_edits']:2d} ({st['oracle_wer_pct']:.2f}%)",
            flush=True,
        )
    return 0


def write_adapt_markdown(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# Track 4.4: Zero-Label Unsupervised Block Adaptation (`days 39–44`)",
        "",
        "- Adaptation uses no validation labels. Past-turn arms use only completed turns. Offline arms may use the full block or day.",
        "- Training references use earlier same-day blocks, falling back to earlier days.",
        "- C-only proposals and scores." if summary["causal_only"] else "- Bidirectional F8 proposals and scores enabled.",
        "- Missing LM scores incur −12 per word." if summary["allow_missing_lm_penalty"] else "- Complete LM coverage required.",
        "",
        "| Arm | Regime | C32 Top-1 (WER) | F8 Top-1 | Ac-MAP | Pool Oracle (WER) | Day 39 | Day 41 | Day 43 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, st in summary["arms"].items():
        f8 = st["f8_top1_edits"] if st["f8_top1_edits"] is not None else "—"
        d39 = st["by_day"].get("39", {}).get("c32_edits", "—")
        d41 = st["by_day"].get("41", {}).get("c32_edits", "—")
        d43 = st["by_day"].get("43", {}).get("c32_edits", "—")
        lines.append(
            f"| `{name}` | {st['setting']} | **{st['c32_top1_edits']}** ({st['c32_top1_wer_pct']:.2f}%) | "
            f"{f8} | {st['ac_map_edits']} | **{st['oracle_edits']}** ({st['oracle_wer_pct']:.2f}%) | "
            f"{d39} | {d41} | {d43} |"
        )
    if summary.get("days0_38_zero_regression_check"):
        lines.extend(
            [
                "",
                "## Zero-Regression Control on `days 0–38` (`629` trials)",
                "",
                "| Arm | C8 Top-1 (WER) | Ac-MAP | Pool Oracle |",
                "|---|---:|---:|---:|",
            ]
        )
        for name, st in summary["days0_38_zero_regression_check"].items():
            lines.append(
                f"| `{name}` | {st['c32_top1_edits']} ({st['c32_top1_wer_pct']:.2f}%) | "
                f"{st['ac_map_edits']} | {st['oracle_edits']} |"
            )
    lines.append("")
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    raise SystemExit(main())
