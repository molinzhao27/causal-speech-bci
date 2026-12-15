#!/usr/bin/env python
"""Frozen-Whisper Adapter-Only & Joint SIRLOIN Synthetic Killer Runner.

Strictly ``--val-only`` (refuses ``--split test`` and never opens ``/test``).

Tests whether compositional synthetic neural data fixes input-side ``A(X)`` limitations
beyond Clean-Audio Rehearsal by freezing 100% of Whisper encoder/decoder/LoRA/lm_head/
LayerNorm/prefix_sink/mode_embedding/CTC heads (default ``--freeze-whisper-backbone``)
or training jointly (``--unfreeze-all``), mixing real ``/train`` trials with matched
``real`` / ``deranged`` / ``synthetic`` arms from the identical base checkpoint, and
auditing per-stratum WER, false target-word substitutions, and cross-arm paired CIs.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import h5py
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import fettuccine_data as fd
from bit_experiments.compositional_synth import (
    SyntheticRecord,
    filter_hidden_trials,
    load_synthetic_bank,
    normalize_words,
    partition_word_strata,
)
from bit_experiments.textmetrics import (
    align_ref_words_full,
    aligned_indices,
    cer,
    normalize,
    wer,
    word_errors,
)
from run_synth_killer_gru import (
    ResilientPhonemeCodec,
    load_word_list,
    paired_ratio_bootstrap,
)

FRONTEND_PARAM_PREFIXES: tuple[str, ...] = ("adapter.", "day_input.")
SIRLOIN_ARMS: tuple[str, ...] = ("real", "deranged", "synthetic")


def _words_sha256(words: Iterable[str]) -> str:
    norm = sorted({tok for w in words for tok in normalize_words(str(w))})
    return hashlib.sha256(json.dumps(norm, separators=(",", ":")).encode("utf-8")).hexdigest()


def apply_backbone_freeze(model: torch.nn.Module, freeze_whisper: bool = True) -> dict[str, Any]:
    """Freeze 100% of non-frontend weights when ``freeze_whisper=True``.

    Leaves ONLY neural frontend parameters (``adapter.*`` + ``day_input.*``) trainable when
    ``freeze_whisper=True``, freezing all Whisper encoder/decoder/LayerNorm/LoRA/proj_out,
    ``prefix_sink``, ``mode_embedding``, and auxiliary CTC heads.
    When ``freeze_whisper=False``, enables standard SIRLOIN joint training parameters.
    """
    raw = getattr(model, "_orig_mod", model)
    if freeze_whisper:
        # Ensure condition is finetune so adapter/day_input stay in train mode during training.
        if hasattr(raw, "configure"):
            raw.configure("fettuccine_finetune", "auto")
        for param in raw.parameters():
            param.requires_grad_(False)
        for raw_name, param in raw.named_parameters():
            name = fd.clean_param_name(raw_name)
            if name.startswith(FRONTEND_PARAM_PREFIXES):
                param.requires_grad_(True)
        if hasattr(raw, "whisper"):
            raw.whisper.eval()
    else:
        if hasattr(raw, "configure"):
            raw.configure("fettuccine_finetune", "auto")
        for raw_name, param in raw.named_parameters():
            name = fd.clean_param_name(raw_name)
            if name.startswith(FRONTEND_PARAM_PREFIXES):
                param.requires_grad_(True)

    trainable_params = 0
    frozen_params = 0
    trainable_tensors = 0
    frozen_tensors = 0
    frontend_trainable_params = 0
    non_frontend_trainable_params = 0
    whisper_trainable_params = 0
    whisper_frozen_params = 0

    for raw_name, param in raw.named_parameters():
        name = fd.clean_param_name(raw_name)
        n = int(param.numel())
        is_frontend = name.startswith(FRONTEND_PARAM_PREFIXES)
        if param.requires_grad:
            trainable_params += n
            trainable_tensors += 1
            if is_frontend:
                frontend_trainable_params += n
            else:
                non_frontend_trainable_params += n
            if name.startswith("whisper."):
                whisper_trainable_params += n
        else:
            frozen_params += n
            frozen_tensors += 1
            if name.startswith("whisper."):
                whisper_frozen_params += n

    if frontend_trainable_params == 0:
        raise ValueError(
            "apply_backbone_freeze found zero trainable neural frontend parameters "
            f"(expected prefixes {FRONTEND_PARAM_PREFIXES})"
        )
    if freeze_whisper and (whisper_trainable_params != 0 or non_frontend_trainable_params != 0):
        raise RuntimeError(
            "Backbone freeze invariant violated: "
            f"whisper_trainable_params={whisper_trainable_params}, "
            f"non_frontend_trainable_params={non_frontend_trainable_params}"
        )

    return {
        "freeze_whisper": bool(freeze_whisper),
        "trainable_params": trainable_params,
        "frozen_params": frozen_params,
        "total_params": trainable_params + frozen_params,
        "trainable_tensors": trainable_tensors,
        "frozen_tensors": frozen_tensors,
        "frontend_trainable_params": frontend_trainable_params,
        "non_frontend_trainable_params": non_frontend_trainable_params,
        "whisper_trainable_params": whisper_trainable_params,
        "whisper_frozen_params": whisper_frozen_params,
    }


def count_false_target_substitutions(
    refs: Sequence[str],
    hyps: Sequence[str],
    target_words: Iterable[str],
) -> dict[str, Any]:
    """Count false substitutions and insertions into ``target_words`` using ``align_ref_words_full``.

    A false target substitution occurs when a hypothesis aligns a word in ``target_words``
    against a different reference word (``op == "sub"`` and ``hyp_w in target_set``).
    A false target insertion occurs when an inserted hypothesis word is in ``target_set``.
    """
    if len(refs) != len(hyps):
        raise ValueError(f"Expected equal refs and hyps lengths, got {len(refs)} vs {len(hyps)}")

    target_set = {tok for w in target_words for tok in normalize_words(str(w))}
    target_ref_count = 0
    true_hits = 0
    target_misses = 0
    false_substitutions = 0
    false_insertions = 0
    total_ref_words = 0
    total_hyp_words = 0
    per_trial_false: list[int] = []
    per_trial_ref_words: list[int] = []

    for ref, hyp in zip(refs, hyps, strict=True):
        r_words = normalize(ref).split()
        h_words = normalize(hyp).split()
        ops, n_insertions = align_ref_words_full(ref, hyp)
        trial_false = 0

        for ref_w, op, hyp_w in ops:
            total_ref_words += 1
            if ref_w in target_set:
                target_ref_count += 1
                if op == "ok":
                    true_hits += 1
                else:
                    target_misses += 1
            if op == "sub" and hyp_w is not None and hyp_w in target_set and hyp_w != ref_w:
                false_substitutions += 1
                trial_false += 1

        if n_insertions > 0 and target_set:
            for i, j in aligned_indices(r_words, h_words):
                if i is None and j is not None and h_words[j] in target_set:
                    false_insertions += 1
                    trial_false += 1

        total_hyp_words += len(h_words)
        per_trial_false.append(trial_false)
        per_trial_ref_words.append(len(r_words))

    false_total = false_substitutions + false_insertions
    return {
        "target_word_count": len(target_set),
        "target_ref_count": target_ref_count,
        "true_hits": true_hits,
        "target_misses": target_misses,
        "false_substitutions": false_substitutions,
        "false_insertions": false_insertions,
        "false_total": false_total,
        "total_ref_words": total_ref_words,
        "total_hyp_words": total_hyp_words,
        "false_target_sub_rate": float(false_total / max(total_ref_words, 1)),
        "false_rate_per_hyp_word": float(false_total / max(total_hyp_words, 1)),
        "false_rate_per_trial": float(false_total / max(len(refs), 1)),
        "target_recall": (float(true_hits / target_ref_count) if target_ref_count > 0 else None),
        "target_precision": (
            float(true_hits / (true_hits + false_total)) if (true_hits + false_total) > 0 else None
        ),
        "per_trial_false": per_trial_false,
        "per_trial_ref_words": per_trial_ref_words,
    }


def _resolve_checkpoint(checkpoint_path: Path) -> tuple[Path, Path]:
    """Resolve ``(run_dir, ckpt_file)`` from either a checkpoint directory (requiring BEST.pt) or an explicit ``.pt`` file."""
    p = Path(checkpoint_path)
    if p.is_file():
        return p.parent, p
    if p.is_dir():
        cand = p / "BEST.pt"
        if cand.is_file():
            return p, cand
        raise FileNotFoundError(
            f"No BEST.pt found in checkpoint directory {p} (pass an explicit .pt path to load LAST.pt)"
        )
    raise FileNotFoundError(f"Checkpoint path does not exist: {p}")


def _extract_checkpoint_state(ckpt_data: dict[str, Any], ckpt_file: Path) -> tuple[dict[str, torch.Tensor], str]:
    """Explicitly prefer ``'model'`` state dict key and report which key was loaded (M7)."""
    for key in ("model", "ema", "ema_state"):
        state = ckpt_data.get(key)
        if state is not None:
            return state, key
    raise ValueError(f"Checkpoint {ckpt_file} contains no 'model', 'ema', or 'ema_state' state dict")


def _extract_target_formatting(
    model: cw.CausalFettuccineWhisper,
    tokenizer,
    run_info: dict[str, Any],
) -> dict[str, Any]:
    """Extract checkpoint-faithful prompt, stop_mode, eos_id, and final_flush_pad_bins (I15)."""
    settings = run_info.get("settings") or {}
    config = run_info.get("config") or {}
    stop_mode = str(getattr(model, "stop_mode", run_info.get("stop_mode", settings.get("stop_token", "eos"))))
    wait_token_id = int(getattr(model, "wait_token_id", run_info.get("wait_token_id", cw.WHISPER_WAIT_ID)))
    eos_id = int(model.whisper.config.eos_token_id)
    prompt = list(tokenizer.prefix_tokens) or [int(model.whisper.config.decoder_start_token_id)]

    flush_ms = settings.get(
        "final_flush_pad_ms",
        config.get("final_flush_pad_ms", run_info.get("final_flush_pad_ms", 0.0)),
    )
    final_flush_pad_bins = max(0, int(round(float(flush_ms or 0.0) / 20.0)))
    capacity = getattr(model, "neural_capacity", None)
    max_target_tokens = max(1, int(model.whisper.config.max_target_positions) - len(prompt) + 1)

    return {
        "stop_mode": stop_mode,
        "wait_token_id": wait_token_id,
        "eos_token_id": eos_id,
        "prompt_tokens": [int(t) for t in prompt],
        "final_flush_pad_bins": int(final_flush_pad_bins),
        "capacity": int(capacity) if capacity is not None else None,
        "max_target_tokens": int(max_target_tokens),
    }


def _prepare_full_spikes(
    x: torch.Tensor,
    *,
    final_flush_pad_bins: int,
    capacity: int | None,
) -> torch.Tensor:
    """Apply checkpoint-faithful capacity truncation and trailing zero final_flush_pad_bins."""
    out = x
    pad = int(final_flush_pad_bins)
    if capacity is not None:
        out = out[: int(capacity)]
        pad = min(pad, max(0, int(capacity) - len(out)))
    if pad > 0:
        out = F.pad(out, (0, 0, 0, pad))
    return out


def _format_full_target(token_ids: Sequence[int], *, eos_id: int, max_target_tokens: int) -> list[int]:
    """Format full-utterance decoder target (matching ``train_causal_fettuccine.make_training_example``)."""
    # Full utterances always end with eos_id (even in stop_mode='nocaptions', where wait_token_id
    # is reserved strictly for incomplete prefix crops).
    trimmed = list(token_ids[: max(0, int(max_target_tokens) - 1)])
    return trimmed + [int(eos_id)]


class PackedAudioRehearsalStream:
    """Lightweight packed 80-bin Whisper mel loader for Clean-Audio Rehearsal."""

    def __init__(self, path: Path, tokenizer, eos_id: int, *, max_target_tokens: int) -> None:
        self.path = Path(path)
        self.file = h5py.File(self.path, "r")
        self.frames = self.file["log_mel"]
        self.offsets = self.file["offsets"][:]
        sentences = self.file["sentence"].asstr()[:].tolist()
        if (
            self.file.attrs.get("sample_rate") != 16000
            or self.file.attrs.get("n_mels") != 80
            or self.frames.ndim != 2
            or self.frames.shape[1] != 80
            or self.offsets.shape != (len(sentences) + 1,)
            or not sentences
            or self.offsets[0] != 0
            or self.offsets[-1] != len(self.frames)
            or np.any(np.diff(self.offsets) <= 0)
        ):
            self.file.close()
            raise ValueError(f"Invalid packed Whisper mel cache: {self.path}")
        self.targets = [
            _format_full_target(ids, eos_id=eos_id, max_target_tokens=max_target_tokens)
            for ids in tokenizer(sentences, add_special_tokens=False).input_ids
        ]

    def close(self) -> None:
        self.file.close()

    def backward_step(
        self,
        model: cw.CausalFettuccineWhisper,
        prompt: Sequence[int],
        *,
        batch_size: int,
        weight: float,
        rng: np.random.Generator,
        device: torch.device,
    ) -> float:
        if weight <= 0.0:
            return 0.0
        ids = rng.integers(len(self.targets), size=batch_size)
        mels = [torch.from_numpy(self.frames[self.offsets[i] : self.offsets[i + 1]].T.copy()) for i in ids]
        ys = [self.targets[int(i)] for i in ids]
        cfg = model.whisper.config
        pad_id = int(cfg.pad_token_id)

        dec_in_rows = [list(prompt) + list(y[:-1]) for y in ys]
        lbl_rows = [[-100] * (len(prompt) - 1) + list(y) for y in ys]
        width = max(map(len, dec_in_rows))
        dec_in = torch.tensor(
            [row + [pad_id] * (width - len(row)) for row in dec_in_rows],
            dtype=torch.long,
            device=device,
        )
        lbl = torch.tensor(
            [row + [-100] * (width - len(row)) for row in lbl_rows],
            dtype=torch.long,
            device=device,
        )
        with fd.autocast(device):
            enc = model.encode_audio_rehearsal(mels, causal_stem=True)
            dec_h = cw.forward_whisper_decoder_hidden(
                model, enc, dec_in, allow_fast=bool(getattr(model, "fast_causal_attn", True))
            )
            valid = lbl.ne(-100)
            logits = model.whisper.proj_out(dec_h[valid])
            ce = F.cross_entropy(logits.float(), lbl[valid])
            loss = float(weight) * ce
        if loss.requires_grad:
            loss.backward()
        return float(ce.detach().item())


def _decode_val_split(
    model: cw.CausalFettuccineWhisper,
    tokenizer,
    val_split: fd.CacheSplit,
    val_ids: Sequence[int],
    *,
    prompt: Sequence[int],
    final_flush_pad_bins: int,
    capacity: int | None,
    batch_size: int,
    beam_size: int,
    max_tokens: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    # M7: Explicitly configure zero_shot / off before baseline and post-training eval decode.
    if hasattr(model, "configure"):
        model.configure("zero_shot", "off")
    model.eval()
    rows: list[dict[str, Any]] = []
    for lo in range(0, len(val_ids), batch_size):
        batch = list(val_ids[lo : lo + batch_size])
        xs = [
            _prepare_full_spikes(
                val_split.spikes(i),
                final_flush_pad_bins=final_flush_pad_bins,
                capacity=capacity,
            ).to(device)
            for i in batch
        ]
        d_opts = fd.day_options(model, val_split.days[batch].tolist())
        with torch.no_grad(), fd.autocast(device):
            if beam_size <= 1:
                decoded = model.greedy(
                    xs,
                    prompt,
                    max_tokens,
                    allow_empty_start=True,
                    allow_wait=False,
                    **d_opts,
                )
                tok_lists = [res.tokens for res in decoded]
            else:
                enc = model.encode(xs, apply_jitter=False, **d_opts)
                beam_out = model.streaming_beam(
                    enc,
                    prompt,
                    [[] for _ in batch],
                    max_tokens,
                    beam_size=beam_size,
                    allow_empty_start=False,
                    allow_wait=False,
                )
                tok_lists = beam_out.tokens
        for tid, toks in zip(batch, tok_lists, strict=True):
            ref = val_split.reference(tid)
            hyp = tokenizer.decode(toks, skip_special_tokens=True)
            ed, n_w = word_errors(ref, hyp)
            rows.append(
                {
                    "trial_id": int(tid),
                    "day": int(val_split.days[tid]),
                    "ref": ref,
                    "hyp": hyp,
                    "edits": int(ed),
                    "ref_words": int(n_w),
                }
            )
    return rows


def evaluate_val_rows(
    rows: Sequence[dict[str, Any]],
    *,
    strata_info: dict[str, Any],
    hidden_words: set[str],
    target_words: Iterable[str],
    checkpoint_saw_hidden_words: bool = False,
) -> dict[str, Any]:
    """Compute overall WER/CER, per-stratum error rates, and false target-word substitutions."""
    refs = [r["ref"] for r in rows]
    hyps = [r["hyp"] for r in rows]
    overall_wer = float(wer(refs, hyps)) if rows else None
    overall_cer = float(cer(refs, hyps)) if rows else None

    word_stratum_map: dict[str, str] = strata_info["word_stratum"]
    base_strata = ("seen", "rare", "hidden", "oov_seen_diphones", "oov_unseen_diphones")
    stratum_names = (
        (*base_strata, "hidden_but_seen_by_checkpoint")
        if checkpoint_saw_hidden_words
        else base_strata
    )
    tok_errors: dict[str, int] = {k: 0 for k in stratum_names}
    tok_counts: dict[str, int] = {k: 0 for k in stratum_names}
    trial_edits: dict[str, int] = {k: 0 for k in stratum_names}
    trial_ref_words: dict[str, int] = {k: 0 for k in stratum_names}
    trial_counts: dict[str, int] = {k: 0 for k in stratum_names}

    hidden_bucket = "hidden_but_seen_by_checkpoint" if checkpoint_saw_hidden_words else "hidden"

    for row in rows:
        ops, _ = align_ref_words_full(row["ref"], row["hyp"])
        present: set[str] = set()
        for ref_w, op, _ in ops:
            st = word_stratum_map.get(ref_w)
            is_err = int(op != "ok")
            if st in tok_counts:
                tok_counts[st] += 1
                tok_errors[st] += is_err
                present.add(st)
            if ref_w in hidden_words:
                tok_counts[hidden_bucket] += 1
                tok_errors[hidden_bucket] += is_err
                present.add(hidden_bucket)
        for st in present:
            trial_edits[st] += int(row["edits"])
            trial_ref_words[st] += int(row["ref_words"])
            trial_counts[st] += 1

    strata_report: dict[str, Any] = {}
    for st in stratum_names:
        tc = tok_counts[st]
        trc = trial_counts[st]
        strata_report[st] = {
            "word_error_rate": (float(tok_errors[st] / tc) if tc > 0 else None),
            "word_errors": tok_errors[st],
            "word_tokens": tc,
            "trial_wer": (float(trial_edits[st] / max(trial_ref_words[st], 1)) if trc > 0 else None),
            "trials": trc,
        }

    false_sub = count_false_target_substitutions(refs, hyps, target_words)
    return {
        "trials": len(rows),
        "wer": overall_wer,
        "cer": overall_cer,
        "edits": int(sum(r["edits"] for r in rows)),
        "ref_words": int(sum(r["ref_words"] for r in rows)),
        "strata": strata_report,
        "false_target_substitutions": {
            k: v for k, v in false_sub.items() if not k.startswith("per_trial_")
        },
        "_per_trial_false": false_sub["per_trial_false"],
        "_per_trial_ref_words": false_sub["per_trial_ref_words"],
    }


def _train_sirloin_step(
    model: cw.CausalFettuccineWhisper,
    optimizer: torch.optim.Optimizer,
    *,
    batch_spikes: list[torch.Tensor],
    batch_targets: list[list[int]],
    batch_ctc_targets: list[list[int]] | None,
    batch_phoneme_targets: list[list[int]] | None,
    batch_days: list[int],
    prompt: Sequence[int],
    lambda_ctc: float,
    freeze_whisper_backbone: bool,
    disable_augment: bool,
    audio_stream: PackedAudioRehearsalStream | None,
    audio_weight: float,
    audio_batch_size: int,
    audio_rng: np.random.Generator,
    device: torch.device,
) -> dict[str, float]:
    model.train(True)
    if freeze_whisper_backbone:
        # Keep frozen Whisper encoder/decoder/LoRA/CTC heads strictly deterministic (no dropout).
        model.whisper.eval()
        for attr in ("ctc_head", "phoneme_ctc_head", "inter_ctc_head", "mode_embedding"):
            mod = getattr(model, attr, None)
            if mod is not None:
                mod.eval()
    if disable_augment:
        model.augment.eval()
    else:
        model.augment.train(True)

    optimizer.zero_grad(set_to_none=True)
    xs = [x.to(device, non_blocking=True) for x in batch_spikes]
    d_opts = fd.day_options(model, batch_days)

    with fd.autocast(device):
        loss, parts = model.loss_with_parts(
            xs,
            batch_targets,
            prompt,
            ctc_targets=batch_ctc_targets if (lambda_ctc > 0.0 and batch_ctc_targets is not None) else None,
            phoneme_targets=batch_phoneme_targets,
            lambda_ctc=lambda_ctc,
            **d_opts,
        )
    loss.backward()

    audio_ce = 0.0
    if audio_stream is not None and audio_weight > 0.0:
        audio_ce = audio_stream.backward_step(
            model,
            prompt,
            batch_size=audio_batch_size,
            weight=audio_weight,
            rng=audio_rng,
            device=device,
        )

    trainable = [p for p in model.parameters() if p.requires_grad]
    torch.nn.utils.clip_grad_norm_(trainable, 5.0, error_if_nonfinite=True)
    optimizer.step()
    return {
        "loss": float(parts["total"]),
        "ce": float(parts["ce"]),
        "ctc": float(parts["ctc"]),
        "audio_ce": float(audio_ce),
    }


def _prepare_bank_tensors(
    records: Sequence[SyntheticRecord],
    *,
    model: cw.CausalFettuccineWhisper,
    tokenizer,
    codec: ResilientPhonemeCodec,
    need_phoneme_ctc: bool,
    eos_id: int,
    max_target_tokens: int,
    final_flush_pad_bins: int,
    capacity: int | None,
) -> dict[str, list[Any]]:
    spikes_t: list[torch.Tensor] = []
    token_targets: list[list[int]] = []
    ctc_targets: list[list[int]] = []
    ph_targets: list[list[int]] = []
    days: list[int] = []

    if not records:
        return {
            "spikes": spikes_t,
            "targets": token_targets,
            "ctc": ctc_targets,
            "phonemes": ph_targets,
            "days": days,
        }

    texts = [rec.text for rec in records]
    if need_phoneme_ctc:
        codec.prepare(texts)
    tok_ids = tokenizer(texts, add_special_tokens=False).input_ids
    for rec, tids in zip(records, tok_ids, strict=True):
        if rec.spikes.shape[1] != model.in_channels:
            raise ValueError(
                f"Synthetic bank channels ({rec.spikes.shape[1]}) != model.in_channels ({model.in_channels})"
            )
        spikes_t.append(
            _prepare_full_spikes(
                torch.from_numpy(rec.spikes),
                final_flush_pad_bins=final_flush_pad_bins,
                capacity=capacity,
            )
        )
        token_targets.append(_format_full_target(tids, eos_id=eos_id, max_target_tokens=max_target_tokens))
        ctc_targets.append(cw.encode_ctc_text(rec.text))
        days.append(int(rec.day))
        if need_phoneme_ctc:
            ph_targets.append(codec.encode_ids(rec.text))

    return {
        "spikes": spikes_t,
        "targets": token_targets,
        "ctc": ctc_targets,
        "phonemes": ph_targets,
        "days": days,
    }


def _paired_sirloin_contrasts(
    rows_a: Sequence[dict[str, Any]],
    eval_a: dict[str, Any],
    rows_b: Sequence[dict[str, Any]],
    eval_b: dict[str, Any],
    *,
    hidden_val_pos: Sequence[int],
    freq_val_pos: Sequence[int],
    n_draws: int,
    seed: int,
) -> dict[str, Any]:
    ed_a = np.asarray([r["edits"] for r in rows_a], dtype=np.float64)
    nw_a = np.asarray([r["ref_words"] for r in rows_a], dtype=np.float64)
    ed_b = np.asarray([r["edits"] for r in rows_b], dtype=np.float64)
    nw_b = np.asarray([r["ref_words"] for r in rows_b], dtype=np.float64)
    return {
        "overall_wer": paired_ratio_bootstrap(ed_a, nw_a, ed_b, nw_b, n_draws=n_draws, seed=seed + 1),
        "hidden_trials_wer": paired_ratio_bootstrap(
            ed_a[hidden_val_pos],
            nw_a[hidden_val_pos],
            ed_b[hidden_val_pos],
            nw_b[hidden_val_pos],
            n_draws=n_draws,
            seed=seed + 2,
        ),
        "frequent_non_hidden_wer": paired_ratio_bootstrap(
            ed_a[freq_val_pos],
            nw_a[freq_val_pos],
            ed_b[freq_val_pos],
            nw_b[freq_val_pos],
            n_draws=n_draws,
            seed=seed + 3,
        ),
        "false_target_sub_rate": paired_ratio_bootstrap(
            np.asarray(eval_a["_per_trial_false"], dtype=np.float64),
            np.asarray(eval_a["_per_trial_ref_words"], dtype=np.float64),
            np.asarray(eval_b["_per_trial_false"], dtype=np.float64),
            np.asarray(eval_b["_per_trial_ref_words"], dtype=np.float64),
            n_draws=n_draws,
            seed=seed + 4,
        ),
    }


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--cache", type=Path, required=True, help="Path to HDF5 neural cache")
    p.add_argument(
        "--checkpoint-dir",
        type=Path,
        required=True,
        help="Existing SIRLOIN checkpoint directory (or .pt file inside a run directory)",
    )
    p.add_argument("--out", type=Path, required=True, help="Output directory")
    p.add_argument(
        "--arms",
        type=str,
        default=None,
        help=(
            "Comma-separated subset of real,deranged,synthetic. "
            "Defaults to 'synthetic' when --synthetic-bank is provided, else 'real'."
        ),
    )
    p.add_argument(
        "--synthetic-bank",
        type=Path,
        default=None,
        help="Optional .npz synthetic bank from SyntheticCorpusBuilder / save_synthetic_bank",
    )
    p.add_argument(
        "--deranged-bank",
        type=Path,
        default=None,
        help="Optional .npz deranged control bank for matched 'deranged' arm",
    )
    p.add_argument("--mix-ratio", type=float, default=0.20, help="Fraction of each batch drawn from synthetic bank")

    freeze_grp = p.add_mutually_exclusive_group()
    freeze_grp.add_argument(
        "--freeze-whisper-backbone",
        dest="freeze_whisper_backbone",
        action="store_true",
        help="Freeze 100%% of Whisper encoder/decoder/LoRA/lm_head/LayerNorm/CTC heads (train neural frontend only; default)",
    )
    freeze_grp.add_argument(
        "--unfreeze-all",
        dest="freeze_whisper_backbone",
        action="store_false",
        help="Train SIRLOIN jointly (adapter + day_input + Whisper LoRAs + heads)",
    )
    p.set_defaults(freeze_whisper_backbone=True)

    p.add_argument(
        "--exclude-words-file",
        type=Path,
        default=None,
        help="Optional hidden-words JSON/txt; strictly excludes matching /train trials",
    )
    p.add_argument(
        "--allow-checkpoint-seen-hidden",
        action="store_true",
        default=False,
        help=(
            "Explicitly allow running with --exclude-words-file against a checkpoint whose run.json "
            "lacks a matching excluded_words_sha256 (reports 'hidden_but_seen_by_checkpoint' stratum)."
        ),
    )
    p.add_argument(
        "--audio-rehearsal-cache",
        type=Path,
        default=None,
        help="Optional packed 80-bin Whisper mel HDF5 cache for Clean-Audio Rehearsal (requires --unfreeze-all)",
    )
    p.add_argument("--audio-rehearsal-weight", type=float, default=0.0)
    p.add_argument("--audio-rehearsal-batch-size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--max-steps", type=int, default=None, help="Optional matched optimizer step cap")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lambda-ctc", type=float, default=0.3)
    p.add_argument("--beam-size", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--bootstrap-draws", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pretrain-max-day", type=int, default=None)
    p.add_argument("--disable-augment", action="store_true", default=False)
    p.add_argument(
        "--allow-rule-g2p",
        action="store_true",
        default=False,
        help="Explicitly allow deterministic grapheme-to-phoneme rule fallback if g2p_en is unavailable",
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--val-only", action="store_true", default=True, help="Strictly lock evaluation to /val")
    p.add_argument("--split", choices=("val", "test"), default="val", help="Must remain 'val'; 'test' is forbidden")
    return p


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.split != "val":
        raise ValueError("Test split is strictly forbidden (--val-only lock); never open /test")
    if args.epochs < 1 or args.batch_size < 1 or not (0.0 < args.lr < math.inf):
        raise ValueError("Invalid epochs, batch_size, or lr")
    if not (0.0 <= args.mix_ratio <= 1.0):
        raise ValueError("--mix-ratio must be in [0, 1]")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("--max-steps must be >= 1")
    if args.beam_size < 1 or args.max_tokens < 1 or args.bootstrap_draws < 1:
        raise ValueError("Invalid beam_size, max_tokens, or bootstrap_draws")
    if args.audio_rehearsal_weight < 0.0:
        raise ValueError("--audio-rehearsal-weight must be >= 0")

    # I1: Refuse frozen Whisper backbone combined with Clean-Audio Rehearsal.
    if args.freeze_whisper_backbone and (
        args.audio_rehearsal_weight > 0.0 or args.audio_rehearsal_cache is not None
    ):
        raise ValueError(
            "Cannot combine --freeze-whisper-backbone with Clean-Audio Rehearsal "
            f"(--audio-rehearsal-weight={args.audio_rehearsal_weight}, "
            f"--audio-rehearsal-cache={args.audio_rehearsal_cache}): "
            "a frozen Whisper backbone receives zero gradients from encode_audio_rehearsal. "
            "Pass --unfreeze-all to train with Clean-Audio Rehearsal."
        )
    if args.audio_rehearsal_weight > 0.0 and args.audio_rehearsal_cache is None:
        raise ValueError("--audio-rehearsal-weight > 0 requires --audio-rehearsal-cache")

    # Resolve requested arms (I15).
    if args.arms is None:
        arms = ["synthetic"] if args.synthetic_bank is not None else ["real"]
    else:
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        if not arms or any(a not in SIRLOIN_ARMS for a in arms):
            raise ValueError(f"Unsupported --arms {args.arms!r}; expected subset of {SIRLOIN_ARMS}")
        arms = list(dict.fromkeys(arms))

    if "synthetic" in arms and args.synthetic_bank is None:
        raise ValueError("Arm 'synthetic' requires --synthetic-bank")
    if "deranged" in arms and args.deranged_bank is None:
        raise ValueError("Arm 'deranged' requires --deranged-bank")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    run_dir, ckpt_file = _resolve_checkpoint(args.checkpoint_dir)
    run_info = fd.read_run_info(run_dir) if (run_dir / "run.json").is_file() else {}

    # Load optional excluded / hidden words and enforce C2 provenance guard BEFORE loading model.
    excluded_words: list[str] = []
    excluded_words_sha256: str | None = None
    ckpt_excluded_sha256: str | None = None
    checkpoint_saw_hidden_words = False

    if args.exclude_words_file is not None:
        excluded_words = load_word_list(args.exclude_words_file)
        excluded_words_sha256 = _words_sha256(excluded_words)
        ckpt_excluded_sha256 = run_info.get("excluded_words_sha256") or (
            run_info.get("settings", {}).get("excluded_words_sha256")
            if isinstance(run_info.get("settings"), dict)
            else None
        )
        if ckpt_excluded_sha256 != excluded_words_sha256:
            if not args.allow_checkpoint_seen_hidden:
                raise ValueError(
                    f"Checkpoint {run_dir} run.json does not record matching excluded_words_sha256 "
                    f"(expected {excluded_words_sha256}, found {ckpt_excluded_sha256!r}); "
                    "the pretrained checkpoint may already have seen the hidden words. "
                    "Use a checkpoint trained with those words excluded, or pass "
                    "--allow-checkpoint-seen-hidden explicitly."
                )
            checkpoint_saw_hidden_words = True
    excluded_set = set(excluded_words)

    use_audio = args.audio_rehearsal_cache is not None and args.audio_rehearsal_weight > 0.0
    model, tokenizer = cw.load_causal_model(run_dir, audio_rehearsal=use_audio)
    ckpt_data, ckpt_sha256 = fd.load_checkpoint(ckpt_file)
    state_dict, ckpt_state_key = _extract_checkpoint_state(ckpt_data, ckpt_file)
    cw.restore(model, state_dict)
    model = model.to(device)
    base_learned_state = cw.learned_state(model)

    target_fmt = _extract_target_formatting(model, tokenizer, run_info)
    prompt = target_fmt["prompt_tokens"]
    eos_id = target_fmt["eos_token_id"]
    final_flush_pad_bins = target_fmt["final_flush_pad_bins"]
    capacity = target_fmt["capacity"]
    max_target_tokens = target_fmt["max_target_tokens"]

    if final_flush_pad_bins > 0 and hasattr(model.augment, "jitter_steps"):
        model.augment.jitter_steps = min(int(model.augment.jitter_steps), int(final_flush_pad_bins))

    # Load optional synthetic and deranged banks.
    synth_records: list[SyntheticRecord] = []
    synth_meta: dict[str, Any] = {}
    if args.synthetic_bank is not None:
        synth_records, synth_meta = load_synthetic_bank(args.synthetic_bank)
        if str(synth_meta.get("split", "train")).lower() == "test":
            raise ValueError("Refusing to load synthetic bank tagged with test split")

    deranged_records: list[SyntheticRecord] = []
    deranged_meta: dict[str, Any] = {}
    if args.deranged_bank is not None:
        deranged_records, deranged_meta = load_synthetic_bank(args.deranged_bank)
        if str(deranged_meta.get("split", "train")).lower() == "test":
            raise ValueError("Refusing to load deranged bank tagged with test split")

    codec = ResilientPhonemeCodec(allow_rule_fallback=bool(args.allow_rule_g2p))
    audio_stream: PackedAudioRehearsalStream | None = None
    if use_audio:
        assert args.audio_rehearsal_cache is not None
        audio_stream = PackedAudioRehearsalStream(
            args.audio_rehearsal_cache,
            tokenizer,
            eos_id,
            max_target_tokens=max_target_tokens,
        )

    try:
        with h5py.File(args.cache, "r") as cache:
            # Strictly open ONLY /train and /val; never open /test.
            train = fd.CacheSplit(cache, "train")
            val = fd.CacheSplit(cache, "val")
            if train.in_channels != model.in_channels:
                raise ValueError(
                    f"Cache channel count ({train.in_channels}) != model.in_channels ({model.in_channels})"
                )
            if device.type == "cuda":
                train.preload()
                val.preload()

            if args.pretrain_max_day is not None:
                train_days = sorted(d for d in train.dates if d <= args.pretrain_max_day)
                val_days = sorted(d for d in val.dates if d <= args.pretrain_max_day)
                all_train_ids = train.indices(train_days)
                val_ids = val.indices(val_days)
            else:
                all_train_ids = list(range(len(train.days)))
                val_ids = list(range(len(val.days)))

            if not all_train_ids or not val_ids:
                raise ValueError("Non-empty /train and /val splits are required")

            all_train_texts = [train.reference(i) for i in all_train_ids]
            val_texts = [val.reference(i) for i in val_ids]

            kept_rel, excluded_rel = filter_hidden_trials(all_train_texts, excluded_words)
            kept_train_ids = [all_train_ids[i] for i in kept_rel]
            excluded_train_ids = [all_train_ids[i] for i in excluded_rel]
            kept_train_texts = [all_train_texts[i] for i in kept_rel]
            if not kept_train_ids:
                raise ValueError("All training trials were excluded by --exclude-words-file")
            if any(set(normalize_words(t)) & excluded_set for t in kept_train_texts):
                raise RuntimeError("Excluded word leaked into kept_train_ids")

            fd.write_json(
                out / "train_filter.json",
                {
                    "n_train_total": len(all_train_ids),
                    "n_train_kept": len(kept_train_ids),
                    "n_train_excluded": len(excluded_train_ids),
                    "kept_train_ids": [int(i) for i in kept_train_ids],
                    "excluded_train_ids": [int(i) for i in excluded_train_ids],
                    "excluded_words": excluded_words,
                    "excluded_words_sha256": excluded_words_sha256,
                    "checkpoint_excluded_words_sha256": ckpt_excluded_sha256,
                    "checkpoint_saw_hidden_words": checkpoint_saw_hidden_words,
                    "kept_hidden_word_overlap": 0,
                },
            )

            # Determine target words for false target-word substitution audit.
            kept_vocab = {w for t in kept_train_texts for w in normalize_words(t)}
            target_words: set[str] = set(excluded_set)
            for bank_recs in (synth_records, deranged_records):
                for rec in bank_recs:
                    if rec.domain == "target":
                        for w in normalize_words(rec.text):
                            if w not in kept_vocab:
                                target_words.add(w)

            # C2: Build word strata against full train when checkpoint already saw hidden words,
            # so hidden words are NOT mislabeled as unseen OOV!
            strata_reference_texts = all_train_texts if checkpoint_saw_hidden_words else kept_train_texts
            codec.prepare(strata_reference_texts + val_texts)
            strata_info = partition_word_strata(
                strata_reference_texts,
                val_texts,
                codec.word_phones,
                hidden_words=excluded_words,
                split="val",
            )

            # 1. Baseline /val evaluation before any updates (model.configure("zero_shot", "off") inside).
            base_rows = _decode_val_split(
                model,
                tokenizer,
                val,
                val_ids,
                prompt=prompt,
                final_flush_pad_bins=final_flush_pad_bins,
                capacity=capacity,
                batch_size=args.batch_size,
                beam_size=args.beam_size,
                max_tokens=args.max_tokens,
                device=device,
            )
            base_eval = evaluate_val_rows(
                base_rows,
                strata_info=strata_info,
                hidden_words=excluded_set,
                target_words=target_words,
                checkpoint_saw_hidden_words=checkpoint_saw_hidden_words,
            )
            fd.write_rows(out / "val_predictions_base.csv", base_rows)

            # Prepare checkpoint-faithful tokenized targets for kept real trials and banks.
            real_token_targets = {
                tid: _format_full_target(ids, eos_id=eos_id, max_target_tokens=max_target_tokens)
                for tid, ids in zip(
                    kept_train_ids,
                    tokenizer(kept_train_texts, add_special_tokens=False).input_ids,
                    strict=True,
                )
            }
            real_ctc_targets = {
                tid: cw.encode_ctc_text(txt)
                for tid, txt in zip(kept_train_ids, kept_train_texts, strict=True)
            }
            need_phoneme_ctc = bool(
                getattr(model, "aux_phoneme_ctc_weight", 0.0) or getattr(model, "inter_ctc_weight", 0.0)
            )
            if need_phoneme_ctc:
                codec.prepare(kept_train_texts)
            real_ph_targets = (
                {tid: codec.encode_ids(txt) for tid, txt in zip(kept_train_ids, kept_train_texts, strict=True)}
                if need_phoneme_ctc
                else {}
            )

            bank_by_arm: dict[str, dict[str, list[Any]] | None] = {
                "real": None,
                "synthetic": (
                    _prepare_bank_tensors(
                        synth_records,
                        model=model,
                        tokenizer=tokenizer,
                        codec=codec,
                        need_phoneme_ctc=need_phoneme_ctc,
                        eos_id=eos_id,
                        max_target_tokens=max_target_tokens,
                        final_flush_pad_bins=final_flush_pad_bins,
                        capacity=capacity,
                    )
                    if "synthetic" in arms
                    else None
                ),
                "deranged": (
                    _prepare_bank_tensors(
                        deranged_records,
                        model=model,
                        tokenizer=tokenizer,
                        codec=codec,
                        need_phoneme_ctc=need_phoneme_ctc,
                        eos_id=eos_id,
                        max_target_tokens=max_target_tokens,
                        final_flush_pad_bins=final_flush_pad_bins,
                        capacity=capacity,
                    )
                    if "deranged" in arms
                    else None
                ),
            }

            hidden_val_pos = [
                pos for pos, txt in enumerate(val_texts) if set(normalize_words(txt)) & excluded_set
            ]
            word_stratum_map = strata_info["word_stratum"]
            freq_val_pos = [
                pos
                for pos, txt in enumerate(val_texts)
                if not (set(normalize_words(txt)) & excluded_set)
                and any(word_stratum_map.get(w) == "seen" for w in normalize_words(txt))
            ]

            steps_per_epoch = max(1, math.ceil(len(kept_train_ids) / args.batch_size))
            kept_ids_arr = np.asarray(kept_train_ids, dtype=np.int64)

            arm_results: dict[str, dict[str, Any]] = {}
            arm_rows: dict[str, list[dict[str, Any]]] = {}
            arm_evals: dict[str, dict[str, Any]] = {}
            last_freeze_report: dict[str, Any] = {}

            # 2. Train each requested arm from the IDENTICAL base checkpoint for matched steps.
            for arm_idx, arm in enumerate(arms):
                arm_out = out if len(arms) == 1 else (out / arm)
                arm_out.mkdir(parents=True, exist_ok=True)

                cw.restore(model, base_learned_state)
                freeze_report = apply_backbone_freeze(model, freeze_whisper=bool(args.freeze_whisper_backbone))
                last_freeze_report = freeze_report

                bank_data = bank_by_arm[arm]
                use_bank = bank_data is not None and len(bank_data["spikes"]) > 0 and args.mix_ratio > 0.0
                n_synth_batch = 0
                if use_bank:
                    n_synth_batch = int(round(args.batch_size * args.mix_ratio))
                    if n_synth_batch == 0:
                        n_synth_batch = 1
                    n_synth_batch = min(n_synth_batch, args.batch_size)
                n_real_batch = args.batch_size - n_synth_batch

                trainable_params = [p for p in model.parameters() if p.requires_grad]
                optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)

                audio_rng = np.random.default_rng(args.seed + 5050)
                train_log: list[dict[str, Any]] = []
                global_step = 0
                stop_training = False

                for epoch in range(1, args.epochs + 1):
                    torch.manual_seed(args.seed * 1000 + epoch)
                    rng = np.random.default_rng([args.seed, epoch])
                    for _ in range(steps_per_epoch):
                        if args.max_steps is not None and global_step >= args.max_steps:
                            stop_training = True
                            break
                        batch_spikes: list[torch.Tensor] = []
                        batch_targets: list[list[int]] = []
                        batch_ctc: list[list[int]] = []
                        batch_ph: list[list[int]] | None = [] if need_phoneme_ctc else None
                        batch_days: list[int] = []

                        if n_real_batch > 0:
                            rep_r = n_real_batch > len(kept_ids_arr)
                            chosen_r = rng.choice(len(kept_ids_arr), size=n_real_batch, replace=rep_r)
                            for idx_r in chosen_r.tolist():
                                tid = int(kept_ids_arr[idx_r])
                                batch_spikes.append(
                                    _prepare_full_spikes(
                                        train.spikes(tid),
                                        final_flush_pad_bins=final_flush_pad_bins,
                                        capacity=capacity,
                                    )
                                )
                                batch_targets.append(real_token_targets[tid])
                                batch_ctc.append(real_ctc_targets[tid])
                                batch_days.append(int(train.days[tid]))
                                if batch_ph is not None:
                                    batch_ph.append(real_ph_targets[tid])

                        if n_synth_batch > 0 and bank_data is not None:
                            n_bank = len(bank_data["spikes"])
                            rep_s = n_synth_batch > n_bank
                            chosen_s = rng.choice(n_bank, size=n_synth_batch, replace=rep_s)
                            for idx_s in chosen_s.tolist():
                                batch_spikes.append(bank_data["spikes"][idx_s])
                                batch_targets.append(bank_data["targets"][idx_s])
                                batch_ctc.append(bank_data["ctc"][idx_s])
                                batch_days.append(bank_data["days"][idx_s])
                                if batch_ph is not None:
                                    batch_ph.append(bank_data["phonemes"][idx_s])

                        step_metrics = _train_sirloin_step(
                            model,
                            optimizer,
                            batch_spikes=batch_spikes,
                            batch_targets=batch_targets,
                            batch_ctc_targets=batch_ctc,
                            batch_phoneme_targets=batch_ph,
                            batch_days=batch_days,
                            prompt=prompt,
                            lambda_ctc=args.lambda_ctc,
                            freeze_whisper_backbone=bool(args.freeze_whisper_backbone),
                            disable_augment=bool(args.disable_augment),
                            audio_stream=audio_stream,
                            audio_weight=args.audio_rehearsal_weight,
                            audio_batch_size=args.audio_rehearsal_batch_size,
                            audio_rng=audio_rng,
                            device=device,
                        )
                        global_step += 1
                        train_log.append({"step": global_step, "epoch": epoch, **step_metrics})
                    if stop_training:
                        break

                (arm_out / "train_log.jsonl").write_text(
                    "".join(json.dumps(r, allow_nan=False) + "\n" for r in train_log),
                    encoding="utf-8",
                )
                fd.save_checkpoint(
                    arm_out / "trained.pt",
                    {
                        "arm": arm,
                        "model": cw.learned_state(model),
                        "steps": global_step,
                        "freeze_whisper_backbone": bool(args.freeze_whisper_backbone),
                        "base_checkpoint_sha256": ckpt_sha256,
                    },
                )

                # 3. Post-training /val evaluation (configure("zero_shot", "off") inside).
                trained_rows = _decode_val_split(
                    model,
                    tokenizer,
                    val,
                    val_ids,
                    prompt=prompt,
                    final_flush_pad_bins=final_flush_pad_bins,
                    capacity=capacity,
                    batch_size=args.batch_size,
                    beam_size=args.beam_size,
                    max_tokens=args.max_tokens,
                    device=device,
                )
                trained_eval = evaluate_val_rows(
                    trained_rows,
                    strata_info=strata_info,
                    hidden_words=excluded_set,
                    target_words=target_words,
                    checkpoint_saw_hidden_words=checkpoint_saw_hidden_words,
                )
                pred_name = "val_predictions_trained.csv" if len(arms) == 1 else "val_predictions.csv"
                fd.write_rows(arm_out / pred_name, trained_rows)

                vs_base = _paired_sirloin_contrasts(
                    trained_rows,
                    trained_eval,
                    base_rows,
                    base_eval,
                    hidden_val_pos=hidden_val_pos,
                    freq_val_pos=freq_val_pos,
                    n_draws=args.bootstrap_draws,
                    seed=args.seed + 2000 + arm_idx * 100,
                )
                arm_rows[arm] = trained_rows
                arm_evals[arm] = trained_eval
                arm_results[arm] = {
                    "steps_completed": global_step,
                    "n_real_batch": n_real_batch,
                    "n_synth_batch": n_synth_batch,
                    "freeze_report": freeze_report,
                    "val": {k: v for k, v in trained_eval.items() if not k.startswith("_")},
                    "paired_bootstrap_vs_base": {
                        "overall_wer_trained_minus_base": vs_base["overall_wer"],
                        "hidden_trials_wer_trained_minus_base": vs_base["hidden_trials_wer"],
                        "frequent_non_hidden_wer_trained_minus_base": vs_base["frequent_non_hidden_wer"],
                        "false_target_sub_rate_trained_minus_base": vs_base["false_target_sub_rate"],
                    },
                }

            # 4. Cross-arm paired bootstrap contrasts (synthetic - real, synthetic - deranged, deranged - real).
            paired_bootstrap_arms: dict[str, Any] = {}
            arm_pairs = [
                ("synthetic_minus_real", "synthetic", "real"),
                ("synthetic_minus_deranged", "synthetic", "deranged"),
                ("deranged_minus_real", "deranged", "real"),
            ]
            for p_idx, (label, arm_a, arm_b) in enumerate(arm_pairs):
                if arm_a in arm_rows and arm_b in arm_rows:
                    paired_bootstrap_arms[label] = _paired_sirloin_contrasts(
                        arm_rows[arm_a],
                        arm_evals[arm_a],
                        arm_rows[arm_b],
                        arm_evals[arm_b],
                        hidden_val_pos=hidden_val_pos,
                        freq_val_pos=freq_val_pos,
                        n_draws=args.bootstrap_draws,
                        seed=args.seed + 4000 + p_idx * 100,
                    )

            primary_arm = "synthetic" if "synthetic" in arm_results else arms[-1]
            primary_res = arm_results[primary_arm]

            summary = {
                "split": "val",
                "val_only": True,
                "cache": str(args.cache),
                "g2p_backend": codec.backend,
                "g2p_fallback_count": int(codec.fallback_count),
                "checkpoint_file": str(ckpt_file),
                "checkpoint_sha256": ckpt_sha256,
                "checkpoint_state_key": ckpt_state_key,
                "excluded_words_sha256": excluded_words_sha256,
                "checkpoint_excluded_words_sha256": ckpt_excluded_sha256,
                "checkpoint_saw_hidden_words": checkpoint_saw_hidden_words,
                "target_formatting": target_fmt,
                "arms_run": arms,
                "primary_arm": primary_arm,
                "synthetic_bank": str(args.synthetic_bank) if args.synthetic_bank is not None else None,
                "synthetic_bank_arm": synth_meta.get("arm"),
                "n_synthetic_records": len(synth_records),
                "deranged_bank": str(args.deranged_bank) if args.deranged_bank is not None else None,
                "deranged_bank_arm": deranged_meta.get("arm"),
                "n_deranged_records": len(deranged_records),
                "mix_ratio": args.mix_ratio,
                "audio_rehearsal_cache": (
                    str(args.audio_rehearsal_cache) if args.audio_rehearsal_cache is not None else None
                ),
                "audio_rehearsal_weight": float(args.audio_rehearsal_weight if use_audio else 0.0),
                "freeze_report": last_freeze_report,
                "steps_completed": primary_res["steps_completed"],
                "batch_size": args.batch_size,
                "lr": args.lr,
                "beam_size": args.beam_size,
                "seed": args.seed,
                "n_train_total": len(all_train_ids),
                "n_train_kept": len(kept_train_ids),
                "n_train_excluded": len(excluded_train_ids),
                "n_val": len(val_ids),
                "target_words_audited": sorted(target_words),
                "base_val": {k: v for k, v in base_eval.items() if not k.startswith("_")},
                "trained_val": primary_res["val"],
                "paired_bootstrap_vs_base": primary_res["paired_bootstrap_vs_base"],
                "arms": arm_results,
                "paired_bootstrap_arms": paired_bootstrap_arms,
            }
            fd.write_json(out / "summary.json", summary)
            return summary
    finally:
        if audio_stream is not None:
            audio_stream.close()


if __name__ == "__main__":
    result = run(parser().parse_args())
    print(
        json.dumps(
            {
                "arms_run": result["arms_run"],
                "base_wer": result["base_val"]["wer"],
                "trained_wer": result["trained_val"]["wer"],
                "false_target_sub_rate_trained": result["trained_val"]["false_target_substitutions"][
                    "false_target_sub_rate"
                ],
                "steps": result["steps_completed"],
            },
            indent=2,
        )
    )
