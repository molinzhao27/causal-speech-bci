#!/usr/bin/env python
"""Train CausalFettuccineWhisper on historical sessions with 50/50 prefix-crop + Aux CTC.

Strictly enforces `--val-only` and hard-verifies historical alignment provenance
(`scope == "past_only_from_scratch"`, `manifest == split`, exact `npz_sha256`,
explicitly rejecting `f4c4b15b8510*`).

Under single-node torchrun, --batch-size is global and --micro-batch-size
is per rank. Each rank replays the same audio batch on rehearsal steps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import threading
import time
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

import h5py
import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from transformers.modeling_outputs import BaseModelOutput
from transformers import WhisperForConditionalGeneration, WhisperTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import build_historical_t15_alignments as align_mod  # noqa: E402
from bit_experiments import fettuccine_data as fd  # noqa: E402
from bit_experiments.fettuccine_data import day_options
from bit_experiments.fettuccine_sync import stage_immutable_file, stage_immutable_tree  # noqa: E402
from bit_experiments.conversational_streaming import silence_donor_ranges
from bit_experiments.fettuccine_streaming import token_word_boundaries  # noqa: E402
from bit_experiments.fettuccine_whisper import AdamWTwoStage, FettuccineWhisper, WIDTHS, cosine_lr  # noqa: E402
from bit_experiments.textmetrics import aligned_indices, normalize  # noqa: E402

QUANTUM_BINS = 16
WHISPER_WAIT_ID = 50361
CAUSAL_VAL_INPUT = "raw_prefix_v1"
VALID_LOOKAHEAD_BINS = (0, 16, 32, 64, None)
V2_SETTINGS = {
    "dual_view_crop_weight": 0.0,
    "full_jitter_max": 0,
    "train_preonset_cap_bins": 0,
    "teacher_ckpt": None,
    "kd_hidden_weight": 0.0,
    "kd_hidden_lag_bins": 16,
    "kd_logit_weight": 0.0,
    "kd_temp": 2.0,
    "ema_decay": 0.0,
    "lr_max": None,
}


CONV_SETTINGS = {
    "midpause_aug_prob": 0.0, "twoturn_aug_prob": 0.0, "long_silence_neg_prob": 0.0,
    "midpause_quanta_range": "4,20", "twoturn_gap_quanta": "1,4",
    "long_silence_quanta_range": "6,48", "init_from_ckpt": None,
}


def _import_causal_module():
    from bit_experiments import causal_fettuccine_whisper as cw

    return cw


def encode_ctc_text_compat(sentence: str) -> list[int]:
    """Use causal_fettuccine_whisper.encode_ctc_text when available, else exact spec implementation."""
    try:
        cw = _import_causal_module()
        return cw.encode_ctc_text(sentence)
    except ImportError:
        ids: list[int] = []
        for word in normalize(sentence).split():
            letters = [ord(ch) - ord("a") + 2 for ch in word if "a" <= ch <= "z"]
            if not letters:
                continue
            if ids:
                ids.append(1)
            ids.extend(letters)
        return ids


def parse_lookahead_bins(raw: str | int | None) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, int):
        val: int | None = raw
    else:
        s = str(raw).strip().lower()
        val = None if s == "none" else int(s)
    if val not in VALID_LOOKAHEAD_BINS:
        raise ValueError(f"--lookahead-bins must be one of {VALID_LOOKAHEAD_BINS}, got {raw!r}")
    return val


def make_training_example(
    spikes: torch.Tensor,
    ref: str,
    full_tokens: list[int],
    spans: list[tuple[int, int, str]],
    word_intervals_ms: list[tuple[int, int]] | None,
    *,
    eos_id: int,
    wait_token_id: int = WHISPER_WAIT_ID,
    stop_mode: str = "eos",
    word_end_margin_ms: float = 400.0,
    rng: np.random.Generator,
    crop_prob: float = 0.5,
    prespeech_crop_prob: float = 0.3,
    quantum_bins: int = QUANTUM_BINS,
    final_flush_pad_bins: int = 0,
    force_crop: bool | None = None,
    force_m: int | None = None,
    encode_ctc_fn: Callable[[str], list[int]] = encode_ctc_text_compat,
) -> dict:
    """Build one 50/50 full-trial or `16*m` prefix-crop training example per Gate 1 Spec §5."""
    if stop_mode not in ("eos", "nocaptions"):
        raise ValueError(f"Unsupported stop_mode {stop_mode!r}; expected 'eos' or 'nocaptions'")
    n_bins = int(spikes.shape[0])
    max_m = n_bins // quantum_bins
    can_crop = (
        word_intervals_ms is not None
        and len(word_intervals_ms) > 0
        and len(word_intervals_ms) == len(spans)
        and max_m >= 1
    )
    do_crop = can_crop and (force_crop if force_crop is not None else bool(rng.random() < crop_prob))

    if not do_crop:
        full_spikes = spikes
        if final_flush_pad_bins > 0:
            pad = torch.zeros((final_flush_pad_bins, spikes.shape[1]), dtype=spikes.dtype, device=spikes.device)
            full_spikes = torch.cat((spikes, pad), dim=0)
        return dict(
            spikes=full_spikes,
            target=list(full_tokens) + [int(eos_id)],
            ctc_target=encode_ctc_fn(ref),
            target_text=ref,
            jitter=True,
            is_crop=False,
            is_silent=False,
            crop_m=None,
            k_words=len(spans),
            flush_pad_bins=max(0, int(final_flush_pad_bins)),
        )

    assert word_intervals_ms is not None
    quantum_ms = quantum_bins * 20
    onset_ms = int(word_intervals_ms[0][0])
    last_end_ms = int(word_intervals_ms[-1][1])
    crop_stop = int(eos_id) if stop_mode == "eos" else int(wait_token_id)

    if force_m is not None:
        m = int(force_m)
        if not 1 <= m <= max_m:
            raise ValueError(f"force_m={m} out of valid range [1, {max_m}]")
    else:
        pre_max_m = min(max_m, onset_ms // quantum_ms)
        if onset_ms >= quantum_ms and pre_max_m >= 1 and rng.random() < prespeech_crop_prob:
            m = int(rng.integers(1, pre_max_m + 1))
        else:
            m = int(rng.integers(1, max_m + 1))

    crop_bins = quantum_bins * m
    t_crop_ms = crop_bins * 20
    k = sum(1 for _, w_end in word_intervals_ms if w_end + word_end_margin_ms <= t_crop_ms)
    ref_words = [w for _, _, w in spans]

    if k == 0:
        y = [crop_stop]
        y_ctc: list[int] = []
        is_silent = True
    elif k < len(spans) or t_crop_ms < last_end_ms + word_end_margin_ms:
        y = list(full_tokens[: spans[k - 1][1]]) + [crop_stop]
        y_ctc = encode_ctc_fn(" ".join(ref_words[:k]))
        is_silent = False
    else:
        y = list(full_tokens) + [int(eos_id)]
        y_ctc = encode_ctc_fn(ref)
        is_silent = False

    return dict(
        spikes=spikes[:crop_bins],
        target=y,
        ctc_target=y_ctc,
        target_text=" ".join(ref_words[:k]),
        jitter=False,
        is_crop=True,
        is_silent=is_silent,
        crop_m=m,
        k_words=k,
        flush_pad_bins=0,
    )


def compress_trial(spikes, intervals_ms, scale):
    """Compress a training trial before any fixed-duration jitter, crop, margin or flush.

    Output prefix k uses exactly the first floor(k * n / m) source bins.
    Round word ends up so a prefix cannot acquire a word before it ends.
    """
    n = len(spikes)
    m = max(1, round(n * scale))
    if m == n:
        return spikes, intervals_ms, False
    edges = torch.arange(m + 1, device=spikes.device) * n // m
    spikes = torch.segment_reduce(spikes, "mean", lengths=edges.diff())
    if intervals_ms:
        intervals_ms = [(a * m // n, min(20 * m, -(-b * m // n))) for a, b in intervals_ms]
    return spikes, intervals_ms, True


def prepare_full_view(spikes, intervals_ms, *, capacity, preonset_cap, flush_bins, jitter_max=0, rng=None, mapping=None):
    """Trim annotated silence and translate neural bins and alignment intervals together."""
    length = len(spikes)
    onset = max(0, intervals_ms[0][0] // 20) if intervals_ms else 0
    end = min(length, -(-intervals_ms[-1][1] // 20)) if intervals_ms else length
    offset = max(0, onset - preonset_cap) if preonset_cap and length > 1464 and intervals_ms else 0
    if intervals_ms:
        offset = max(offset, min(onset, end + jitter_max - capacity))
    onset -= offset
    end -= offset
    out = spikes[offset:]
    left_pad = max(0, jitter_max - onset) if intervals_ms else 0
    stride = 1
    if end + left_pad + (jitter_max if intervals_ms else 0) > capacity:
        # An utterance can itself exceed the native encoder envelope. Group adjacent
        # frames for these training examples and use the same view for both models.
        usable = capacity - (2 * jitter_max if intervals_ms else 0)
        if usable < 1:
            raise ValueError("Encoder capacity cannot accommodate the requested jitter")
        stride = -(-end // usable)
        out = F.avg_pool1d(out.T.unsqueeze(0), stride, ceil_mode=True).squeeze(0).T
        left_pad = max(0, jitter_max - onset // stride) if intervals_ms else 0
    shift = int(rng.integers(-jitter_max, jitter_max + 1)) if jitter_max else 0
    translation = left_pad + shift
    if translation < 0:
        out = out[-translation:]
    extra_left = max(0, translation)
    right = max(0, flush_bins + jitter_max + shift - max(0, translation))
    signal_end = min(capacity, extra_left + len(out))
    out = F.pad(out, (0, 0, extra_left, right))[:capacity]
    flush_pad_bins = max(0, len(out) - signal_end)
    intervals = [
        ((start - 20 * offset) // stride + 20 * translation,
         -(-(end - 20 * offset) // stride) + 20 * translation)
        for start, end in intervals_ms
    ] if intervals_ms else None
    if mapping is not None:
        mapping.update(offset=offset, translation=translation, stride=stride, flush_pad_bins=flush_pad_bins)
    return out, intervals, stride


def make_dual_view_example(
    spikes, ref, tokens, spans, intervals, *, capacity, preonset_cap, jitter_max,
    rng, flush_bins, quantum_bins, prespeech_crop_prob, eos_id, wait_id, word_end_margin_ms, mapping=None, crop_ctc=False,
):
    view_map: dict = {}
    spikes, intervals, stride = prepare_full_view(
        spikes, intervals, capacity=capacity, preonset_cap=preonset_cap,
        flush_bins=flush_bins, jitter_max=jitter_max, rng=rng, mapping=view_map,
    )
    if mapping is not None:
        mapping.update(view_map)
    full = make_training_example(spikes, ref, tokens, spans, intervals, eos_id=eos_id, rng=rng, force_crop=False)
    full["jitter"] = False
    full["flush_pad_bins"] = int(view_map.get("flush_pad_bins", 0))
    full["active_bins"] = (max(0, intervals[0][0] // 20), -(-intervals[-1][1] // 20)) if intervals else (0, 0)
    full["crop_bins"] = 0
    full["crop_target"] = []
    full["time_rescaled"] = stride > 1
    quantum_ms = quantum_bins * 20
    max_m = (len(spikes) - 1) // quantum_bins
    if intervals and len(intervals) == len(spans) and max_m > 0:
        pre_end = min(max_m, intervals[0][0] // quantum_ms)
        mid_end = min(max_m, (intervals[-1][1] - 1) // quantum_ms)
        if pre_end > 0 and (mid_end <= pre_end or rng.random() < prespeech_crop_prob):
            m = int(rng.integers(1, pre_end + 1))
        else:
            lo, hi = min(max_m, pre_end + 1), min(max_m, max(1, mid_end))
            m = int(rng.integers(min(lo, hi), hi + 1))
        crop = make_training_example(
            spikes, ref, tokens, spans, intervals, eos_id=eos_id, wait_token_id=wait_id,
            stop_mode="nocaptions", rng=rng, force_crop=True, force_m=m,
            quantum_bins=quantum_bins, word_end_margin_ms=word_end_margin_ms,
        )
        full.update(crop_bins=m * quantum_bins, crop_target=crop["target"], is_silent=crop["is_silent"])
        if crop_ctc:
            full["crop_ctc_target"] = crop["ctc_target"]
    return full


def quanta_range(raw, maximum=None):
    lo, hi = map(int, raw.split(","))
    if lo < 1 or hi < lo or (maximum is not None and hi > maximum):
        raise ValueError(f"Invalid conversational quanta range {raw}")
    return lo, hi


class ConversationalMixture:
    def __init__(self, train, refs, tokens, spans, intervals, tokenizer, args, source=None, *, past_days=None):
        if past_days is None:
            past_days = range(getattr(args, "pretrain_max_day", 33) + 1)
        if train.group.name != "/train" or any(train.days[i] not in past_days for i in refs):
            raise ValueError("Conversation sources must be historical training trials")
        self.source = source
        self.train, self.refs, self.tokens = train, refs, tokens
        self.spans, self.intervals, self.tokenizer = spans, intervals, tokenizer
        self.max_target_tokens = min(tokenizer.model_max_length, 448) - len(tokenizer.prefix_tokens) + 1
        self.probs = np.cumsum([args.midpause_aug_prob, args.twoturn_aug_prob, args.long_silence_neg_prob])
        self.ranges = [quanta_range(args.midpause_quanta_range), quanta_range(args.twoturn_gap_quanta, 4),
                       quanta_range(args.long_silence_quanta_range)]
        self.leads = silence_donor_ranges(
            ((i, train.days[i], int(train.offsets[i+1] - train.offsets[i])) for i in refs), intervals)
        self.active = {}
        for i in refs:
            times = intervals.get(i)
            if not times:
                continue
            day = train.days[i]
            size = int(train.offsets[i + 1] - train.offsets[i])
            onset, end = times[0][0] // 20, -(-times[-1][1] // 20)
            if len(times) == len(spans[i]) and 0 <= onset < end <= size:
                self.active.setdefault(day, {})[i] = (onset, end)

    def silence(self, day, bins, rng):
        pieces = []
        pool = self.leads[day]
        while bins:
            i, begin, end = pool[rng.integers(len(pool))]
            size = end - begin
            n = min(size, bins)
            start = begin + rng.integers(size - n + 1)
            pieces.append(self.train.spikes(i)[start:start + n])
            bins -= n
        return torch.cat(pieces)

    def example(self, i, **opts):
        opts["crop_ctc"] = True
        scale = opts.pop("time_scale", 1.)
        rng, capacity = opts["rng"], opts["capacity"]
        day = self.train.days[i]
        x, ref, tokens = self.train.spikes(i), self.refs[i], self.tokens[i]
        spans, times = self.spans[i], self.intervals.get(i)
        active = self.active.get(day, {})
        branch = int(np.searchsorted(self.probs, rng.random(), side="right"))
        if branch < 3 and day in self.leads:
            lo, hi = self.ranges[branch]
            gap = QUANTUM_BINS * int(rng.integers(lo, hi + 1))
            if branch == 2 and gap <= capacity:
                return dict(spikes=self.silence(day, gap, rng), target_text="", target=[opts["wait_id"]], ctc_target=[],
                            crop_target=[], crop_bins=0, active_bins=(0, 0), is_silent=True, time_rescaled=False,
                            kd_spans=[], kd_sources={}, standard=False, intervals_ms=[])
            if i in active:
                start, end = active[i]
                clean = {i: x}
                forced = None
                offset = max(0, start - 96)
                if branch == 0 and len(spans) >= 4 and len(x) - offset + gap <= capacity:
                    j = int(rng.integers(1, len(spans)))
                    cut = -(-times[j - 1][1] // 20)
                    if cut * 20 <= times[j][0] + 19:
                        data = torch.cat([x[offset:cut], self.silence(day, gap, rng), x[cut:]])
                        shifted = list(times[:j]) + [(a + gap * 20, b + gap * 20) for a, b in times[j:]]
                        shifted = [(a - offset*20, b - offset*20) for a, b in shifted]
                        kd = [(i, start, cut, start - offset), (i, cut, end, cut + gap - offset)]
                        if rng.random() < 0.75:
                            forced = (cut - offset, j)
                        return self.composite(data, ref, tokens, spans, shifted, kd, clean, opts, forced, gap)
                if branch == 1:
                    length = end - start
                    partners = [j for j, (a, b) in active.items()
                                if j != i and length + gap + b - a <= capacity]
                    if partners:
                        j = partners[rng.integers(len(partners))]
                        a, b = active[j]
                        clean[j] = self.train.spikes(j)
                        preroll = int(rng.integers(min(start, 96, capacity - length - gap - (b-a)) + 1))
                        dst = preroll + length + gap
                        data = torch.cat([x[start-preroll:end], self.silence(day, gap, rng), clean[j][a:b]])
                        joined = ref.rstrip() + " " + self.refs[j].lstrip()
                        ids = self.tokenizer(joined, add_special_tokens=False).input_ids
                        joined_spans = token_word_boundaries(self.tokenizer, ids)
                        shifted = [(u - (start-preroll)*20, v - (start-preroll)*20) for u, v in times]
                        shifted += [(u + (dst-a)*20, v + (dst-a)*20) for u, v in self.intervals[j]]
                        if len(joined_spans) == len(shifted) and len(ids) + 1 <= self.max_target_tokens:
                            kd = [(i, start, end, preroll), (j, a, b, dst)]
                            return self.composite(data, joined, ids, joined_spans, shifted, kd, clean, opts)
        if self.source is not None:
            x, ref, tokens, spans, times = self.source(i, rng)
        # Only standard trials are eligible. Preserve inserted silence durations
        # and the native source coordinates of synthetic multi-turn examples.
        x, times, compressed = compress_trial(x, times, scale)
        mapping = {}
        ex = make_dual_view_example(x, ref, tokens, spans, times, mapping=mapping, **opts)
        ex["speed_augmented"] = compressed
        ex["time_rescaled"] |= compressed
        start, end = ex["active_bins"]
        shift = mapping["offset"] - mapping["translation"]
        # Rescaled speech lacks a one-to-one native-bin match.
        if mapping["stride"] != 1:
            start = end = 0
        ex.update(kd_spans=[(i, start + shift, end + shift, start)], kd_sources={i: x}, standard=True)
        return ex

    @staticmethod
    def composite(data, ref, tokens, spans, times, kd, clean, opts, forced=None, gap=0):
        opts = dict(opts, jitter_max=0, preonset_cap=0)
        ex = make_dual_view_example(data, ref, tokens, spans, times, **opts)
        ex.update(kd_spans=kd, kd_sources=clean, standard=False, intervals_ms=times)
        if forced:
            cut, j = forced
            quantum = opts["quantum_bins"]
            margin_bins = int(np.ceil(opts["word_end_margin_ms"] / 20))
            lo, hi = (cut + margin_bins) // quantum + 1, (cut + gap - 1) // quantum
            if lo <= hi:
                ex.update(crop_bins=quantum * int(opts["rng"].integers(lo, hi + 1)),
                          crop_target=list(tokens[:spans[j-1][1]]) + [opts["wait_id"]],
                          crop_ctc_target=encode_ctc_text_compat(" ".join(w for _, _, w in spans[:j])),
                          is_silent=False)
        return ex


def kd_windows(ex, lag, teacher_capacity):
    for index, (i, start, end, dst) in enumerate(ex["kd_spans"]):
        # The offline encoder compresses overlength inputs; native-bin slices then lack correspondence.
        if len(ex["kd_sources"][i]) <= teacher_capacity:
            count = min(end - start, len(ex["spikes"]) - dst - lag)
            if index + 1 < len(ex["kd_spans"]):
                # A delayed student frame must not land inside the inserted silence.
                count = min(count, end - start - lag)
            if count > 0:
                yield i, start, dst, count


WHISPER_LEXICAL_VOCAB = 50256
KD_LOGIT_MODES = ("legacy_top_k", "top_k_tail", "full_vocab")


def _log1mexp(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable log(1 - exp(x)) for log-probabilities x <= -1e-7."""
    xc = x.clamp_max(-1e-7)
    return torch.where(
        xc < -0.6931471805599453,
        torch.log1p(-torch.exp(xc)),
        torch.log(-torch.expm1(xc)),
    )


def _kd_supervised_mask(
    labels: torch.Tensor, eos_id: int, pad_id: int, wait_id: int, *, include_eos: bool
) -> torch.Tensor:
    if include_eos:
        mask = (labels >= 0) & (labels <= eos_id) & labels.ne(wait_id)
        if pad_id != eos_id:
            mask = mask & labels.ne(pad_id)
        return mask
    return (labels >= 0) & (labels < eos_id) & labels.ne(pad_id) & labels.ne(wait_id)


def _kd_token_ok(tok: int, eos_id: int, pad_id: int, wait_id: int, *, include_eos: bool) -> bool:
    if include_eos:
        return 0 <= tok <= eos_id and tok != wait_id and (pad_id == eos_id or tok != pad_id)
    return 0 <= tok < eos_id and tok not in (pad_id, wait_id)


def _verify_kd_d_model(model, teacher, kd_hidden_weight: float, kd_dec_hidden_weight: float) -> None:
    if teacher is not None and (kd_hidden_weight > 0.0 or kd_dec_hidden_weight > 0.0):
        s_dim = int(model.whisper.config.d_model)
        t_dim = int(teacher.whisper.config.d_model)
        if s_dim != t_dim:
            raise ValueError(
                f"Hidden/decoder-hidden KD requires matching teacher and student d_model, "
                f"got teacher={t_dim}, student={s_dim}"
            )


def _kd_logit_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor | None,
    *,
    temp: float,
    lexical: int | float,
    top_k: int = 0,
    precomputed_teacher_topk: tuple[torch.Tensor, ...] | None = None,
    mode: str = "legacy_top_k",
    eos_id: int = WHISPER_LEXICAL_VOCAB,
) -> torch.Tensor:
    """Lexical / <EOS>-inclusive KD KL in float32 supporting legacy_top_k, top_k_tail, and full_vocab."""
    if mode not in KD_LOGIT_MODES:
        raise ValueError(f"Unsupported --kd-logit-mode {mode!r}; expected one of {KD_LOGIT_MODES}")
    if mode == "top_k_tail" and top_k <= 0:
        raise ValueError("--kd-logit-mode top_k_tail requires --kd-top-k > 0")
    if student_logits.shape[0] == 0:
        return student_logits.float().sum() * 0.0
    s_f = student_logits.float()

    if mode == "full_vocab":
        assert teacher_logits is not None
        v_lim = min(int(eos_id) + 1, s_f.size(-1))
        s_sub = s_f[:, :v_lim] / temp
        t_sub = teacher_logits.float()[:, :v_lim] / temp
        return (
            F.kl_div(
                F.log_softmax(s_sub, dim=-1),
                F.softmax(t_sub, dim=-1),
                reduction="sum",
            )
            / float(lexical)
        ) * (temp ** 2)

    if mode == "top_k_tail":
        v_lim = min(int(eos_id) + 1, s_f.size(-1))
        s_sub = s_f[:, :v_lim] / temp
        if precomputed_teacher_topk is not None:
            t_top_scaled, idx, t_lse = precomputed_teacher_topk
        else:
            assert teacher_logits is not None
            t_sub = teacher_logits.float()[:, :v_lim] / temp
            if int(top_k) >= v_lim:
                return (
                    F.kl_div(
                        F.log_softmax(s_sub, dim=-1),
                        F.softmax(t_sub, dim=-1),
                        reduction="sum",
                    )
                    / float(lexical)
                ) * (temp ** 2)
            t_lse = torch.logsumexp(t_sub, dim=-1, keepdim=True)
            t_top_scaled, idx = torch.topk(t_sub, k=int(top_k), dim=-1)
        log_p_t_top = t_top_scaled - t_lse
        p_t_top = log_p_t_top.exp()
        p_t_tail = (1.0 - p_t_top.sum(dim=-1, keepdim=True)).clamp_min(1e-7)
        p_t = torch.cat((p_t_top, p_t_tail), dim=-1)

        s_lse = torch.logsumexp(s_sub, dim=-1, keepdim=True)
        log_p_s_top = torch.gather(s_sub, dim=-1, index=idx) - s_lse
        log_p_s_tail = _log1mexp(torch.logsumexp(log_p_s_top, dim=-1, keepdim=True))
        log_p_s = torch.cat((log_p_s_top, log_p_s_tail), dim=-1)
        return (F.kl_div(log_p_s, p_t, reduction="sum") / float(lexical)) * (temp ** 2)

    if top_k <= 0:
        assert teacher_logits is not None
        t_f = teacher_logits.float()
        return F.kl_div(
            F.log_softmax(s_f / temp, dim=-1),
            F.softmax(t_f / temp, dim=-1),
            reduction="sum",
        ) * (temp ** 2) / float(lexical)
    if precomputed_teacher_topk is not None:
        t_top, idx = precomputed_teacher_topk
    else:
        assert teacher_logits is not None
        t_f = teacher_logits.float()
        t_slice = t_f[:, :WHISPER_LEXICAL_VOCAB] if t_f.size(-1) > WHISPER_LEXICAL_VOCAB else t_f
        k = min(int(top_k), t_slice.size(-1))
        t_top, idx = torch.topk(t_slice, k=k, dim=-1)
    s_top = torch.gather(s_f, dim=-1, index=idx)
    if isinstance(lexical, int) and s_top.shape[0] == lexical:
        return F.kl_div(
            F.log_softmax(s_top / temp, dim=-1),
            F.softmax(t_top / temp, dim=-1),
            reduction="batchmean",
        ) * (temp ** 2)
    return (
        F.kl_div(
            F.log_softmax(s_top / temp, dim=-1),
            F.softmax(t_top / temp, dim=-1),
            reduction="sum",
        )
        / float(lexical)
    ) * (temp ** 2)


def conversation_kd(
    chunk, enc, logits, labels, ids, teacher, model, lag, hidden_weight,
    logit_weight, temp, frames, lexical, *,
    kd_top_k: int = 0,
    kd_logit_mode: str = "legacy_top_k",
    kd_dec_hidden_weight: float = 0.0,
    denom_dec_tokens: int | float = 1,
    valid_logits: torch.Tensor | None = None,
    valid_dec_hidden: torch.Tensor | None = None,
    bidirectional: bool = False,
    return_dec_hidden: bool = False,
):
    _verify_kd_d_model(model, teacher, hidden_weight, kd_dec_hidden_weight)
    dev = enc.last_hidden_state.device
    hidden = enc.last_hidden_state.new_zeros((), dtype=torch.float32)
    soft = hidden
    dec_kd = hidden
    capacity = teacher.whisper.model.encoder.embed_positions.num_embeddings
    enc_xs, enc_days = [], []
    row_windows = []
    dec_requests = []
    for row, ex in enumerate(chunk):
        windows = list(kd_windows(ex, lag, capacity)) if hidden_weight else []
        sources = {i for i, _, _, _ in windows}
        use_logits = bool(ex["standard"] and logit_weight and lexical)
        use_dec_h = bool(ex["standard"] and kd_dec_hidden_weight and denom_dec_tokens)
        if use_logits or use_dec_h:
            sources.update(ex["kd_sources"])
        src_to_enc_idx = {}
        day_id = ex.get("day_id", -1)
        for i in sorted(sources):
            enc_idx = len(enc_xs)
            src_to_enc_idx[i] = enc_idx
            enc_xs.append(ex["kd_sources"][i].to(dev, non_blocking=True))
            enc_days.append(day_id)
            if use_logits or use_dec_h:
                dec_requests.append((row, enc_idx))
        if windows:
            row_windows.append((row, windows, src_to_enc_idx))
    if not enc_xs:
        return (hidden, soft, dec_kd) if return_dec_hidden else (hidden, soft)

    cw = _import_causal_module()
    fast_dec = bool(getattr(model, "fast_causal_attn", True))
    cfg = model.whisper.config
    eos_id, pad_id, wait_id = int(cfg.eos_token_id), int(cfg.pad_token_id), int(model.wait_token_id)
    include_eos = kd_logit_mode in ("top_k_tail", "full_vocab")
    want_logits = bool(logit_weight and lexical and dec_requests)
    want_dec_h = bool(kd_dec_hidden_weight and denom_dec_tokens and dec_requests)
    logit_tok_ok = _kd_supervised_mask(labels, eos_id, pad_id, wait_id, include_eos=include_eos) if want_logits else None
    dec_tok_ok = _kd_supervised_mask(labels, eos_id, pad_id, wait_id, include_eos=True) if want_dec_h else None

    enc_sel = None
    row_sel = None
    req_logit_mask = None
    req_dec_mask = None
    if dec_requests:
        enc_sel = torch.tensor([e_idx for _, e_idx in dec_requests], dtype=torch.long, device=dev)
        row_sel = torch.tensor([r_idx for r_idx, _ in dec_requests], dtype=torch.long, device=dev)
        if want_logits and logit_tok_ok is not None:
            req_logit_mask = logit_tok_ok.index_select(0, row_sel)
        if want_dec_h and dec_tok_ok is not None:
            req_dec_mask = dec_tok_ok.index_select(0, row_sel)

    t_sparse_logits_raw = None
    t_sparse_dec_h_raw = None
    with torch.inference_mode():
        clean_all = teacher.encode(enc_xs, **day_options(teacher, enc_days))
        if dec_requests:
            assert enc_sel is not None and row_sel is not None
            sub_clean = BaseModelOutput(last_hidden_state=clean_all.last_hidden_state.index_select(0, enc_sel))
            t_dec_h = cw.forward_whisper_decoder_hidden(
                teacher, sub_clean, ids.index_select(0, row_sel), allow_fast=fast_dec
            )
            if req_logit_mask is not None:
                t_sparse_h = t_dec_h[req_logit_mask]
                proj_w = teacher.whisper.proj_out.weight
                proj_b = teacher.whisper.proj_out.bias
                if kd_logit_mode == "legacy_top_k" and kd_top_k > 0 and proj_w.size(0) > WHISPER_LEXICAL_VOCAB:
                    v_cap = WHISPER_LEXICAL_VOCAB
                elif include_eos and proj_w.size(0) > eos_id + 1:
                    v_cap = eos_id + 1
                else:
                    v_cap = proj_w.size(0)
                t_sparse_logits_raw = F.linear(
                    t_sparse_h,
                    proj_w[:v_cap],
                    None if proj_b is None else proj_b[:v_cap],
                ).float()
            if req_dec_mask is not None:
                t_sparse_dec_h_raw = t_dec_h[req_dec_mask].float()
        clean_hidden_raw = clean_all.last_hidden_state if row_windows else None

    t_sparse_logits = t_sparse_logits_raw.clone() if t_sparse_logits_raw is not None else None
    t_sparse_dec_h = t_sparse_dec_h_raw.clone() if t_sparse_dec_h_raw is not None else None
    clean_hidden = clean_hidden_raw.clone() if clean_hidden_raw is not None else None

    distinct_rows = len(dec_requests) == len({r for r, _ in dec_requests})
    valid_mask = labels.ne(-100) if (valid_logits is not None or valid_dec_hidden is not None) else None

    def _gather_from_valid(sparse_tensor: torch.Tensor, tok_ok: torch.Tensor, req_mask: torch.Tensor) -> torch.Tensor:
        assert valid_mask is not None and row_sel is not None
        if distinct_rows:
            std_rows = torch.zeros(len(chunk), dtype=torch.bool, device=dev)
            std_rows[row_sel] = True
            return sparse_tensor[(std_rows[:, None] & tok_ok)[valid_mask]]
        row_counts = valid_mask.sum(dim=1)
        row_starts = F.pad(row_counts.cumsum(dim=0)[:-1], (1, 0))
        pieces = []
        for k_idx, (r_idx, _) in enumerate(dec_requests):
            r_valid = valid_mask[r_idx]
            r_sub = req_mask[k_idx][r_valid]
            start_i = int(row_starts[r_idx].item())
            end_i = start_i + int(row_counts[r_idx].item())
            pieces.append(sparse_tensor[start_i:end_i][r_sub])
        return torch.cat(pieces, dim=0) if pieces else sparse_tensor[:0]

    if want_logits and t_sparse_logits is not None and req_logit_mask is not None and logit_tok_ok is not None:
        if valid_logits is not None:
            s_sparse_logits = _gather_from_valid(valid_logits, logit_tok_ok, req_logit_mask)
        else:
            assert row_sel is not None
            s_sparse_logits = logits.index_select(0, row_sel)[req_logit_mask]
        soft = soft + _kd_logit_kl_loss(
            s_sparse_logits,
            t_sparse_logits,
            temp=temp,
            lexical=lexical,
            top_k=kd_top_k,
            mode=kd_logit_mode,
            eos_id=eos_id,
        )

    if want_dec_h and t_sparse_dec_h is not None and req_dec_mask is not None and dec_tok_ok is not None:
        if valid_dec_hidden is None:
            s_dec_all = cw.forward_whisper_decoder_hidden(model, enc, ids, allow_fast=fast_dec)
            assert row_sel is not None
            s_sparse_dec_h = s_dec_all.index_select(0, row_sel)[req_dec_mask].float()
        else:
            s_sparse_dec_h = _gather_from_valid(valid_dec_hidden, dec_tok_ok, req_dec_mask).float()
        if s_sparse_dec_h.shape[0] > 0:
            dec_cos = 1.0 - F.cosine_similarity(s_sparse_dec_h, t_sparse_dec_h, dim=-1)
            dec_kd = dec_kd + dec_cos.sum() / float(denom_dec_tokens)

    eff_lag = 0 if bidirectional else lag
    if clean_hidden is not None:
        for row, windows, src_to_enc_idx in row_windows:
            for src, start, dst, n in windows:
                enc_idx = src_to_enc_idx[src]
                dst_shifted = dst + model.prefix_sink_bins + eff_lag
                similarity = F.cosine_similarity(
                    enc.last_hidden_state[row, dst_shifted : dst_shifted + n].float(),
                    clean_hidden[enc_idx, start : start + n].float(),
                    dim=-1,
                )
                hidden = hidden + (1 - similarity).sum() / float(frames)
    return (hidden, soft, dec_kd) if return_dec_hidden else (hidden, soft)


INIT_FROM_TEACHER_MODES = ("none", "day_only", "day_ctc", "all")


def warm_start_from_teacher(model, path: Path | None, mode: str, out: Path, resume: bool, manifest: dict, *, anchors=None, extra_days=()) -> dict | None:
    """Optionally copy compatible day_input, phoneme41 CTC head, and encoder LoRA weights from offline Teacher."""
    if mode == "none" or path is None:
        return None
    if mode not in INIT_FROM_TEACHER_MODES:
        raise ValueError(f"Unsupported --init-from-teacher mode {mode!r}; expected one of {INIT_FROM_TEACHER_MODES}")
    checkpoint, digest = fd.load_checkpoint(path)
    fd.verify_training_days(checkpoint.get("manifest") or {}, manifest)
    info = fd.read_run_info(path.parent) if (path.parent / "run.json").is_file() else {}
    if int(checkpoint.get("in_channels", info.get("in_channels", model.in_channels))) != model.in_channels:
        raise ValueError("Teacher and student cache channel counts differ")
    resuming = resume and (out / "LAST.pt").exists()
    if resuming and anchors is None:
        return dict(digest=digest, mode=mode, applied=False, copied={})

    cw = _import_causal_module()
    raw_teacher = checkpoint.get("ema") or checkpoint["model"]
    t_state = {fd.clean_param_name(k): v for k, v in raw_teacher.items()}
    s_map = dict(cw.learned_parameters(model))

    day_copied = 0
    ctc_copied = 0
    lora_pairs_copied = 0
    lora_pairs_rank_expanded = 0
    lora_pairs_skipped_dim = 0

    with torch.no_grad():
        # 1. Physical-array 45-day / historical-day alignment maps (day_input.*).
        extra_prefixes = tuple(f"day_input.maps.{d}." for d in extra_days)
        s_day_keys = {k for k in s_map if k.startswith("day_input.") and not k.startswith(extra_prefixes)}
        t_day_keys = {k for k in t_state if k.startswith("day_input.")}
        if s_day_keys:
            if not t_day_keys:
                raise ValueError("--init-from-teacher requires day_input.* weights in --teacher-ckpt")
            if s_day_keys != t_day_keys:
                raise ValueError(
                    "Teacher and student day_input.* keys do not match "
                    f"(missing={sorted(s_day_keys - t_day_keys)}, unexpected={sorted(t_day_keys - s_day_keys)})"
                )
            for k in sorted(s_day_keys):
                if s_map[k].shape != t_state[k].shape:
                    raise ValueError(
                        f"Teacher day_input shape mismatch for {k!r}: "
                        f"expected {tuple(s_map[k].shape)}, got {tuple(t_state[k].shape)}"
                    )
            for k in sorted(s_day_keys):
                if anchors is not None:
                    anchors[k.removeprefix("day_input.")] = t_state[k].detach().clone()
                if not resuming:
                    s_map[k].copy_(t_state[k])
                day_copied += 1

        if resuming:
            return dict(digest=digest, mode=mode, applied=False, copied={})

        # 2. Adapter-level 41-phoneme CTC head (Teacher aux_ctc.* -> Student phoneme_ctc_head.*).
        if mode in ("day_ctc", "all") and "phoneme_ctc_head.weight" in s_map:
            src_prefix = (
                "aux_ctc." if "aux_ctc.weight" in t_state
                else ("phoneme_ctc_head." if "phoneme_ctc_head.weight" in t_state else None)
            )
            if src_prefix is not None:
                t_w, t_b = t_state[src_prefix + "weight"], t_state[src_prefix + "bias"]
                s_w, s_b = s_map["phoneme_ctc_head.weight"], s_map["phoneme_ctc_head.bias"]
                if t_w.shape == s_w.shape and t_b.shape == s_b.shape:
                    s_w.copy_(t_w)
                    s_b.copy_(t_b)
                    ctc_copied = 2

        # 3. Whisper LoRA projections (*.{a,b}.weight), supporting lossless rank expansion (r_student >= r_teacher).
        if mode == "all":
            s_lora_a = sorted(k for k in s_map if k.endswith(".a.weight"))
            for k_a in s_lora_a:
                k_b = k_a[: -len(".a.weight")] + ".b.weight"
                if k_a not in t_state or k_b not in t_state:
                    continue  # e.g. student has attn_ffn (fc1/fc2) while teacher has attn only -> keep fresh causal init
                t_a, t_b = t_state[k_a], t_state[k_b]
                s_a, s_b = s_map[k_a], s_map[k_b]
                if t_a.ndim != 2 or t_b.ndim != 2 or t_a.shape[0] != t_b.shape[1]:
                    raise ValueError(f"Malformed teacher LoRA pair ({k_a}, {k_b}): {tuple(t_a.shape)}, {tuple(t_b.shape)}")
                if (t_a.shape[1], t_b.shape[0]) != (s_a.shape[1], s_b.shape[0]):
                    # Cross-size teacher -> student (e.g. Small d=768 -> Base d=512): skip incompatible d_model cleanly.
                    lora_pairs_skipped_dim += 1
                    continue
                r_t, r_s = int(t_a.shape[0]), int(s_a.shape[0])
                if r_s < r_t:
                    raise ValueError(
                        f"Student lora_rank ({r_s}) < teacher lora_rank ({r_t}) for {k_a!r}; "
                        "increase --lora-rank or use --init-from-teacher day_ctc"
                    )
                # Preserve Kaiming initialization on extra rows s_a[r_t:] and zero s_b[:, r_t:]
                # so B_s @ A_s == B_t @ A_t exactly at Step 0 while extra rank directions have live gradients.
                s_a[:r_t, :].copy_(t_a)
                s_b.zero_()
                s_b[:, :r_t].copy_(t_b)
                lora_pairs_copied += 1
                if r_s > r_t:
                    lora_pairs_rank_expanded += 1

    total_copied = day_copied + ctc_copied + 2 * lora_pairs_copied
    if total_copied == 0:
        raise ValueError(f"--init-from-teacher={mode!r} matched zero compatible tensors from {path}")
    if hasattr(model, "_invalidate_learned_parameters_cache"):
        model._invalidate_learned_parameters_cache()
    return dict(
        digest=digest,
        mode=mode,
        applied=True,
        copied=dict(
            day_input_tensors=day_copied,
            phoneme_ctc_tensors=ctc_copied,
            lora_pairs=lora_pairs_copied,
            lora_pairs_rank_expanded=lora_pairs_rank_expanded,
            lora_pairs_skipped_dim=lora_pairs_skipped_dim,
        ),
    )


def warm_start(model, path, out, resume, manifest):
    if path is None or (resume and (out / "LAST.pt").exists()):
        return
    state, digest = fd.load_checkpoint(path)
    if state.get("manifest") != manifest:
        raise ValueError("Warm-start checkpoint historical split mismatch")
    _import_causal_module().restore(model, state.get("ema_state") or state["model"], initialize_new_heads=True)
    return digest


def decoder_targets(targets, prompt, pad_id, max_positions):
    """Collate inputs and labels together for one microbatch and one host-to-device copy."""
    width = len(prompt) + max(map(len, targets)) - 1
    if width > max_positions:
        raise ValueError("Transcription exceeds Whisper decoder context")
    ids, labels = [], []
    for target in targets:
        pad = width - (len(prompt) + len(target) - 1)
        ids.append(list(prompt) + list(target[:-1]) + [pad_id] * pad)
        labels.append([-100] * (len(prompt) - 1) + list(target) + [-100] * pad)
    return torch.tensor([ids, labels], dtype=torch.long, device="cpu")


def _stage_ctc_targets(targets: list[list[int]], device: torch.device):
    """Pre-build and pin flat CTC targets on CPU worker when every row in the microbatch is non-empty."""
    if not targets or any(len(t) == 0 for t in targets):
        return None
    lens = torch.tensor([len(t) for t in targets], dtype=torch.long, device="cpu")
    flat = fd.pin_for_training(
        torch.tensor([tok for t in targets for tok in t], dtype=torch.long, device="cpu"), device
    )
    lens_f = fd.pin_for_training(lens.float(), device)
    return flat, lens, lens_f


def prepare_decoder_batches(examples, micro_batch, prompt, pad_id, max_positions, crop_weight, device):
    def prepare(targets):
        return fd.pin_for_training(decoder_targets(targets, prompt, pad_id, max_positions), device)

    batches = []
    for start in range(0, len(examples), micro_batch):
        chunk = examples[start:start + micro_batch]
        full = prepare([ex["target"] for ex in chunk])
        crops = [ex["crop_target"] for ex in chunk if ex["crop_target"]]
        batches.append((full, prepare(crops) if crop_weight and crops else None))
    return batches


def teacher_forced(model, encoder, targets, prompt, *, staged=None):
    if staged is None:
        cfg = model.whisper.config
        staged = decoder_targets(targets, prompt, cfg.pad_token_id, cfg.max_target_positions)
    device = encoder.last_hidden_state.device
    ids, labels = staged.to(device, non_blocking=True).unbind()
    cw = _import_causal_module()
    fast_dec = bool(getattr(model, "fast_causal_attn", True))
    dec_hidden = cw.forward_whisper_decoder_hidden(model, encoder, ids, allow_fast=fast_dec)
    logits = model.whisper.proj_out(dec_hidden)
    return logits, labels, ids


def _teacher_forced_sparse(model, encoder, targets, prompt, *, staged=None, return_dec_hidden: bool = False):
    """Project only valid (labels != -100) decoder tokens through 51,865-vocab proj_out."""
    if staged is None:
        cfg = model.whisper.config
        staged = decoder_targets(targets, prompt, cfg.pad_token_id, cfg.max_target_positions)
    device = encoder.last_hidden_state.device
    ids, labels = staged.to(device, non_blocking=True).unbind()
    cw = _import_causal_module()
    fast_dec = bool(getattr(model, "fast_causal_attn", True))
    dec_hidden = cw.forward_whisper_decoder_hidden(model, encoder, ids, allow_fast=fast_dec)
    valid_mask = labels.ne(-100)
    valid_labels = labels[valid_mask]
    valid_dec_hidden = dec_hidden[valid_mask]
    valid_logits = model.whisper.proj_out(valid_dec_hidden)
    if return_dec_hidden:
        return valid_logits, valid_labels, labels, ids, valid_dec_hidden
    return valid_logits, valid_labels, labels, ids


AUDIO_REHEARSAL_AUG_DEFAULTS = {
    "audio_rehearsal_stretch_range": "1.0,1.0",
    "audio_rehearsal_noise_sd": 0.0,
    "audio_rehearsal_pre_pad_max": 0,
    "audio_rehearsal_post_pad_max": 0,
    "audio_rehearsal_specaug_freq": 0,
    "audio_rehearsal_specaug_time": 0,
}


def parse_audio_stretch_range(spec: str) -> tuple[float, float]:
    parts = [s.strip() for s in str(spec).split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected 'min,max' for --audio-rehearsal-stretch-range, got {spec!r}")
    lo, hi = float(parts[0]), float(parts[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo <= hi):
        raise ValueError(f"Invalid --audio-rehearsal-stretch-range {spec!r}: require 0 < min <= max")
    return lo, hi


class _MicrobatchLoss(torch.nn.Module):
    """Run each custom encoder/decoder loss inside DDP's forward/backward boundary."""

    def __init__(self, student):
        super().__init__()
        self.student = student

    def forward(self, compute, start):
        loss, metrics = compute(start)
        if not loss.requires_grad:
            # Empty tail shard or rehearsal before LoRA activation. Trigger the
            # reducer on a parameter also used by every nonempty neural batch.
            loss = loss + self.student.adapter.project.weight.flatten()[0] * 0
        return loss, metrics


def _backward_microbatch(compute, start, ddp, *, sync, scale=1, rehearsal=False):
    if ddp is None:
        loss, metrics = compute(start)
        if not rehearsal or loss.requires_grad:
            loss.backward()
    else:
        with (nullcontext() if sync else ddp.no_sync()):
            loss, metrics = ddp(compute, start)
            (loss * scale).backward()
    return metrics.detach()


def _accumulate_neural(compute, n_local, micro_batch, metric_names, device, ddp, audio_backward):
    # Neural losses use global denominators. Undo DDP's averaging for these
    # disjoint contributions only. Rehearsal is replicated and already normalized.
    world = ddp.process_group.size() if ddp is not None else 1

    def empty_shard(start):
        zeros = torch.zeros(len(metric_names), device=device)
        return zeros[0], zeros

    rows = []
    for lo in range(0, max(1, n_local), micro_batch):
        sync = lo + micro_batch >= n_local and audio_backward is None
        rows.append(_backward_microbatch(compute if n_local else empty_shard, lo, ddp, sync=sync, scale=world))
    if audio_backward is not None:
        audio_backward()
    metrics = torch.stack(rows)
    if ddp is not None:
        metrics = metrics.sum(0, keepdim=True)
        dist.all_reduce(metrics)
    return metrics


class AudioRehearsal:
    """Stream packed mels and accumulate clean-speech gradients on selected neural steps."""

    def __init__(self, cache, tokenizer, eos_id, args):
        self.args = args
        self.frames = cache["log_mel"]
        self.offsets = cache["offsets"][:]
        sentences = cache["sentence"].asstr()[:].tolist()
        if (cache.attrs.get("sample_rate") != 16000 or cache.attrs.get("n_mels") != 80
                or self.frames.ndim != 2 or self.frames.shape[1] != 80 or self.frames.dtype != np.float16
                or self.offsets.dtype != np.int64 or self.offsets.shape != (len(sentences) + 1,)
                or not sentences or self.offsets[0] != 0 or self.offsets[-1] != len(self.frames)
                or np.any(np.diff(self.offsets) <= 0)):
            raise ValueError("Invalid packed Whisper mel cache")
        self.targets = [ids + [eos_id] for ids in tokenizer(sentences, add_special_tokens=False).input_ids]
        self.ctc = [encode_ctc_text_compat(text) for text in sentences] if args.audio_rehearsal_ctc_weight else None
        self.stretch_range = parse_audio_stretch_range(getattr(args, "audio_rehearsal_stretch_range", "1.0,1.0"))
        self.noise_sd = float(getattr(args, "audio_rehearsal_noise_sd", 0.0))
        self.pre_pad_max = int(getattr(args, "audio_rehearsal_pre_pad_max", 0))
        self.post_pad_max = int(getattr(args, "audio_rehearsal_post_pad_max", 0))
        self.specaug_freq = int(getattr(args, "audio_rehearsal_specaug_freq", 0))
        self.specaug_time = int(getattr(args, "audio_rehearsal_specaug_time", 0))
        self.has_aug = (
            self.stretch_range != (1.0, 1.0)
            or self.noise_sd > 0.0
            or self.pre_pad_max > 0
            or self.post_pad_max > 0
            or self.specaug_freq > 0
            or self.specaug_time > 0
        )

    def _augment_mel(self, mel: torch.Tensor, rng: np.random.Generator, max_mel_frames: int) -> torch.Tensor:
        """Apply T15-matched time-stretch, silence padding, SpecAugment, and mel noise deterministically."""
        x = mel.float()
        lo, hi = self.stretch_range
        if lo != 1.0 or hi != 1.0:
            factor = lo if lo == hi else float(rng.uniform(lo, hi))
            new_t = min(max_mel_frames, max(2, int(round(x.size(1) * factor))))
            if new_t != x.size(1):
                x = F.interpolate(x.unsqueeze(0), size=new_t, mode="linear", align_corners=False).squeeze(0)
        floor = x.amin(dim=1, keepdim=True)
        speech_len = x.size(1)
        if self.specaug_freq > 0 or self.specaug_time > 0:
            x = x.clone()
            n_mels = x.size(0)
            if self.specaug_freq > 0:
                f_lim = min(self.specaug_freq, n_mels)
                for _ in range(2):
                    w = int(rng.integers(0, f_lim + 1))
                    if w > 0:
                        f0 = int(rng.integers(0, n_mels - w + 1))
                        x[f0:f0 + w, :] = floor[f0:f0 + w, :]
            if self.specaug_time > 0 and speech_len > 2:
                t_lim = min(self.specaug_time, max(1, int(0.15 * speech_len)))
                for _ in range(2):
                    w = int(rng.integers(0, t_lim + 1))
                    if w > 0:
                        t0 = int(rng.integers(0, speech_len - w + 1))
                        x[:, t0:t0 + w] = floor
        if self.pre_pad_max > 0 or self.post_pad_max > 0:
            avail = max(0, max_mel_frames - x.size(1))
            pre = int(rng.integers(0, self.pre_pad_max + 1)) if self.pre_pad_max > 0 else 0
            post = int(rng.integers(0, self.post_pad_max + 1)) if self.post_pad_max > 0 else 0
            if pre + post > avail:
                pre = min(pre, avail)
                post = min(post, max(0, avail - pre))
            parts = []
            if pre > 0:
                parts.append(floor.expand(-1, pre))
            parts.append(x)
            if post > 0:
                parts.append(floor.expand(-1, post))
            if len(parts) > 1:
                x = torch.cat(parts, dim=1)
        if self.noise_sd > 0.0:
            noise = rng.standard_normal(x.shape, dtype=np.float32) * self.noise_sd
            x = x + torch.from_numpy(noise)
        return x

    def backward(self, model, prompt, rng, device, *, stem_aligner: StemAligner | None = None, ddp=None):
        """Normalize CE over all supervised tokens and CTC over all sampled utterances."""
        args = self.args
        ids = rng.integers(len(self.targets), size=args.audio_rehearsal_batch_size)
        n_tokens = sum(len(self.targets[i]) for i in ids)
        totals = torch.zeros(2, device=device)
        max_mel_frames = max(2, 2 * (model.whisper.model.encoder.embed_positions.num_embeddings - model.prefix_sink_bins) - 1)

        def compute(start):
            rows = ids[start:start + args.micro_batch_size]
            mels = [torch.from_numpy(self.frames[self.offsets[i]:self.offsets[i + 1]].T) for i in rows]
            if self.has_aug:
                mels = [self._augment_mel(m, rng, max_mel_frames) for m in mels]
            with fd.autocast(device):
                enc = model.encode_audio_rehearsal(mels, causal_stem=args.audio_rehearsal_causal_stem)
                if stem_aligner is not None and getattr(enc, "stem_embeds", None) is not None:
                    stem_aligner.update(enc.stem_embeds, [n - model.prefix_sink_bins for n in enc.valid_lengths_cpu])
                logits, labels, _, _ = _teacher_forced_sparse(model, enc, [self.targets[i] for i in rows], prompt)
                ce = F.cross_entropy(logits.float(), labels, reduction="sum") / n_tokens
                ctc = ce.new_zeros(())
                if self.ctc is not None:
                    targets = [self.ctc[i] for i in rows]
                    ctc = F.ctc_loss(
                        enc.ctc_logits.float().log_softmax(-1).transpose(0, 1),
                        torch.tensor([t for seq in targets for t in seq], dtype=torch.long, device=device),
                        [n - model.prefix_sink_bins for n in enc.valid_lengths_cpu],
                        [len(seq) for seq in targets], blank=0, zero_infinity=True,
                    ) * (len(rows) / len(ids))
                loss = args.audio_rehearsal_weight * (ce + args.audio_rehearsal_ctc_weight * ctc)
            return loss, torch.stack((ce.detach(), ctc.detach()))

        for start in range(0, len(ids), args.micro_batch_size):
            totals += _backward_microbatch(
                compute, start, ddp, sync=start + args.micro_batch_size >= len(ids), rehearsal=True,
            )
        if ddp is not None:
            dist.all_reduce(totals)
            totals /= ddp.process_group.size()
        return totals


class StemAligner:
    """Training-only Layer-0 moment + CORAL alignment to the frozen Whisper audio stem (+0 deployed params)."""

    def __init__(self, device: torch.device, *, momentum: float = 0.05):
        self.device = device
        self.momentum = float(momentum)
        self.mean: torch.Tensor | None = None
        self.std: torch.Tensor | None = None
        self.cov: torch.Tensor | None = None

    @staticmethod
    def _moments(frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Disable AMP autocast so (xc.T @ xc) stays fp32 under bf16/fp16 CUDA training.
        dev_type = frames.device.type if frames.device.type in ("cuda", "cpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            x = frames.float()
            mu = x.mean(dim=0)
            xc = x - mu
            n = max(1, x.size(0) - 1)
            cov = (xc.T @ xc) / float(n)
            sd = cov.diag().clamp_min(1e-6).sqrt()
            return mu, sd, cov

    @torch.no_grad()
    def update(self, stem_embeds: torch.Tensor, lengths: Sequence[int]) -> None:
        pieces = [stem_embeds[i, :n] for i, n in enumerate(lengths) if n > 0]
        if not pieces:
            return
        frames = torch.cat(pieces, dim=0)
        if frames.size(0) < 2:
            return
        mu, sd, cov = self._moments(frames)
        if self.mean is None:
            self.mean, self.std, self.cov = mu.detach().float().clone(), sd.detach().float().clone(), cov.detach().float().clone()
        else:
            m = self.momentum
            self.mean.lerp_(mu.detach().float(), m)
            self.std.lerp_(sd.detach().float(), m)
            self.cov.lerp_(cov.detach().float(), m)

    @torch.no_grad()
    def prewarm(self, audio: AudioRehearsal, model, seed: int, max_utts: int = 64) -> None:
        n_total = len(audio.targets)
        if n_total == 0:
            return
        rng = np.random.default_rng([int(seed), 918273])
        count = min(int(max_utts), n_total)
        ids = rng.choice(n_total, size=count, replace=False)
        max_mel_frames = max(2, 2 * (model.whisper.model.encoder.embed_positions.num_embeddings - model.prefix_sink_bins) - 1)
        was_training = model.training
        model.eval()
        all_frames = []
        bs = max(1, int(audio.args.micro_batch_size))
        for start in range(0, len(ids), bs):
            rows = ids[start:start + bs]
            mels = [torch.from_numpy(audio.frames[audio.offsets[i]:audio.offsets[i + 1]].T) for i in rows]
            if audio.has_aug:
                mels = [audio._augment_mel(m, rng, max_mel_frames) for m in mels]
            conv1, conv2 = model.audio_stem["conv1"], model.audio_stem["conv2"]
            mel_lens = [m.size(1) for m in mels]
            lengths = [(n + 1) // 2 for n in mel_lens]
            padded = torch.nn.utils.rnn.pad_sequence([m.T for m in mels], batch_first=True).transpose(1, 2).to(conv1.weight)
            def _conv(x, layer):
                if audio.args.audio_rehearsal_causal_stem:
                    return F.gelu(F.conv1d(F.pad(x, (2, 0)), layer.weight, layer.bias, stride=layer.stride))
                return F.gelu(layer(x))
            x = _conv(padded, conv1)
            if not audio.args.audio_rehearsal_causal_stem:
                end = torch.tensor(mel_lens, device=x.device)[:, None]
                x = x.masked_fill((torch.arange(x.size(-1), device=x.device) >= end)[:, None], 0)
            x = _conv(x, conv2).transpose(1, 2)
            for i, n in enumerate(lengths):
                if n > 0:
                    all_frames.append(x[i, :n].float())
        if was_training:
            model.train()
        if all_frames:
            frames = torch.cat(all_frames, dim=0)
            if frames.size(0) >= 2:
                mu, sd, cov = self._moments(frames)
                self.mean, self.std, self.cov = mu.detach().clone(), sd.detach().clone(), cov.detach().clone()

    def loss(self, stem_embeds: torch.Tensor, chunk: Sequence[dict]) -> torch.Tensor:
        zero = stem_embeds.new_zeros((), dtype=torch.float32)
        if self.mean is None or self.std is None or self.cov is None:
            return zero
        pieces = []
        t_max = stem_embeds.size(1)
        for i, ex in enumerate(chunk):
            if ex.get("is_silent", False):
                continue
            lo, hi = ex.get("active_bins", (0, len(ex["spikes"])))
            lo = max(0, min(int(lo), t_max))
            hi = max(lo, min(int(hi), t_max))
            if hi - lo > 0:
                pieces.append(stem_embeds[i, lo:hi])
        if not pieces:
            return zero
        frames = torch.cat(pieces, dim=0)
        if frames.size(0) < 2:
            return zero
        mu, sd, cov = self._moments(frames)
        # Standard Deep CORAL Frobenius scaling: (1 / (4*d)) * ||C_s - C_t||_F^2
        # keeps covariance alignment O(0.05-0.15), on par with mean and std MSE.
        coral_cov = (cov - self.cov).pow(2).sum() / (4.0 * float(cov.size(0)))
        return (
            F.mse_loss(mu, self.mean)
            + F.mse_loss(sd, self.std)
            + coral_cov
        )


def slice_encoder_prefixes(model, encoder, row_indices, crop_bins):
    hidden = encoder.last_hidden_state
    rows = torch.as_tensor(row_indices, device=hidden.device)
    sink = model.prefix_sink_bins
    lengths_list = [c + sink for c in crop_bins]
    valid_cpu = getattr(encoder, "valid_lengths_cpu", None)
    if valid_cpu is not None:
        if any(length > valid_cpu[r] for r, length in zip(row_indices, lengths_list, strict=True)):
            raise ValueError("Crop extends beyond the arrived encoder context")
    lengths = torch.tensor(lengths_list, dtype=torch.long, device=hidden.device)
    if valid_cpu is None and torch.any(lengths > encoder.valid_lengths.index_select(0, rows)):
        raise ValueError("Crop extends beyond the arrived encoder context")
    width = max(lengths_list)
    cropped = BaseModelOutput(last_hidden_state=hidden.index_select(0, rows)[:, :width])
    cropped.__dict__["valid_lengths"] = lengths
    cropped.__dict__["valid_lengths_cpu"] = lengths_list
    cropped.__dict__["encoder_attention_mask"] = model._build_cross_attn_mask(lengths, width)
    return cropped


def _batched_crop_ctc_loss(model, crop_source, crops, selected, silence_ctc_weight: float) -> torch.Tensor | None:
    entries = [(sel_i, row, ex) for sel_i, (row, ex) in enumerate(selected) if "crop_ctc_target" in ex]
    if not entries:
        return None
    dev = crop_source.last_hidden_state.device
    if model.ctc_tap == "adapter":
        max_cb = max(ex["crop_bins"] for _, _, ex in entries)
        row_t = torch.tensor([row for _, row, _ in entries], dtype=torch.long, device=dev)
        c_hidden = crop_source.adapter_out.index_select(0, row_t)[:, :max_cb]
    elif len(entries) == len(selected):
        c_hidden = crops.last_hidden_state[:, model.prefix_sink_bins :]
    else:
        sel_t = torch.tensor([sel_i for sel_i, _, _ in entries], dtype=torch.long, device=dev)
        c_hidden = crops.last_hidden_state.index_select(0, sel_t)[:, model.prefix_sink_bins :]
    c_lp = model.ctc_head(c_hidden).float().log_softmax(dim=-1)
    active_k, silent_k = [], []
    for k, (_, _, ex) in enumerate(entries):
        tgt = ex["crop_ctc_target"]
        cb = int(ex["crop_bins"])
        if len(tgt) > 0:
            repeats = sum(1 for a, b in zip(tgt, tgt[1:]) if a == b)
            if len(tgt) + repeats <= cb:
                active_k.append((k, cb, tgt))
        else:
            silent_k.append((k, cb))
    total = c_lp.sum() * 0.0
    if active_k:
        if len(active_k) == len(entries):
            lp_act = c_lp.transpose(0, 1)
        else:
            act_t = torch.tensor([k for k, _, _ in active_k], dtype=torch.long, device=dev)
            lp_act = c_lp.index_select(0, act_t).transpose(0, 1)
        in_lens = torch.tensor([cb for _, cb, _ in active_k], dtype=torch.long)
        tgt_lens = torch.tensor([len(tgt) for _, _, tgt in active_k], dtype=torch.long)
        flat_tgts = torch.tensor([tok for _, _, tgt in active_k for tok in tgt], dtype=torch.long, device=dev)
        raw_ctc = F.ctc_loss(lp_act, flat_tgts, in_lens, tgt_lens, blank=0, reduction="none", zero_infinity=True)
        total = total + (raw_ctc / tgt_lens.to(dev).float()).sum()
    if silent_k and silence_ctc_weight != 0.0:
        silent_terms = [-c_lp[k, :cb, 0].mean() for k, cb in silent_k]
        total = total + float(silence_ctc_weight) * torch.stack(silent_terms).sum()
    return total


def _teacher_input_len(ex: dict, *, kd_trim_teacher_flush: bool = False, flush_pad_bins: int = 0) -> int:
    s_len = len(ex["spikes"])
    if not kd_trim_teacher_flush:
        return s_len
    trim = int(ex.get("flush_pad_bins", flush_pad_bins))
    if trim <= 0:
        return s_len
    return max(1, s_len - trim)


def _active_kd_window(
    ex,
    teacher_capacity: int,
    kd_hidden_lag_bins: int,
    *,
    kd_trim_teacher_flush: bool = False,
    flush_pad_bins: int = 0,
) -> tuple[int, int]:
    # Offline compression changes the time coordinate even for early speech in a long trial.
    s_len = len(ex["spikes"])
    t_len = _teacher_input_len(ex, kd_trim_teacher_flush=kd_trim_teacher_flush, flush_pad_bins=flush_pad_bins)
    if t_len > teacher_capacity:
        return 0, 0
    start, end = ex["active_bins"]
    end = min(end, t_len, s_len - kd_hidden_lag_bins)
    return start, max(start, end)


def train_dual_view_batch(
    model, optimizer, examples, prompt, micro_batch, device, *, crop_weight, lambda_ctc,
    silence_ctc_weight, teacher=None, kd_hidden_weight=0.0, kd_hidden_lag_bins=16,
    kd_logit_weight=0.0, kd_dec_hidden_weight=0.0, kd_temp=2.0, kd_top_k: int = 0,
    kd_logit_mode: str = "legacy_top_k", kd_trim_teacher_flush: bool = False,
    flush_pad_bins: int = 0, kd_scale: float = 1.0, ema=None, anchors=None, day_anchor_l2=0.,
    label_smoothing=0.0, decoder_batches=None, staged_ctc_batches=None, bucket_denoms: dict | None = None,
    async_metrics: bool = False, audio_backward=None, ddp=None,
    stem_aligner: StemAligner | None = None, stem_align_weight: float = 0.0,
):
    if kd_logit_mode not in KD_LOGIT_MODES:
        raise ValueError(f"Unsupported --kd-logit-mode {kd_logit_mode!r}; expected one of {KD_LOGIT_MODES}")
    if kd_logit_mode == "top_k_tail" and kd_top_k <= 0:
        raise ValueError("--kd-logit-mode top_k_tail requires --kd-top-k > 0")
    _verify_kd_d_model(model, teacher, kd_hidden_weight, kd_dec_hidden_weight)

    cw = _import_causal_module()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_full = sum(len(ex["target"]) for ex in examples)
    total_crop = max(1, sum(len(ex["crop_target"]) for ex in examples))
    cfg = model.whisper.config
    eos_id, pad_id, wait_id = int(cfg.eos_token_id), int(cfg.pad_token_id), int(model.wait_token_id)
    include_eos = kd_logit_mode in ("top_k_tail", "full_vocab")
    lexical = sum(
        0 <= token < eos_id and token not in (pad_id, wait_id)
        for ex in examples if ex.get("standard", True) for token in ex["target"]
    )
    kd_logit_tokens = (
        sum(
            _kd_token_ok(token, eos_id, pad_id, wait_id, include_eos=True)
            for ex in examples if ex.get("standard", True) for token in ex["target"]
        )
        if include_eos
        else lexical
    )
    total_dec_kd = sum(
        _kd_token_ok(token, eos_id, pad_id, wait_id, include_eos=True)
        for ex in examples if ex.get("standard", True) for token in ex["target"]
    )

    hidden_windows = []
    total_frames = 1
    conversation = "kd_spans" in examples[0]
    if teacher is not None and kd_hidden_weight:
        teacher_capacity = teacher.whisper.model.encoder.embed_positions.num_embeddings
        if conversation:
            total_frames = max(1, sum(n for ex in examples for _, _, _, n in kd_windows(ex, kd_hidden_lag_bins, teacher_capacity)))
        else:
            hidden_windows = [
                _active_kd_window(
                    ex,
                    teacher_capacity,
                    kd_hidden_lag_bins,
                    kd_trim_teacher_flush=kd_trim_teacher_flush,
                    flush_pad_bins=flush_pad_bins,
                )
                for ex in examples
            ]
            total_frames = max(1, sum(end - start for start, end in hidden_windows))

    denom_full: int | float = total_full
    denom_crop: int | float = total_crop
    denom_kd_logits: int | float = kd_logit_tokens
    denom_dec_tokens: int | float = max(1, total_dec_kd)
    denom_frames: int | float = total_frames
    ctc_mega_scale = 1.0
    phon_mega_scale = 1.0
    if bucket_denoms is not None:
        denom_full = float(bucket_denoms.get("full", total_full))
        denom_crop = float(bucket_denoms.get("crop", total_crop))
        if include_eos:
            if kd_logit_tokens > 0 and "kd_logits" in bucket_denoms:
                denom_kd_logits = float(bucket_denoms["kd_logits"])
        elif lexical > 0 and "lexical" in bucket_denoms:
            denom_kd_logits = float(bucket_denoms["lexical"])
        if total_dec_kd > 0 and "dec_kd" in bucket_denoms:
            denom_dec_tokens = float(bucket_denoms["dec_kd"])
        if teacher is not None and kd_hidden_weight and "frames" in bucket_denoms:
            denom_frames = float(bucket_denoms["frames"])
        ctc_mega_scale = float(bucket_denoms.get("ctc_scale", 1.0))
        phon_mega_scale = float(bucket_denoms.get("phoneme_ctc_scale", ctc_mega_scale))

    fast_dec = bool(getattr(model, "fast_causal_attn", True))
    inter_weight = float(getattr(model, "inter_ctc_weight", 0.0))
    use_inter_ctc = bool(inter_weight > 0.0 and getattr(model, "inter_ctc_head", None) is not None)
    need_dec_hidden = bool(teacher is not None and kd_dec_hidden_weight > 0.0 and total_dec_kd > 0)
    metric_names = ["full_ce_loss", "crop_ce_loss", "kd_hidden_loss", "kd_logit_loss", "ctc_loss", "loss"]
    if model.aux_phoneme_ctc_weight:
        metric_names.append("phoneme_ctc_loss")
    if use_inter_ctc:
        metric_names.append("inter_ctc_loss")
    if kd_dec_hidden_weight:
        metric_names.append("kd_dec_hidden_loss")
    use_stem_align = bool(stem_aligner is not None and stem_align_weight > 0.0)
    if use_stem_align:
        metric_names.append("stem_align_loss")
    n_total = len(examples)
    rank = 0
    if ddp is not None:
        rank, world = ddp.process_group.rank(), ddp.process_group.size()
        examples = examples[rank::world]
        hidden_windows = hidden_windows[rank::world]

    def compute(lo):
        mb_idx = lo // micro_batch
        chunk = examples[lo:lo + micro_batch]
        xs = [ex["spikes"].to(device, non_blocking=True) for ex in chunk]
        t_lens = [
            _teacher_input_len(ex, kd_trim_teacher_flush=kd_trim_teacher_flush, flush_pad_bins=flush_pad_bins)
            for ex in chunk
        ]
        full_inputs, crop_inputs = decoder_batches[mb_idx] if decoder_batches is not None else (None, None)
        ctc_staged, phon_staged = staged_ctc_batches[mb_idx] if staged_ctc_batches is not None else (None, None)
        with fd.autocast(device):
            days = [ex.get("day_id", -1) for ex in chunk]
            bidir = bool(model.dual_mask_bidir_prob and torch.rand(()).item() < model.dual_mask_bidir_prob)
            enc = model.encode(xs, apply_jitter=False, day_ids=days, bidirectional=bidir)
            if need_dec_hidden:
                valid_logits, valid_labels, labels, ids, valid_dec_hidden = _teacher_forced_sparse(
                    model, enc, [ex["target"] for ex in chunk], prompt, staged=full_inputs, return_dec_hidden=True
                )
            else:
                valid_dec_hidden = None
                valid_logits, valid_labels, labels, ids = _teacher_forced_sparse(
                    model, enc, [ex["target"] for ex in chunk], prompt, staged=full_inputs
                )
            full_ce = (
                F.cross_entropy(valid_logits.float(), valid_labels, reduction="sum", label_smoothing=label_smoothing)
                / denom_full
            )
            zero = full_ce.new_zeros(())
            crop_ce = hidden_kd = logit_kd = dec_hidden_kd = ctc = inter_ctc = zero
            selected = [(i, ex) for i, ex in enumerate(chunk) if ex["crop_target"]]
            # A full-view bidirectional state must never be reused for a prefix loss.
            crop_source = enc
            if model.training_lookahead_bins and crop_weight and selected:
                # Give each crop its own physical endpoint before applying a positive training mask.
                crop_source = model.encode(
                    [x[:ex["crop_bins"]] if ex["crop_target"] else x[:1] for x, ex in zip(xs, chunk)],
                    apply_jitter=False, day_ids=days)
            elif bidir and crop_weight and selected:
                max_crop_bins = max(int(ex["crop_bins"]) for _, ex in selected)
                if model.unet_causal_mode not in cw.FRAME_CAUSAL_MODES and max_crop_bins % model.chunk_bins != 0:
                    max_crop_bins = ((max_crop_bins + model.chunk_bins - 1) // model.chunk_bins) * model.chunk_bins
                crop_source = model.encode([x[:max_crop_bins] for x in xs], apply_jitter=False, day_ids=days)
            if crop_weight and selected:
                crops = slice_encoder_prefixes(model, crop_source, [i for i, _ in selected], [ex["crop_bins"] for _, ex in selected])
                crop_valid_logits, crop_valid_labels, _, _ = _teacher_forced_sparse(
                    model, crops, [ex["crop_target"] for _, ex in selected], prompt, staged=crop_inputs
                )
                crop_ce = (
                    F.cross_entropy(
                        crop_valid_logits.float(), crop_valid_labels, reduction="sum", label_smoothing=label_smoothing
                    )
                    / denom_crop
                )
            if lambda_ctc:
                ctc = model.ctc_loss_from_encoder(
                    enc,
                    [ex["ctc_target"] for ex in chunk],
                    silence_ctc_weight=silence_ctc_weight,
                    staged_ctc=ctc_staged,
                ) * (len(chunk) / n_total)
                if crop_weight and selected:
                    crop_ctc_sum = _batched_crop_ctc_loss(model, crop_source, crops, selected, silence_ctc_weight)
                    if crop_ctc_sum is not None:
                        ctc = ctc + crop_weight * crop_ctc_sum / n_total
                if ctc_mega_scale != 1.0:
                    ctc = ctc * ctc_mega_scale
            phoneme_ctc = zero
            if model.aux_phoneme_ctc_weight:
                phoneme_ctc = (
                    model.phoneme_loss_from_encoder(
                        enc, [ex["phoneme_target"] for ex in chunk], silence_ctc_weight, staged_ctc=phon_staged
                    )
                    * (len(chunk) / n_total)
                    * phon_mega_scale
                )
            if use_inter_ctc:
                inter_ctc = (
                    model.inter_phoneme_loss_from_encoder(
                        enc, [ex["phoneme_target"] for ex in chunk], silence_ctc_weight, staged_ctc=phon_staged
                    )
                    * (len(chunk) / n_total)
                    * phon_mega_scale
                )
            if conversation and teacher is not None and (kd_hidden_weight or kd_logit_weight or kd_dec_hidden_weight):
                conv_dummy = enc.last_hidden_state.new_zeros((len(chunk), 1, 1))
                hidden_kd, logit_kd, dec_hidden_kd = conversation_kd(
                    chunk, enc, conv_dummy, labels, ids, teacher, model,
                    kd_hidden_lag_bins, kd_hidden_weight, kd_logit_weight, kd_temp,
                    denom_frames, denom_kd_logits if kd_logit_tokens > 0 else 0,
                    kd_top_k=kd_top_k, kd_logit_mode=kd_logit_mode,
                    kd_dec_hidden_weight=kd_dec_hidden_weight, denom_dec_tokens=denom_dec_tokens,
                    valid_logits=valid_logits, valid_dec_hidden=valid_dec_hidden,
                    bidirectional=bidir, return_dec_hidden=True,
                )
            elif teacher is not None and (kd_hidden_weight or kd_logit_weight or kd_dec_hidden_weight):
                windows = hidden_windows[lo:lo + len(chunk)]
                use_logits = bool(kd_logit_weight and kd_logit_tokens > 0)
                use_dec_h = bool(kd_dec_hidden_weight and total_dec_kd > 0)
                teacher_rows = (
                    list(range(len(chunk)))
                    if (use_logits or use_dec_h)
                    else [i for i, (a, b) in enumerate(windows) if a < b]
                )
                active_pairs = (
                    [(t_r, row, windows[row][0], windows[row][1]) for t_r, row in enumerate(teacher_rows) if windows[row][0] < windows[row][1]]
                    if kd_hidden_weight and teacher_rows
                    else []
                )
                logit_mask = (
                    _kd_supervised_mask(labels, eos_id, pad_id, wait_id, include_eos=include_eos)
                    if use_logits
                    else None
                )
                dec_kd_mask = (
                    _kd_supervised_mask(labels, eos_id, pad_id, wait_id, include_eos=True)
                    if use_dec_h
                    else None
                )

                t_lex_logits_raw = None
                t_topk_pre_raw = None
                t_dec_valid_raw = None
                t_win_raw = None
                min_s = max_e = 0
                if teacher_rows:
                    with torch.inference_mode():
                        teacher_xs = [xs[i][: t_lens[i]] for i in teacher_rows]
                        teacher_enc = teacher.encode(
                            teacher_xs,
                            **day_options(teacher, [days[i] for i in teacher_rows]),
                        )
                        if (use_logits and logit_mask is not None) or (use_dec_h and dec_kd_mask is not None):
                            t_dec_h = cw.forward_whisper_decoder_hidden(
                                teacher, teacher_enc, ids, allow_fast=fast_dec
                            )
                            if use_dec_h and dec_kd_mask is not None:
                                t_dec_valid_raw = t_dec_h[dec_kd_mask].float()
                            if use_logits and logit_mask is not None:
                                t_lex_h = t_dec_h[logit_mask]
                                proj_w = teacher.whisper.proj_out.weight
                                proj_b = teacher.whisper.proj_out.bias
                                if kd_logit_mode == "legacy_top_k" and kd_top_k > 0 and proj_w.size(0) > WHISPER_LEXICAL_VOCAB:
                                    v_cap = WHISPER_LEXICAL_VOCAB
                                elif include_eos and proj_w.size(0) > eos_id + 1:
                                    v_cap = eos_id + 1
                                else:
                                    v_cap = proj_w.size(0)
                                t_lex = F.linear(
                                    t_lex_h,
                                    proj_w[:v_cap],
                                    None if proj_b is None else proj_b[:v_cap],
                                ).float()
                                if kd_logit_mode == "legacy_top_k" and kd_top_k > 0 and t_lex.size(0) > 0:
                                    t_sl = t_lex[:, :WHISPER_LEXICAL_VOCAB] if t_lex.size(-1) > WHISPER_LEXICAL_VOCAB else t_lex
                                    k_eff = min(int(kd_top_k), t_sl.size(-1))
                                    tv, ti = torch.topk(t_sl, k=k_eff, dim=-1)
                                    t_topk_pre_raw = (tv, ti)
                                elif kd_logit_mode == "top_k_tail" and t_lex.size(0) > 0 and int(kd_top_k) < t_lex.size(-1):
                                    t_sub = t_lex / kd_temp
                                    t_lse = torch.logsumexp(t_sub, dim=-1, keepdim=True)
                                    tv, ti = torch.topk(t_sub, k=int(kd_top_k), dim=-1)
                                    t_topk_pre_raw = (tv, ti, t_lse)
                                else:
                                    t_lex_logits_raw = t_lex
                        if active_pairs:
                            min_s = min(s for _, _, s, _ in active_pairs)
                            max_e = max(e for _, _, _, e in active_pairs)
                            t_idx_t = torch.tensor([t_r for t_r, _, _, _ in active_pairs], dtype=torch.long, device=device)
                            t_win_raw = teacher_enc.last_hidden_state.index_select(0, t_idx_t)[:, min_s:max_e].float()

                # Clone escaping tensors outside inference_mode() so autograd backward never touches inference storage.
                if use_logits:
                    lex_sub = _kd_supervised_mask(valid_labels, eos_id, pad_id, wait_id, include_eos=include_eos)
                    s_lex_logits = valid_logits[lex_sub]
                    if t_topk_pre_raw is not None:
                        pre_topk = tuple(t.clone() for t in t_topk_pre_raw)
                        logit_kd = _kd_logit_kl_loss(
                            s_lex_logits, None, temp=kd_temp, lexical=denom_kd_logits, top_k=kd_top_k,
                            precomputed_teacher_topk=pre_topk, mode=kd_logit_mode, eos_id=eos_id,
                        )
                    else:
                        t_lex_cl = t_lex_logits_raw.clone() if t_lex_logits_raw is not None else s_lex_logits.detach()
                        logit_kd = _kd_logit_kl_loss(
                            s_lex_logits, t_lex_cl, temp=kd_temp, lexical=denom_kd_logits, top_k=kd_top_k,
                            mode=kd_logit_mode, eos_id=eos_id,
                        )
                if use_dec_h and valid_dec_hidden is not None and t_dec_valid_raw is not None:
                    dec_sub = _kd_supervised_mask(valid_labels, eos_id, pad_id, wait_id, include_eos=True)
                    s_dec_valid = valid_dec_hidden[dec_sub].float()
                    t_dec_valid = t_dec_valid_raw.clone()
                    if s_dec_valid.shape[0] > 0:
                        dec_cos = 1.0 - F.cosine_similarity(s_dec_valid, t_dec_valid, dim=-1)
                        dec_hidden_kd = dec_cos.sum() / float(denom_dec_tokens)
                if active_pairs and t_win_raw is not None:
                    # Pass-1 causal encoder states (bidir=False) use kd_hidden_lag_bins right-context allowance;
                    # Pass-2 bidirectional encoder states (bidir=True) align frame-for-frame (0 lag) with teacher.
                    lag = model.prefix_sink_bins + (0 if bidir else kd_hidden_lag_bins)
                    t_win = t_win_raw.clone()
                    s_idx_t = torch.tensor([r for _, r, _, _ in active_pairs], dtype=torch.long, device=device)
                    s_win = enc.last_hidden_state.index_select(0, s_idx_t)[:, min_s + lag : max_e + lag].float()
                    t_grid = torch.arange(min_s, max_e, device=device)[None, :]
                    starts_t = torch.tensor([s for _, _, s, _ in active_pairs], dtype=torch.long, device=device)[:, None]
                    ends_t = torch.tensor([e for _, _, _, e in active_pairs], dtype=torch.long, device=device)[:, None]
                    win_mask = (t_grid >= starts_t) & (t_grid < ends_t)
                    cos_dist = 1.0 - F.cosine_similarity(s_win, t_win, dim=-1)
                    hidden_kd = torch.where(win_mask, cos_dist, torch.zeros_like(cos_dist)).sum() / float(denom_frames)
            if kd_scale != 1.0:
                hidden_kd = hidden_kd * float(kd_scale)
                logit_kd = logit_kd * float(kd_scale)
                dec_hidden_kd = dec_hidden_kd * float(kd_scale)
            stem_align = zero
            if use_stem_align and getattr(enc, "stem_embeds", None) is not None:
                stem_align = stem_aligner.loss(enc.stem_embeds, chunk) * (len(chunk) / n_total)
            loss = (
                full_ce
                + crop_weight * crop_ce
                + lambda_ctc * ctc
                + kd_hidden_weight * hidden_kd
                + kd_logit_weight * logit_kd
                + kd_dec_hidden_weight * dec_hidden_kd
                + model.aux_phoneme_ctc_weight * phoneme_ctc
                + inter_weight * inter_ctc
                + float(stem_align_weight) * stem_align
            )
        if day_anchor_l2 and lo == 0 and rank == 0:
            loss = loss + day_anchor_l2 * day_anchor_penalty(model.day_input, anchors)
        values = [full_ce, crop_ce, hidden_kd, logit_kd, ctc, loss]
        if model.aux_phoneme_ctc_weight:
            values.append(phoneme_ctc)
        if use_inter_ctc:
            values.append(inter_ctc)
        if kd_dec_hidden_weight:
            values.append(dec_hidden_kd)
        if use_stem_align:
            values.append(stem_align)
        return loss, torch.stack([v.detach() for v in values])

    metrics = _accumulate_neural(compute, len(examples), micro_batch, metric_names, device, ddp, audio_backward)
    grad_norm = torch.nn.utils.clip_grad_norm_(
        (p for p in model.parameters() if p.requires_grad), 5.0, error_if_nonfinite=not async_metrics
    )
    if async_metrics:
        optimizer.step()
        if ema is not None:
            update_ema(model, ema)
        return dict(
            _metric_tensor=metrics,
            _metric_names=metric_names,
            _grad_norm=grad_norm.detach(),
            effective_lexical_tokens=lexical,
        )
    # One host read per effective batch, retaining Python float accumulation order.
    stats = dict.fromkeys(metric_names, 0.0)
    for row in metrics.tolist():
        for key, value in zip(metric_names, row, strict=True):
            stats[key] += value
    optimizer.step()
    if ema is not None:
        update_ema(model, ema)
    return dict(stats, ce_loss=stats["full_ce_loss"], effective_lexical_tokens=lexical)


@torch.no_grad()
def update_ema(model, ema):
    cw = _import_causal_module()
    for name, param in cw.learned_parameters(model):
        if param.requires_grad:
            ema["weights"][name].lerp_(param.detach(), 1.0 - ema["decay"])


@contextmanager
def validation_weights(model, ema):
    if ema is None:
        yield
        return
    cw = _import_causal_module()
    training = cw.learned_state(model)
    cw.restore(model, ema["weights"])
    try:
        yield
    finally:
        cw.restore(model, training)


def load_teacher(path, backbone_path, split, device, in_channels=512, *, student_hf_model=None):
    path = Path(path)
    checkpoint, digest = fd.load_checkpoint(path)
    history = checkpoint.get("manifest") or {}
    fd.verify_training_days(history, split)
    info = fd.read_run_info(path.parent) if (path.parent / "run.json").is_file() else {}
    if int(checkpoint.get("in_channels", info.get("in_channels", in_channels))) != in_channels:
        raise ValueError("Teacher and student cache channel counts differ")
    # Some earlier exports put architecture fields in settings or config.
    # Prefer the architecture saved with the weights over the sibling run file.
    keys = ("adapter_widths", "widths", "lora_rank", "lora_dropout", "aux_ctc_type", "aux_ctc_weight",
            "label_smoothing", "dataset_preset", "day_input_mode", "day_identity_dropout", "day_ids",
            "augment_options", "extend_encoder_positions", "single_gelu")
    options = {}
    for source in (info, checkpoint):
        for section in (source.get("settings") or {}, source, source.get("config") or {}):
            options.update({k: section[k] for k in keys if k in section})
        # Forward the full canonical architecture, including future teacher options.
        options.update(source.get("architecture") or {})
    options.pop("ema_decay", None)
    if options.get("day_input_mode", "none") != "none":
        options.setdefault("day_ids", history["past"])
    if "adapter_widths" in options:
        options["widths"] = parse_widths(options.pop("adapter_widths"))
    source = path.parent / "backbone"
    student = Path(backbone_path)
    if not source.is_dir():
        # A student backbone is only a valid fallback for legacy same-model exports.
        expected = checkpoint.get("hf_model") or info.get("hf_model")
        student_run = fd.read_run_info(student.parent)
        actual = student_hf_model or student_run.get("hf_model") or student_run.get("settings", {}).get("hf_model")
        if expected and expected != actual:
            raise ValueError("Missing teacher backbone and unverified student backbone provenance")
        source = student
    backbone = WhisperForConditionalGeneration.from_pretrained(source, local_files_only=True)
    if source != student and (student / "tokenizer.json").is_file():
        teacher_tok = fd.configure_whisper_tokenizer(fd.load_tokenizer(source), backbone)
        student_tok = fd.load_tokenizer(student)
        if (teacher_tok.get_vocab() != student_tok.get_vocab()
                or teacher_tok.prefix_tokens != student_tok.prefix_tokens
                or teacher_tok.eos_token_id != student_tok.eos_token_id):
            raise ValueError("Teacher and student tokenizer IDs differ")
    if options and hasattr(fd, "teacher_from_metadata"):
        teacher = fd.teacher_from_metadata(backbone, dict(in_channels=in_channels, architecture=options))
    else:
        teacher = FettuccineWhisper(backbone, in_channels=in_channels, **options)
    fd.restore(teacher, checkpoint["model"])
    teacher.configure("zero_shot", "off")
    return teacher.to(device).eval().requires_grad_(False), digest


class PilotAdamW(AdamWTwoStage):
    def __init__(self, model, epochs, lora_start_epoch, lr_max, warmup_epochs=0, lr_min=1e-5, *, fused=None):
        self.lr_min = lr_min
        self.warmup_epochs = warmup_epochs
        self.lr_max = lr_max
        super().__init__(model, epochs, lora_start_epoch, fused=fused)

    def set_epoch(self, epoch):
        self.model.set_lora(epoch >= self.start)
        if epoch < self.warmup_epochs:
            lr = self.lr_min + (self.lr_max - self.lr_min) * epoch / self.warmup_epochs
        else:
            lr = cosine_lr(epoch - self.warmup_epochs, self.epochs - self.warmup_epochs, self.lr_max, self.lr_min)
        for group in self.param_groups:
            group["lr"] = lr
        return lr


class CausalGroupAdamW(AdamWTwoStage):
    """Separate adapter, encoder/cross-KV LoRA/LN, and optional day_input schedules."""

    def __init__(
        self,
        model,
        epochs: int,
        lora_start_epoch: int,
        *,
        lr_adapter: float,
        lr_lora: float,
        lr_day: float | None = None,
        freeze_day_stage1: bool = False,
        lr_min: float = 1e-5,
        warmup_epochs: int = 0,
        weight_decay: float = 0.1,
        day_weight_decay: float = -1.,
        fused: bool | None = None,
    ):
        if (
            lr_min < 0
            or not math.isfinite(lr_min)
            or not 0 <= weight_decay < math.inf
            or warmup_epochs < 0
            or any(not (0 < rate < math.inf and lr_min <= rate) for rate in (lr_adapter, lr_lora))
            or (lr_day is not None and not (0 < lr_day < math.inf))
        ):
            raise ValueError("Invalid adapter/LoRA/day learning rate, minimum LR, warmup, or weight decay")
        self.has_lora_group = True
        self.group_rates = True
        self.schedule_floor = float(lr_min)
        self.adapter_peak = float(lr_adapter)
        self.lora_peak = float(lr_lora)
        self.day_peak = float(lr_adapter if lr_day is None else lr_day)
        self.freeze_day_stage1 = bool(freeze_day_stage1)
        self.separate_day = (lr_day is not None) or self.freeze_day_stage1 or day_weight_decay >= 0
        self.group_warmup = int(warmup_epochs)

        raw_model = getattr(model, "_orig_mod", model)
        all_params = list(raw_model.parameters())
        if fused is None:
            from bit_experiments.fettuccine_whisper import _cuda_fused_adamw_supported

            use_fused = True if _cuda_fused_adamw_supported(all_params) else None
        else:
            use_fused = True if fused else None

        adapter_params, lora_params, enc_ln_params, day_params = [], [], [], []
        unfreeze_ln = bool(getattr(raw_model, "unfreeze_encoder_ln", False))
        for name, param in raw_model.named_parameters():
            clean = fd.clean_param_name(name)
            if clean.endswith((".a.weight", ".b.weight")):
                lora_params.append(param)
            elif unfreeze_ln and clean.startswith("whisper.model.encoder.") and "_norm." in clean:
                enc_ln_params.append(param)
            elif self.separate_day and clean.startswith("day_input."):
                day_params.append(param)
            else:
                adapter_params.append(param)
        self._enc_ln_params = tuple(enc_ln_params)
        self._day_params = tuple(day_params)
        self.has_day_group = bool(day_params)
        groups = [
            dict(params=adapter_params, weight_decay=float(weight_decay)),
            dict(params=lora_params, weight_decay=float(weight_decay)),
        ]
        self._enc_ln_group_idx: int | None = None
        if enc_ln_params:
            # Pretrained LayerNorm scales are centered at ~1.0 (not 0.0); never pull gamma -> 0 with weight decay.
            self._enc_ln_group_idx = len(groups)
            groups.append(dict(params=enc_ln_params, weight_decay=0.0))
        self.day_group_idx: int | None = None
        if day_params:
            self.day_group_idx = len(groups)
            groups.append(dict(params=day_params, weight_decay=float(weight_decay if day_weight_decay < 0 else day_weight_decay)))
        self.day_lr = 0.0
        torch.optim.AdamW.__init__(self, groups, lr=self.adapter_peak, weight_decay=float(weight_decay), fused=use_fused)
        self.model = model
        self.epochs = int(epochs)
        self.start = int(lora_start_epoch)
        self.set_epoch(0)

    def _rate_for(self, epoch: int, peak: float, start: int, *, floor: float | None = None) -> float:
        step = epoch - start
        if step < 0:
            return 0.0
        if self.group_warmup > 0 and step < self.group_warmup:
            return peak * (step + 1) / self.group_warmup
        eff_floor = self.schedule_floor if floor is None else float(floor)
        return cosine_lr(
            step - self.group_warmup,
            self.epochs - start - self.group_warmup,
            peak,
            eff_floor,
        )

    def set_epoch(self, epoch: int) -> float:
        active = epoch >= self.start
        self.model.set_lora(active)
        raw_model = getattr(self.model, "_orig_mod", self.model)
        in_finetunes = getattr(raw_model, "condition", "fettuccine_finetune") in _import_causal_module().FINETUNES
        invalidated = False
        if self._enc_ln_params and in_finetunes:
            for p in self._enc_ln_params:
                p.requires_grad_(active)
            invalidated = True
        if self._day_params and in_finetunes:
            day_active = active if self.freeze_day_stage1 else True
            for p in self._day_params:
                p.requires_grad_(day_active)
            invalidated = True
        if invalidated and hasattr(raw_model, "_invalidate_learned_parameters_cache"):
            raw_model._invalidate_learned_parameters_cache()
        lr_adapter = self._rate_for(epoch, self.adapter_peak, 0)
        lr_lora = self._rate_for(epoch, self.lora_peak, self.start)
        self.param_groups[0]["lr"] = lr_adapter
        self.param_groups[1]["lr"] = lr_lora
        if self._enc_ln_group_idx is not None:
            self.param_groups[self._enc_ln_group_idx]["lr"] = lr_lora
        if self.day_group_idx is not None:
            day_start = self.start if self.freeze_day_stage1 else 0
            day_floor = min(self.schedule_floor, self.day_peak)
            self.day_lr = self._rate_for(epoch, self.day_peak, day_start, floor=day_floor)
            self.param_groups[self.day_group_idx]["lr"] = self.day_lr
        else:
            self.day_lr = lr_adapter
        return lr_adapter


def train_causal_batch(
    model,
    optimizer,
    examples: list[dict],
    prompt: list[int],
    micro_batch: int,
    device: torch.device,
    *,
    lambda_ctc: float,
    silence_ctc_weight: float,
    label_smoothing: float = 0.0,
    decoder_batches: list[torch.Tensor] | None = None,
    bucket_denoms: dict | None = None,
    async_metrics: bool = False,
    audio_backward=None,
    ddp=None,
    stem_aligner: StemAligner | None = None,
    stem_align_weight: float = 0.0,
) -> dict:
    """Accumulate gradients over micro-batches with token-weighted CE + example-weighted Aux CTC."""
    if stem_aligner is not None and float(stem_align_weight) > 0.0:
        raise ValueError("--stem-align-weight > 0 requires dual-view training (--dual-view-crop-weight > 0)")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    n_total = len(examples)
    total_ce_tokens: int | float = max(1, sum(len(ex["target"]) for ex in examples))
    ctc_mega_scale = 1.0
    if bucket_denoms is not None:
        if "full" in bucket_denoms:
            total_ce_tokens = max(1.0, float(bucket_denoms["full"]))
        ctc_mega_scale = float(bucket_denoms.get("ctc_scale", 1.0))
    use_inter = bool(float(getattr(model, "inter_ctc_weight", 0.0)) > 0.0 and getattr(model, "inter_ctc_head", None) is not None)
    metric_names: tuple[str, ...] = (
        ("loss", "ce_loss", "ctc_loss", "phoneme_ctc_loss", "inter_ctc_loss")
        if use_inter
        else ("loss", "ce_loss", "ctc_loss", "phoneme_ctc_loss")
    )
    if ddp is not None:
        examples = examples[ddp.process_group.rank()::ddp.process_group.size()]

    def compute(lo):
        chunk = examples[lo : lo + micro_batch]
        ctc_w = (len(chunk) / n_total) * ctc_mega_scale
        xs = [ex["spikes"].to(device, non_blocking=True) for ex in chunk]
        ys = [ex["target"] for ex in chunk]
        ce_w = sum(len(y) for y in ys) / total_ce_tokens
        ctcs = [ex["ctc_target"] for ex in chunk]
        jmask = [bool(ex["jitter"]) for ex in chunk]
        staged = None if decoder_batches is None else decoder_batches[lo // micro_batch]
        with fd.autocast(device):
            scaled, parts = model.loss_with_parts(
                xs,
                ys,
                prompt,
                ctc_targets=ctcs,
                **(dict(label_smoothing=label_smoothing) if label_smoothing else {}),
                **(dict(phoneme_targets=[ex["phoneme_target"] for ex in chunk]) if "phoneme_target" in chunk[0] else {}),
                **(dict(day_ids=[ex["day_id"] for ex in chunk]) if "day_id" in chunk[0] else {}),
                **(dict(staged_decoder=staged) if staged is not None else {}),
                lambda_ctc=lambda_ctc,
                silence_ctc_weight=silence_ctc_weight,
                ce_weight=ce_w,
                ctc_weight=ctc_w,
                apply_jitter=True,
                jitter_mask=jmask,
                sync_parts=False,
            )
        zero = scaled.detach().new_zeros(())
        ce_t = parts.get("ce", parts.get("ce_loss", zero))
        ctc_t = parts.get("ctc", parts.get("ctc_loss", zero))
        phon_t = parts.get("phoneme_ctc", zero)
        tot_t = parts.get("total", scaled.detach())
        cols = [
            tot_t.float(),
            (ce_t * ce_w).float(),
            (ctc_t * ctc_w).float(),
            (phon_t * ctc_w).float(),
        ]
        if use_inter:
            inter_t = parts.get("inter_ctc", zero)
            cols.append((inter_t * ctc_w).float())
        return scaled, torch.stack(cols).detach()

    metrics = _accumulate_neural(compute, len(examples), micro_batch, metric_names, device, ddp, audio_backward)
    grad_norm = torch.nn.utils.clip_grad_norm_(
        (p for p in model.parameters() if p.requires_grad), 5.0, error_if_nonfinite=not async_metrics
    )
    if async_metrics:
        optimizer.step()
        return dict(
            _metric_tensor=metrics,
            _metric_names=metric_names,
            _grad_norm=grad_norm.detach(),
        )
    stats = dict.fromkeys(metric_names, 0.0)
    for row in metrics.tolist():
        for key, value in zip(metric_names, row, strict=True):
            stats[key] += value
    optimizer.step()
    return stats


def _check_causal_stats_finite(raw_batch_stats: list[dict]) -> None:
    """Verify finiteness of a window of async causal step dicts in one combined host read."""
    items = [item for item in raw_batch_stats if "_metric_tensor" in item]
    if not items:
        return
    combined = torch.cat([
        torch.stack([item["_grad_norm"].float() for item in items]),
        *(item["_metric_tensor"].reshape(-1).float() for item in items),
    ])
    if not bool(torch.isfinite(combined).all().item()):
        raise RuntimeError("The total norm of order 2.0 for gradients or step loss is non-finite")


def _resolve_causal_epoch_stats(raw_batch_stats: list[dict]) -> list[dict]:
    """Resolve async per-step metric & grad-norm tensors once per epoch with exact Python float summation."""
    async_indices = [i for i, item in enumerate(raw_batch_stats) if "_metric_tensor" in item]
    if not async_indices:
        return raw_batch_stats
    grad_norms = torch.stack([raw_batch_stats[i]["_grad_norm"].float() for i in async_indices])
    if not bool(torch.isfinite(grad_norms).all().item()):
        raise RuntimeError("The total norm of order 2.0 for gradients from `parameters` is non-finite")
    tensors = [raw_batch_stats[i]["_metric_tensor"] for i in async_indices]
    shapes = [(t.shape[0], t.shape[1]) for t in tensors]
    flat = torch.cat([t.reshape(-1) for t in tensors]).cpu().tolist()
    if not all(math.isfinite(v) for v in flat):
        raise RuntimeError("Non-finite step metric encountered")
    resolved_map = {}
    pos = 0
    for idx, (n_micro, n_cols) in zip(async_indices, shapes, strict=True):
        item = raw_batch_stats[idx]
        names = item["_metric_names"]
        stats = dict.fromkeys(names, 0.0)
        for _ in range(n_micro):
            row = flat[pos : pos + n_cols]
            pos += n_cols
            for key, value in zip(names, row, strict=True):
                stats[key] += value
        if "full_ce_loss" in stats:
            stats["ce_loss"] = stats["full_ce_loss"]
        if "effective_lexical_tokens" in item:
            stats["effective_lexical_tokens"] = item["effective_lexical_tokens"]
        resolved_map[idx] = stats
    return [resolved_map[i] if i in resolved_map else item for i, item in enumerate(raw_batch_stats)]


def _gather_decodes(rows, world_size):
    """Reassemble disjoint complete decode batches in original trial/probe order."""
    if world_size > 1:
        shards = [None] * world_size
        dist.all_gather_object(shards, [(i, row) for i, row in enumerate(rows) if row is not None])
        for shard in shards:
            for i, row in shard:
                rows[i] = row


@torch.no_grad()
def predict_full_val(model, tokenizer, split: fd.CacheSplit, indices: list[int], micro_batch: int,
                     device: torch.device, max_tokens: int, *, final_flush_pad_bins: int = 0,
                     capacity: int | None = None, rank=0, world_size=1) -> list[dict]:
    model.eval()
    if not indices:
        return []
    has_offsets = hasattr(split, "offsets")

    def _effective_len(idx: int) -> int:
        raw_len = int(split.offsets[idx + 1] - split.offsets[idx]) if has_offsets else len(split.spikes(idx))
        eff = min(raw_len, capacity) if capacity is not None else raw_len
        pad = min(final_flush_pad_bins, capacity - eff) if capacity is not None else final_flush_pad_bins
        return eff + max(0, pad)

    ordered = sorted(enumerate(indices), key=lambda pair: (_effective_len(pair[1]), pair[0]))
    rows: list[dict | None] = [None] * len(indices)
    use_day = getattr(model, "day_input", None) is not None
    for start in range(rank * micro_batch, len(ordered), world_size * micro_batch):
        batch_pairs = ordered[start : start + micro_batch]
        xs = []
        for _, i in batch_pairs:
            x = split.spikes(i)
            pad = final_flush_pad_bins
            if capacity is not None:
                # Preserve the recorded prefix at native speed and use remaining space for the flush.
                x = x[:capacity]
                pad = min(pad, capacity - len(x))
            x = x.to(device)
            xs.append(F.pad(x, (0, 0, 0, pad)) if pad else x)
        with fd.autocast(device):
            decoded = model.greedy(
                xs,
                tokenizer.prefix_tokens,
                max_tokens,
                allow_empty_start=True,
                allow_wait=False,
                **(dict(day_ids=[int(split.days[i]) for _, i in batch_pairs]) if use_day else {}),
            )
        for (orig_pos, i), result in zip(batch_pairs, decoded, strict=True):
            rows[orig_pos] = dict(
                trial_id=i,
                ref=split.reference(i),
                hyp=tokenizer.decode(result.tokens, skip_special_tokens=True),
                day=int(split.days[i]),
            )
    _gather_decodes(rows, world_size)
    decoded_rows = [r for r in rows if r is not None]
    unique_trial_ids = {row["trial_id"] for row in decoded_rows}
    if len(unique_trial_ids) != len(indices) or unique_trial_ids != set(indices):
        raise AssertionError(f"Incomplete validation coverage: {len(unique_trial_ids)} unique trials, expected {len(indices)}")
    return decoded_rows


@torch.no_grad()
def evaluate_val_prefixes(
    model,
    tokenizer,
    val_split: fd.CacheSplit,
    val_ids: list[int],
    val_intervals: dict[int, list[tuple[int, int]] | None],
    *,
    micro_batch: int,
    device: torch.device,
    max_tokens: int,
    stop_mode: str,
    word_end_margin_ms: float,
    max_trials: int = 100,
    quantum_bins: int = QUANTUM_BINS,
    capacity: int | None = None,
    conversational: bool = False,
    internal_cal: bool = False,
    max_day: int = 33,
    rank=0, world_size=1,
) -> dict:
    """Measure live held-out pre-speech hallucination, prefix over-gen, and complete-word recall."""
    model.eval()
    if conversational and (val_split.group.name != ("/train" if internal_cal else "/val") or any(
        not 0 <= val_split.days[i] <= max_day for i in val_ids
    )):
        raise ValueError("Conversation validation requires historical val trials")
    quantum_ms = quantum_bins * 20
    eligible = [i for i in val_ids if val_intervals.get(i)]
    if max_trials > 0 and len(eligible) > max_trials:
        step = len(eligible) / max_trials
        eligible = [eligible[int(k * step)] for k in range(max_trials)]

    probes: list[dict] = []
    for tid in eligible:
        iv = val_intervals[tid]
        assert iv is not None
        n_bins = int(val_split.offsets[tid + 1] - val_split.offsets[tid])
        if capacity is not None:
            n_bins = min(n_bins, capacity)
        max_m = n_bins // quantum_bins
        if max_m < 1:
            continue
        ref_words = normalize(val_split.reference(tid)).split()
        onset_ms = int(iv[0][0])
        last_end_ms = int(iv[-1][1])

        # 1. Pre-speech silence probe (strictly <= onset_ms).
        pre_m = min(max_m, onset_ms // quantum_ms)
        if pre_m >= 1:
            t_ms = pre_m * quantum_ms
            probes.append(
                dict(
                    tid=tid,
                    kind="pre_speech",
                    crop_bins=pre_m * quantum_bins,
                    t_ms=t_ms,
                    spoken_raw=0,
                    spoken_margin=0,
                    ref_words=ref_words,
                )
            )

        # 2. Mid-utterance prefix probe.
        if len(iv) >= 2 and max_m >= 2:
            mid_target_ms = 0.5 * (onset_ms + last_end_ms)
            mid_m = int(round(mid_target_ms / quantum_ms))
            mid_m = max(1, min(max_m - 1, mid_m))
            t_ms = mid_m * quantum_ms
            spoken_raw = sum(1 for _, w_end in iv if w_end <= t_ms)
            spoken_margin = sum(1 for _, w_end in iv if w_end + word_end_margin_ms <= t_ms)
            probes.append(
                dict(
                    tid=tid,
                    kind="mid_prefix",
                    crop_bins=mid_m * quantum_bins,
                    t_ms=t_ms,
                    spoken_raw=spoken_raw,
                    spoken_margin=spoken_margin,
                    ref_words=ref_words,
                )
            )

    conv_metrics = {}
    if conversational:
        rng = np.random.default_rng(42)
        leads = silence_donor_ranges(
            ((i, val_split.days[i], int(val_split.offsets[i+1] - val_split.offsets[i])) for i in val_ids),
            val_intervals, quantum_bins)

        def silence(day, length):
            pieces = []
            while length:
                pool = leads[day]
                source, begin, end = pool[rng.integers(len(pool))]
                available = end - begin
                count = min(available, length)
                offset = begin + rng.integers(available - count + 1)
                pieces.append(val_split.spikes(source)[offset:offset + count])
                length -= count
            return torch.cat(pieces)

        recovery_probes = []
        for metric in ("midpause_5s_wait_rate", "long_silence_wait_rate"):
            windows, window_days = [], []
            for i in rng.permutation(val_ids):
                day = val_split.days[i]
                if day not in leads:
                    continue
                if metric == "midpause_5s_wait_rate":
                    times = val_intervals.get(i)
                    if not times or len(times) < 6:
                        continue
                    cut = (times[len(times)//2 - 1][1] + 19) // 20
                    start = max(0, times[0][0] // 20 - 96)
                    raw = val_split.spikes(i)
                    pause = silence(day, 250)
                    x = torch.cat((raw[start:cut], pause))
                    if capacity and len(x) >= capacity:
                        continue
                    resumed = torch.cat((x, raw[cut:]))[:capacity]
                    ref = normalize(val_split.reference(i)).split()
                    if len(ref) == len(times) and len(resumed) >= (times[-1][1]+19)//20 - start + len(pause):
                        recovery_probes.append((cut-start, len(x), resumed, ref, int(day)))
                else:
                    x = silence(day, int(rng.integers(250, 501)))
                windows.append(x)
                window_days.append(int(day))
                if len(windows) == 32:
                    break
            if not windows:
                raise ValueError(f"No eligible historical val windows for {metric}")
            win_order = sorted(range(len(windows)), key=lambda idx: (len(windows[idx]), idx))
            win_decoded: list = [None] * len(windows)
            for pos in range(rank * micro_batch, len(win_order), world_size * micro_batch):
                sub_order = win_order[pos : pos + micro_batch]
                with fd.autocast(device):
                    decoded = model.greedy([windows[idx].to(device) for idx in sub_order],
                                           tokenizer.prefix_tokens, max_tokens, allow_empty_start=True,
                                           allow_wait=True, **day_options(model, [window_days[idx] for idx in sub_order]))
                for orig_idx, d in zip(sub_order, decoded, strict=True):
                    win_decoded[orig_idx] = d
            _gather_decodes(win_decoded, world_size)
            hits = sum(d.waited if metric == "midpause_5s_wait_rate" else not d.tokens for d in win_decoded)
            conv_metrics[metric] = hits / len(windows)
            conv_metrics[metric + "_n"] = len(windows)
        hits = total = 0
        # Track reference identities displayed at any sampled pre-resumption prefix,
        # including words subsequently withdrawn. Score the surviving live transcript.
        seen = [set() for _ in recovery_probes]
        final = [set() for _ in recovery_probes]
        prefixes = []
        for index, (cut, pause_end, raw, ref, _) in enumerate(recovery_probes):
            boundaries = set(range(quantum_bins, pause_end + 1, quantum_bins))
            boundaries.update((cut, pause_end, len(raw)))
            prefixes.extend((index, end) for end in sorted(boundaries) if end > 0)
        pref_order = sorted(
            range(len(prefixes)),
            key=lambda k: (min(prefixes[k][1], len(recovery_probes[prefixes[k][0]][2])), k),
        )
        pref_decoded: list = [None] * len(prefixes)
        for pos in range(rank * micro_batch, len(pref_order), world_size * micro_batch):
            sub_order = pref_order[pos : pos + micro_batch]
            batch = [prefixes[k] for k in sub_order]
            with fd.autocast(device):
                decoded = model.greedy([recovery_probes[i][2][:end].to(device) for i, end in batch],
                                       tokenizer.prefix_tokens, max_tokens, allow_empty_start=True, allow_wait=True,
                                       **day_options(model, [recovery_probes[i][4] for i, end in batch]))
            for orig_k, result in zip(sub_order, decoded, strict=True):
                pref_decoded[orig_k] = result
        _gather_decodes(pref_decoded, world_size)
        for (index, end), result in zip(prefixes, pref_decoded, strict=True):
            _, pause_end, _, ref, _ = recovery_probes[index]
            words = normalize(tokenizer.decode(result.tokens, skip_special_tokens=True)).split()
            matches = seen[index] if end <= pause_end else final[index]
            matches.update(i for i, j in aligned_indices(ref, words)
                           if i is not None and j is not None and ref[i] == words[j])
        for probe, before, after in zip(recovery_probes, seen, final, strict=True):
            ref = probe[3]
            targets = set(range(len(ref)//2, len(ref)))
            hits += len(targets & (after - before))
            total += len(targets)
        conv_metrics["post_pause_recovery_rate"] = hits / total if total else None
        conv_metrics["post_pause_recovery_words"] = total
        conv_metrics["long_silence_fp_rate"] = 1 - conv_metrics["long_silence_wait_rate"]
        conv_metrics["conv_score"] = (conv_metrics["midpause_5s_wait_rate"] + conv_metrics["long_silence_wait_rate"]) / 2

    if not probes:
        return dict(
            **conv_metrics, pre_speech_n=0,
            mid_prefix_n=0,
            pre_speech_hallucination_rate=None,
            overgen_chunk_rate=None,
            aligned_complete_word_recall=None,
        )

    allow_wait = stop_mode == "nocaptions"
    pre_total = pre_halluc = 0
    overgen_total = overgen_hits = 0
    recall_num = recall_den = 0

    probe_order = sorted(range(len(probes)), key=lambda k: (int(probes[k]["crop_bins"]), k))
    decoded_probes: list = [None] * len(probes)
    use_day = getattr(model, "day_input", None) is not None
    for lo in range(rank * micro_batch, len(probe_order), world_size * micro_batch):
        sub_order = probe_order[lo : lo + micro_batch]
        batch = [probes[k] for k in sub_order]
        xs = [val_split.spikes(p["tid"])[:p["crop_bins"]].to(device) for p in batch]
        with fd.autocast(device):
            decoded = model.greedy(
                xs,
                tokenizer.prefix_tokens,
                max_tokens,
                allow_empty_start=True,
                allow_wait=allow_wait,
                **(dict(day_ids=[int(val_split.days[p["tid"]]) for p in batch]) if use_day else {}),
            )
        for orig_k, dec in zip(sub_order, decoded, strict=True):
            decoded_probes[orig_k] = dec

    _gather_decodes(decoded_probes, world_size)
    for probe, dec in zip(probes, decoded_probes, strict=True):
        hyp_text = tokenizer.decode(dec.tokens, skip_special_tokens=True)
        hyp_words = normalize(hyp_text).split()
        overgen_total += 1
        if len(hyp_words) > probe["spoken_raw"]:
            overgen_hits += 1
        if probe["kind"] == "pre_speech":
            pre_total += 1
            if len(hyp_words) > 0:
                pre_halluc += 1
        elif probe["spoken_margin"] > 0:
            k_m = min(probe["spoken_margin"], len(probe["ref_words"]))
            target_prefix = probe["ref_words"][:k_m]
            hits = sum(
                1
                for i, j in aligned_indices(target_prefix, hyp_words)
                if i is not None and j is not None and target_prefix[i] == hyp_words[j]
            )
            recall_num += hits
            recall_den += k_m

    return dict(
        **conv_metrics, pre_speech_n=pre_total,
        mid_prefix_n=len(probes) - pre_total,
        pre_speech_hallucination_rate=pre_halluc / pre_total if pre_total else None,
        overgen_chunk_rate=overgen_hits / overgen_total if overgen_total else None,
        aligned_complete_word_recall=recall_num / recall_den if recall_den else None,
    )


def checkpoint_generation(record: dict) -> tuple[int, int]:
    epoch, step = record["epoch"], record.get("global_step", 0)
    if type(epoch) is not int or type(step) is not int or min(epoch, step) < 0:
        raise ValueError(f"Invalid checkpoint generation: epoch={epoch!r}, global_step={step!r}")
    return epoch, step


def history_generation(history: list[dict]) -> tuple[int, int] | None:
    if not history:
        return None
    epoch, step = max(checkpoint_generation(row) for row in history)
    return epoch, step or sum(row.get("steps", 0) for row in history)


def last_generation(state: dict) -> tuple[int, int]:
    if state.get("history"):
        return history_generation(state["history"])
    return checkpoint_generation(state)


def read_last(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


# Runtime and selection summaries change while training and must not change run identity.
RUN_PROGRESS = {"versions", "world_size", "eligible_conv_epochs", "best_from_parent_fallback",
                "best_ckpt_wer", "best_ckpt_epoch", "best_wer_ckpt_wer", "best_wer_ckpt_epoch"}


def write_sync_meta(out: Path, state: dict, *, last_md5: str | None = None) -> tuple[int, int]:
    epoch, step = last_generation(state)
    run_info = fd.read_run_info(out)
    for key in RUN_PROGRESS:
        run_info.pop(key, None)
    run_id = hashlib.sha256(json.dumps(run_info, sort_keys=True).encode()).hexdigest()
    meta = dict(
        epoch=epoch, global_step=step, best_val_wer=(state.get("best") or {}).get("wer"),
        run_id=run_id, updated_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    if last_md5 is not None:
        meta["last_md5"] = last_md5
    fd.write_json(out / "sync_meta.json", meta)
    return epoch, step


def rclone_text(rclone_bin: str, command: str, path: str, *args: str) -> str | None:
    try:
        proc = subprocess.run(
            [rclone_bin, command, path, *args], capture_output=True, text=True, timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Could not check Drive checkpoint progress at {path}: {exc}") from exc
    if proc.returncode in (3, 4):  # rclone directory/file not found
        return None
    if proc.returncode:
        raise RuntimeError(f"Could not check Drive checkpoint progress at {path}: {proc.stderr.strip()}")
    return proc.stdout


def remote_generation(
    rclone_bin: str, dest: str, staged_last: Path, *, last_exists: bool | None = None,
) -> tuple[int, int] | None:
    # Only metadata linked to the current LAST.pt can stand in for the checkpoint.
    try:
        meta = json.loads(rclone_text(rclone_bin, "cat", f"{dest}/sync_meta.json") or "{}")
        expected = meta.get("last_md5")
        if expected:
            stat = rclone_text(rclone_bin, "lsjson", f"{dest}/LAST.pt", "--stat", "--hash-type", "MD5")
            if stat:
                last_exists = True
                hashes = json.loads(stat).get("Hashes", {})
                if hashes.get("md5", hashes.get("MD5")) == expected:
                    return checkpoint_generation(meta)
    except (RuntimeError, ValueError, AttributeError, KeyError, TypeError):
        pass  # Metadata or checksum unavailable. Inspect LAST.pt itself.
    if last_exists is None:
        listing = rclone_text(rclone_bin, "lsf", dest, "--files-only")
        last_exists = "LAST.pt" in (listing or "").splitlines()
    if last_exists:
        download_checkpoint_file(rclone_bin, dest, staged_last)
        return last_generation(read_last(staged_last))
    return None


def download_checkpoint_file(rclone_bin: str, dest: str, path: Path) -> None:
    subprocess.run([rclone_bin, "copyto", f"{dest}/{path.name}", str(path)], check=True, timeout=300)


def restore_rclone_checkpoint(out: Path, dest: str, rclone_bin: str) -> bool:
    """Restore a newer Drive checkpoint, including across persistent VMs."""
    dest = dest.rstrip("/")
    files = set((rclone_text(rclone_bin, "lsf", dest, "--files-only") or "").splitlines())
    last = out / "LAST.pt"
    local = None
    if last.exists():
        try:
            local = last_generation(read_last(last))
        except (OSError, RuntimeError, EOFError, pickle.UnpicklingError, KeyError, TypeError, ValueError, AttributeError):
            print(f"Cannot read local {last}; checking Drive for a replacement", file=sys.stderr)
    if "LAST.pt" not in files:
        if local is None and (last.exists() or "BEST.pt" in files or (out / "BEST.pt").exists()):
            raise RuntimeError("No resumable LAST.pt found locally or on Drive. Restore LAST.pt before restarting.")
        return False

    with TemporaryDirectory(prefix=".restore-", dir=out) as scratch:
        staging = Path(scratch)
        staged_last = staging / "LAST.pt"
        remote = remote_generation(rclone_bin, dest, staged_last, last_exists=True)
        if remote is not None and local is not None and remote <= local:
            return False
        if not staged_last.exists():
            download_checkpoint_file(rclone_bin, dest, staged_last)
        downloaded = last_generation(read_last(staged_last))
        if remote is not None and downloaded < remote:
            raise RuntimeError(f"Drive LAST.pt generation {downloaded} is older than its metadata {remote}")
        if local is not None and downloaded <= local:
            return False
        for name in ("run.json", "BEST.pt", "BEST_WER.pt", "log.jsonl", "sync_meta.json"):
            if name in files:
                download_checkpoint_file(rclone_bin, dest, staging / name)
        for name in ("run.json", "BEST.pt", "BEST_WER.pt", "log.jsonl", "sync_meta.json", "LAST.pt"):
            if (staging / name).exists():
                (staging / name).replace(out / name)
    print(f"Restored Drive LAST.pt at epoch {downloaded[0]}, step {downloaded[1]}", file=sys.stderr)
    return True


def sync_to_rclone(
    out: Path, rclone_dest: str | None, rclone_bin: str = "rclone", *,
    include_backbone: bool = False, allow_older_remote_overwrite: bool = False,
    skip_remote_check: bool = False, include_run_json: bool = True, include_best: bool = True,
    meta_out: Path | None = None,
) -> bool:
    if not rclone_dest:
        return False
    dest = rclone_dest.rstrip("/")
    last = out / "LAST.pt"
    if not last.is_file():
        print(f"[rclone-warn] sync to {dest} failed: missing LAST.pt", flush=True)
        return False
    digest = hashlib.md5(usedforsecurity=False)  # Drive exposes this content fingerprint.
    with last.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    last_md5 = digest.hexdigest()
    local = write_sync_meta(out, read_last(last), last_md5=last_md5)
    # Never overwrite live meta_out/sync_meta.json from an async snapshot worker;
    # main thread owns live out/sync_meta.json directly.
    del meta_out

    def check_remote() -> None:
        with TemporaryDirectory(prefix=".sync-check-", dir=out) as scratch:
            remote = remote_generation(rclone_bin, dest, Path(scratch) / "LAST.pt")
        if remote is not None and remote > local:
            raise RuntimeError(
                f"Drive has a newer checkpoint generation at {dest}: epoch {remote[0]}, step {remote[1]} "
                f"(local epoch {local[0]}, step {local[1]}). Resume from Drive, or explicitly pass "
                "--allow-older-remote-overwrite to replace it."
            )

    do_remote_check = (not allow_older_remote_overwrite) and (not skip_remote_check)
    if do_remote_check:
        check_remote()
    names = []
    if include_run_json:
        names.append("run.json")
    names.extend((f"EVAL{local[0]}.pt", "LAST.pt", "sync_meta.json"))
    if include_best:
        names.extend(("BEST.pt", "BEST_WER.pt"))
    names.extend(("FINAL_EMA.pt", "log.jsonl", "summary.json"))
    targets = [(name, "copyto", 300) for name in names]
    if include_best:
        targets.append(("decodes", "copy", 300))
    if include_backbone:
        targets.append(("backbone", "copy", 600))
    for name, command, timeout in targets:
        path = out / name
        if not path.exists():
            continue
        for delay in (0, 2, 5, 10):
            if delay:
                time.sleep(delay)
            if name == "LAST.pt" and (delay or (out / "run.json").exists()) and do_remote_check:
                check_remote()
            try:
                cmd = [rclone_bin, command, str(path), f"{dest}/{name}"]
                if name == "LAST.pt":
                    cmd.extend(["--checksum", "--retries", "1"])
                proc = subprocess.run(cmd, check=False, timeout=timeout)
                if proc.returncode == 0:
                    break
                error = f"exit code {proc.returncode}"
            except (OSError, subprocess.TimeoutExpired) as exc:
                error = str(exc)
        else:
            print(f"[rclone-warn] sync of {name} to {dest} failed after 4 attempts: {error}", flush=True)
            return False
    return True


class AsyncCausalRcloneSyncer:
    """Non-blocking background Drive syncer with O(1) hardlink snapshot isolation and pending-slot coalescing."""

    _SNAPSHOT_FILES = ("run.json", "LAST.pt", "FINAL_EMA.pt", "log.jsonl", "summary.json")

    def __init__(self, rclone_dest: str, rclone_bin: str = "rclone", *, allow_older_remote_overwrite: bool = False):
        self.rclone_dest = rclone_dest.rstrip("/")
        self.rclone_bin = rclone_bin
        self.allow_older_remote_overwrite = allow_older_remote_overwrite
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._pending: dict | None = None
        self._in_flight = False
        self._closed = False
        self._seq = 0
        self._remote_verified = False
        self._last_run_json = None
        self._retry_best = False
        self._last_succeeded = False
        self._fatal_error: BaseException | None = None
        self._worker = threading.Thread(target=self._loop, name="causal-rclone-sync", daemon=True)
        self._worker.start()

    def raise_if_fatal(self) -> None:
        with self._lock:
            err = self._fatal_error
        if err is not None:
            raise err

    def submit(self, out: Path, *, include_best: bool = True, include_backbone: bool = False, eval_epoch: int | None = None) -> None:
        self.raise_if_fatal()
        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncCausalRcloneSyncer is already closed")
            self._seq += 1
            seq = self._seq
            eff_best = bool(include_best or self._retry_best)
            self._retry_best = False

        snap_dir = out / f".rclone_snap_{seq}"
        if snap_dir.exists():
            shutil.rmtree(snap_dir, ignore_errors=True)
        snap_dir.mkdir(parents=True, exist_ok=True)
        # Always link run.json into snapshot so write_sync_meta can compute exact run_id inside snap_dir.
        for fname in self._SNAPSHOT_FILES:
            src = out / fname
            if src.is_file():
                stage_immutable_file(src, snap_dir / fname)
        if eval_epoch is not None and (out / f"EVAL{eval_epoch}.pt").is_file():
            stage_immutable_file(out / f"EVAL{eval_epoch}.pt", snap_dir / f"EVAL{eval_epoch}.pt")
        if eff_best:
            for name in ("BEST.pt", "BEST_WER.pt"):
                if (out / name).is_file():
                    stage_immutable_file(out / name, snap_dir / name)
            if (out / "decodes").is_dir():
                stage_immutable_tree(out / "decodes", snap_dir / "decodes")
        if include_backbone and (out / "backbone").is_dir():
            stage_immutable_tree(out / "backbone", snap_dir / "backbone")

        to_clean: list[Path] = []
        with self._cv:
            if self._pending is not None:
                prev = self._pending
                if prev["include_best"] and not eff_best:
                    eff_best = True
                    for name in ("BEST.pt", "BEST_WER.pt"):
                        if (prev["snap_dir"] / name).is_file():
                            stage_immutable_file(prev["snap_dir"] / name, snap_dir / name)
                    if (prev["snap_dir"] / "decodes").is_dir():
                        stage_immutable_tree(prev["snap_dir"] / "decodes", snap_dir / "decodes")
                if prev["include_backbone"] and not include_backbone:
                    include_backbone = True
                    if (prev["snap_dir"] / "backbone").is_dir():
                        stage_immutable_tree(prev["snap_dir"] / "backbone", snap_dir / "backbone")
                for ev in prev["snap_dir"].glob("EVAL*.pt"):
                    if not (snap_dir / ev.name).exists():
                        stage_immutable_file(ev, snap_dir / ev.name)
                to_clean.append(prev["snap_dir"])
            self._pending = dict(
                snap_dir=snap_dir,
                include_best=eff_best,
                include_backbone=include_backbone,
            )
            self._cv.notify_all()
        for stale_dir in to_clean:
            shutil.rmtree(stale_dir, ignore_errors=True)

    def _loop(self) -> None:
        while True:
            with self._cv:
                while self._pending is None and not self._closed:
                    self._cv.wait()
                if self._pending is None and self._closed:
                    return
                job = self._pending
                self._pending = None
                self._in_flight = True

            snap_dir: Path = job["snap_dir"]
            try:
                run_path = snap_dir / "run.json"
                # Atomic run.json replacements mark each checkpoint, even on a WER tie.
                run_stamp = (run_path.stat().st_mtime_ns, run_path.read_bytes()) if run_path.is_file() else None
                ok = sync_to_rclone(
                    snap_dir,
                    self.rclone_dest,
                    self.rclone_bin,
                    include_backbone=job["include_backbone"],
                    allow_older_remote_overwrite=self.allow_older_remote_overwrite,
                    skip_remote_check=self._remote_verified,
                    include_run_json=run_stamp != self._last_run_json,
                    include_best=job["include_best"],
                )
                with self._cv:
                    self._last_succeeded = bool(ok)
                    if ok:
                        self._remote_verified = True
                        self._last_run_json = run_stamp
                    elif job["include_best"]:
                        self._retry_best = True
            except BaseException as exc:
                with self._cv:
                    self._fatal_error = exc
                    self._last_succeeded = False
            finally:
                shutil.rmtree(snap_dir, ignore_errors=True)
                with self._cv:
                    self._in_flight = False
                    self._cv.notify_all()

    def flush(self) -> bool:
        with self._cv:
            while (self._pending is not None or self._in_flight) and self._fatal_error is None:
                self._cv.wait()
            err = self._fatal_error
            ok = self._last_succeeded
        if err is not None:
            raise err
        return ok

    def close(self) -> bool:
        try:
            ok = self.flush()
        finally:
            self.shutdown_no_throw()
        return ok

    def shutdown_no_throw(self) -> None:
        stale_dir = None
        with self._cv:
            self._closed = True
            if self._pending is not None:
                stale_dir = self._pending["snap_dir"]
                self._pending = None
            self._cv.notify_all()
        if stale_dir is not None:
            shutil.rmtree(stale_dir, ignore_errors=True)
        if self._worker.is_alive():
            self._worker.join(timeout=30.0)


def write_log(out: Path, history: list[dict]) -> None:
    tmp = out / "log.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in history), encoding="utf-8")
    tmp.replace(out / "log.jsonl")


def conv_rank(wer, prefix, ceiling, parent=None, floor=.50, tolerance=.05):
    parent = parent or {}
    eligible = wer <= ceiling and all(
        prefix.get(key) is not None and prefix[key] >= max(floor, (parent.get(key) or 0) - tolerance)
        for key in ("aligned_complete_word_recall", "post_pause_recovery_rate")
    )
    return eligible, prefix["conv_score"] if eligible else 0, -wer


def export_weights(path, weights, epoch, manifest, config):
    state = dict(model=weights, epoch=epoch, manifest=manifest)
    if config:
        state["config"] = config
    fd.save_checkpoint(path, state)


def export_best(out: Path, best: dict, split_manifest: dict, config=None) -> None:
    export_weights(out / "BEST.pt", best["model"], best["epoch"], split_manifest, config)
    fd.write_rows(out / "decodes/val_greedy_real.csv", best["rows"])


def parse_widths(raw):
    values = tuple(map(int, raw.split(",") if isinstance(raw, str) else raw))
    if len(values) != 4 or min(values) < 1:
        raise ValueError("Expected four positive adapter widths")
    return values


def epoch_order(ids, days, alpha, rng):
    if not alpha:
        return rng.permutation(ids).tolist()
    _, which, counts = np.unique(days[ids], return_inverse=True, return_counts=True)
    log_weights = -alpha * (np.log(counts[which]) - math.log(counts.min()))
    weights = np.exp(log_weights)
    return rng.choice(ids, size=len(ids), replace=True, p=weights / weights.sum()).tolist()


def parse_curriculum(raw):
    if not raw:
        return ()
    try:
        stages = [tuple(map(int, stage.split(":"))) for stage in raw.split(",")]
        if (any(len(stage) != 2 for stage in stages) or stages[0][0] != 0 or stages[-1][1] != 0
                or any(bins < 0 for _, bins in stages)
                or any(a >= b or x < y for (a, x), (b, y) in zip(stages, stages[1:]))):
            raise ValueError
    except ValueError:
        raise ValueError("Lookahead curriculum requires increasing epochs from zero and decreasing bins to zero")
    return tuple(stages)


def day_anchor_penalty(day_input, anchors):
    params = dict(day_input.named_parameters())
    n_days = max(1, len({k.split(".")[1] for k in anchors if "." in k}))
    return sum((params[k] - ref).square().sum() for k, ref in anchors.items()) / float(n_days)


def parse_lora_targets(raw: str) -> str:
    if raw not in ("attn", "attn_ffn", "attn_mlp", "attn_cross_kv", "attn_ffn_cross_all", "attn_cross_all"):
        raise argparse.ArgumentTypeError(
            f"Unknown --lora-targets selection {raw!r}"
        )
    return "attn_ffn" if raw == "attn_mlp" else raw


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--cache", type=Path, help="Defaults to the selected participant cache")
    p.add_argument("--alignments", type=Path, required=True, help="Historical alignment cache (<out>.npz or <out>.json)")
    p.add_argument("--out", type=Path, required=True)
    fd.split_arguments(p, select_days=True)
    p.add_argument("--holdout-cal-split", action="store_true", help="Exclude Phase 0 calibration prompts from T15 training")
    p.add_argument("--block-split-manifest", type=Path, help="Frozen Wave 7 /train split. Requires --all-days and --select-on-internal-cal")
    p.add_argument("--select-on-internal-cal", action="store_true", help="Use held-out /train IDs for checkpoint selection")
    p.add_argument("--cal-cohort", type=Path, default=ROOT / "results/paper1/wer2_phase0/_phase0_work/cohort.json",
                   help="Frozen Phase 0 split (only training IDs and labels are used)")
    p.add_argument("--hf-model", default="openai/whisper-base.en")
    p.add_argument("--lookahead-bins", default="0", choices=("0", "16", "32", "64", "none"))
    p.add_argument("--chunk-bins", type=int, default=16)
    p.add_argument("--stop-token", default="eos", choices=("eos", "nocaptions"))
    p.add_argument("--word-end-margin-ms", type=float, default=400.0)
    p.add_argument("--final-flush-pad-ms", type=float, default=720.0,
                   help="Zero-frame tail appended to full trials (resolves end-of-trial margin conflict)")
    p.add_argument("--crop-prob", type=float, default=0.5)
    p.add_argument("--prespeech-crop-prob", type=float, default=0.3)
    p.add_argument("--lambda-ctc", "--ctc-weight", dest="lambda_ctc", type=float, default=0.3)
    p.add_argument("--silence-ctc-weight", type=float, default=0.2)
    p.add_argument("--max-source-positions", type=int, default=2560)
    p.add_argument("--no-causal-unet", dest="causal_unet", action="store_false", default=True)
    p.add_argument("--max-epochs", "--epochs", dest="max_epochs", type=int, default=300)
    p.add_argument("--lora-start-epoch", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--length-bucket-mult", type=int, default=0,
                   help="Length-bucketing multiplier (0=legacy order, 1=runtime intra-batch sort, >=2=locked mega-bucket)")
    p.add_argument("--bucket-token-norm", choices=("batch", "mega"), default="batch",
                   help="Token denominator for length-bucketed batches ('mega' removes short-utterance bias for mult>=2)")
    p.add_argument("--bucket-ctc-norm", choices=("batch", "mega"), default="batch",
                   help="CTC/phoneme-CTC batch scaling under length bucketing ('mega' aligns CTC scale with mega token norm)")
    p.add_argument("--prefetch-batches", type=int, default=2, help="CPU batches to queue (0 runs synchronously)")
    p.add_argument("--audio-rehearsal-cache", type=Path, help="Packed clean-speech Whisper log-mel cache")
    p.add_argument("--audio-rehearsal-prob", type=float, default=0., help="Probability per neural optimizer step")
    p.add_argument("--audio-rehearsal-weight", type=float, default=.5)
    p.add_argument("--audio-rehearsal-batch-size", type=int, default=16)
    p.add_argument("--audio-rehearsal-ctc-weight", type=float, default=0.)
    p.add_argument("--audio-rehearsal-causal-stem", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--audio-rehearsal-stretch-range", default="1.0,1.0",
                   help="Mel time-stretch factor range 'min,max' (e.g. '1.3,2.3' to match slower BCI speech)")
    p.add_argument("--audio-rehearsal-noise-sd", type=float, default=0.0,
                   help="Additive Gaussian noise SD on log-mel frames during audio rehearsal")
    p.add_argument("--audio-rehearsal-pre-pad-max", type=int, default=0,
                   help="Max leading silence-floor padding in 100 Hz mel frames (e.g. 200 = 2.0 s)")
    p.add_argument("--audio-rehearsal-post-pad-max", type=int, default=0,
                   help="Max trailing silence-floor padding in 100 Hz mel frames (e.g. 150 = 1.5 s)")
    p.add_argument("--audio-rehearsal-specaug-freq", type=int, default=0,
                   help="Max SpecAugment frequency mask width in mel bins (2 masks; 0=off)")
    p.add_argument("--audio-rehearsal-specaug-time", type=int, default=0,
                   help="Max SpecAugment time mask width in 100 Hz frames (2 masks capped at 15%%; 0=off)")
    p.add_argument("--neural-entry-mode", choices=("double_gelu", "single_gelu"), default="double_gelu",
                   help="Neural stem activation before encoder ('single_gelu' removes the -0.0735 double-GELU floor)")
    p.add_argument("--stem-align-weight", type=float, default=0.0,
                   help="Training-only Layer-0 moment+CORAL alignment loss weight to frozen audio_stem (+0 deployed params)")
    p.add_argument("--freeze-lora-ffn", action="store_true",
                   help="Freeze fc1/fc2 LoRA weights during training while retaining them in checkpoints")
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=0,
                   help="Validation physical batch size (0 defaults to --micro-batch-size)")
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--prefix-eval-max-trials", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=("cuda", "cpu"))
    p.add_argument("--no-fast-causal-attn", dest="fast_causal_attn", action="store_false", default=True,
                   help="Disable fast SDPA causal attention path and use dense encoder mask")
    p.add_argument("--no-fused-adamw", dest="fused_adamw", action="store_false", default=True,
                   help="Disable CUDA fused AdamW kernel (default: auto-enabled on CUDA)")
    p.add_argument("--compile", action="store_true", help="Compile neural U-Net, Whisper encoder, and SDPA decoder")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--rclone-dest", default=None, help="Optional Google Drive remote destination")
    p.add_argument("--rclone-bin", default="rclone")
    p.add_argument("--no-async-rclone-sync", dest="async_rclone_sync", action="store_false", default=True,
                   help="Run rclone Drive uploads synchronously on main thread instead of background snapshot worker")
    p.add_argument("--rclone-sync-every", type=int, default=0,
                   help="Drive LAST.pt sync interval in epochs (0=every --eval-every; >0 syncs every N epochs + new BEST.pt)")
    p.add_argument("--save-last-every-epoch", action="store_true",
                   help="Write LAST.pt on every epoch instead of only eval/sync/improved/final epochs")
    p.add_argument("--allow-older-remote-overwrite", action="store_true",
                   help="Allow replacing a newer Drive checkpoint with local progress")
    p.add_argument("--prefix-sink-bins", type=int, default=0)
    p.add_argument("--causal-norm-tau-bins", type=float, default=32.)
    p.add_argument("--causal-input-center-tau-bins", type=float, default=0.)
    p.add_argument("--unet-max-downsample-levels", type=int, choices=range(5), default=4)
    p.add_argument("--lora-ffn-rank", type=int)
    p.add_argument("--day-balanced-sampling", "--day-balance-alpha", type=float, default=0.,
                   help="Per-trial sampling weight proportional to day count ** -alpha")
    p.add_argument("--time-rescale-prob", type=float, default=0.,
                   help="Probability of compressing a standard neural training trial before cropping")
    p.add_argument("--time-rescale-min", type=float, default=.75, help="Minimum duration multiplier (0, 1]")
    p.add_argument("--time-rescale-max", type=float, default=.95, help="Maximum duration multiplier (0, 1]")
    p.add_argument("--day-weight-decay", type=float, default=-1.)
    p.add_argument("--day-anchor-l2", type=float, default=0.)
    p.add_argument("--word-warp-range", default="0.80,1.25")
    p.add_argument("--lookahead-curriculum", default="")
    p.add_argument("--extra-train-h5", type=Path, help="Wairagkar converter HDF5 file/directory, or packed T15 /train with w_session and w_index")
    p.add_argument("--unet-causal-mode", choices=("frame", "block", "frame_ln", "frame_ln_stationary", "ema_group_unet"), default="frame")
    p.add_argument("--adapter-widths", type=parse_widths, default=WIDTHS)
    p.add_argument("--dataset-preset", choices=("t15", "t12"))
    p.add_argument("--aux-phoneme-ctc-weight", type=float, default=0.)
    p.add_argument("--inter-ctc-layer", type=int, default=0,
                   help="Intermediate Whisper encoder layer (1-indexed, 0=off) for causal Phoneme-41 InterCTC")
    p.add_argument("--inter-ctc-weight", type=float, default=0.0,
                   help="Loss weight for intermediate encoder Phoneme-41 InterCTC")
    p.add_argument("--dual-mask-bidir-prob", type=float, default=0.)
    p.add_argument("--label-smoothing", type=float, default=0.)
    p.add_argument("--encoder-dropout", type=float, default=0.0,
                   help="Training-only Whisper encoder residual/embedding dropout in [0, 1)")
    p.add_argument("--encoder-layerdrop", type=float, default=0.0,
                   help="Training-only Whisper encoder stochastic depth (LayerDrop) in [0, 1)")
    p.add_argument("--day-input-mode", choices=("none", "ortho", "shift_scale_ortho"), default="none")
    p.add_argument("--day-identity-dropout", type=float, default=0.)
    p.add_argument("--rezero-masks-after-day-input", action="store_true",
                   help="Re-apply Table-11 channel/time zero masks after day_input so day bias never leaks into masked spans")
    for name in ("warp-prob", "gain-sd", "crop-prob", "splice-prob"):
        p.add_argument("--word-" + name, type=float, default=0.)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-targets", type=parse_lora_targets, default="attn", metavar="{attn,attn_ffn,attn_mlp,attn_cross_kv,attn_cross_all,attn_ffn_cross_all}")
    p.add_argument("--lora-dropout", type=float)
    p.add_argument("--unfreeze-encoder-ln", action="store_true")
    p.add_argument("--ctc-tap", choices=("encoder", "adapter"), default="encoder")
    p.add_argument("--dual-view-crop-weight", type=float, default=0.0)
    p.add_argument("--full-jitter-max", type=int, default=0)
    p.add_argument("--train-preonset-cap-bins", type=int, default=0)
    p.add_argument("--teacher-ckpt", type=Path)
    p.add_argument(
        "--init-from-teacher",
        "--warm-start-from-teacher",
        dest="init_from_teacher",
        nargs="?",
        const="all",
        default="none",
        choices=INIT_FROM_TEACHER_MODES,
        help="Warm-start compatible day_input, phoneme41 CTC head, and/or encoder LoRA weights from --teacher-ckpt",
    )
    p.add_argument("--kd-hidden-weight", type=float, default=0.0)
    p.add_argument("--kd-hidden-lag-bins", type=int, default=16)
    p.add_argument("--kd-logit-weight", type=float, default=0.0)
    p.add_argument("--kd-dec-hidden-weight", type=float, default=0.0,
                   help="Token-aligned decoder-hidden cosine KD weight over valid target tokens including <EOS>")
    p.add_argument("--kd-temp", type=float, default=2.0)
    p.add_argument("--kd-top-k", type=int, default=0,
                   help="Top-K lexical gather KD (0=legacy full-vocab KL; >0 locked into run.json/run_id)")
    p.add_argument("--kd-logit-mode", choices=KD_LOGIT_MODES, default="legacy_top_k",
                   help="Logit KD formulation ('legacy_top_k', 'top_k_tail' with exact tail bucket + <EOS>, or 'full_vocab' + <EOS>)")
    p.add_argument("--kd-trim-teacher-flush", action="store_true",
                   help="Trim trailing synthetic final_flush_pad zero bins from teacher.encode inputs during KD")
    p.add_argument("--kd-every-n", type=int, default=1,
                   help="Run frozen Teacher KD every N steps with unbiased N*weight scaling (1=every step; >1 locked)")
    p.add_argument("--ema-decay", type=float, default=0.0)
    p.add_argument("--warmup-epochs", type=int)
    p.add_argument("--conv-recall-floor", type=float, default=.50)
    p.add_argument("--conv-recall-tolerance", type=float, default=.05)
    p.add_argument("--conv-max-wer-regression", type=float, default=0.002)
    p.add_argument("--save-eval-snapshots", action="store_true")
    p.add_argument("--lr-max", type=float)
    p.add_argument("--lr-lora", type=float, default=None,
                   help="Separate encoder LoRA/LN peak learning rate (enables independent LoRA warmup)")
    p.add_argument("--lr-day", type=float, default=None,
                   help="Separate day_input.* peak learning rate (defaults to adapter LR when unset)")
    p.add_argument("--freeze-day-stage1", action="store_true",
                   help="Keep day_input.* frozen until --lora-start-epoch in CausalGroupAdamW")
    p.add_argument("--lr-min", type=float, default=None,
                   help="Minimum cosine learning-rate floor (enables CausalGroupAdamW schedule)")
    p.add_argument("--weight-decay", type=float, default=None,
                   help="AdamW weight decay (0.0 automatically applied to unfrozen Whisper encoder LayerNorms)")
    for key, default in CONV_SETTINGS.items():
        p.add_argument("--" + key.replace("_", "-"), default=default, type=Path if default is None else type(default))
    return p


def run(args: argparse.Namespace) -> dict:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return _run(args, torch.device(args.device), 0, 1)
    rank = int(os.environ["RANK"])
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
    created = not dist.is_initialized()
    if created:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(minutes=60))
    try:
        return _run(args, device, rank, world_size)
    finally:
        if created:
            dist.destroy_process_group()


def internal_cal_split(train, cohort_path):
    """Reproduce Phase 0 without consulting validation prompts in the trainer."""
    import eval_wer2_phase0 as phase

    if train.dataset != "brandman_2024_text" or train.in_channels != 512 or train.group.name != "/train":
        raise ValueError("Internal calibration requires T15 /train")
    refs = [normalize(t) for t in train.group["sentence"].asstr()[:]]
    if len(refs) == 8072 or len(train.dates) == 45:
        # Phase 0 blocked overlapping validation prompts. Recover its *frozen*
        # /train IDs rather than rerunning an unblocked split on the real cohort.
        meta = json.loads(cohort_path.read_text())
        cal = meta["calibration"]
        held = set(cal)
        inner = [i for i in range(len(refs)) if i not in held]
        if (train.signature() != meta["manifest"]["train_index_sha256"]
                or meta.get("split_sha256") != phase.T15_CAL_SPLIT_SHA256
                or phase.fingerprint((inner, cal)) != phase.T15_CAL_SPLIT_SHA256
                or any(meta["cal_labels"][str(i)] != refs[i] for i in cal)):
            raise ValueError("Frozen Phase 0 calibration does not match T15 training data")
    else:
        # Small offline fixtures have no frozen validation exclusion list.
        inner, cal = phase.prompt_split(refs, train.days)
    if ({refs[i] for i in inner}.intersection(refs[i] for i in cal)
            or set(train.days[inner]) != set(train.days)):
        raise ValueError("Prompt overlap or missing training day after calibration holdout")
    return inner, cal, dict(holdout_cal_split=True, n_inner_train=len(inner), n_internal_cal=len(cal),
                            internal_cal_sha256=phase.fingerprint((inner, cal)))


def train_only_alignments(path, train):
    """Validate the historical archive, opening only its /train arrays for internal selection."""
    npz, sidecar = align_mod.resolve_alignment_paths(path)
    meta = json.loads(sidecar.read_text())
    manifest = fd.manifest(train, train, all_days=True)
    # Retain the original index identifier for checkpoint compatibility. No val data is loaded.
    manifest["val_index_sha256"] = meta["manifest"]["val_index_sha256"]
    digest = align_mod.file_sha256(npz)
    source_digest = meta.get("ctc_checkpoint_sha256")
    if (meta.get("scope") != "past_only_from_scratch" or meta.get("init") not in (None, "none")
            or meta.get("manifest") != manifest or meta.get("pretrain_max_day") != max(manifest["past"])
            or meta.get("npz_sha256") != digest
            or any(prefix in str(npz) or digest.startswith(prefix) for prefix in align_mod.LEAKED_ALIGNMENT_PREFIXES)
            or not isinstance(source_digest, str) or len(source_digest) != 64
            or set(source_digest) - set("0123456789abcdef")):
        raise ValueError("Invalid training alignment provenance")
    with np.load(npz, allow_pickle=False) as archive:
        ids = archive["train/trial_ids"]
        intervals = archive["train/word_intervals_ms"]
        offsets = archive["train/word_intervals_offsets"]
        valid = archive["train/word_intervals_valid"]
        if (sorted(ids.tolist()) != list(range(len(train.days)))
                or not np.array_equal(archive["train/days"], train.days[ids])
                or not np.array_equal(archive["train/n_bins"], np.diff(train.offsets)[ids])
                or len(offsets) != len(ids) + 1 or offsets[0] != 0 or offsets[-1] != len(intervals)
                or np.any(np.diff(offsets) < 0) or len(valid) != len(ids)
                or any(normalize(s) != normalize(train.reference(int(i)))
                       for i, s in zip(ids, archive["train/sentences"].tolist(), strict=True))):
            raise ValueError("Train alignment rows do not match T15 cache")
        times = {int(i): [tuple(map(int, row)) for row in intervals[offsets[j]:offsets[j + 1]]]
                 if valid[j] else None for j, i in enumerate(ids)}
    return manifest, {"train": times}, meta


def _run(args, device, global_rank, world_size):
    is_main = global_rank == 0

    def barrier():
        if world_size > 1:
            dist.barrier()

    if args.block_split_manifest and not args.select_on_internal_cal:
        raise ValueError("--block-split-manifest requires --select-on-internal-cal")
    if args.select_on_internal_cal and not (args.holdout_cal_split or args.block_split_manifest):
        raise ValueError("--select-on-internal-cal requires --holdout-cal-split or --block-split-manifest")
    if (args.holdout_cal_split or args.block_split_manifest) and (not args.all_days or args.extra_train_h5):
        raise ValueError("Calibration holdout requires T15 --all-days --val-only without extra training data")
    if not (0 <= args.time_rescale_prob <= 1 and 0 < args.time_rescale_min <= args.time_rescale_max <= 1):
        raise ValueError("Expected --time-rescale-prob in [0,1] and 0 < time-rescale-min <= time-rescale-max <= 1")
    if args.all_days and (args.split != "val" or args.allow_test):
        raise ValueError("All-days training requires --val-only")
    if args.split == "test" and not args.allow_test:
        raise ValueError("--split test requires --allow-test")
    if min(args.max_epochs, args.batch_size, args.micro_batch_size, args.eval_every, args.max_tokens, args.chunk_bins) < 1:
        raise ValueError("Epochs, batch sizes, chunk_bins, and evaluation intervals/lengths must be positive")
    if args.chunk_bins % QUANTUM_BINS != 0:
        raise ValueError(f"--chunk-bins must be a multiple of {QUANTUM_BINS}, got {args.chunk_bins}")
    if args.lora_start_epoch < 0 or args.seed < 0 or args.word_end_margin_ms < 0 or args.lambda_ctc < 0:
        raise ValueError("Expected nonnegative seed, lora_start_epoch, word_end_margin_ms, and lambda_ctc")
    if (
        args.length_bucket_mult < 0
        or args.eval_batch_size < 0
        or args.kd_top_k < 0
        or args.rclone_sync_every < 0
        or args.kd_every_n < 1
    ):
        raise ValueError(
            "Expected nonnegative length_bucket_mult, eval_batch_size, kd_top_k, rclone_sync_every, and kd_every_n >= 1"
        )
    if not (0.0 <= args.crop_prob <= 1.0 and 0.0 <= args.prespeech_crop_prob <= 1.0):
        raise ValueError("Probabilities must be in [0, 1]")

    lookahead = parse_lookahead_bins(args.lookahead_bins)
    cw = _import_causal_module()
    if not (0 <= args.audio_rehearsal_prob <= 1 and args.audio_rehearsal_batch_size > 0
            and 0 <= args.audio_rehearsal_weight < math.inf and 0 <= args.audio_rehearsal_ctc_weight < math.inf):
        raise ValueError("Invalid audio rehearsal probability, batch size or loss weight")
    parse_audio_stretch_range(args.audio_rehearsal_stretch_range)
    if (not math.isfinite(args.audio_rehearsal_noise_sd) or args.audio_rehearsal_noise_sd < 0
            or min(args.audio_rehearsal_pre_pad_max, args.audio_rehearsal_post_pad_max,
                   args.audio_rehearsal_specaug_freq, args.audio_rehearsal_specaug_time) < 0):
        raise ValueError("Invalid audio rehearsal augmentation parameter")
    if args.audio_rehearsal_prob and args.audio_rehearsal_cache is None:
        raise ValueError("--audio-rehearsal-prob requires --audio-rehearsal-cache")
    if args.audio_rehearsal_cache is not None:
        if args.split != "val" or args.allow_test:
            raise ValueError("Audio rehearsal requires --val-only")
        if lookahead != 0 or not args.causal_unet or args.unet_causal_mode not in cw.FRAME_CAUSAL_MODES:
            raise ValueError("Audio rehearsal requires a frame-causal U-Net and --lookahead-bins 0")
        if args.extra_train_h5:
            raise ValueError("--extra-train-h5 fingerprints BIT-test features and cannot run with audio rehearsal")
        if args.audio_rehearsal_prob <= 0:
            raise ValueError("--audio-rehearsal-cache requires positive --audio-rehearsal-prob")
        if args.audio_rehearsal_ctc_weight > 0 and args.ctc_tap == "adapter":
            raise ValueError("Audio rehearsal CTC requires --ctc-tap encoder (adapter tap differs from audio stem)")
    if not math.isfinite(args.stem_align_weight) or args.stem_align_weight < 0.0:
        raise ValueError("--stem-align-weight must be finite and non-negative")
    if args.stem_align_weight > 0.0 and args.audio_rehearsal_cache is None:
        raise ValueError("--stem-align-weight > 0 requires --audio-rehearsal-cache")
    out = args.out
    if args.cache is None:
        cache_name = "t12_b2t24_cache.h5" if args.dataset_preset == "t12" else "t15_b2t25_cache.h5"
        args.cache = ROOT / "data/processed" / cache_name
    if args.day_identity_dropout and args.day_input_mode == "none":
        raise ValueError("--day-identity-dropout requires a learned day input mode")
    if args.lora_dropout is None:
        args.lora_dropout = .15 if args.dataset_preset == "t12" else .25
    if args.dataset_preset and not args.all_days and args.pretrain_max_day is None and args.heldout_dates is None:
        args.pretrain_max_day = 15 if args.dataset_preset == "t12" else 33
    if any(not 0 <= v <= 1 for v in (args.label_smoothing, args.dual_mask_bidir_prob, args.day_identity_dropout,
                                      args.word_warp_prob, args.word_crop_prob, args.word_splice_prob)):
        raise ValueError("Smoothing, dropout and augmentation probabilities must be in [0, 1]")
    if not (0.0 <= args.encoder_dropout < 1.0 and 0.0 <= args.encoder_layerdrop < 1.0):
        raise ValueError("Expected --encoder-dropout and --encoder-layerdrop in [0, 1)")
    if not 0 <= args.word_gain_sd < math.inf or not 0 <= args.aux_phoneme_ctc_weight < math.inf:
        raise ValueError("Invalid gain or phoneme weight")
    if args.inter_ctc_layer < 0 or not 0.0 <= args.inter_ctc_weight < math.inf:
        raise ValueError("Expected nonnegative --inter-ctc-layer and finite nonnegative --inter-ctc-weight")
    if args.inter_ctc_weight > 0.0 and args.inter_ctc_layer <= 0:
        raise ValueError("--inter-ctc-weight > 0 requires --inter-ctc-layer >= 1")
    if args.kd_logit_mode == "top_k_tail" and args.kd_top_k <= 0:
        raise ValueError("--kd-logit-mode top_k_tail requires --kd-top-k > 0")
    schedule = parse_curriculum(args.lookahead_curriculum)
    if schedule and (lookahead != 0 or args.unet_causal_mode not in cw.FRAME_CAUSAL_MODES):
        raise ValueError("Training lookahead requires a frame-causal L=0 evaluation model")
    if not (0 <= args.day_balanced_sampling < math.inf and 0 <= args.day_anchor_l2 < math.inf
            and (args.day_weight_decay == -1 or 0 <= args.day_weight_decay < math.inf)):
        raise ValueError("Invalid day sampling, anchor or decay")
    if args.day_anchor_l2 and (args.init_from_teacher == "none" or args.day_input_mode == "none"):
        raise ValueError("Day anchoring requires teacher-initialized day maps")
    if args.day_weight_decay >= 0 and args.day_input_mode == "none":
        raise ValueError("Day weight decay requires day maps")
    from bit_experiments.word_augmentations import parse_warp_range
    warp_range = parse_warp_range(args.word_warp_range)
    v3_defaults = dict(day_balanced_sampling=0., day_weight_decay=-1., day_anchor_l2=0.,
                       lookahead_curriculum="", extra_train_h5=None, word_warp_range="0.80,1.25")
    v3_settings = {k: str(v) if isinstance(v, Path) else v for k, default in v3_defaults.items()
                   if (v := getattr(args, k)) != default}
    arch = cw.architecture_options(vars(args))
    word_options = {k: v for k, v in vars(args).items() if k in
                    ("word_warp_prob", "word_gain_sd", "word_crop_prob", "word_splice_prob")}
    use_words = any(word_options.values())
    if warp_range != (.8, 1.25):
        word_options["word_warp_range"] = list(warp_range)
    custom_widths = tuple(args.adapter_widths) != WIDTHS
    v2 = {key: getattr(args, key) for key in V2_SETTINGS}
    probs = [args.midpause_aug_prob, args.twoturn_aug_prob, args.long_silence_neg_prob]
    if not all(0 <= prob <= 1 for prob in probs) or sum(probs) > 1:
        raise ValueError("Conversation probabilities must be nonnegative and sum to at most one")
    conv = any(probs)
    warmup = args.warmup_epochs if args.warmup_epochs is not None else (3 if args.init_from_ckpt else 0)
    if warmup < 0 or not args.conv_max_wer_regression >= 0:
        raise ValueError("Warmup and WER regression allowance must be nonnegative")
    use_group_opt = (
        any(v is not None for v in (args.lr_lora, args.lr_min, args.weight_decay, args.lr_day))
        or bool(args.freeze_day_stage1)
    )
    if args.init_from_teacher != "none":
        if args.teacher_ckpt is None:
            raise ValueError("--init-from-teacher requires --teacher-ckpt")
        if args.init_from_ckpt is not None:
            raise ValueError("--init-from-teacher cannot be combined with --init-from-ckpt")
    pilot = conv or args.init_from_ckpt is not None or arch != cw.ARCHITECTURE_DEFAULTS or v2 != V2_SETTINGS
    pilot = (
        pilot
        or bool(v3_settings)
        or use_words
        or custom_widths
        or bool(args.label_smoothing)
        or bool(args.kd_top_k)
        or bool(args.kd_dec_hidden_weight)
        or (args.kd_logit_mode != "legacy_top_k")
        or bool(args.kd_trim_teacher_flush)
        or (args.kd_every_n > 1)
        or use_group_opt
        or (args.init_from_teacher != "none")
        or (args.bucket_token_norm != "batch")
        or (args.bucket_ctc_norm != "batch")
        or bool(args.stem_align_weight)
        or bool(args.freeze_lora_ffn)
    )
    full_view = conv or bool(
        args.dual_mask_bidir_prob
        or args.dual_view_crop_weight
        or args.teacher_ckpt
        or args.full_jitter_max
        or args.train_preonset_cap_bins
        or args.kd_dec_hidden_weight
    )
    if pilot and (args.split != "val" or args.allow_test or lookahead != 0
                  or (not args.all_days and args.pretrain_max_day not in (15, 33))):
        raise ValueError("Pilot training requires --val-only with a verified historical cutoff with zero lookahead")
    if (conv or args.dual_view_crop_weight) and (args.stop_token != "nocaptions" or not args.causal_unet):
        raise ValueError("Dual-view training requires a causal U-Net and the nocaptions wait token")
    if min(args.dual_view_crop_weight, args.full_jitter_max, args.train_preonset_cap_bins,
           args.kd_hidden_weight, args.kd_hidden_lag_bins, args.kd_logit_weight, args.kd_dec_hidden_weight) < 0:
        raise ValueError("Pilot loss weights, jitter, cap, and lag must be nonnegative")
    if not 0 <= args.ema_decay < 1 or not args.kd_temp > 0 or (
        not use_group_opt and args.lr_max is not None and args.lr_max < 1e-5
    ):
        raise ValueError("Invalid EMA decay, distillation temperature, or maximum learning rate")
    if use_group_opt:
        default_lr_floor = 1e-7 if args.dataset_preset == "t12" else 1e-5
        default_wd = 0.05 if args.dataset_preset == "t12" else 0.1
        eff_lr_min = default_lr_floor if args.lr_min is None else float(args.lr_min)
        eff_wd = default_wd if args.weight_decay is None else float(args.weight_decay)
        eff_lr_adapter = float(args.lr_max if args.lr_max is not None else 8e-4)
        eff_lr_lora = float(args.lr_lora if args.lr_lora is not None else eff_lr_adapter)
        eff_lr_day = None if args.lr_day is None else float(args.lr_day)
        if (
            not (0.0 <= eff_lr_min < math.inf)
            or not (0.0 <= eff_wd < math.inf)
            or not (0.0 < eff_lr_adapter < math.inf and eff_lr_min <= eff_lr_adapter)
            or not (0.0 < eff_lr_lora < math.inf and eff_lr_min <= eff_lr_lora)
            or (eff_lr_day is not None and not (0.0 < eff_lr_day < math.inf))
        ):
            raise ValueError("Invalid adapter/LoRA/day learning rate, minimum LR, or weight decay")
    if (args.kd_hidden_weight or args.kd_logit_weight or args.kd_dec_hidden_weight) and args.teacher_ckpt is None:
        raise ValueError("Distillation weights require --teacher-ckpt")

    with ExitStack() as files:
        cache = files.enter_context(h5py.File(args.cache, "r"))
        train = fd.CacheSplit(cache, "train", allow_test=False)
        val = train if args.select_on_internal_cal else fd.CacheSplit(cache, "val", allow_test=False)
        if args.dataset_preset and train.in_channels != {"t12": 256, "t15": 512}[args.dataset_preset]:
            raise ValueError("Dataset preset disagrees with cache channels")
        historical_cutoff = align_mod.HISTORICAL_MAX_DAY.get((train.dataset, int(train.in_channels)))
        if pilot and (historical_cutoff is None or (not args.all_days and historical_cutoff != args.pretrain_max_day)):
            raise ValueError("Pilot training requires a matching historical dataset, channel count and cutoff")
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            # Variable-length Conv1d inputs trigger catastrophic cuDNN 9.x autotuner thrashing
            # (measured 1,852 ms vs 4.9 ms = 378x slowdown on A100 cuDNN 9.29); keep False.
            torch.backends.cudnn.benchmark = False
            train.preload()
            val.preload()

        frozen = None
        if args.block_split_manifest:
            import build_wave7_block_split as wave7

            frozen = wave7.load_manifest(args.block_split_manifest, train)
            split = wave7.training_manifest(train, frozen)
            alignments, align_meta = align_mod.load_and_verify_alignments(
                args.alignments, split, split_objs={"train": train}
            )
        elif args.select_on_internal_cal:
            split, alignments, align_meta = train_only_alignments(args.alignments, train)
        else:
            split = align_mod.build_manifest(
                train,
                val,
                pretrain_max_day=args.pretrain_max_day,
                heldout_dates=args.heldout_dates.split(",") if args.heldout_dates is not None else None,
                all_days=args.all_days,
            )
            if pilot and not args.all_days and split["past"] != list(range(args.pretrain_max_day + 1)):
                raise ValueError("Pilot training requires the complete historical day range")
            # Hard-verify alignment cache provenance (scope, manifest, exact npz_sha256, rejects f4c4b15b8510*).
            alignments, align_meta = align_mod.load_and_verify_alignments(
                args.alignments, split, split_objs={"train": train, "val": val}
            )
        train_ids = train.indices(split["past"])
        val_ids = val.indices(split["past"])
        holdout = {}
        if frozen is not None:
            train_ids = frozen["inner_train_ids"]
            val_ids = frozen["cal_select_ids"]
            holdout = {k: split[k] for k in ("block_split_sha256", "train_ids_sha256", "selection_split",
                                              "n_inner_train", "n_cal_select", "n_cal_confirm", "holdout_cal_split")}
            holdout["aligner_ckpt_sha256"] = align_meta["aligner_ckpt_sha256"]
        elif args.holdout_cal_split:
            train_ids, cal_ids, holdout = internal_cal_split(train, args.cal_cohort)
            split.update(holdout)
            if args.select_on_internal_cal:
                val_ids = cal_ids

        extra_days = []
        if args.extra_train_h5:
            path = args.extra_train_h5
            paths = sorted((*path.glob("*.hdf5"), *path.glob("*.h5"))) if path.is_dir() else [path]
            if not paths:
                raise ValueError("No Wairagkar HDF5 files found")
            extra_files = [files.enter_context(h5py.File(p, "r")) for p in paths]
            last_date = None if args.all_days else max(train.dates[d] for d in split["past"])
            train = fd.ExtraTrainSplit(cache, train, extra_files, latest_date=last_date)
            extra_days = train.extra_days
            train_ids.extend(range(len(train.base.days), len(train.days)))
            v3_settings["extra_train_audit"] = train.audit

        runtime_only_keys = (
            "prefetch_batches", "compile", "eval_batch_size", "fused_adamw", "fast_causal_attn",
            "async_rclone_sync", "rclone_sync_every", "save_last_every_epoch",
        )
        ignored_settings = {
            "holdout_cal_split", "select_on_internal_cal", "cal_cohort", "block_split_manifest",
            *v3_defaults, *cw.V2D_DEFAULTS, *word_options, "label_smoothing", "adapter_widths", "length_bucket_mult", "bucket_token_norm",
            "bucket_ctc_norm", "kd_top_k", "kd_dec_hidden_weight", "kd_logit_mode", "kd_trim_teacher_flush",
            "kd_every_n", "lr_lora", "lr_day", "freeze_day_stage1", "lr_min", "weight_decay", "init_from_teacher",
            "stem_align_weight", "freeze_lora_ffn",
            "conv_recall_floor", "conv_recall_tolerance", "warmup_epochs", "conv_max_wer_regression", "save_eval_snapshots", "resume", "out", "cache", "alignments", "device", "rclone_dest", "rclone_bin", "prefix_eval_max_trials",
            "allow_older_remote_overwrite", *runtime_only_keys, *cw.ARCHITECTURE_DEFAULTS, *V2_SETTINGS, *CONV_SETTINGS,
        }
        if not args.time_rescale_prob:
            ignored_settings.update(("time_rescale_prob", "time_rescale_min", "time_rescale_max"))
        if args.audio_rehearsal_cache is None:
            ignored_settings.update(k for k in vars(args) if k.startswith("audio_rehearsal_"))
        else:
            # Key run_id on audio_rehearsal_cache_sha256 rather than machine-local file path.
            ignored_settings.add("audio_rehearsal_cache")
            for k, default in AUDIO_REHEARSAL_AUG_DEFAULTS.items():
                if getattr(args, k) == default:
                    ignored_settings.add(k)
        settings = {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k not in ignored_settings
        }
        audio_cache = None
        if args.audio_rehearsal_cache is not None:
            audio_cache = files.enter_context(h5py.File(args.audio_rehearsal_cache, "r"))
            digest = [align_mod.file_sha256(args.audio_rehearsal_cache) if is_main else None]
            if world_size > 1:
                dist.broadcast_object_list(digest, src=0)
            settings["audio_rehearsal_cache_sha256"] = digest[0]
        settings.update(v3_settings)
        if not args.all_days:
            settings.pop("all_days")
        if args.length_bucket_mult >= 2:
            settings["length_bucket_mult"] = int(args.length_bucket_mult)
        if args.bucket_token_norm != "batch":
            settings["bucket_token_norm"] = args.bucket_token_norm
        if args.bucket_ctc_norm != "batch":
            settings["bucket_ctc_norm"] = args.bucket_ctc_norm
        if args.kd_top_k > 0:
            settings["kd_top_k"] = int(args.kd_top_k)
        if args.kd_dec_hidden_weight > 0.0:
            settings["kd_dec_hidden_weight"] = float(args.kd_dec_hidden_weight)
        if args.kd_logit_mode != "legacy_top_k":
            settings["kd_logit_mode"] = args.kd_logit_mode
        if args.kd_trim_teacher_flush:
            settings["kd_trim_teacher_flush"] = True
        if args.kd_every_n > 1:
            settings["kd_every_n"] = int(args.kd_every_n)
        if args.lr_lora is not None:
            settings["lr_lora"] = float(args.lr_lora)
        if args.lr_day is not None:
            settings["lr_day"] = float(args.lr_day)
        if args.freeze_day_stage1:
            settings["freeze_day_stage1"] = True
        if args.stem_align_weight > 0.0:
            settings["stem_align_weight"] = float(args.stem_align_weight)
        if args.freeze_lora_ffn:
            settings["freeze_lora_ffn"] = True
        if args.lr_min is not None:
            settings["lr_min"] = float(args.lr_min)
        if args.weight_decay is not None:
            settings["weight_decay"] = float(args.weight_decay)
        if args.init_from_teacher != "none":
            settings["init_from_teacher"] = args.init_from_teacher
        if args.label_smoothing:
            settings["label_smoothing"] = args.label_smoothing
        if use_words:
            settings.update(word_options)
        if warmup or args.init_from_ckpt:
            settings["warmup_epochs"] = warmup
        if conv:
            if not all(0 <= v <= 1 for v in (args.conv_recall_floor, args.conv_recall_tolerance)):
                raise ValueError("Invalid Conv-FT recall threshold")
            settings.update(conv_recall_floor=args.conv_recall_floor, conv_recall_tolerance=args.conv_recall_tolerance)
            settings["conv_max_wer_regression"] = args.conv_max_wer_regression
            settings.update({k: getattr(args, k) for k in CONV_SETTINGS if k != "init_from_ckpt"})
        if args.init_from_ckpt:
            settings["init_from_ckpt"] = args.init_from_ckpt.name
        settings["lookahead_bins"] = lookahead
        import transformers

        run_info = dict(
            model_kind="causal_fettuccine_whisper",
            dataset=train.dataset,
            in_channels=int(train.in_channels),
            chunk_bins=int(args.chunk_bins),
            lookahead_bins=lookahead,
            stop_mode=args.stop_token,
            wait_token_id=int(cw.WHISPER_WAIT_ID),
            max_source_positions=int(args.max_source_positions),
            causal_unet=bool(args.causal_unet),
            word_end_margin_ms=float(args.word_end_margin_ms),
            lambda_ctc=float(args.lambda_ctc),
            silence_ctc_weight=float(args.silence_ctc_weight),
            alignments_sha256=align_meta["npz_sha256"],
            alignments_scope=align_meta["scope"],
            settings=settings,
            manifest=split,
            n_train=len(train_ids),
            n_val=len(val_ids),
            augmentations="causal_fettuccine_table11_no_word",
            versions=dict(torch=torch.__version__, transformers=transformers.__version__),
        )
        if holdout:
            run_info.update(holdout, select_on_internal_cal=args.select_on_internal_cal)
        run_info.update(world_size=world_size, best_ckpt_wer=None, best_ckpt_epoch=None,
                        best_wer_ckpt_wer=None, best_wer_ckpt_epoch=None)
        if extra_days:
            run_info["extra_day_ids"] = extra_days
        if custom_widths:
            run_info["widths"] = list(args.adapter_widths)
        if use_words:
            run_info["augmentations"] = "causal_fettuccine_table11_aligned_word"
        config = {}
        if pilot:
            config = dict(arch, **v2, ctc_weight=args.lambda_ctc)
            if custom_widths:
                config["adapter_widths"] = list(args.adapter_widths)
            if args.teacher_ckpt:
                config["teacher_ckpt"] = args.teacher_ckpt.name
            run_info["config"] = config

        if is_main:
            out.mkdir(parents=True, exist_ok=True)
        barrier()
        resuming = args.resume and (out / "run.json").exists()
        barrier()  # All ranks must agree before the first run.json is published.
        if resuming:
            original_info = fd.read_run_info(out)
            saved_info = {k: v for k, v in original_info.items() if k not in RUN_PROGRESS}
            curr_info = {k: v for k, v in run_info.items() if k not in RUN_PROGRESS}
            if args.teacher_ckpt:
                config["teacher_sha256"] = saved_info.get("config", {}).get("teacher_sha256")
            if (
                args.init_from_teacher != "none"
                and saved_info.get("settings", {}).get("init_from_teacher") == args.init_from_teacher
                and "init_from_teacher_sha256" in saved_info["settings"]
            ):
                settings["init_from_teacher_sha256"] = saved_info["settings"]["init_from_teacher_sha256"]
            if "init_from_ckpt_sha256" in saved_info.get("settings", {}):
                settings["init_from_ckpt_sha256"] = saved_info["settings"]["init_from_ckpt_sha256"]
            if (out / "LAST.pt").exists():
                # Initialization is historical provenance once the run has its own state.
                settings.pop("init_from_ckpt", None)
                if "init_from_ckpt" in saved_info.get("settings", {}):
                    settings["init_from_ckpt"] = saved_info["settings"]["init_from_ckpt"]
            if "settings" in saved_info:
                # Allow micro_batch_size to adapt across GPUs (e.g. 40GB A100 <-> 96GB G4) without mutating run.json.
                resume_override_keys = ("micro_batch_size",)
                saved_info["settings"] = {
                    k: v for k, v in saved_info["settings"].items()
                    if k not in runtime_only_keys
                    and k not in resume_override_keys
                    and not (k == "length_bucket_mult" and v in (0, 1))
                    and not (k == "bucket_token_norm" and v == "batch")
                    and not (k == "bucket_ctc_norm" and v == "batch")
                    and not (k == "kd_top_k" and v == 0)
                    and not (k == "kd_dec_hidden_weight" and v == 0)
                    and not (k == "kd_logit_mode" and v == "legacy_top_k")
                    and not (k == "kd_trim_teacher_flush" and not v)
                    and not (k == "freeze_day_stage1" and not v)
                    and not (k == "kd_every_n" and v == 1)
                    and not (k == "stem_align_weight" and v == 0)
                    and not (k == "freeze_lora_ffn" and not v)
                }
                curr_info = dict(curr_info)
                curr_info["settings"] = {
                    k: v for k, v in curr_info["settings"].items()
                    if k not in resume_override_keys
                }
            if saved_info != curr_info:
                raise ValueError("Resume settings, alignments, or cache split differ from the original run")
            # Keep the immutable settings (including original microbatch) on every metadata refresh.
            run_info = dict(original_info, world_size=world_size)
        elif is_main:
            if any(out.iterdir()) and not (pilot and args.resume and {p.name for p in out.iterdir()} == {"backbone"}):
                raise ValueError("Use a new output directory or --resume (with existing run.json)")
            if not (out / "backbone" / "tokenizer.json").is_file():
                backbone = WhisperForConditionalGeneration.from_pretrained(args.hf_model)
                tokenizer = WhisperTokenizerFast.from_pretrained(args.hf_model)
                backbone.save_pretrained(out / "backbone")
                tokenizer.save_pretrained(out / "backbone")
                del backbone
            if args.teacher_ckpt is None:
                fd.write_json(out / "run.json", run_info)

        barrier()
        torch.manual_seed(args.seed)
        teacher = None
        had_run_json = (out / "run.json").is_file()
        if args.teacher_ckpt and (
            args.kd_hidden_weight or args.kd_logit_weight or args.kd_dec_hidden_weight or args.init_from_teacher == "none"
        ):
            teacher, digest = load_teacher(
                args.teacher_ckpt, out / "backbone", split, device, train.in_channels, student_hf_model=args.hf_model
            )
            if config.get("teacher_sha256", digest) != digest:
                raise ValueError("Teacher checkpoint changed since the original run")
            config["teacher_sha256"] = digest
            if is_main and args.init_from_teacher == "none":
                fd.write_json(out / "run.json", run_info)
        if is_main and args.teacher_ckpt and args.init_from_teacher != "none" and not (out / "run.json").is_file():
            fd.write_json(out / "run.json", run_info)
        barrier()
        try:
            load_options = {"audio_rehearsal": True} if audio_cache is not None else {}
            model, tokenizer = cw.load_causal_model(out, **load_options)
            model.fast_causal_attn = bool(args.fast_causal_attn)
            model.freeze_lora_ffn = bool(args.freeze_lora_ffn)
            _verify_kd_d_model(model, teacher, args.kd_hidden_weight, args.kd_dec_hidden_weight)
            anchors = {} if args.day_anchor_l2 else None
            teacher_warm_info = warm_start_from_teacher(
                model, args.teacher_ckpt, args.init_from_teacher, out, args.resume, split, anchors=anchors, extra_days=extra_days
            )
            if teacher_warm_info is not None:
                t_sha = teacher_warm_info["digest"]
                if (
                    config.get("teacher_sha256", t_sha) != t_sha
                    or settings.get("init_from_teacher_sha256", t_sha) != t_sha
                ):
                    raise ValueError("Teacher checkpoint changed since the original run")
                config["teacher_sha256"] = t_sha
                settings["init_from_teacher_sha256"] = t_sha
                if is_main:
                    fd.write_json(out / "run.json", run_info)
        except Exception:
            if is_main and not had_run_json and (out / "run.json").is_file():
                (out / "run.json").unlink()
            raise
        digest = warm_start(model, args.init_from_ckpt, out, args.resume, split)
        if digest:
            if settings.get("init_from_ckpt_sha256", digest) != digest:
                raise ValueError("Parent checkpoint changed since initialization")
            settings["init_from_ckpt_sha256"] = digest
            if is_main:
                fd.write_json(out / "run.json", run_info)
        model.to(device)
        # Register every potential gradient before set_epoch freezes stage-one
        # LoRA/day/LN weights. The optimizer, EMA and exports keep the raw model.
        ddp = None
        if world_size > 1:
            ddp = DistributedDataParallel(
                _MicrobatchLoss(model), device_ids=[device.index] if device.type == "cuda" else None,
                find_unused_parameters=True, broadcast_buffers=False,
            )
        if anchors is not None:
            anchors = {k: v.to(device) for k, v in anchors.items()}
        opt_fused = None if args.fused_adamw else False
        if use_group_opt:
            optimizer = CausalGroupAdamW(
                model,
                args.max_epochs,
                args.lora_start_epoch,
                lr_adapter=eff_lr_adapter,
                lr_lora=eff_lr_lora,
                lr_day=eff_lr_day,
                freeze_day_stage1=bool(args.freeze_day_stage1),
                lr_min=eff_lr_min,
                warmup_epochs=warmup,
                weight_decay=eff_wd,
                day_weight_decay=args.day_weight_decay,
                fused=opt_fused,
            )
        else:
            optimizer = (
                AdamWTwoStage(model, args.max_epochs, args.lora_start_epoch, fused=opt_fused)
                if args.lr_max is None and not warmup and args.dataset_preset != "t12"
                else PilotAdamW(
                    model, args.max_epochs, args.lora_start_epoch, args.lr_max or 8e-4, warmup,
                    lr_min=1e-7 if args.dataset_preset == "t12" else 1e-5, fused=opt_fused,
                )
            )
            if args.dataset_preset == "t12":
                for group in optimizer.param_groups:
                    group["weight_decay"] = .05
            if args.day_weight_decay >= 0:
                # Preserve the legacy shared LR schedule when only the day decay was overridden.
                day_params = list(model.day_input.parameters())
                day_ids = {id(p) for p in day_params}
                group = optimizer.param_groups[0]
                group["params"] = [p for p in group["params"] if id(p) not in day_ids]
                optimizer.add_param_group({**group, "params": day_params, "weight_decay": args.day_weight_decay})
        ema = (
            {"decay": args.ema_decay, "weights": {n: p.detach().clone() for n, p in cw.learned_parameters(model)}}
            if args.ema_decay else None
        )

        # Precompute cased full_tokens and word spans once for fast O(1) prefix cropping.
        train_refs = {i: train.reference(i) for i in train_ids}
        train_full_tokens = {
            i: tokenizer(train_refs[i], add_special_tokens=False).input_ids for i in train_ids
        }
        train_spans = {i: token_word_boundaries(tokenizer, train_full_tokens[i]) for i in train_ids}

        final_flush_pad_bins = max(0, int(round(args.final_flush_pad_ms / 20.0)))
        capacity = model.neural_capacity or (args.max_source_positions if args.unet_causal_mode in cw.FRAME_CAUSAL_MODES else cw.V2_NEURAL_BINS)
        if use_words:
            from bit_experiments import word_augmentations as wa
            pool = wa.SameDaySplicePool(train, train_ids, alignments["train"]) if args.word_splice_prob else None
        need_phonemes = bool(args.aux_phoneme_ctc_weight or args.inter_ctc_weight)
        if need_phonemes:
            encode_phones = fd.phoneme_ctc_encoder()

        def source(i, rng):
            raw, ref, times = train.spikes(i), train_refs[i], alignments["train"].get(i)
            tokens, spans = train_full_tokens[i], train_spans[i]
            if use_words:
                raw, ref, bins = wa.augment_words(
                    raw, ref, wa.ms_to_bins(times), rng=rng, max_bins=capacity, splice_pool=pool,
                    split="train", day_idx=int(train.days[i]), trial_id=i, **word_options)
                times = wa.bins_to_ms(bins)
                if ref != train_refs[i]:
                    tokens = tokenizer(ref, add_special_tokens=False).input_ids
                    spans = token_word_boundaries(tokenizer, tokens)
            return raw, ref, tokens, spans, times

        mixture = (ConversationalMixture(train, train_refs, train_full_tokens, train_spans, alignments["train"],
                                         tokenizer, args, source=source if use_words else None,
                                         past_days=[*split["past"], *extra_days]) if conv else None)

        val_kwargs = dict(
            final_flush_pad_bins=final_flush_pad_bins,
            capacity=capacity if pilot else None,
        )
        distributed_eval = dict(rank=global_rank, world_size=world_size) if world_size > 1 else {}
        val_kwargs.update(distributed_eval)
        eval_bs = args.eval_batch_size or args.micro_batch_size
        history, best = [], None
        if args.resume and (out / "LAST.pt").exists():
            state = torch.load(out / "LAST.pt", map_location="cpu", weights_only=True)
            if holdout and state.get("manifest") != split:
                raise ValueError("LAST.pt calibration split mismatch")
            cw.restore(model, state["model"])
            if config and state.get("config") != config:
                raise ValueError("LAST.pt configuration differs from run.json")
            if ema is not None:
                clean_ema = {fd.clean_param_name(n): w for n, w in state["ema_state"].items()}
                if clean_ema.keys() != ema["weights"].keys():
                    raise ValueError("EMA checkpoint keys differ from causal model")
                for k, w in clean_ema.items():
                    if ema["weights"][k].shape != w.shape:
                        raise ValueError(
                            f"EMA tensor shape mismatch for {k!r}: expected {tuple(ema['weights'][k].shape)}, got {tuple(w.shape)}"
                        )
                ema["weights"] = {k: w.to(device) for k, w in clean_ema.items()}
            optimizer.load_state_dict(state["optimizer"])
            history, best = state["history"], state["best"]
            if best and full_view and best.get("val_input") != CAUSAL_VAL_INPUT:
                # Re-score the saved candidate before comparing it with new checkpoints.
                cw.restore(model, best["model"])
                rows = predict_full_val(
                    model, tokenizer, val, val_ids, eval_bs, device, args.max_tokens, **val_kwargs,
                )
                cw.restore(model, state["model"])
                best.update(wer=fd.metrics(rows)["wer"], rows=rows, val_input=CAUSAL_VAL_INPUT, val_prefix=None)
                if is_main:
                    fd.save_checkpoint(out / "LAST.pt", state)
            if is_main:
                write_log(out, history)
                write_sync_meta(out, state)
                if best:
                    export_best(out, best, split, config)
            barrier()

        if args.compile:
            fd.compile_for_training(model)
            if teacher is not None:
                fd.compile_for_training(teacher)
        compile_targets = []
        if args.compile:
            compile_targets = ["student.adapter", "student.encoder"]
            if "_compiled_fast_decoder" in model.__dict__:
                compile_targets.append("student.decoder")
            if teacher is not None:
                compile_targets.extend(["teacher.adapter", "teacher.encoder"])
                if "_compiled_fast_decoder" in teacher.__dict__:
                    compile_targets.append("teacher.decoder")
        runtime_summary = dict(
            device=str(device),
            length_bucket_mult=int(args.length_bucket_mult),
            length_bucket_locked=bool(args.length_bucket_mult >= 2),
            bucket_token_norm=str(args.bucket_token_norm),
            bucket_ctc_norm=str(args.bucket_ctc_norm),
            kd_top_k=int(args.kd_top_k),
            kd_logit_mode=str(args.kd_logit_mode),
            kd_dec_hidden_weight=float(args.kd_dec_hidden_weight),
            kd_trim_teacher_flush=bool(args.kd_trim_teacher_flush),
            kd_every_n=int(args.kd_every_n),
            init_from_teacher=str(args.init_from_teacher),
            group_lrs=bool(use_group_opt),
            prefetch_batches=int(args.prefetch_batches),
            eval_batch_size=int(eval_bs),
            fused_adamw=bool(optimizer.defaults.get("fused")),
            fast_causal_attn=bool(model.fast_causal_attn),
            async_rclone_sync=bool(args.async_rclone_sync and bool(args.rclone_dest)),
            rclone_sync_every=int(args.rclone_sync_every),
            compile=bool(args.compile),
            compile_targets=compile_targets,
            finite_check_every_steps=int(fd.FINITE_CHECK_EVERY),
        )
        if teacher_warm_info is not None and teacher_warm_info.get("applied"):
            runtime_summary["warm_started"] = teacher_warm_info["copied"]
        if world_size > 1:
            runtime_summary["world_size"] = world_size
        if is_main:
            print(f"[runtime] {json.dumps(runtime_summary, sort_keys=True)}", file=sys.stderr, flush=True)

        def prefix_metrics():
            return evaluate_val_prefixes(
                model, tokenizer, val, val_ids, alignments["train" if args.select_on_internal_cal else "val"],
                micro_batch=eval_bs,
                device=device, max_tokens=args.max_tokens, stop_mode=args.stop_token,
                word_end_margin_ms=args.word_end_margin_ms, max_trials=args.prefix_eval_max_trials,
                conversational=conv, internal_cal=args.select_on_internal_cal, max_day=max(split["past"]),
                quantum_bins=args.chunk_bins if full_view else QUANTUM_BINS, capacity=val_kwargs["capacity"],
                **distributed_eval,
            )

        parent_prefix = history[0]["parent_prefix"] if conv and history else {}
        eligible_epochs = sum(r.get("conv_eligible", False) for r in history)
        parent_val_wer = None
        if args.init_from_ckpt or conv:
            if history:
                parent_val_wer = history[0]["parent_val_wer"]
            else:
                with validation_weights(model, ema):
                    rows = predict_full_val(model, tokenizer, val, val_ids, eval_bs,
                                            device, args.max_tokens, **val_kwargs)
                    parent_val_wer = fd.metrics(rows)["wer"]
                    if conv:
                        parent_prefix = prefix_metrics()
                        best = dict(epoch=-1, wer=parent_val_wer, model=cw.learned_state(model),
                                    rows=rows, val_prefix=parent_prefix, val_input=CAUSAL_VAL_INPUT)
                        if is_main:
                            export_best(out, best, split, config)
                barrier()

        if conv:
            best_conv_rank = (True, best["val_prefix"]["conv_score"], -best["wer"])

        # Recover the minimum eligible WER from LAST history, independent of
        # conversational ranking and any newer, partially published run.json.
        eligible = [r for r in history if "val" in r and r.get("conv_eligible", True)]
        previous = min(eligible, key=lambda r: r["val"]["wer"], default=None)
        best_wer = previous["val"]["wer"] if previous else None
        best_wer_epoch = previous["epoch"] if previous else None
        wer_path = out / "BEST_WER.pt"
        if is_main and previous:
            saved = read_last(wer_path) if wer_path.is_file() else {}
            if saved.get("epoch") != best_wer_epoch or saved.get("manifest") != split:
                if best["epoch"] == best_wer_epoch:
                    export_weights(wer_path, best["model"], best_wer_epoch, split, config)
                elif (out / f"EVAL{best_wer_epoch}.pt").exists():
                    stage_immutable_file(out / f"EVAL{best_wer_epoch}.pt", wer_path)
                elif saved:
                    raise ValueError("BEST_WER.pt disagrees with resumed history and cannot be recovered")
                else:
                    # Earlier Conv-FT versions did not always retain the WER winner.
                    best_wer = best_wer_epoch = None
            del saved

        def write_selection():
            run_info.update(best_ckpt_wer=best["wer"] if best else None,
                            best_ckpt_epoch=best["epoch"] if best else None,
                            best_wer_ckpt_wer=best_wer, best_wer_ckpt_epoch=best_wer_epoch)
            fd.write_json(out / "run.json", run_info)

        if is_main and best:
            write_selection()
        if is_main:
            for stale_snap in out.glob(".rclone_snap_*"):
                shutil.rmtree(stale_snap, ignore_errors=True)
        rclone_syncer = (
            AsyncCausalRcloneSyncer(
                args.rclone_dest,
                args.rclone_bin,
                allow_older_remote_overwrite=args.allow_older_remote_overwrite,
            )
            if (is_main and args.rclone_dest and args.async_rclone_sync)
            else None
        )
        synced = False
        best_synced = False
        remote_checked_sync = False
        eos_id = int(model.whisper.config.eos_token_id)
        audio = AudioRehearsal(audio_cache, tokenizer, eos_id, args) if audio_cache is not None else None
        stem_aligner = StemAligner(device) if (audio is not None and args.stem_align_weight > 0.0) else None
        if stem_aligner is not None:
            stem_aligner.prewarm(audio, model, args.seed)
        wait_id = model.wait_token_id
        use_days = model.day_input is not None or getattr(teacher, "day_input", None) is not None
        prompt = tokenizer.prefix_tokens
        pad_id = model.whisper.config.pad_token_id
        max_positions = model.whisper.config.max_target_positions
        teacher_cap = (
            int(teacher.whisper.model.encoder.embed_positions.num_embeddings)
            if (teacher is not None and args.kd_hidden_weight)
            else 0
        )
        if final_flush_pad_bins > 0 and hasattr(model.augment, "jitter_steps"):
            # Cap full-trial delay jitter at final_flush_pad_bins so full trials never clip the final word's margin.
            model.augment.jitter_steps = min(int(model.augment.jitter_steps), int(final_flush_pad_bins))

        def _build_unpinned_example(i, rng, options):
            scale = 1.
            if args.time_rescale_prob and rng.random() < args.time_rescale_prob:
                scale = rng.uniform(args.time_rescale_min, args.time_rescale_max)
            if mixture:
                ex = mixture.example(i, time_scale=scale, **options)
            else:
                x, ref, tokens, spans, times = source(i, rng)
                x, times, compressed = compress_trial(x, times, scale)
                if full_view:
                    ex = make_dual_view_example(x, ref, tokens, spans, times, **options)
                else:
                    ex = make_training_example(
                        x, ref, tokens, spans, times, eos_id=eos_id, wait_token_id=int(cw.WHISPER_WAIT_ID),
                        stop_mode=args.stop_token, word_end_margin_ms=args.word_end_margin_ms, rng=rng,
                        crop_prob=args.crop_prob, prespeech_crop_prob=args.prespeech_crop_prob,
                        quantum_bins=QUANTUM_BINS, final_flush_pad_bins=final_flush_pad_bins,
                        encode_ctc_fn=cw.encode_ctc_text,
                    )
                ex["speed_augmented"] = compressed
                ex["time_rescaled"] = compressed or ex.get("time_rescaled", False)
            if use_days:
                ex["day_id"] = int(train.days[i])
            if need_phonemes:
                ex["phoneme_target"] = encode_phones(ex["target_text"]) if ex["target_text"] else []
            return ex

        def _example_counts(ex) -> tuple[int, int, int, int, int, int, int]:
            n_full = len(ex["target"])
            n_crop = len(ex.get("crop_target") or ())
            is_std = bool(ex.get("standard", True))
            n_lex = (
                sum(0 <= tok < eos_id and tok not in (pad_id, wait_id) for tok in ex["target"])
                if is_std
                else 0
            )
            n_dec_kd = (
                sum(_kd_token_ok(tok, eos_id, pad_id, wait_id, include_eos=True) for tok in ex["target"])
                if is_std
                else 0
            )
            n_frames = 0
            if teacher_cap > 0:
                if "kd_spans" in ex:
                    n_frames = sum(n for _, _, _, n in kd_windows(ex, args.kd_hidden_lag_bins, teacher_cap))
                else:
                    s_bin, e_bin = _active_kd_window(
                        ex,
                        teacher_cap,
                        args.kd_hidden_lag_bins,
                        kd_trim_teacher_flush=bool(args.kd_trim_teacher_flush),
                        flush_pad_bins=final_flush_pad_bins,
                    )
                    n_frames = e_bin - s_bin
            n_ctc = max(1, len(ex.get("ctc_target") or ()))
            n_phon = max(1, len(ex.get("phoneme_target") or ())) if need_phonemes else n_ctc
            return n_full, n_crop, n_lex, n_dec_kd, n_frames, n_ctc, n_phon

        def _stage_batch(examples, bucket_denoms: dict | None = None):
            # Preserve the global ordering, bucket denominators and crop RNG.
            # Only pin and collate the examples this rank actually trains on.
            global_examples = examples
            if world_size > 1:
                examples = examples[global_rank::world_size]
            for ex in examples:
                ex["spikes"] = fd.pin_for_training(ex["spikes"], device)
                if mixture and (args.kd_hidden_weight or args.kd_logit_weight or args.kd_dec_hidden_weight):
                    ex["kd_sources"] = {j: fd.pin_for_training(x, device) for j, x in ex["kd_sources"].items()}
            staged_ctc = None
            if full_view:
                decoder_batches = prepare_decoder_batches(
                    examples, args.micro_batch_size, prompt, pad_id, max_positions, args.dual_view_crop_weight, device
                )
                staged_ctc = []
                for start in range(0, len(examples), args.micro_batch_size):
                    sub = examples[start : start + args.micro_batch_size]
                    c_st = _stage_ctc_targets([ex["ctc_target"] for ex in sub], device) if args.lambda_ctc else None
                    p_st = (
                        _stage_ctc_targets([ex["phoneme_target"] for ex in sub], device)
                        if need_phonemes
                        else None
                    )
                    staged_ctc.append((c_st, p_st))
            else:
                decoder_batches = fd.prepare_teacher_decoder_batches(
                    [ex["target"] for ex in examples], args.micro_batch_size, prompt, pad_id, max_positions, device
                )
            return global_examples, decoder_batches, staged_ctc, bucket_denoms

        def training_batches(epoch):
            if world_size > 1 and device.type == "cuda":
                torch.cuda.set_device(device)  # Pinning runs on the prefetch thread.
            # Only this iterator uses the epoch RNG, tokenizer and training cache during updates.
            rng = np.random.default_rng([args.seed, epoch])
            order = epoch_order(train_ids, getattr(train, "days", None), args.day_balanced_sampling, rng)
            options = dict(capacity=capacity, preonset_cap=args.train_preonset_cap_bins,
                           jitter_max=args.full_jitter_max, rng=rng, flush_bins=final_flush_pad_bins,
                           quantum_bins=args.chunk_bins, prespeech_crop_prob=args.prespeech_crop_prob,
                           eos_id=eos_id, wait_id=wait_id, word_end_margin_ms=args.word_end_margin_ms)
            if args.length_bucket_mult <= 0:
                for lo in range(0, len(order), args.batch_size):
                    ids = order[lo : lo + args.batch_size]
                    yield _stage_batch([_build_unpinned_example(i, rng, options) for i in ids])
                return

            bucket_rng = np.random.default_rng([args.seed, epoch, 2])
            unpinned_stream = (_build_unpinned_example(i, rng, options) for i in order)
            use_mega_token = args.bucket_token_norm == "mega"
            use_mega_ctc = args.bucket_ctc_norm == "mega"
            if args.length_bucket_mult < 2 or (not use_mega_token and not use_mega_ctc):
                for examples in fd.iter_length_bucketed_batches(
                    unpinned_stream, args.batch_size, args.length_bucket_mult, bucket_rng,
                    key_fn=lambda ex: (len(ex["spikes"]), len(ex["target"])),
                ):
                    yield _stage_batch(examples)
                return

            # Unbiased mega-bucket token & CTC normalization: shuffle ALL batches in each mega-bucket
            # (including any partial tail batch so longest trials are never pinned to the final step).
            mega_size = args.batch_size * args.length_bucket_mult
            it = iter(unpinned_stream)
            while True:
                mega = list(islice(it, mega_size))
                if not mega:
                    return
                n_mega = len(mega)
                counts = [_example_counts(ex) for ex in mega]
                mean_full = sum(c[0] for c in counts) / n_mega
                mean_crop = sum(c[1] for c in counts) / n_mega
                mean_lex = sum(c[2] for c in counts) / n_mega
                mean_dec_kd = sum(c[3] for c in counts) / n_mega
                mean_frames = sum(c[4] for c in counts) / n_mega
                mean_ctc = sum(c[5] for c in counts) / n_mega
                mean_phon = sum(c[6] for c in counts) / n_mega
                mega.sort(key=lambda ex: (len(ex["spikes"]), len(ex["target"])))
                batches = [mega[i : i + args.batch_size] for i in range(0, n_mega, args.batch_size)]
                if len(batches) > 1:
                    perm = bucket_rng.permutation(len(batches)).tolist()
                    batches = [batches[idx] for idx in perm]
                for b_ex in batches:
                    nb = len(b_ex)
                    b_denoms: dict[str, float] = {}
                    if use_mega_token:
                        b_denoms.update(
                            full=max(1.0, nb * mean_full),
                            crop=max(1.0, nb * mean_crop),
                            lexical=max(1.0, nb * mean_lex),
                            kd_logits=max(1.0, nb * mean_dec_kd),
                            dec_kd=max(1.0, nb * mean_dec_kd),
                            frames=max(1.0, nb * mean_frames),
                        )
                    if use_mega_ctc:
                        b_ctc = sum(max(1, len(ex.get("ctc_target") or ())) for ex in b_ex)
                        b_phon = (
                            sum(max(1, len(ex.get("phoneme_target") or ())) for ex in b_ex)
                            if need_phonemes
                            else b_ctc
                        )
                        b_denoms["ctc_scale"] = b_ctc / max(1.0, nb * mean_ctc)
                        b_denoms["phoneme_ctc_scale"] = b_phon / max(1.0, nb * mean_phon)
                    yield _stage_batch(b_ex, b_denoms)

        try:
            for epoch in range(len(history), args.max_epochs):
                t_ep = time.perf_counter()
                torch.manual_seed(args.seed + epoch * world_size + global_rank)
                if schedule:
                    model.training_lookahead_bins = next(b for e, b in reversed(schedule) if epoch >= e)
                lr = optimizer.set_epoch(epoch)
                raw_batch_stats = []
                audio_metrics = []
                if audio is not None:
                    # Dedicated rank-independent stream for the gate, mel IDs and augmentation.
                    audio_rng = np.random.default_rng([args.seed, epoch, 3])

                    def audio_backward():
                        audio_metrics.append(audio.backward(
                            model, prompt, audio_rng, device, stem_aligner=stem_aligner, ddp=ddp,
                        ))

                crop_count = silent_count = total_seen = rescaled_count = speed_count = 0
                with fd.prefetch_iter(lambda: training_batches(epoch), args.prefetch_batches) as batches:
                    for examples, decoder_batches, staged_ctc, bucket_denoms in batches:
                        rehearse = audio is not None and audio_rng.random() < args.audio_rehearsal_prob
                        silent_count += sum(ex["is_silent"] for ex in examples)
                        total_seen += len(examples)
                        rescaled_count += sum(ex["time_rescaled"] for ex in examples)
                        if args.time_rescale_prob:
                            speed_count += sum(ex.get("speed_augmented", False) for ex in examples)
                        if full_view:
                            step_idx = len(raw_batch_stats)
                            active_kd = (step_idx % args.kd_every_n == 0)
                            step_teacher = teacher if active_kd else None
                            step_kd_scale = float(args.kd_every_n) if (active_kd and teacher is not None) else 1.0
                            crop_count += sum(bool(ex["crop_target"]) for ex in examples)
                            raw_batch_stats.append(train_dual_view_batch(
                                model, optimizer, examples, prompt, args.micro_batch_size, device,
                                crop_weight=args.dual_view_crop_weight, lambda_ctc=args.lambda_ctc,
                                silence_ctc_weight=args.silence_ctc_weight, teacher=step_teacher,
                                kd_hidden_weight=args.kd_hidden_weight, kd_hidden_lag_bins=args.kd_hidden_lag_bins,
                                kd_logit_weight=args.kd_logit_weight, kd_dec_hidden_weight=args.kd_dec_hidden_weight,
                                kd_temp=args.kd_temp, kd_top_k=args.kd_top_k, kd_logit_mode=args.kd_logit_mode,
                                kd_trim_teacher_flush=bool(args.kd_trim_teacher_flush),
                                flush_pad_bins=final_flush_pad_bins,
                                kd_scale=step_kd_scale, ema=ema, anchors=anchors, day_anchor_l2=args.day_anchor_l2, label_smoothing=args.label_smoothing,
                                decoder_batches=decoder_batches, staged_ctc_batches=staged_ctc,
                                bucket_denoms=bucket_denoms, async_metrics=True,
                                audio_backward=audio_backward if rehearse else None, ddp=ddp,
                                stem_aligner=stem_aligner,
                                stem_align_weight=float(args.stem_align_weight),
                            ))
                        else:
                            crop_count += sum(ex["is_crop"] for ex in examples)
                            raw_batch_stats.append(train_causal_batch(
                                model, optimizer, examples, prompt, args.micro_batch_size, device,
                                lambda_ctc=args.lambda_ctc, label_smoothing=args.label_smoothing,
                                silence_ctc_weight=args.silence_ctc_weight, decoder_batches=decoder_batches,
                                bucket_denoms=bucket_denoms, async_metrics=True,
                                audio_backward=audio_backward if rehearse else None, ddp=ddp,
                                stem_aligner=stem_aligner,
                                stem_align_weight=float(args.stem_align_weight),
                            ))
                            if ema is not None:
                                update_ema(model, ema)
                        if fd.FINITE_CHECK_EVERY > 0 and len(raw_batch_stats) % fd.FINITE_CHECK_EVERY == 0:
                            _check_causal_stats_finite(raw_batch_stats[-fd.FINITE_CHECK_EVERY:])

                batch_stats = _resolve_causal_epoch_stats(raw_batch_stats)

                record: dict = dict(
                    epoch=epoch,
                    lr=float(lr),
                    loss=float(np.mean([b["loss"] for b in batch_stats])),
                    ce_loss=float(np.mean([b["ce_loss"] for b in batch_stats])),
                    ctc_loss=float(np.mean([b["ctc_loss"] for b in batch_stats])),
                    steps=len(batch_stats),
                    length_bucket_mult=int(args.length_bucket_mult),
                    crop_frac=crop_count / max(1, total_seen),
                    silent_crop_frac=silent_count / max(1, total_seen),
                    wall_s=float(time.perf_counter() - t_ep),
                )
                if schedule:
                    record["training_lookahead_bins"] = model.training_lookahead_bins
                if audio is not None:
                    record["audio_steps"] = len(audio_metrics)
                    ce, ctc = torch.stack(audio_metrics).mean(0).tolist() if audio_metrics else (0., 0.)
                    if not math.isfinite(ce + ctc):
                        raise RuntimeError("Non-finite audio rehearsal loss")
                    record["audio_ce_loss"] = ce
                    if args.audio_rehearsal_ctc_weight:
                        record["audio_ctc_loss"] = ctc
                    record["loss"] += (args.audio_rehearsal_weight * (ce + args.audio_rehearsal_ctc_weight * ctc)
                                       * len(audio_metrics) / len(batch_stats))
                if getattr(optimizer, "has_lora_group", False):
                    record["lr_lora"] = float(optimizer.param_groups[1]["lr"])
                if getattr(optimizer, "has_day_group", False):
                    record["lr_day"] = float(optimizer.day_lr)
                if args.aux_phoneme_ctc_weight:
                    record["phoneme_ctc_loss"] = float(np.mean([b["phoneme_ctc_loss"] for b in batch_stats]))
                if args.inter_ctc_weight:
                    record["inter_ctc_loss"] = float(np.mean([b["inter_ctc_loss"] for b in batch_stats]))
                if full_view:
                    for name in ("full_ce_loss", "crop_ce_loss", "kd_hidden_loss", "kd_logit_loss"):
                        record[name] = float(np.mean([b[name] for b in batch_stats]))
                    if args.kd_dec_hidden_weight:
                        record["kd_dec_hidden_loss"] = float(np.mean([b["kd_dec_hidden_loss"] for b in batch_stats]))
                    if stem_aligner is not None:
                        record["stem_align_loss"] = float(np.mean([b["stem_align_loss"] for b in batch_stats]))
                    record["effective_lexical_tokens"] = sum(b["effective_lexical_tokens"] for b in batch_stats)
                if full_view or args.time_rescale_prob:
                    record["time_rescaled_trials"] = rescaled_count
                if args.time_rescale_prob:
                    record["speed_augmented_trials"] = speed_count

                if parent_val_wer is not None:
                    record["parent_val_wer"] = parent_val_wer
                improved = wer_improved = False
                did_eval = (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.max_epochs
                if did_eval:
                    barrier()
                    with validation_weights(model, ema):
                        rows = predict_full_val(
                            model, tokenizer, val, val_ids, eval_bs, device, args.max_tokens, **val_kwargs,
                        )
                        record["val"] = fd.metrics(rows)
                        record["val_prefix"] = prefix_metrics()
                        improved = best is None or record["val"]["wer"] < best["wer"]
                        if conv:
                            gates = (parent_val_wer + args.conv_max_wer_regression, parent_prefix,
                                     args.conv_recall_floor, args.conv_recall_tolerance)
                            rank = conv_rank(record["val"]["wer"], record["val_prefix"], *gates)
                            record["conv_eligible"] = rank[0]
                            improved = rank[0] and rank > best_conv_rank
                            if improved:
                                best_conv_rank = rank
                            eligible_epochs += int(rank[0])
                        wer_improved = record.get("conv_eligible", True) and (
                            best_wer is None or record["val"]["wer"] < best_wer
                        )
                        need_weights = improved or (is_main and (args.save_eval_snapshots or wer_improved))
                        weights = cw.learned_state(model) if need_weights else None
                        if is_main and args.save_eval_snapshots:
                            export_weights(out / f"EVAL{epoch}.pt", weights, epoch, split, config)
                        if wer_improved:
                            best_wer, best_wer_epoch = record["val"]["wer"], epoch
                            if is_main:
                                export_weights(wer_path, weights, epoch, split, config)
                        if improved:
                            best = dict(
                                epoch=epoch, wer=record["val"]["wer"], model=weights,
                                rows=rows, val_prefix=record["val_prefix"],
                            )
                            if pilot:
                                best["val_input"] = CAUSAL_VAL_INPUT
                        del weights

                if conv:
                    selection = dict(eligible_conv_epochs=eligible_epochs, best_from_parent_fallback=best["epoch"] == -1)
                    record.update(parent_prefix=parent_prefix, **selection)
                    run_info.update(selection)
                history.append(record)
                if not is_main:
                    barrier()
                    continue
                should_sync = False
                if args.rclone_dest:
                    if rclone_syncer is not None:
                        rclone_syncer.raise_if_fatal()
                    if args.rclone_sync_every > 0:
                        should_sync = (
                            (not synced)
                            or improved or wer_improved
                            or ((epoch + 1) % args.rclone_sync_every == 0)
                            or (epoch + 1 == args.max_epochs)
                        )
                    else:
                        should_sync = did_eval or (not synced)
                should_save_last = (
                    bool(args.save_last_every_epoch)
                    or did_eval
                    or should_sync
                    or improved
                    or (epoch + 1 == args.max_epochs)
                    or not (out / "LAST.pt").is_file()
                )
                if should_save_last:
                    last = dict(model=cw.learned_state(model), optimizer=optimizer.state_dict(), best=best, history=history)
                    if holdout:
                        last["manifest"] = split
                    if config:
                        last["config"] = config
                    if ema is not None:
                        last["ema_state"] = {n: w.detach().cpu() for n, w in ema["weights"].items()}
                    fd.save_checkpoint(out / "LAST.pt", last)
                if improved:
                    export_best(out, best, split, config)
                write_log(out, history)
                if should_save_last:
                    write_selection()
                    write_sync_meta(out, last)
                if args.rclone_dest and should_sync:
                    need_best = improved or wer_improved or (not best_synced)
                    ev_ep = epoch if (did_eval and args.save_eval_snapshots) else None
                    if rclone_syncer is not None:
                        rclone_syncer.submit(out, include_best=need_best, eval_epoch=ev_ep)
                        synced = True
                        if need_best and (out / "BEST.pt").is_file():
                            best_synced = True
                    else:
                        synced = sync_to_rclone(
                            out,
                            args.rclone_dest,
                            args.rclone_bin,
                            allow_older_remote_overwrite=args.allow_older_remote_overwrite,
                            skip_remote_check=remote_checked_sync,
                            include_run_json=True,
                            include_best=need_best,
                        )
                        if synced:
                            remote_checked_sync = True
                            if need_best and (out / "BEST.pt").is_file():
                                best_synced = True
                print(json.dumps(record), flush=True)
                barrier()

            if not is_main:
                barrier()
                return json.loads((out / "summary.json").read_text())
            assert best is not None
            with validation_weights(model, ema):
                export_weights(out / "FINAL_EMA.pt", cw.learned_state(model), history[-1]["epoch"], split, config)
            summary = dict(
                model_kind="causal_fettuccine_whisper",
                dataset=train.dataset,
                in_channels=int(train.in_channels),
                chunk_bins=int(args.chunk_bins),
                lookahead_bins=lookahead,
                stop_mode=args.stop_token,
                word_end_margin_ms=float(args.word_end_margin_ms),
                lambda_ctc=float(args.lambda_ctc),
                alignments_sha256=align_meta["npz_sha256"],
                encoder_positions=int(model.whisper.model.encoder.embed_positions.num_embeddings),
                nominal_frame_hz=50,
                parameters=dict(
                    backbone=sum(
                        p.numel()
                        for n, p in model.whisper.named_parameters()
                        if not n.endswith((".a.weight", ".b.weight"))
                    ),
                    lora=sum(
                        p.numel()
                        for n, p in model.whisper.named_parameters()
                        if n.endswith((".a.weight", ".b.weight"))
                    ),
                    adapter=sum(p.numel() for p in model.adapter.parameters()),
                    ctc_head=sum(p.numel() for p in model.ctc_head.parameters()) if hasattr(model, "ctc_head") else 0,
                ),
                best_epoch=best["epoch"],
                **({"select_on_internal_cal": args.select_on_internal_cal, **holdout} if holdout else {}),
                val=fd.metrics(best["rows"]),
                val_prefix=best.get("val_prefix"),
                epochs=len(history),
                n_train=len(train_ids),
                n_val=len(val_ids),
                future_days=split["future"],
            )
            if args.split == "test":
                cw.restore(model, best["model"])
                test = fd.CacheSplit(cache, "test", allow_test=args.allow_test)
                rows = predict_full_val(
                    model, tokenizer, test, test.indices(split["past"]), eval_bs, device, args.max_tokens
                )
                fd.write_rows(out / "decodes/test_greedy_real.csv", rows)
                summary["test"] = fd.metrics(rows)
            fd.write_json(out / "summary.json", summary)
            if args.rclone_dest:
                if rclone_syncer is not None:
                    rclone_syncer.submit(out, include_best=True)
                    if not rclone_syncer.close():
                        raise RuntimeError("Final rclone sync failed. Resume with the local LAST.pt to retry.")
                elif not sync_to_rclone(
                    out,
                    args.rclone_dest,
                    args.rclone_bin,
                    allow_older_remote_overwrite=args.allow_older_remote_overwrite,
                    skip_remote_check=remote_checked_sync,
                ):
                    raise RuntimeError("Final rclone sync failed. Resume with the local LAST.pt to retry.")
            barrier()
            return summary
        finally:
            if rclone_syncer is not None:
                rclone_syncer.shutdown_no_throw()


if __name__ == "__main__":
    run(parser().parse_args())
