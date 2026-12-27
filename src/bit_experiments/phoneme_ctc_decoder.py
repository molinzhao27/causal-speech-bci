"""Standalone 41-phoneme CTC architectures, exact blank-subtracted scoring, prefix/lexicon decoding,
and reference-free phoneme-anchored span repair.

Vocabulary contract (external/bit/vocab.json):
    0 = BLANK
    1..39 = 39 ARPAbet phonemes (stress removed)
    40 = SIL (inserted between every adjacent pair of words AND utterance-final)
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .phoneme_frames import BLANK as _PF_BLANK
from .phoneme_frames import ctc_viterbi, edit_distance
from .subword_ctc import CharTokenizer, CompactBPETokenizer
from .textmetrics import aligned_indices, normalize

DATASET_PRESETS: dict[str, dict[str, float | int]] = {
    "t15": dict(
        channel_gain_sd=0.4,
        max_channel_masks=10,
        max_masked_channels=16,
        max_time_masks=10,
        jitter_steps=30,
        white_noise_sd=0.5,
    ),
    "t12": dict(
        channel_gain_sd=0.501,
        max_channel_masks=11,
        max_masked_channels=8,
        max_time_masks=11,
        jitter_steps=16,
        white_noise_sd=0.594,
    ),
}


def array_electrode_groups(in_channels: int) -> Tensor:
    """Physical 64-electrode Utah-array groupings (T15: 4x128 contiguous; T12: 2x128 6v sup/inf)."""
    if in_channels <= 0 or in_channels % 128 != 0:
        raise ValueError("Array block alignment requires a positive multiple of 128 channels")
    half = in_channels // 2
    if in_channels == 256:
        superior = torch.arange(32, 96)
        inferior = torch.cat((torch.arange(0, 32), torch.arange(96, 128)))
        return torch.stack((superior, inferior), dim=0)
    return torch.arange(half).reshape(in_channels // 128, 64)


class ArrayDayInputAlignment(nn.Module):
    """Per-day physical-array shift-scale + block-SO(128) input alignment (pure PyTorch, zero Whisper deps)."""

    def __init__(
        self,
        in_channels: int = 512,
        day_ids: Sequence[int] = (),
        mode: str = "shift_scale_ortho",
        identity_dropout: float = 0.0,
    ):
        super().__init__()
        if mode not in ("none", "ortho", "shift_scale_ortho"):
            raise ValueError(f"Unsupported day alignment mode {mode!r}")
        if not day_ids:
            raise ValueError("day_ids must be non-empty")
        if in_channels <= 0 or in_channels % 128 != 0:
            raise ValueError("in_channels must be a positive multiple of 128")
        self.in_channels = int(in_channels)
        self.day_ids = tuple(int(d) for d in day_ids)
        self.mode = mode
        self.identity_dropout = float(identity_dropout)
        self.n_blocks = self.in_channels // 128
        self.block_dim = 128

        half = self.in_channels // 2
        groups = array_electrode_groups(self.in_channels)
        order = torch.cat((groups, groups + half), dim=1).flatten()
        self.register_buffer("order", order)
        self.register_buffer("inverse", order.argsort())

        self._day_to_idx = {d: i for i, d in enumerate(self.day_ids)}
        n_days = len(self.day_ids)
        if mode != "none":
            self.skew_raw = nn.Parameter(torch.zeros(n_days, self.n_blocks, self.block_dim, self.block_dim))
        else:
            self.register_parameter("skew_raw", None)
        if mode == "shift_scale_ortho":
            self.delta_gain = nn.Parameter(torch.zeros(n_days, self.in_channels))
            self.bias = nn.Parameter(torch.zeros(n_days, self.in_channels))
        else:
            self.register_parameter("delta_gain", None)
            self.register_parameter("bias", None)

    def _rotations(self, slots: Tensor, work_dtype: torch.dtype = torch.float32) -> Tensor:
        a = self.skew_raw.index_select(0, slots).to(work_dtype)
        q = torch.linalg.matrix_exp(0.5 * (a - a.mT))
        ident = torch.eye(self.block_dim, device=q.device, dtype=q.dtype)
        for _ in range(2):
            q = q - 0.5 * (q @ (q.mT @ q - ident))
        return q

    def forward(self, x: Tensor, day_ids: Sequence[int]) -> Tensor:
        if self.mode == "none" or self.skew_raw is None:
            return x
        if self.training and self.identity_dropout >= 1.0:
            return x
        dropped = (
            (torch.rand(len(day_ids)) < self.identity_dropout).tolist()
            if self.training and self.identity_dropout > 0.0
            else [False] * len(day_ids)
        )
        active_rows = [i for i, d in enumerate(day_ids) if (int(d) in self._day_to_idx) and not dropped[i]]
        if not active_rows:
            return x
        work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        with torch.autocast(x.device.type, enabled=False):
            slots_list = [self._day_to_idx[int(day_ids[i])] for i in active_rows]
            unique_slots, inv_idx = torch.unique(
                torch.tensor(slots_list, dtype=torch.long, device=x.device), return_inverse=True
            )
            q_uniq = self._rotations(unique_slots, work_dtype=work_dtype)  # [U, B_arr, 128, 128]
            q_rows = q_uniq.index_select(0, inv_idx)  # [A, B_arr, 128, 128]

            row_t = torch.tensor(active_rows, dtype=torch.long, device=x.device)
            y = x.index_select(0, row_t).to(work_dtype)
            if self.delta_gain is not None and self.bias is not None:
                row_slots = unique_slots.index_select(0, inv_idx)
                g = 1.0 + self.delta_gain.index_select(0, row_slots).to(work_dtype)
                b = self.bias.index_select(0, row_slots).to(work_dtype)
                y = y * g[:, None, :] + b[:, None, :]

            blocks = y.index_select(2, self.order).unflatten(2, (self.n_blocks, self.block_dim))
            rotated = torch.einsum("btgi,bgji->btgj", blocks, q_rows)
            mapped = rotated.flatten(2).index_select(2, self.inverse).to(x.dtype)
            if len(active_rows) == len(day_ids):
                return mapped
            out = x.clone()
            out[row_t] = mapped
            return out


class Table11NeuralAugment(nn.Module):
    """Exact FETTUCCINE Table-11 per-channel & temporal neural augmentations (pure PyTorch)."""

    def __init__(
        self,
        channel_gain_sd: float = 0.4,
        channel_offset_sd: float = 0.2,
        mask_channel_prob: float = 0.1,
        max_masked_channels: int = 16,
        max_channel_masks: int = 10,
        jitter_steps: int = 30,
        mask_time_prob: float = 0.1,
        max_masked_timesteps: int = 30,
        max_time_masks: int = 10,
        white_noise_sd: float = 0.5,
        smooth_sd_range: tuple[float, float] = (0.5, 2.0),
        eval_smooth_sd: float = 1.25,
    ):
        super().__init__()
        self.channel_gain_sd = float(channel_gain_sd)
        self.channel_offset_sd = float(channel_offset_sd)
        self.mask_channel_prob = float(mask_channel_prob)
        self.max_masked_channels = int(max_masked_channels)
        self.max_channel_masks = int(max_channel_masks)
        self.jitter_steps = int(jitter_steps)
        self.mask_time_prob = float(mask_time_prob)
        self.max_masked_timesteps = int(max_masked_timesteps)
        self.max_time_masks = int(max_time_masks)
        self.white_noise_sd = float(white_noise_sd)
        self.smooth_sd_range = (float(smooth_sd_range[0]), float(smooth_sd_range[1]))
        self.eval_smooth_sd = float(eval_smooth_sd)
        self.register_buffer("grid", torch.arange(-6, 7).float(), persistent=False)

    def _smooth(self, x: Tensor, pad: Tensor, sd: float) -> Tensor:
        grid = self.grid.to(dtype=x.dtype, device=x.device)
        kernel = (-grid.square() / (2.0 * sd * sd)).exp()
        kernel = kernel / kernel.sum()
        weight = kernel.expand(x.size(-1), 1, -1)
        out = F.conv1d(x.masked_fill(pad, 0.0).transpose(1, 2), weight, padding=6, groups=x.size(-1))
        return out.transpose(1, 2).masked_fill(pad, -100.0)

    def forward(self, x: Tensor) -> Tensor:
        pad = x.eq(-100.0).all(-1, keepdim=True)
        if not self.training:
            return self._smooth(x, pad, self.eval_smooth_sd)
        b, t, c = x.shape
        device, dtype = x.device, x.dtype
        y = x.masked_fill(pad, 0.0)
        if self.channel_gain_sd > 0:
            y = y * (1.0 + torch.randn((b, 1, c), device=device, dtype=dtype) * self.channel_gain_sd)
        if self.channel_offset_sd > 0:
            y = y + torch.randn((b, 1, c), device=device, dtype=dtype) * self.channel_offset_sd
        if self.white_noise_sd > 0:
            y = y + torch.randn_like(y) * self.white_noise_sd
        sd = float(torch.empty(()).uniform_(*self.smooth_sd_range).item())
        y = self._smooth(y.masked_fill(pad, -100.0), pad, sd).masked_fill(pad, 0.0)
        lengths_t = (~pad.squeeze(-1)).sum(dim=1)
        signal_frames = ~pad.squeeze(-1)
        if self.jitter_steps > 0 and t > 1:
            shifts = torch.randint(-self.jitter_steps, self.jitter_steps + 1, (b,), device=device)
            max_shift = (lengths_t - 1).clamp_min(0)
            shifts = shifts.clamp(-max_shift, max_shift)
            pos = torch.arange(t, device=device)[None, :]
            src = pos - shifts[:, None]
            in_bounds = (pos < lengths_t[:, None]) & (src >= 0) & (src < lengths_t[:, None])
            signal_frames = in_bounds
            src_clamped = src.clamp(0, t - 1).unsqueeze(-1).expand(-1, -1, c)
            y = torch.where(in_bounds.unsqueeze(-1), y.gather(1, src_clamped), torch.zeros_like(y))
        if self.mask_channel_prob > 0 and self.max_channel_masks > 0:
            m = self.max_channel_masks
            active = torch.rand((b, m), device=device) < self.mask_channel_prob
            widths = torch.randint(1, min(self.max_masked_channels, c) + 1, (b, m), device=device)
            starts = (torch.rand((b, m), device=device) * (c - widths + 1).clamp_min(1)).long()
            c_idx = torch.arange(c, device=device)[None, None, :]
            cmask = (active.unsqueeze(-1) & (c_idx >= starts.unsqueeze(-1)) & (c_idx < (starts + widths).unsqueeze(-1))).any(dim=1)
            cmask = cmask & ~cmask.all(dim=1, keepdim=True)
            y = y.masked_fill(cmask.unsqueeze(1), 0.0)
        if self.mask_time_prob > 0 and self.max_time_masks > 0 and t > 1:
            m = self.max_time_masks
            active = (torch.rand((b, m), device=device) < self.mask_time_prob) & (lengths_t[:, None] > 1)
            max_w = lengths_t[:, None].clamp_max(self.max_masked_timesteps).clamp_min(1)
            widths = (torch.rand((b, m), device=device) * max_w).long() + 1
            starts = (torch.rand((b, m), device=device) * (lengths_t[:, None] - widths + 1).clamp_min(1)).long()
            t_idx = torch.arange(t, device=device)[None, None, :]
            tmask = (active.unsqueeze(-1) & (t_idx >= starts.unsqueeze(-1)) & (t_idx < (starts + widths).unsqueeze(-1))).any(dim=1)
            tmask = tmask & (signal_frames & ~tmask).any(dim=1, keepdim=True)
            y = y.masked_fill(tmask.unsqueeze(-1), 0.0)
        return y.masked_fill(pad, -100.0)


class CausalTable11Augment(Table11NeuralAugment):
    """Strictly causal Table-11 augmentation: 7-tap left-only half-Gaussian & nonnegative delay-only jitter."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.register_buffer("grid", torch.arange(-6, 1).float(), persistent=False)

    def _smooth(self, x: Tensor, pad: Tensor, sd: float) -> Tensor:
        grid = self.grid.to(dtype=x.dtype, device=x.device)
        kernel = (-grid.square() / (2.0 * sd * sd)).exp()
        kernel = kernel / kernel.sum()
        weight = kernel.expand(x.size(-1), 1, -1)
        left_pad = int(grid.numel()) - 1
        padded = F.pad(x.masked_fill(pad, 0.0).transpose(1, 2), (left_pad, 0))
        out = F.conv1d(padded, weight, padding=0, groups=x.size(-1))
        return out.transpose(1, 2).masked_fill(pad, -100.0)

    def forward(self, x: Tensor) -> Tensor:
        pad = x.eq(-100.0).all(-1, keepdim=True)
        if not self.training:
            return self._smooth(x, pad, self.eval_smooth_sd)
        b, t, c = x.shape
        device, dtype = x.device, x.dtype
        y = x.masked_fill(pad, 0.0)
        if self.channel_gain_sd > 0:
            y = y * (1.0 + torch.randn((b, 1, c), device=device, dtype=dtype) * self.channel_gain_sd)
        if self.channel_offset_sd > 0:
            y = y + torch.randn((b, 1, c), device=device, dtype=dtype) * self.channel_offset_sd
        if self.white_noise_sd > 0:
            y = y + torch.randn_like(y) * self.white_noise_sd
        sd = float(torch.empty(()).uniform_(*self.smooth_sd_range).item())
        y = self._smooth(y.masked_fill(pad, -100.0), pad, sd).masked_fill(pad, 0.0)
        lengths_t = (~pad.squeeze(-1)).sum(dim=1)
        signal_frames = ~pad.squeeze(-1)
        if self.jitter_steps > 0 and t > 1:
            # Nonnegative delay-only jitter: src = pos - shift <= pos (zero future frame reads)
            shifts = torch.randint(0, self.jitter_steps + 1, (b,), device=device)
            max_shift = (lengths_t - 1).clamp_min(0)
            shifts = torch.minimum(shifts, max_shift)
            pos = torch.arange(t, device=device)[None, :]
            src = pos - shifts[:, None]
            in_bounds = (pos < lengths_t[:, None]) & (src >= 0) & (src < lengths_t[:, None])
            signal_frames = in_bounds
            src_clamped = src.clamp(0, t - 1).unsqueeze(-1).expand(-1, -1, c)
            y = torch.where(in_bounds.unsqueeze(-1), y.gather(1, src_clamped), torch.zeros_like(y))
        if self.mask_channel_prob > 0 and self.max_channel_masks > 0:
            m = self.max_channel_masks
            active = torch.rand((b, m), device=device) < self.mask_channel_prob
            widths = torch.randint(1, min(self.max_masked_channels, c) + 1, (b, m), device=device)
            starts = (torch.rand((b, m), device=device) * (c - widths + 1).clamp_min(1)).long()
            c_idx = torch.arange(c, device=device)[None, None, :]
            cmask = (active.unsqueeze(-1) & (c_idx >= starts.unsqueeze(-1)) & (c_idx < (starts + widths).unsqueeze(-1))).any(dim=1)
            cmask = cmask & ~cmask.all(dim=1, keepdim=True)
            y = y.masked_fill(cmask.unsqueeze(1), 0.0)
        if self.mask_time_prob > 0 and self.max_time_masks > 0 and t > 1:
            m = self.max_time_masks
            active = (torch.rand((b, m), device=device) < self.mask_time_prob) & (lengths_t[:, None] > 1)
            max_w = lengths_t[:, None].clamp_max(self.max_masked_timesteps).clamp_min(1)
            widths = (torch.rand((b, m), device=device) * max_w).long() + 1
            starts = (torch.rand((b, m), device=device) * (lengths_t[:, None] - widths + 1).clamp_min(1)).long()
            t_idx = torch.arange(t, device=device)[None, None, :]
            tmask = (active.unsqueeze(-1) & (t_idx >= starts.unsqueeze(-1)) & (t_idx < (starts + widths).unsqueeze(-1))).any(dim=1)
            tmask = tmask & (signal_frames & ~tmask).any(dim=1, keepdim=True)
            y = y.masked_fill(tmask.unsqueeze(-1), 0.0)
        return y.masked_fill(pad, -100.0)

ROOT = Path(__file__).resolve().parents[2]
VOCAB_PATH = ROOT / "external" / "bit" / "vocab.json"

BLANK_ID = 0
SIL_ID = 40
N_VOCAB = 41
NEG_INF = -1e30

DEFAULT_PHONEME_VOCAB: tuple[str, ...] = (
    "BLANK",
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH",
    "EH", "ER", "EY", "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH",
    "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
    "SIL",
)


def load_phoneme_vocab(path: Path = VOCAB_PATH) -> tuple[str, ...]:
    if path.exists():
        vocab = tuple(json.loads(path.read_text(encoding="utf-8")))
        if len(vocab) != N_VOCAB or vocab[BLANK_ID] != "BLANK" or vocab[SIL_ID] != "SIL":
            raise ValueError(f"Unexpected phoneme vocab in {path}: len={len(vocab)}")
        return vocab
    return DEFAULT_PHONEME_VOCAB


PHONEME_VOCAB: tuple[str, ...] = load_phoneme_vocab()
ID_TO_PHONEME: tuple[str, ...] = PHONEME_VOCAB
PHONEME_TO_ID: dict[str, int] = {sym: idx for idx, sym in enumerate(PHONEME_VOCAB)}

assert BLANK_ID == _PF_BLANK == 0
assert PHONEME_TO_ID["BLANK"] == BLANK_ID
assert PHONEME_TO_ID["SIL"] == SIL_ID
assert len(PHONEME_VOCAB) == N_VOCAB


# ---------------------------------------------------------------------------
# Exact 41-phoneme encoder (matches fettuccine_data.phoneme_ctc_encoder)
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-z0-9']+")
_STRESS_RE = re.compile(r"[0-9]")
_ALPHA_UPPER_RE = re.compile(r"[A-Z]+")


class PhonemeEncoder:
    """Deterministic 41-phoneme encoder matching `fettuccine_data.phoneme_ctc_encoder()`.

    Uses BLANK=0 and inserts SIL=40 between every word and at utterance end.
    Accepts an optional custom `word_to_phones` mapping/callable for deterministic
    offline testing without requiring g2p_en.
    """

    vocab_type = "phoneme41"
    vocab_size = N_VOCAB

    def __init__(
        self,
        word_to_phones: Mapping[str, Sequence[int | str]] | Callable[[str], Sequence[int | str]] | None = None,
    ):
        self._custom = word_to_phones
        self._word_cache: dict[str, tuple[int, ...]] = {}
        self._g2p = None
        self._cmu: dict[str, list[list[str]]] | None = None

    def _ensure_g2p(self) -> None:
        if self._g2p is not None:
            return
        from g2p_en import G2p

        self._g2p = G2p()
        cmu = getattr(self._g2p, "cmu", None)
        self._cmu = cmu if isinstance(cmu, dict) else None

    @property
    def cmu(self) -> dict[str, list[list[str]]] | None:
        if self._custom is None:
            self._ensure_g2p()
        return self._cmu

    @staticmethod
    def _coerce_phone_ids(phones: Sequence[int | str]) -> tuple[int, ...]:
        out: list[int] = []
        for p in phones:
            if isinstance(p, (int, np.integer)):
                pid = int(p)
                if 0 < pid < SIL_ID:
                    out.append(pid)
            else:
                sym = _STRESS_RE.sub("", str(p).upper())
                pid = PHONEME_TO_ID.get(sym, -1)
                if 0 < pid < SIL_ID:
                    out.append(pid)
        return tuple(out)

    def encode_word(self, word: str) -> tuple[int, ...]:
        w = word.lower().strip()
        if not w:
            return ()
        cached = self._word_cache.get(w)
        if cached is not None:
            return cached
        if self._custom is not None:
            raw = self._custom[w] if isinstance(self._custom, Mapping) else self._custom(w)
            ids = self._coerce_phone_ids(raw)
        else:
            self._ensure_g2p()
            ids = ()
            if self._cmu is not None:
                prons = self._cmu.get(w)
                if prons:
                    cleaned = [_STRESS_RE.sub("", p) for p in prons[0]]
                    if cleaned and all(p in PHONEME_TO_ID for p in cleaned):
                        ids = tuple(PHONEME_TO_ID[p] for p in cleaned if 0 < PHONEME_TO_ID[p] < SIL_ID)
            if not ids:
                phones = [_STRESS_RE.sub("", p) for p in self._g2p(w) if _ALPHA_UPPER_RE.match(p)]
                ids = tuple(PHONEME_TO_ID[p] for p in phones if 0 < PHONEME_TO_ID.get(p, -1) < SIL_ID)
        self._word_cache[w] = ids
        return ids

    def encode_words_with_spans(self, text: str) -> tuple[list[str], list[int], list[tuple[int, int]]]:
        """Return (words, phoneme_ids_with_sil, [(lo, hi), ...]) for each word.

        `phoneme_ids_with_sil` matches `fettuccine_data.phoneme_ctc_encoder()` exactly
        on all non-empty texts: inter-word SIL=40 and utterance-final SIL=40.
        """
        raw_words = _WORD_RE.findall((text or "").lower())
        words: list[str] = []
        seq: list[int] = []
        spans: list[tuple[int, int]] = []
        for w in raw_words:
            ids = self.encode_word(w)
            if not ids:
                continue
            if seq:
                seq.append(SIL_ID)
            lo = len(seq)
            seq.extend(ids)
            hi = len(seq)
            words.append(w)
            spans.append((lo, hi))
        if seq:
            seq.append(SIL_ID)
        return words, seq, spans

    def encode_text(self, text: str) -> list[int]:
        _, seq, _ = self.encode_words_with_spans(text)
        return seq

    def __call__(self, text: str) -> list[int]:
        return self.encode_text(text)

    @staticmethod
    def decode_ids(ids: Sequence[int]) -> str:
        return " ".join(ID_TO_PHONEME[int(i)] for i in ids if 0 < int(i) < N_VOCAB)

    @staticmethod
    def to_dict() -> dict:
        return {"vocab_type": "phoneme41", "vocab_size": N_VOCAB}

    @staticmethod
    def split_by_sil(ids: Sequence[int]) -> list[tuple[int, ...]]:
        words: list[tuple[int, ...]] = []
        cur: list[int] = []
        for i in ids:
            pid = int(i)
            if pid == BLANK_ID:
                continue
            if pid == SIL_ID:
                if cur:
                    words.append(tuple(cur))
                    cur = []
            elif 0 < pid < SIL_ID:
                cur.append(pid)
        if cur:
            words.append(tuple(cur))
        return words


VOCAB_TYPES: tuple[str, ...] = ("phoneme41", "char28", "bpe129")


class SubwordCTCEncoder:
    """Unified CTC text encoder adapter over `CharTokenizer` (`char28`) and `CompactBPETokenizer` (`bpe129`)."""

    def __init__(self, vocab_type: str, tokenizer: CharTokenizer | CompactBPETokenizer):
        if vocab_type not in ("char28", "bpe129"):
            raise ValueError(f"Unsupported subword vocab_type {vocab_type!r}")
        self.vocab_type = str(vocab_type)
        self.tokenizer = tokenizer

    @property
    def vocab_size(self) -> int:
        return int(self.tokenizer.vocab_size)

    def encode_text(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def __call__(self, text: str) -> list[int]:
        return self.encode_text(text)

    def decode_ids(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(ids)

    def to_dict(self) -> dict:
        return {
            "vocab_type": self.vocab_type,
            "vocab_size": self.vocab_size,
            "tokenizer": self.tokenizer.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> SubwordCTCEncoder:
        vtype = str(data["vocab_type"])
        tok_d = data["tokenizer"]
        if vtype == "char28":
            return cls(vtype, CharTokenizer.from_dict(tok_d))
        if vtype == "bpe129":
            return cls(vtype, CompactBPETokenizer.from_dict(tok_d))
        raise ValueError(f"Unsupported subword vocab_type {vtype!r}")


def build_ctc_encoder(
    vocab_type: str = "phoneme41",
    *,
    train_sentences: Sequence[str] | None = None,
    tokenizer_dict: Mapping | None = None,
) -> PhonemeEncoder | SubwordCTCEncoder:
    """Build or restore a deterministic CTC encoder (`phoneme41`, `char28`, or train-only `bpe129`)."""
    vtype = str(tokenizer_dict["vocab_type"]) if tokenizer_dict is not None and "vocab_type" in tokenizer_dict else str(vocab_type)
    if vtype not in VOCAB_TYPES:
        raise ValueError(f"Unsupported vocab_type {vtype!r} (expected one of {VOCAB_TYPES})")
    if vtype == "phoneme41":
        return PhonemeEncoder()
    if tokenizer_dict is not None and "tokenizer" in tokenizer_dict:
        return SubwordCTCEncoder.from_dict(tokenizer_dict)
    if vtype == "char28":
        return SubwordCTCEncoder("char28", CharTokenizer())
    if train_sentences is None:
        raise ValueError("bpe129 requires train_sentences (strictly /train only) or saved tokenizer_dict")
    bpe = CompactBPETokenizer.fit(train_sentences, vocab_size=129)
    return SubwordCTCEncoder("bpe129", bpe)


# ---------------------------------------------------------------------------
# Standalone Non-Whisper 41-Phoneme CTC Architectures (shared stride=4 grid)
# ---------------------------------------------------------------------------

def _drop_path(x: Tensor, drop_prob: float, training: bool) -> Tensor:
    if drop_prob <= 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = x.new_empty(shape).bernoulli_(keep_prob).div_(keep_prob)
    return x * mask


def _apply_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # x: [B, H, T, D], cos/sin: [1, 1, T, D/2]
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        self.head_dim = int(head_dim)
        self.base = float(base)
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_len = 0
        self._cos: Tensor | None = None
        self._sin: Tensor | None = None

    def get_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        if dtype == torch.float64:
            inv_freq64 = 1.0 / (self.base ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float64) / self.head_dim))
            t = torch.arange(seq_len, device=device, dtype=torch.float64)
            freqs = torch.outer(t, inv_freq64)
            return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]
        if self._cos is None or self._cached_len < seq_len or self._cos.device != device:
            t = torch.arange(max(seq_len, 256), device=device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq.to(device))
            self._cos = freqs.cos()[None, None, :, :]
            self._sin = freqs.sin()[None, None, :, :]
            self._cached_len = self._cos.shape[2]
        return self._cos[:, :, :seq_len, :].to(dtype), self._sin[:, :, :seq_len, :].to(dtype)


class RoPEMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.2, causal: bool = False):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model {d_model} not divisible by num_heads {num_heads}")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.causal = bool(causal)
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = float(dropout)
        self.out_dropout = nn.Dropout(dropout)
        self.rope = RotaryEmbedding(self.head_dim)

    def forward(self, x: Tensor, valid_mask: Tensor) -> Tensor:
        # x: [B, T, D], valid_mask: [B, T] bool (True = valid)
        bsz, seq_len, _ = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, T, Dh]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        cos, sin = self.rope.get_cos_sin(seq_len, x.device, q.dtype)
        q = _apply_rotary(q, cos, sin)
        k = _apply_rotary(k, cos, sin)

        dp = self.attn_dropout if self.training else 0.0
        if self.causal:
            # For contiguous prefix valid_mask (always true for padded utterances), any valid query i < L
            # only attends to keys j <= i < L under is_causal=True, so padded keys are never attended to
            # and Flash/mem-efficient causal SDPA can run directly with attn_mask=None.
            is_prefix = seq_len <= 1 or bool((valid_mask[:, 1:].to(torch.int8) <= valid_mask[:, :-1].to(torch.int8)).all())
            if is_prefix:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dp, is_causal=True)
            else:
                tril = torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool).tril()
                allow = tril[None, None, :, :] & valid_mask[:, None, None, :]
                diag = torch.eye(seq_len, device=x.device, dtype=torch.bool)[None, None, :, :]
                allow = allow | diag
                attn_mask = torch.zeros((bsz, 1, seq_len, seq_len), device=x.device, dtype=q.dtype)
                attn_mask.masked_fill_(~allow, torch.finfo(q.dtype).min)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp, is_causal=False)
        else:
            attn_mask = None
            if not bool(valid_mask.all()):
                # Additive mask [B, 1, 1, T]: 0 for valid keys, -inf for padded keys
                attn_mask = torch.zeros((bsz, 1, 1, seq_len), device=x.device, dtype=q.dtype)
                attn_mask.masked_fill_(~valid_mask[:, None, None, :], torch.finfo(q.dtype).min)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dp, is_causal=False)
        out = out.transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        out = self.out_dropout(self.out_proj(out))
        return out.masked_fill(~valid_mask.unsqueeze(-1), 0.0)


class ConformerFFN(nn.Module):
    def __init__(self, d_model: int, ffn_mult: int = 3, dropout: float = 0.2):
        super().__init__()
        inner = d_model * ffn_mult
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, inner),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(inner, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor, valid_mask: Tensor) -> Tensor:
        return self.net(x).masked_fill(~valid_mask.unsqueeze(-1), 0.0)


class ConformerConvModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 15, dropout: float = 0.2, causal: bool = False):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"Conformer conv kernel_size must be odd, got {kernel_size}")
        self.kernel_size = int(kernel_size)
        self.causal = bool(causal)
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, 2 * d_model)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size,
            padding=0 if self.causal else kernel_size // 2,
            groups=d_model,
        )
        # Per-frame LayerNorm (never normalizes over variable-length padded time axis!)
        self.post_norm = nn.LayerNorm(d_model)
        self.act = nn.SiLU()
        self.pw2 = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, valid_mask: Tensor) -> Tensor:
        mask_f = valid_mask.unsqueeze(-1)
        h = F.glu(self.pw1(self.norm(x)), dim=-1)
        h = h.masked_fill(~mask_f, 0.0)
        h_t = h.transpose(1, 2)
        if self.causal:
            h_t = F.pad(h_t, (self.kernel_size - 1, 0))
        h = self.dw(h_t).transpose(1, 2)
        h = self.act(self.post_norm(h))
        h = self.dropout(self.pw2(h))
        return h.masked_fill(~mask_f, 0.0)


class ConformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_mult: int = 3,
        conv_kernel: int = 15,
        dropout: float = 0.2,
        drop_path: float = 0.0,
        causal: bool = False,
    ):
        super().__init__()
        self.ffn1 = ConformerFFN(d_model, ffn_mult, dropout)
        self.attn = RoPEMultiHeadAttention(d_model, num_heads, dropout, causal=causal)
        self.conv = ConformerConvModule(d_model, conv_kernel, dropout, causal=causal)
        self.ffn2 = ConformerFFN(d_model, ffn_mult, dropout)
        self.final_norm = nn.LayerNorm(d_model)
        self.drop_path = float(drop_path)

    def forward(self, x: Tensor, valid_mask: Tensor) -> Tensor:
        x = x + 0.5 * _drop_path(self.ffn1(x, valid_mask), self.drop_path, self.training)
        x = x + _drop_path(self.attn(x, valid_mask), self.drop_path, self.training)
        x = x + _drop_path(self.conv(x, valid_mask), self.drop_path, self.training)
        x = x + 0.5 * _drop_path(self.ffn2(x, valid_mask), self.drop_path, self.training)
        return self.final_norm(x).masked_fill(~valid_mask.unsqueeze(-1), 0.0)


class GruPhonemeCTC(nn.Module):
    """Deep 5-layer GRU CTC encoder (bidirectional or strictly causal unidirectional) with stride=4 patching & InterCTC."""

    def __init__(
        self,
        in_channels: int = 512,
        hidden_size: int = 768,
        num_layers: int = 5,
        dropout: float = 0.4,
        input_dropout: float = 0.3,
        stride: int = 4,
        bidirectional: bool = True,
        inter_layer: int = 3,
        vocab_size: int = N_VOCAB,
        causal: bool = False,
    ):
        super().__init__()
        if stride < 1 or num_layers < 1:
            raise ValueError("stride and num_layers must be positive")
        self.causal = bool(causal)
        if self.causal:
            bidirectional = False
        self.in_channels = int(in_channels)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.stride = int(stride)
        self.bidirectional = bool(bidirectional)
        self.vocab_size = int(vocab_size)
        self.inter_layer = int(inter_layer) if 0 < inter_layer < num_layers else 0
        out_dim = hidden_size * (2 if bidirectional else 1)

        self.in_proj = nn.Sequential(
            nn.Linear(in_channels * stride, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(input_dropout),
        )
        if self.inter_layer > 0:
            self.gru_low = nn.GRU(
                out_dim,
                hidden_size,
                num_layers=self.inter_layer,
                dropout=dropout if self.inter_layer > 1 else 0.0,
                batch_first=True,
                bidirectional=bidirectional,
            )
            self.inter_head = nn.Sequential(nn.LayerNorm(out_dim), nn.Linear(out_dim, vocab_size))
            self.inter_cond = nn.Linear(vocab_size, out_dim)
            self.inter_drop = nn.Dropout(dropout)
            rem = num_layers - self.inter_layer
            self.gru_high = nn.GRU(
                out_dim,
                hidden_size,
                num_layers=rem,
                dropout=dropout if rem > 1 else 0.0,
                batch_first=True,
                bidirectional=bidirectional,
            )
        else:
            self.gru_low = nn.GRU(
                out_dim,
                hidden_size,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                batch_first=True,
                bidirectional=bidirectional,
            )
            self.inter_head = None
            self.inter_cond = None
            self.inter_drop = None
            self.gru_high = None

        self.out_drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.LayerNorm(out_dim), nn.Linear(out_dim, vocab_size))

    def _run_gru(self, gru: nn.GRU, x: Tensor, lengths: Tensor) -> Tensor:
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = gru(packed)
        unpacked, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        return unpacked

    def forward(self, x: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor, Tensor | None]:
        bsz, seq_len, channels = x.shape
        t_idx = torch.arange(seq_len, device=x.device)
        x = x.masked_fill((t_idx >= lengths[:, None]).unsqueeze(-1), 0.0)
        rem = (-seq_len) % self.stride
        if rem:
            x = F.pad(x, (0, 0, 0, rem))
        out_len = (lengths + self.stride - 1) // self.stride
        patched = x.reshape(bsz, -1, self.stride * channels)
        h = self.in_proj(patched)
        valid = torch.arange(h.size(1), device=x.device)[None, :] < out_len[:, None]
        h = h.masked_fill(~valid.unsqueeze(-1), 0.0)

        h = self._run_gru(self.gru_low, h, out_len)
        inter_logits: Tensor | None = None
        if self.gru_high is not None and self.inter_head is not None and self.inter_cond is not None:
            inter_logits = self.inter_head(h)
            sm_dtype = torch.float64 if h.dtype == torch.float64 else torch.float32
            h = h + self.inter_cond(F.softmax(inter_logits.to(sm_dtype), dim=-1).to(h.dtype))
            h = self.inter_drop(h).masked_fill(~valid.unsqueeze(-1), 0.0)
            h = self._run_gru(self.gru_high, h, out_len)

        logits = self.head(self.out_drop(h))
        return logits, out_len, inter_logits


class ConformerPhonemeCTC(nn.Module):
    """RoPE-Conformer CTC encoder (bidirectional or strictly causal) on the exact stride=4 frame grid."""

    def __init__(
        self,
        in_channels: int = 512,
        d_model: int = 512,
        num_layers: int = 10,
        num_heads: int = 8,
        ffn_mult: int = 3,
        conv_kernel: int = 15,
        dropout: float = 0.25,
        drop_path: float = 0.1,
        stride: int = 4,
        inter_layer: int = 5,
        vocab_size: int = N_VOCAB,
        causal: bool = False,
    ):
        super().__init__()
        if stride != 4:
            raise ValueError(f"ConformerPhonemeCTC requires stride=4 to match GRU frame grid, got {stride}")
        self.in_channels = int(in_channels)
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.stride = 4
        self.vocab_size = int(vocab_size)
        self.causal = bool(causal)
        self.inter_layer = int(inter_layer) if 0 < inter_layer < num_layers else 0

        self.stem_conv1 = nn.Conv1d(in_channels, d_model, kernel_size=7, stride=2, padding=0 if self.causal else 3)
        self.stem_norm1 = nn.LayerNorm(d_model)
        self.stem_conv2 = nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=0 if self.causal else 2)
        self.stem_norm2 = nn.LayerNorm(d_model)
        self.stem_drop = nn.Dropout(dropout)

        dp_rates = np.linspace(0.0, drop_path, num_layers).tolist()
        self.blocks = nn.ModuleList(
            [
                ConformerBlock(d_model, num_heads, ffn_mult, conv_kernel, dropout, dp_rates[i], causal=self.causal)
                for i in range(num_layers)
            ]
        )
        if self.inter_layer > 0:
            self.inter_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, vocab_size))
            self.inter_cond = nn.Linear(vocab_size, d_model)
        else:
            self.inter_head = None
            self.inter_cond = None
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, vocab_size))

    def forward(self, x: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor, Tensor | None]:
        bsz, seq_len, _ = x.shape
        t_idx = torch.arange(seq_len, device=x.device)
        x = x.masked_fill((t_idx >= lengths[:, None]).unsqueeze(-1), 0.0)
        rem = (-seq_len) % 4
        if rem:
            x = F.pad(x, (0, 0, 0, rem))

        len1 = (lengths + 1) // 2
        len2 = (lengths + 3) // 4

        x1 = x.transpose(1, 2)
        if self.causal:
            # Left-only causal padding (k - stride, 0) = (7 - 2, 0) = (5, 0)
            x1 = F.pad(x1, (7 - 2, 0))
        h = self.stem_conv1(x1).transpose(1, 2)
        mask1 = torch.arange(h.size(1), device=x.device)[None, :] < len1[:, None]
        h = F.gelu(self.stem_norm1(h)).masked_fill(~mask1.unsqueeze(-1), 0.0)

        x2 = h.transpose(1, 2)
        if self.causal:
            # Left-only causal padding (k - stride, 0) = (5 - 2, 0) = (3, 0)
            x2 = F.pad(x2, (5 - 2, 0))
        h = self.stem_conv2(x2).transpose(1, 2)
        mask2 = torch.arange(h.size(1), device=x.device)[None, :] < len2[:, None]
        h = self.stem_drop(F.gelu(self.stem_norm2(h))).masked_fill(~mask2.unsqueeze(-1), 0.0)

        inter_logits: Tensor | None = None
        for idx, blk in enumerate(self.blocks, start=1):
            h = blk(h, mask2)
            if idx == self.inter_layer and self.inter_head is not None and self.inter_cond is not None:
                inter_logits = self.inter_head(h)
                sm_dtype = torch.float64 if h.dtype == torch.float64 else torch.float32
                h = h + self.inter_cond(F.softmax(inter_logits.to(sm_dtype), dim=-1).to(h.dtype))
                h = h.masked_fill(~mask2.unsqueeze(-1), 0.0)

        logits = self.head(h)
        return logits, len2, inter_logits


def _cuda_native_bf16_supported() -> bool:
    """Return True only when the CUDA device has native (non-emulated) BF16 support."""
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


class StandalonePhonemeCTC(nn.Module):
    """Full standalone non-Whisper CTC model (`phoneme41`, `char28`, `bpe129`; bidirectional or strictly causal)."""

    def __init__(
        self,
        arch: str = "gru",
        *,
        in_channels: int = 512,
        day_ids: Sequence[int] | None = None,
        day_input_mode: str = "shift_scale_ortho",
        day_identity_dropout: float = 0.05,
        dataset_preset: str = "t15",
        augment_options: Mapping[str, float | int] | None = None,
        backbone_kwargs: Mapping[str, int | float | bool] | None = None,
        causal: bool = False,
        vocab_type: str = "phoneme41",
        tokenizer_dict: Mapping | None = None,
    ):
        super().__init__()
        self.arch = str(arch)
        self.in_channels = int(in_channels)
        self.day_input_mode = str(day_input_mode)
        self.day_identity_dropout = float(day_identity_dropout)
        self.dataset_preset = str(dataset_preset)
        self.causal = bool(causal)
        if vocab_type not in VOCAB_TYPES:
            raise ValueError(f"Unsupported vocab_type {vocab_type!r} (expected one of {VOCAB_TYPES})")
        self.vocab_type = str(vocab_type)
        self.tokenizer_dict = copy.deepcopy(dict(tokenizer_dict)) if tokenizer_dict is not None else None
        self.backbone_kwargs = dict(backbone_kwargs or {})

        # Resolve vocab_size cleanly while preserving exact legacy defaults
        if "vocab_size" not in self.backbone_kwargs:
            if self.tokenizer_dict is not None and "vocab_size" in self.tokenizer_dict:
                self.backbone_kwargs["vocab_size"] = int(self.tokenizer_dict["vocab_size"])
            elif self.vocab_type == "char28":
                self.backbone_kwargs["vocab_size"] = 28
            elif self.vocab_type == "phoneme41":
                self.backbone_kwargs["vocab_size"] = N_VOCAB
        if self.causal:
            self.backbone_kwargs["causal"] = True
            if self.arch == "gru":
                self.backbone_kwargs["bidirectional"] = False

        if day_input_mode != "none":
            if day_ids is None:
                raise ValueError("day_ids required when day_input_mode != 'none'")
            self.day_input: ArrayDayInputAlignment | None = ArrayDayInputAlignment(
                in_channels=in_channels,
                day_ids=day_ids,
                mode=day_input_mode,
                identity_dropout=day_identity_dropout,
            )
        else:
            self.day_input = None

        aug = dict(DATASET_PRESETS[dataset_preset])
        if augment_options:
            aug.update(augment_options)
        self.augment: Table11NeuralAugment = CausalTable11Augment(**aug) if self.causal else Table11NeuralAugment(**aug)
        self.augment_options = dict(aug)

        if self.arch == "gru":
            self.backbone: nn.Module = GruPhonemeCTC(in_channels=in_channels, **self.backbone_kwargs)
        elif self.arch == "conformer":
            self.backbone = ConformerPhonemeCTC(in_channels=in_channels, **self.backbone_kwargs)
        else:
            raise ValueError(f"Unsupported StandalonePhonemeCTC arch {arch!r} (expected 'gru' or 'conformer')")

    @property
    def vocab_size(self) -> int:
        return int(self.backbone.vocab_size)

    def build_encoder(self) -> PhonemeEncoder | SubwordCTCEncoder:
        return build_ctc_encoder(self.vocab_type, tokenizer_dict=self.tokenizer_dict)

    def config_dict(self) -> dict:
        cfg = {
            "arch": self.arch,
            "in_channels": self.in_channels,
            "day_ids": list(self.day_input.day_ids) if self.day_input is not None else None,
            "day_input_mode": self.day_input_mode,
            "day_identity_dropout": self.day_identity_dropout,
            "dataset_preset": self.dataset_preset,
            "augment_options": self.augment_options,
            "backbone_kwargs": self.backbone_kwargs,
            "causal": self.causal,
            "vocab_type": self.vocab_type,
            "tokenizer_dict": self.tokenizer_dict,
        }
        return cfg

    def forward(
        self,
        trials: Sequence[Tensor],
        day_ids: Sequence[int] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        first_param = next(self.backbone.parameters())
        device = first_param.device
        in_dtype = torch.float64 if first_param.dtype == torch.float64 else torch.float32
        lengths = torch.tensor([len(x) for x in trials], dtype=torch.long, device=device)
        raw = nn.utils.rnn.pad_sequence(trials, batch_first=True, padding_value=-100.0).to(device, in_dtype)
        pad = (torch.arange(raw.size(1), device=device)[None, :] >= lengths[:, None]).unsqueeze(-1)
        if self.day_input is not None and day_ids is not None:
            raw = self.day_input(raw.masked_fill(pad, 0.0), day_ids).masked_fill(pad, -100.0)
        raw = self.augment(raw)
        x = raw.masked_fill(pad, 0.0)

        use_bf16 = (in_dtype != torch.float64) and device.type == "cuda" and _cuda_native_bf16_supported()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits, out_lengths, inter_logits = self.backbone(x, lengths)

        out_dtype = torch.float64 if in_dtype == torch.float64 else torch.float32
        log_probs = F.log_softmax(logits.to(out_dtype), dim=-1)
        inter_lp = F.log_softmax(inter_logits.to(out_dtype), dim=-1) if inter_logits is not None else None
        return log_probs, out_lengths, inter_lp

    @torch.no_grad()
    def predict_log_probs(
        self,
        trials: Sequence[Tensor],
        day_ids: Sequence[int] | None = None,
    ) -> list[np.ndarray]:
        was_training = self.training
        self.eval()
        try:
            log_probs, out_lengths, _ = self.forward(trials, day_ids=day_ids)
            return [
                log_probs[i, : int(out_lengths[i].item())].cpu().numpy().astype(np.float32)
                for i in range(len(trials))
            ]
        finally:
            self.train(was_training)


def compute_ctc_loss(
    log_probs: Tensor,
    out_lengths: Tensor,
    targets: Sequence[Sequence[int]],
    *,
    inter_log_probs: Tensor | None = None,
    inter_weight: float = 0.3,
    blank_id: int = BLANK_ID,
) -> tuple[Tensor, int]:
    """Token-normalized CTC loss with optional intermediate CTC supervision."""
    valid = [
        i
        for i, (y, t_len) in enumerate(zip(targets, out_lengths.tolist(), strict=True))
        if y and (len(y) + sum(a == b for a, b in zip(y, y[1:]))) <= t_len
    ]
    if not valid:
        return log_probs.new_zeros(()), 0
    ys = [targets[i] for i in valid]
    tgt_lens = torch.tensor([len(y) for y in ys], dtype=torch.long)
    tokens = int(tgt_lens.sum().item())
    flat = torch.tensor([v for y in ys for v in y], dtype=torch.long, device=log_probs.device)
    in_lens = out_lengths[valid].cpu()

    main_loss = F.ctc_loss(
        log_probs[valid].transpose(0, 1),
        flat,
        in_lens,
        tgt_lens,
        blank=blank_id,
        reduction="sum",
        zero_infinity=True,
    ) / tokens
    if inter_log_probs is not None and inter_weight > 0.0:
        inter_loss = F.ctc_loss(
            inter_log_probs[valid].transpose(0, 1),
            flat,
            in_lens,
            tgt_lens,
            blank=blank_id,
            reduction="sum",
            zero_infinity=True,
        ) / tokens
        return (1.0 - inter_weight) * main_loss + inter_weight * inter_loss, tokens
    return main_loss, tokens


def greedy_decode_phonemes(log_probs: Tensor | np.ndarray, lengths: Sequence[int] | Tensor | None = None) -> list[list[int]]:
    """Standard CTC greedy collapse (remove consecutive repeats, then BLANK_ID=0)."""
    if isinstance(log_probs, np.ndarray):
        arr = log_probs
        if arr.ndim == 2:
            arr = arr[None, ...]
        best = arr.argmax(axis=-1).tolist()
        lens = [arr.shape[1]] * arr.shape[0] if lengths is None else [int(x) for x in lengths]
    else:
        lp = log_probs.unsqueeze(0) if log_probs.ndim == 2 else log_probs
        best = lp.argmax(dim=-1).detach().cpu().tolist()
        lens = [lp.size(1)] * lp.size(0) if lengths is None else [int(x) for x in (lengths.tolist() if isinstance(lengths, Tensor) else lengths)]
    out: list[list[int]] = []
    for seq, length in zip(best, lens, strict=True):
        collapsed: list[int] = []
        prev = BLANK_ID
        for tok in seq[:length]:
            if tok != BLANK_ID and tok != prev:
                collapsed.append(int(tok))
            prev = int(tok)
        out.append(collapsed)
    return out


def save_phoneme_ctc_checkpoint(path: Path, model: StandalonePhonemeCTC, meta: dict, *, ema_state: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = ema_state if ema_state is not None else {k: v.detach().cpu() for k, v in model.state_dict().items()}
    tmp = path.with_suffix(".pt.tmp")
    torch.save({"config": model.config_dict(), "model": state, "meta": meta}, tmp)
    tmp.replace(path)


def load_phoneme_ctc_checkpoint(path: Path, *, device: str | torch.device = "cpu") -> tuple[StandalonePhonemeCTC, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = StandalonePhonemeCTC(**ckpt["config"])
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()
    return model, ckpt.get("meta", {})


# ---------------------------------------------------------------------------
# Frame-level ensembling & Exact Blank-Subtracted Phoneme-CTC Scoring
# ---------------------------------------------------------------------------

def _shift_probs_with_blank(probs: np.ndarray, lag: int, blank_id: int = BLANK_ID) -> np.ndarray:
    """Shift `(T, V)` frame probabilities by `lag` frames, filling exposed edges with pure blank."""
    if lag == 0:
        return probs
    t_len, vocab = probs.shape
    out = np.zeros_like(probs)
    out[:, blank_id] = 1.0
    if lag > 0:
        if lag < t_len:
            out[lag:] = probs[:-lag]
    else:
        shift = -lag
        if shift < t_len:
            out[:-shift] = probs[shift:]
    return out


def ensemble_frame_log_probs(
    log_probs_list: Sequence[np.ndarray | Tensor],
    weights: Sequence[float] | None = None,
    *,
    align_lags: bool = True,
    max_lag: int = 3,
    mode: str = "mixture",
) -> np.ndarray:
    """Combine `(T, 41)` CTC frame log-posteriors across models without phase-shift spike cancellation.

    - `mode="mixture"` (default): lag-aligned probability-space Bayesian model averaging
      `log(sum_m w_m * P_m_aligned)`. Unlike geometric mean, a blank frame in one model cannot
      destroy a shifted phoneme spike in another model.
    - `mode="poe"`: lag-aligned log-linear product of experts `log_softmax(sum_m w_m * log P_m_aligned)`.
    """
    if not log_probs_list:
        raise ValueError("log_probs_list must be non-empty")
    if mode not in ("mixture", "poe"):
        raise ValueError(f"Unsupported ensemble mode {mode!r}")
    arrs = [
        lp.detach().cpu().numpy().astype(np.float64) if isinstance(lp, Tensor) else np.asarray(lp, dtype=np.float64)
        for lp in log_probs_list
    ]
    shape = arrs[0].shape
    if len(shape) != 2 or shape[1] < 2:
        raise ValueError(f"Expected (T, V) log_probs with V >= 2, got {shape}")
    for a in arrs[1:]:
        if a.shape != shape:
            raise ValueError(f"Frame shape mismatch across ensemble models: {a.shape} vs {shape}")
    if weights is None:
        w = np.full(len(arrs), 1.0 / len(arrs), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if len(w) != len(arrs) or np.any(w < 0) or w.sum() <= 0:
            raise ValueError("Ensemble weights must be nonnegative and sum to > 0")
        w = w / w.sum()

    # Convert to normalized frame probabilities for lag alignment (and mixture averaging)
    probs_list = []
    for arr in arrs:
        m = arr.max(axis=-1, keepdims=True)
        e = np.exp(arr - m)
        probs_list.append(e / e.sum(axis=-1, keepdims=True))

    ref_nb = 1.0 - probs_list[0][:, BLANK_ID]
    aligned_probs = [probs_list[0]]
    aligned_lps = [arrs[0]]
    for m_idx in range(1, len(probs_list)):
        pm = probs_list[m_idx]
        best_lag = 0
        if align_lags and max_lag > 0 and shape[0] > 2 * max_lag:
            best_score = -1.0
            for lag in range(-max_lag, max_lag + 1):
                shifted_nb = 1.0 - _shift_probs_with_blank(pm, lag)[:, BLANK_ID]
                score = float(np.dot(ref_nb, shifted_nb))
                if score > best_score:
                    best_score = score
                    best_lag = lag
        pm_al = _shift_probs_with_blank(pm, best_lag)
        aligned_probs.append(pm_al)
        if mode == "poe":
            aligned_lps.append(np.log(np.clip(pm_al, 1e-12, 1.0)))

    if mode == "mixture":
        mix = np.zeros(shape, dtype=np.float64)
        for weight, pm_al in zip(w, aligned_probs, strict=True):
            mix += weight * pm_al
        mix = np.clip(mix, 1e-12, 1.0)
        mix /= mix.sum(axis=-1, keepdims=True)
        return np.log(mix).astype(np.float32)

    comb = np.zeros(shape, dtype=np.float64)
    for weight, lp_al in zip(w, aligned_lps, strict=True):
        comb += weight * lp_al
    max_v = comb.max(axis=-1, keepdims=True)
    lse = max_v + np.log(np.exp(comb - max_v).sum(axis=-1, keepdims=True))
    return (comb - lse).astype(np.float32)


def all_blank_log_sum(log_probs: np.ndarray | Tensor, blank_id: int = BLANK_ID) -> float:
    """Exact all-blank log-probability sum B = sum_t log p_t(blank=0)."""
    if isinstance(log_probs, Tensor):
        return float(log_probs[:, blank_id].double().sum().item())
    return float(np.asarray(log_probs, dtype=np.float64)[:, blank_id].sum())


def score_phoneme_sequences_ctc(
    log_probs: np.ndarray | Tensor,
    phoneme_seqs: Sequence[Sequence[int]],
    *,
    blank_id: int = BLANK_ID,
    device: str | torch.device | None = None,
) -> list[float]:
    """Compute exact blank-subtracted CTC score `log P_CTC(seq | X) - B` for raw phoneme ID sequences."""
    lp_t = (
        log_probs.detach().to(dtype=torch.float32)
        if isinstance(log_probs, Tensor)
        else torch.as_tensor(log_probs, dtype=torch.float32)
    )
    if device is not None:
        lp_t = lp_t.to(device)
    t_len = int(lp_t.shape[0])
    n_vocab = int(lp_t.shape[1])
    blank_sum = all_blank_log_sum(lp_t, blank_id=blank_id)
    out = [-1e9] * len(phoneme_seqs)
    valid_idx: list[int] = []
    valid_seqs: list[list[int]] = []
    for idx, seq in enumerate(phoneme_seqs):
        y = [int(u) for u in seq if u != blank_id]
        if not y:
            out[idx] = 0.0
            continue
        min_f = len(y) + sum(a == b for a, b in zip(y, y[1:]))
        if min_f <= t_len:
            valid_idx.append(idx)
            valid_seqs.append(y)
    if valid_idx:
        bsz = len(valid_idx)
        flat = torch.tensor([v for y in valid_seqs for v in y], dtype=torch.long, device=lp_t.device)
        in_lens = torch.full((bsz,), t_len, dtype=torch.long)
        tgt_lens = torch.tensor([len(y) for y in valid_seqs], dtype=torch.long)
        lp_exp = lp_t.unsqueeze(1).expand(t_len, bsz, n_vocab)
        losses = F.ctc_loss(lp_exp, flat, in_lens, tgt_lens, blank=blank_id, reduction="none", zero_infinity=False)
        for idx, loss_val in zip(valid_idx, losses.detach().cpu().tolist(), strict=True):
            if math.isfinite(loss_val):
                out[idx] = -float(loss_val) - blank_sum
    return out


def ensemble_sequence_phoneme_decode(
    log_probs_list: Sequence[np.ndarray | Tensor],
    weights: Sequence[float] | None = None,
    *,
    beam_width: int = 8,
    top_k_per_model: int = 6,
    device: str | torch.device | None = None,
) -> tuple[list[int], float]:
    """Spike-timing-invariant sequence-level CTC ensemble decode across heterogeneous models.

    Each model proposes sharp top-K phoneme sequences via prefix beam search; all models then
    score the candidate union with exact blank-subtracted `F.ctc_loss` (marginalizing out
    per-model spike timing), selecting the sequence with highest weighted ensemble score.
    """
    if not log_probs_list:
        raise ValueError("log_probs_list must be non-empty")
    if weights is None:
        w = np.full(len(log_probs_list), 1.0 / len(log_probs_list), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()

    cands: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    for lp in log_probs_list:
        g = tuple(greedy_decode_phonemes(lp)[0])
        if g not in seen:
            seen.add(g)
            cands.append(g)
        for hyp in phoneme_prefix_beam_search(lp, beam_width=beam_width, top_k_phones=6)[:top_k_per_model]:
            if hyp.phoneme_ids not in seen:
                seen.add(hyp.phoneme_ids)
                cands.append(hyp.phoneme_ids)

    if not cands:
        return [], 0.0
    total_scores = np.zeros(len(cands), dtype=np.float64)
    for weight, lp in zip(w, log_probs_list, strict=True):
        sc = score_phoneme_sequences_ctc(lp, cands, device=device)
        total_scores += weight * np.asarray(sc, dtype=np.float64)
    best_idx = int(np.argmax(total_scores))
    return list(cands[best_idx]), float(total_scores[best_idx])


def score_candidates_ctc(
    log_probs: np.ndarray | Tensor,
    candidate_texts: Sequence[str],
    encoder: PhonemeEncoder | SubwordCTCEncoder,
    *,
    blank_id: int = BLANK_ID,
    device: str | torch.device | None = None,
) -> list[dict]:
    """Compute exact forward CTC log-likelihood and blank-subtracted scores for all candidate texts.

    Works uniformly for `phoneme41`, `char28`, and `bpe129` encoders:
        B        = sum_{t=1..T} log p_t(blank=0)
        log_lik  = log P_CTC(y | X)     [exact forward sum via -F.ctc_loss]
        raw_sub  = log_lik - B
        norm_sub = (log_lik - B) / max(|y|, 1)
    """
    lp_t = (
        log_probs.detach().to(dtype=torch.float32)
        if isinstance(log_probs, Tensor)
        else torch.as_tensor(log_probs, dtype=torch.float32)
    )
    if lp_t.ndim != 2 or lp_t.shape[1] < 2:
        raise ValueError(f"Expected (T, V) log_probs with V >= 2, got {tuple(lp_t.shape)}")
    n_vocab = int(lp_t.shape[1])
    if device is not None:
        lp_t = lp_t.to(device)
    t_len = int(lp_t.shape[0])
    blank_sum = all_blank_log_sum(lp_t, blank_id=blank_id)
    sep_id = SIL_ID if getattr(encoder, "vocab_type", "phoneme41") == "phoneme41" else 1

    results: list[dict] = []
    valid_indices: list[int] = []
    valid_targets: list[list[int]] = []

    for idx, text in enumerate(candidate_texts):
        y = encoder.encode_text(text)
        n_units = len(y)
        n_phonemes = sum(1 for u in y if u != sep_id)
        min_frames = n_units + sum(a == b for a, b in zip(y, y[1:]))
        if n_units == 0:
            results.append(
                {
                    "log_lik": blank_sum,
                    "blank_sum": blank_sum,
                    "raw_sub": 0.0,
                    "norm_sub": 0.0,
                    "norm_non_sil": 0.0,
                    "n_units": 0,
                    "n_phonemes": 0,
                    "valid": True,
                }
            )
        elif min_frames > t_len:
            results.append(
                {
                    "log_lik": -1e9,
                    "blank_sum": blank_sum,
                    "raw_sub": -1e9,
                    "norm_sub": -1e9,
                    "norm_non_sil": -1e9,
                    "n_units": n_units,
                    "n_phonemes": n_phonemes,
                    "valid": False,
                }
            )
        else:
            results.append(
                {
                    "log_lik": 0.0,
                    "blank_sum": blank_sum,
                    "raw_sub": 0.0,
                    "norm_sub": 0.0,
                    "norm_non_sil": 0.0,
                    "n_units": n_units,
                    "n_phonemes": n_phonemes,
                    "valid": True,
                }
            )
            valid_indices.append(idx)
            valid_targets.append(y)

    if valid_indices:
        n_valid = len(valid_indices)
        # Process in chunks to keep memory tiny even on very large candidate lists.
        chunk_sz = 256
        for start in range(0, n_valid, chunk_sz):
            sub_idx = valid_indices[start : start + chunk_sz]
            sub_y = valid_targets[start : start + chunk_sz]
            bsz = len(sub_idx)
            flat = torch.tensor([v for y in sub_y for v in y], dtype=torch.long, device=lp_t.device)
            in_lens = torch.full((bsz,), t_len, dtype=torch.long)
            tgt_lens = torch.tensor([len(y) for y in sub_y], dtype=torch.long)
            lp_exp = lp_t.unsqueeze(1).expand(t_len, bsz, n_vocab)
            losses = F.ctc_loss(
                lp_exp,
                flat,
                in_lens,
                tgt_lens,
                blank=blank_id,
                reduction="none",
                zero_infinity=False,
            )
            for idx, loss_val in zip(sub_idx, losses.detach().cpu().tolist(), strict=True):
                row = results[idx]
                if not math.isfinite(loss_val):
                    row["log_lik"] = -1e9
                    row["raw_sub"] = -1e9
                    row["norm_sub"] = -1e9
                    row["norm_non_sil"] = -1e9
                    row["valid"] = False
                else:
                    ll = -float(loss_val)
                    raw_sub = ll - blank_sum
                    row["log_lik"] = ll
                    row["raw_sub"] = raw_sub
                    row["norm_sub"] = raw_sub / max(row["n_units"], 1)
                    row["norm_non_sil"] = raw_sub / max(row["n_phonemes"], 1)

    return results


# ---------------------------------------------------------------------------
# 41-Phoneme Prefix Beam Search
# ---------------------------------------------------------------------------

def _logaddexp(a: float, b: float) -> float:
    if a <= NEG_INF * 0.5:
        return b
    if b <= NEG_INF * 0.5:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


@dataclass
class PhonemeBeamHypothesis:
    phoneme_ids: tuple[int, ...]
    log_prob: float
    raw_sub: float
    norm_sub: float
    words_by_sil: list[tuple[int, ...]]


def phoneme_prefix_beam_search(
    log_probs: np.ndarray | Tensor,
    *,
    beam_width: int = 32,
    top_k_phones: int = 8,
    blank_skip_prob: float = 0.995,
    phone_prune_gap: float = 8.0,
    collapse_leading_sil: bool = True,
    collapse_repeated_sil: bool = True,
) -> list[PhonemeBeamHypothesis]:
    """Exact Graves/Hannun 41-phoneme CTC prefix beam search with high-blank folding."""
    arr = log_probs.detach().cpu().numpy() if isinstance(log_probs, Tensor) else np.asarray(log_probs)
    if arr.ndim != 2 or arr.shape[1] != N_VOCAB:
        raise ValueError(f"Expected (T, {N_VOCAB}) log_probs, got {arr.shape}")
    arr = arr.astype(np.float64, copy=False)
    t_len = arr.shape[0]
    blank_sum = all_blank_log_sum(arr)
    blank_skip_lp = math.log(blank_skip_prob) if blank_skip_prob < 1.0 else 0.0

    # prefix_tuple -> (p_b, p_nb)
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, NEG_INF)}

    for t in range(t_len):
        frame = arr[t]
        lp_blank = float(frame[BLANK_ID])

        if lp_blank >= blank_skip_lp:
            beams = {p: (_logaddexp(pb, pnb) + lp_blank, NEG_INF) for p, (pb, pnb) in beams.items()}
            continue

        nb_lp = frame[1:]
        k = min(top_k_phones, nb_lp.shape[0])
        top_idx = np.argpartition(nb_lp, -k)[-k:]
        max_nb = float(nb_lp[top_idx].max())
        cand_phones = [
            (int(idx) + 1, float(nb_lp[idx]))
            for idx in top_idx
            if float(nb_lp[idx]) >= max_nb - phone_prune_gap
        ]

        nxt: dict[tuple[int, ...], list[float]] = {}
        for p, (pb, pnb) in beams.items():
            p_tot = _logaddexp(pb, pnb)
            # Emit blank
            entry = nxt.get(p)
            if entry is None:
                nxt[p] = [p_tot + lp_blank, NEG_INF]
            else:
                entry[0] = _logaddexp(entry[0], p_tot + lp_blank)

            last_ph = p[-1] if p else -1
            for pid, lp_c in cand_phones:
                if pid == SIL_ID and ((collapse_leading_sil and not p) or (collapse_repeated_sil and last_ph == SIL_ID)):
                    e = nxt.get(p)
                    if e is None:
                        nxt[p] = [NEG_INF, p_tot + lp_c]
                    else:
                        e[1] = _logaddexp(e[1], p_tot + lp_c)
                    continue

                if pid == last_ph:
                    # Repeat without blank stays on p
                    e_same = nxt.get(p)
                    if e_same is None:
                        nxt[p] = [NEG_INF, pnb + lp_c]
                    else:
                        e_same[1] = _logaddexp(e_same[1], pnb + lp_c)
                    # Repeat after blank extends to p + (pid,)
                    if pb > NEG_INF * 0.5:
                        p_ext = p + (pid,)
                        e_ext = nxt.get(p_ext)
                        if e_ext is None:
                            nxt[p_ext] = [NEG_INF, pb + lp_c]
                        else:
                            e_ext[1] = _logaddexp(e_ext[1], pb + lp_c)
                else:
                    p_ext = p + (pid,)
                    e_ext = nxt.get(p_ext)
                    if e_ext is None:
                        nxt[p_ext] = [NEG_INF, p_tot + lp_c]
                    else:
                        e_ext[1] = _logaddexp(e_ext[1], p_tot + lp_c)

        ranked = sorted(nxt.items(), key=lambda kv: _logaddexp(kv[1][0], kv[1][1]), reverse=True)[:beam_width]
        beams = {p: (v[0], v[1]) for p, v in ranked}

    hyps: list[PhonemeBeamHypothesis] = []
    for p, (pb, pnb) in beams.items():
        lp = _logaddexp(pb, pnb)
        raw_sub = lp - blank_sum
        norm_sub = raw_sub / max(len(p), 1)
        hyps.append(
            PhonemeBeamHypothesis(
                phoneme_ids=p,
                log_prob=lp,
                raw_sub=raw_sub,
                norm_sub=norm_sub,
                words_by_sil=PhonemeEncoder.split_by_sil(p),
            )
        )
    hyps.sort(key=lambda h: h.log_prob, reverse=True)
    return hyps


# ---------------------------------------------------------------------------
# Phonetic Confusion Distance & CMUdict/G2P Pronunciation Trie
# ---------------------------------------------------------------------------

_VOWELS = frozenset({"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"})
_CLOSE_PAIRS = (
    ("P", "B"), ("T", "D"), ("K", "G"), ("F", "V"), ("TH", "DH"), ("S", "Z"), ("SH", "ZH"), ("CH", "JH"),
    ("S", "SH"), ("Z", "ZH"), ("T", "CH"), ("D", "JH"), ("F", "TH"), ("V", "DH"),
    ("M", "N"), ("N", "NG"), ("L", "R"), ("W", "Y"), ("HH", "F"),
    ("AA", "AO"), ("AA", "AH"), ("AO", "AH"), ("AO", "OW"), ("AE", "EH"), ("EH", "IH"),
    ("IH", "IY"), ("IH", "AH"), ("UH", "UW"), ("UH", "AH"), ("ER", "AH"), ("EY", "EH"), ("AY", "AA"), ("AW", "AA"),
)
_MANNER_GROUPS = (
    frozenset({"P", "B", "T", "D", "K", "G"}),
    frozenset({"F", "V", "TH", "DH", "S", "Z", "SH", "ZH", "HH"}),
    frozenset({"CH", "JH"}),
    frozenset({"M", "N", "NG"}),
    frozenset({"L", "R", "W", "Y"}),
)


def _build_phoneme_cost_matrix() -> np.ndarray:
    mat = np.ones((N_VOCAB, N_VOCAB), dtype=np.float32)
    np.fill_diagonal(mat, 0.0)
    for grp in (*_MANNER_GROUPS, _VOWELS):
        ids = [PHONEME_TO_ID[s] for s in grp]
        for a in ids:
            for b in ids:
                if a != b:
                    mat[a, b] = 0.75
    for s1, s2 in _CLOSE_PAIRS:
        a, b = PHONEME_TO_ID[s1], PHONEME_TO_ID[s2]
        mat[a, b] = 0.45
        mat[b, a] = 0.45
    return mat


PHONEME_COST_MATRIX = _build_phoneme_cost_matrix()


def weighted_phoneme_distance(a: Sequence[int], b: Sequence[int], *, indel_cost: float = 0.85) -> float:
    """Linguistically weighted Levenshtein distance between two phoneme-ID sequences."""
    m, n = len(a), len(b)
    if m == 0:
        return n * indel_cost
    if n == 0:
        return m * indel_cost
    prev = [j * indel_cost for j in range(n + 1)]
    cost_mat = PHONEME_COST_MATRIX
    for i in range(1, m + 1):
        ai = a[i - 1]
        cur = [i * indel_cost] + [0.0] * n
        row_cost = cost_mat[ai]
        for j in range(1, n + 1):
            sub = prev[j - 1] + float(row_cost[b[j - 1]])
            ins = cur[j - 1] + indel_cost
            dele = prev[j] + indel_cost
            best = sub if sub <= ins else ins
            cur[j] = best if best <= dele else dele
        prev = cur
    return float(prev[n])


class _TrieNode:
    __slots__ = ("node_id", "children", "words")

    def __init__(self, node_id: int):
        self.node_id = node_id
        self.children: dict[int, int] = {}
        self.words: list[str] = []


class PronunciationTrie:
    """Pronunciation prefix trie + fuzzy phonetic neighbor index (strictly public lexicons only)."""

    def __init__(self):
        self.nodes: list[_TrieNode] = [_TrieNode(0)]
        self.pron_to_words: dict[tuple[int, ...], list[str]] = defaultdict(list)
        self.word_to_prons: dict[str, list[tuple[int, ...]]] = defaultdict(list)
        self._by_len: dict[int, list[tuple[tuple[int, ...], list[str], int, int]]] = defaultdict(list)
        self._neighbor_cache: dict[tuple[tuple[int, ...], float], list[tuple[str, float, tuple[int, ...]]]] = {}
        self._index_dirty = True

    @staticmethod
    def _phone_bitmask(pt: Sequence[int]) -> tuple[int, int]:
        mask = 0
        for p in pt:
            mask |= 1 << p
        return mask, mask.bit_count()

    def add_pronunciation(self, word: str, phones: Sequence[int]) -> None:
        w = normalize(word)
        if not w or " " in w:
            return
        pt = tuple(int(p) for p in phones if 0 < int(p) < SIL_ID)
        if not pt:
            return
        cur = 0
        for p in pt:
            nxt = self.nodes[cur].children.get(p)
            if nxt is None:
                nxt = len(self.nodes)
                self.nodes.append(_TrieNode(nxt))
                self.nodes[cur].children[p] = nxt
            cur = nxt
        if w not in self.nodes[cur].words:
            self.nodes[cur].words.append(w)
        if w not in self.pron_to_words[pt]:
            self.pron_to_words[pt].append(w)
        if pt not in self.word_to_prons[w]:
            self.word_to_prons[w].append(pt)
        self._index_dirty = True

    def _rebuild_index(self) -> None:
        if not self._index_dirty:
            return
        self._by_len = defaultdict(list)
        for pt, words in self.pron_to_words.items():
            mask, n_uniq = self._phone_bitmask(pt)
            self._by_len[len(pt)].append((pt, words, mask, n_uniq))
        self._neighbor_cache.clear()
        self._index_dirty = False

    @classmethod
    def from_word_prons(cls, mapping: Mapping[str, Sequence[Sequence[int | str]]]) -> PronunciationTrie:
        trie = cls()
        for word, prons in mapping.items():
            for pron in prons:
                ids = PhonemeEncoder._coerce_phone_ids(pron)
                if ids:
                    trie.add_pronunciation(word, ids)
        trie._rebuild_index()
        return trie

    @classmethod
    def from_cmudict(
        cls,
        encoder: PhonemeEncoder | None = None,
        extra_public_words: Sequence[str] | None = None,
    ) -> PronunciationTrie:
        """Build from public CMUdict (via g2p_en) plus optional public extra words (NEVER BIT-val/test!)."""
        enc = encoder or PhonemeEncoder()
        cmu = enc.cmu
        if cmu is None:
            raise RuntimeError("CMUdict unavailable; pass an explicit mapping to PronunciationTrie.from_word_prons")
        trie = cls()
        for raw_word, prons in cmu.items():
            w = raw_word.lower().strip()
            if not re.fullmatch(r"[a-z][a-z'\-]*", w):
                continue
            for pron in prons:
                ids = PhonemeEncoder._coerce_phone_ids(pron)
                if ids:
                    trie.add_pronunciation(w, ids)
        if extra_public_words:
            for raw_word in extra_public_words:
                w = normalize(raw_word)
                if not w or " " in w or w in trie.word_to_prons:
                    continue
                ids = enc.encode_word(w)
                if ids:
                    trie.add_pronunciation(w, ids)
        trie._rebuild_index()
        return trie

    def exact_lookup(self, phones: Sequence[int]) -> list[str]:
        return list(self.pron_to_words.get(tuple(int(p) for p in phones if 0 < int(p) < SIL_ID), ()))

    def find_neighbors(
        self,
        target_phones: Sequence[int],
        *,
        top_k: int = 15,
        max_dist: float = 2.25,
        word_prior: Mapping[str, float] | None = None,
        prior_tiebreak: float = 0.03,
        indel_cost: float = 0.85,
    ) -> list[tuple[str, float, tuple[int, ...]]]:
        """Return up to `top_k` pronunciation-consistent words `(word, dist, phones)` within `max_dist`."""
        self._rebuild_index()
        tgt = tuple(int(p) for p in target_phones if 0 < int(p) < SIL_ID)
        if not tgt:
            return []
        cache_key = (tgt, round(float(max_dist), 3))
        raw_hits = self._neighbor_cache.get(cache_key)
        if raw_hits is None:
            tlen = len(tgt)
            max_len_diff = int(math.floor(max_dist / max(indel_cost, 1e-6))) + 1
            scored: dict[str, tuple[float, tuple[int, ...]]] = {}
            for w in self.pron_to_words.get(tgt, ()):
                scored[w] = (0.0, tgt)

            if max_dist > 0.0:
                tgt_mask, tgt_uniq = self._phone_bitmask(tgt)
                max_miss = int(math.floor((max_dist + 1e-6) / 0.45))
                for cand_len in range(max(1, tlen - max_len_diff), tlen + max_len_diff + 1):
                    len_lb = abs(cand_len - tlen) * indel_cost
                    if len_lb > max_dist + 1e-6:
                        continue
                    for pt, words, pt_mask, pt_uniq in self._by_len.get(cand_len, ()):
                        if pt == tgt:
                            continue
                        shared = (tgt_mask & pt_mask).bit_count()
                        if (tgt_uniq - shared) > max_miss or (pt_uniq - shared) > max_miss:
                            continue
                        d = weighted_phoneme_distance(tgt, pt, indel_cost=indel_cost)
                        if d <= max_dist + 1e-6:
                            for w in words:
                                prev = scored.get(w)
                                if prev is None or d < prev[0]:
                                    scored[w] = (d, pt)
            # Keep up to 64 closest candidates in cache so prior re-ranking stays exact & instant
            raw_hits = sorted(((w, float(d), pt) for w, (d, pt) in scored.items()), key=lambda x: (x[1], x[0]))[:64]
            if len(self._neighbor_cache) < 50_000:
                self._neighbor_cache[cache_key] = raw_hits

        if word_prior is None:
            return raw_hits[:top_k]

        ranked = sorted(
            raw_hits,
            key=lambda x: (x[1] - word_prior.get(x[0], -15.0) * prior_tiebreak, x[0]),
        )
        return ranked[:top_k]

    def find_split_neighbors(
        self,
        target_phones: Sequence[int],
        *,
        top_k: int = 8,
        max_dist: float = 1.6,
        word_prior: Mapping[str, float] | None = None,
    ) -> list[tuple[str, float]]:
        """Find 2-word splits `"w1 w2"` matching `target_phones` (recovers missing inter-word SIL)."""
        tgt = tuple(int(p) for p in target_phones if 0 < int(p) < SIL_ID)
        if len(tgt) < 4:
            return []
        best: dict[str, float] = {}
        # Fast O(1) exact split check first across all split points
        for cut in range(2, len(tgt) - 1):
            w1s = self.pron_to_words.get(tgt[:cut])
            if not w1s:
                continue
            w2s = self.pron_to_words.get(tgt[cut:])
            if not w2s:
                continue
            for w1 in w1s[:4]:
                for w2 in w2s[:4]:
                    best[f"{w1} {w2}"] = 0.0
        return sorted(best.items(), key=lambda kv: (kv[1], kv[0]))[:top_k]


# ---------------------------------------------------------------------------
# Lexicon-Constrained 41-Phoneme CTC Beam Search (Standalone Non-Whisper Decoder)
# ---------------------------------------------------------------------------

@dataclass
class WordBeamHypothesis:
    text: str
    total_score: float
    ctc_score: float
    raw_sub: float
    prior_score: float
    n_words: int


def phoneme_lexicon_beam_search(
    log_probs: np.ndarray | Tensor,
    trie: PronunciationTrie,
    *,
    beam_width: int = 32,
    top_k_phones: int = 8,
    blank_skip_prob: float = 0.995,
    phone_prune_gap: float = 7.5,
    word_bonus: float = 0.5,
    word_prior: Mapping[str, float] | None = None,
    prior_weight: float = 0.25,
    oov_prior: float = -12.0,
    max_homophones_per_node: int = 3,
) -> list[WordBeamHypothesis]:
    """Standalone non-Whisper word-level CTC prefix beam search constrained by `PronunciationTrie`.

    State = (completed_words_tuple, trie_node_id, last_emitted_phone_id) -> (p_b, p_nb, prior_sum).
    Zero autoregressive sentence grammar bias: ideal for random word lists & rare proper nouns.
    """
    arr = log_probs.detach().cpu().numpy() if isinstance(log_probs, Tensor) else np.asarray(log_probs)
    if arr.ndim != 2 or arr.shape[1] != N_VOCAB:
        raise ValueError(f"Expected (T, {N_VOCAB}) log_probs, got {arr.shape}")
    arr = arr.astype(np.float64, copy=False)
    t_len = arr.shape[0]
    blank_sum = all_blank_log_sum(arr)
    blank_skip_lp = math.log(blank_skip_prob) if blank_skip_prob < 1.0 else 0.0
    nodes = trie.nodes

    # Cache top homophones per trie node (ranked by word_prior if given)
    node_words_cache: dict[int, list[tuple[str, float]]] = {}

    def get_node_words(nid: int) -> list[tuple[str, float]]:
        cached = node_words_cache.get(nid)
        if cached is not None:
            return cached
        ws = nodes[nid].words
        if not ws:
            node_words_cache[nid] = []
            return []
        if word_prior is not None:
            pairs = sorted(((w, float(word_prior.get(w, oov_prior))) for w in ws), key=lambda x: (-x[1], x[0]))
        else:
            pairs = [(w, 0.0) for w in ws]
        res = pairs[:max_homophones_per_node]
        node_words_cache[nid] = res
        return res

    # Key: (words_tuple, node_id, last_phone) -> [pb, pnb, prior_sum]
    StateKey = tuple[tuple[str, ...], int, int]
    beams: dict[StateKey, tuple[float, float, float]] = {((), 0, -1): (0.0, NEG_INF, 0.0)}

    def state_rank(key: StateKey, val: tuple[float, float, float]) -> float:
        pb, pnb, pr = val
        return _logaddexp(pb, pnb) + prior_weight * pr + word_bonus * len(key[0])

    for t in range(t_len):
        frame = arr[t]
        lp_blank = float(frame[BLANK_ID])

        if lp_blank >= blank_skip_lp:
            beams = {k: (_logaddexp(pb, pnb) + lp_blank, NEG_INF, pr) for k, (pb, pnb, pr) in beams.items()}
            continue

        nb_lp = frame[1:]
        k_top = min(top_k_phones, nb_lp.shape[0])
        top_idx = np.argpartition(nb_lp, -k_top)[-k_top:]
        max_nb = float(nb_lp[top_idx].max())
        cand_phones = [
            (int(idx) + 1, float(nb_lp[idx]))
            for idx in top_idx
            if float(nb_lp[idx]) >= max_nb - phone_prune_gap
        ]

        nxt: dict[StateKey, list[float]] = {}

        def add_mass(key: StateKey, is_blank: bool, mass: float, pr: float) -> None:
            e = nxt.get(key)
            if e is None:
                nxt[key] = [mass, NEG_INF, pr] if is_blank else [NEG_INF, mass, pr]
            else:
                if is_blank:
                    e[0] = _logaddexp(e[0], mass)
                else:
                    e[1] = _logaddexp(e[1], mass)

        for (words, nid, last_ph), (pb, pnb, pr) in beams.items():
            p_tot = _logaddexp(pb, pnb)
            # 1. Emit blank -> stays in exact same state
            add_mass((words, nid, last_ph), True, p_tot + lp_blank, pr)

            node = nodes[nid]
            for pid, lp_c in cand_phones:
                if pid == SIL_ID:
                    if nid == 0:
                        # Leading or repeated SIL stays at root
                        add_mass((words, 0, SIL_ID), False, p_tot + lp_c, pr)
                    else:
                        # Complete word if node is terminal
                        term = get_node_words(nid)
                        if term:
                            for w, w_pr in term:
                                add_mass((words + (w,), 0, SIL_ID), False, p_tot + lp_c, pr + w_pr)
                    continue

                # Non-SIL phoneme pid in 1..39
                if pid == last_ph and nid != 0:
                    # Repeat same phoneme without blank -> stays on current state
                    if pnb > NEG_INF * 0.5:
                        add_mass((words, nid, last_ph), False, pnb + lp_c, pr)
                    # Repeat after blank -> follow trie edge if exists
                    if pb > NEG_INF * 0.5:
                        child = node.children.get(pid)
                        if child is not None:
                            add_mass((words, child, pid), False, pb + lp_c, pr)
                else:
                    child = node.children.get(pid)
                    if child is not None:
                        add_mass((words, child, pid), False, p_tot + lp_c, pr)

        ranked = sorted(
            nxt.items(),
            key=lambda kv: state_rank(kv[0], (kv[1][0], kv[1][1], kv[1][2])),
            reverse=True,
        )[:beam_width]
        beams = {k: (v[0], v[1], v[2]) for k, v in ranked}

    # Finalize: merge states producing the same text (also allow terminal word without trailing SIL)
    merged: dict[str, tuple[float, float]] = {}
    for (words, nid, _), (pb, pnb, pr) in beams.items():
        ctc = _logaddexp(pb, pnb)
        if nid == 0:
            txt = " ".join(words)
            prev = merged.get(txt)
            merged[txt] = (ctc, pr) if prev is None else (_logaddexp(prev[0], ctc), max(prev[1], pr))
        else:
            for w, w_pr in get_node_words(nid):
                txt = " ".join(words + (w,))
                prev = merged.get(txt)
                merged[txt] = (ctc, pr + w_pr) if prev is None else (_logaddexp(prev[0], ctc), max(prev[1], pr + w_pr))

    out: list[WordBeamHypothesis] = []
    for txt, (ctc, pr) in merged.items():
        if not txt:
            continue
        nw = len(txt.split())
        tot = ctc + prior_weight * pr + word_bonus * nw
        out.append(
            WordBeamHypothesis(
                text=txt,
                total_score=tot,
                ctc_score=ctc,
                raw_sub=ctc - blank_sum,
                prior_score=pr,
                n_words=nw,
            )
        )
    out.sort(key=lambda h: h.total_score, reverse=True)
    return out


# ---------------------------------------------------------------------------
# Reference-Free Phoneme-Anchored Span Alignment & Repair
# ---------------------------------------------------------------------------

@dataclass
class WordFrameSpan:
    word_idx: int
    word: str
    phone_ids: tuple[int, ...]
    frame_start: int
    frame_end: int  # half-open [frame_start, frame_end)
    greedy_local_phones: tuple[int, ...]
    local_phone_edits: int
    local_phone_edit_rate: float


@dataclass
class UncertainSpan:
    word_start: int
    word_end: int  # half-open word indices in top-1 hypothesis
    words: tuple[str, ...]
    frame_start: int
    frame_end: int
    agreement: float
    phone_edit_rate: float
    phone_edits: int
    reason: str


def align_hypothesis_word_frames(
    log_probs: np.ndarray | Tensor,
    text: str,
    encoder: PhonemeEncoder,
) -> list[WordFrameSpan]:
    """Align a candidate hypothesis's words to CTC frames strictly without any reference text."""
    arr = log_probs.detach().cpu().numpy() if isinstance(log_probs, Tensor) else np.asarray(log_probs)
    arr = arr.astype(np.float64, copy=False)
    t_len = arr.shape[0]
    words, seq, spans = encoder.encode_words_with_spans(text)
    if not words or not seq:
        return []

    states = ctc_viterbi(arr, seq, blank=BLANK_ID)
    greedy_full = greedy_decode_phonemes(arr)[0]

    if states is None:
        # Uniform fallback if utterance is unusually short for the hypothesis
        edges = np.linspace(0, t_len, len(words) + 1).astype(int)
        out: list[WordFrameSpan] = []
        for idx, (w, (lo, hi)) in enumerate(zip(words, spans, strict=True)):
            w_phones = tuple(seq[lo:hi])
            f0, f1 = int(edges[idx]), max(int(edges[idx]) + 1, int(edges[idx + 1]))
            loc_g = tuple(p for p in greedy_decode_phonemes(arr[f0:f1])[0] if 0 < p < SIL_ID)
            ed = edit_distance(w_phones, loc_g)
            out.append(WordFrameSpan(idx, w, w_phones, f0, f1, loc_g, ed, ed / max(len(w_phones), 1)))
        return out

    # Map each extended label token j -> active frames (states == 2*j + 1)
    n_tok = len(seq)
    tok_first = np.full(n_tok, -1, dtype=np.int64)
    tok_last = np.full(n_tok, -1, dtype=np.int64)
    for t_i, s in enumerate(states.tolist()):
        if s % 2 == 1:
            j = (s - 1) // 2
            if tok_first[j] == -1:
                tok_first[j] = t_i
            tok_last[j] = t_i

    # Compute per-word frame intervals [f0, f1)
    raw_bounds: list[tuple[int, int]] = []
    for lo, hi in spans:
        f0 = int(tok_first[lo])
        f1 = int(tok_last[hi - 1]) + 1
        raw_bounds.append((max(0, f0), min(t_len, max(f0 + 1, f1))))

    # Expand halfway into inter-word SIL gaps so local CTC slice captures boundary phonemes
    out = []
    for idx, (w, (lo, hi)) in enumerate(zip(words, spans, strict=True)):
        f0, f1 = raw_bounds[idx]
        left_bound = (raw_bounds[idx - 1][1] + f0) // 2 if idx > 0 else max(0, f0 - 2)
        right_bound = (f1 + raw_bounds[idx + 1][0]) // 2 if idx + 1 < len(words) else min(t_len, f1 + 2)
        left_bound = min(left_bound, f0)
        right_bound = max(right_bound, f1)

        w_phones = tuple(seq[lo:hi])
        loc_g = tuple(p for p in greedy_decode_phonemes(arr[left_bound:right_bound])[0] if 0 < p < SIL_ID)
        ed = edit_distance(w_phones, loc_g)
        out.append(
            WordFrameSpan(
                word_idx=idx,
                word=w,
                phone_ids=w_phones,
                frame_start=int(left_bound),
                frame_end=int(right_bound),
                greedy_local_phones=loc_g,
                local_phone_edits=int(ed),
                local_phone_edit_rate=float(ed / max(len(w_phones), 1)),
            )
        )
    return out


def compute_nbest_word_agreement(
    candidates: Sequence[tuple[str, float]],
    *,
    top_k: int = 12,
    temperature: float = 1.0,
) -> tuple[list[str], list[float]]:
    """Compute posterior agreement of each word in top-1 candidate against top-K N-best candidates.

    Strictly reference-free: uses only candidate strings and their scalar model scores.
    """
    if not candidates:
        return [], []
    ranked = sorted(candidates, key=lambda x: x[1], reverse=True)[:top_k]
    top_words = normalize(ranked[0][0]).split()
    if not top_words:
        return [], []
    max_s = ranked[0][1]
    weights = [math.exp(max(-60.0, (s - max_s) / max(temperature, 1e-6))) for _, s in ranked]
    total_w = sum(weights)
    probs = [w / total_w for w in weights]

    agree = [0.0] * len(top_words)
    for (cand_text, _), p in zip(ranked, probs, strict=True):
        c_words = normalize(cand_text).split()
        for r_idx, h_idx in aligned_indices(top_words, c_words):
            if r_idx is not None and h_idx is not None and top_words[r_idx] == c_words[h_idx]:
                agree[r_idx] += p
    return top_words, agree


def detect_uncertain_spans(
    log_probs: np.ndarray | Tensor,
    candidates: Sequence[tuple[str, float]],
    encoder: PhonemeEncoder,
    *,
    agreement_thresh: float = 0.85,
    phone_edit_thresh: float = 0.25,
    min_phone_edits: int = 1,
    top_k_agreement: int = 12,
    max_spans: int = 5,
) -> list[UncertainSpan]:
    """Detect uncertain or CTC-mismatched spans strictly without reference text."""
    if not candidates:
        return []
    ranked = sorted(candidates, key=lambda x: x[1], reverse=True)
    top_text = normalize(ranked[0][0])
    top_words, agree = compute_nbest_word_agreement(ranked, top_k=top_k_agreement)
    if not top_words:
        return []

    word_frames = align_hypothesis_word_frames(log_probs, top_text, encoder)
    # Match word_frames to top_words (encode_words_with_spans uses [a-z0-9']+ so lengths match normalized words)
    if len(word_frames) != len(top_words):
        t_len = int(log_probs.shape[0])
        edges = np.linspace(0, t_len, len(top_words) + 1).astype(int)
        wf_map = {
            i: WordFrameSpan(
                i, top_words[i], encoder.encode_word(top_words[i]), int(edges[i]), max(int(edges[i]) + 1, int(edges[i + 1])), (), 0, 0.0
            )
            for i in range(len(top_words))
        }
    else:
        wf_map = {wf.word_idx: wf for wf in word_frames}

    flagged: list[UncertainSpan] = []
    for i, w in enumerate(top_words):
        wf = wf_map[i]
        ag = float(agree[i])
        low_agree = ag < agreement_thresh
        ctc_mismatch = (wf.local_phone_edits >= min_phone_edits) and (wf.local_phone_edit_rate >= phone_edit_thresh)
        if low_agree or ctc_mismatch:
            reason = "both" if (low_agree and ctc_mismatch) else ("nbest_disagreement" if low_agree else "ctc_mismatch")
            flagged.append(
                UncertainSpan(
                    word_start=i,
                    word_end=i + 1,
                    words=(w,),
                    frame_start=wf.frame_start,
                    frame_end=wf.frame_end,
                    agreement=ag,
                    phone_edit_rate=wf.local_phone_edit_rate,
                    phone_edits=wf.local_phone_edits,
                    reason=reason,
                )
            )

    # Also consider adjacent 2-word spans when either word is flagged (recovers split/compound words)
    flagged_indices = {s.word_start for s in flagged}
    pair_spans: list[UncertainSpan] = []
    for i in range(len(top_words) - 1):
        if i in flagged_indices and (i + 1) in flagged_indices:
            wf1, wf2 = wf_map[i], wf_map[i + 1]
            pair_spans.append(
                UncertainSpan(
                    word_start=i,
                    word_end=i + 2,
                    words=(top_words[i], top_words[i + 1]),
                    frame_start=wf1.frame_start,
                    frame_end=wf2.frame_end,
                    agreement=min(agree[i], agree[i + 1]),
                    phone_edit_rate=max(wf1.local_phone_edit_rate, wf2.local_phone_edit_rate),
                    phone_edits=wf1.local_phone_edits + wf2.local_phone_edits,
                    reason="adjacent_pair",
                )
            )

    all_spans = flagged + pair_spans
    # Prioritize highest combined uncertainty (CTC mismatch + N-best disagreement)
    all_spans.sort(key=lambda s: (-(s.phone_edit_rate + (1.0 - s.agreement)), s.word_start, s.word_end))
    return all_spans[:max_spans]


def propose_span_repairs(
    log_probs: np.ndarray | Tensor,
    candidates: Sequence[tuple[str, float]],
    encoder: PhonemeEncoder,
    trie: PronunciationTrie,
    *,
    word_prior: Mapping[str, float] | None = None,
    agreement_thresh: float = 0.85,
    phone_edit_thresh: float = 0.25,
    min_phone_edits: int = 1,
    max_spans_per_trial: int = 4,
    local_beam_width: int = 12,
    neighbors_per_phone_seq: int = 12,
    max_phonetic_dist: float = 2.0,
    max_proposals_per_trial: int = 24,
    pad_frames: int = 2,
    include_lexicon_beam: bool = True,
    lexicon_beam_width: int = 24,
    lexicon_top_k: int = 6,
) -> dict:
    """Propose and exact-CTC-score localized phoneme-anchored span repairs (strictly zero reference access).

    Returns a dictionary containing:
      - `base_text`: top-1 normalized baseline hypothesis
      - `base_ctc`: exact blank-subtracted CTC score dict for `base_text`
      - `flagged_spans`: list of serialized UncertainSpan dicts
      - `proposals`: sorted list of dicts `{text, is_novel, source, raw_sub, norm_sub, log_lik, delta_raw_sub}`
    """
    arr = log_probs.detach().cpu().numpy() if isinstance(log_probs, Tensor) else np.asarray(log_probs)
    arr = arr.astype(np.float32, copy=False)
    t_len = arr.shape[0]
    if not candidates:
        return {"base_text": "", "base_ctc": None, "flagged_spans": [], "proposals": []}

    ranked = sorted(candidates, key=lambda x: x[1], reverse=True)
    base_text = normalize(ranked[0][0])
    base_words = base_text.split()
    existing_norm = {normalize(c[0]) for c in candidates}

    spans = detect_uncertain_spans(
        arr,
        ranked,
        encoder,
        agreement_thresh=agreement_thresh,
        phone_edit_thresh=phone_edit_thresh,
        min_phone_edits=min_phone_edits,
        max_spans=max_spans_per_trial,
    )

    # Collect candidate replacement sentences -> provenance source tag
    proposal_sources: dict[str, str] = {}

    for sp in spans:
        f0 = max(0, sp.frame_start - pad_frames)
        f1 = min(t_len, sp.frame_end + pad_frames)
        if f1 <= f0:
            continue
        local_slice = arr[f0:f1]
        local_beams = phoneme_prefix_beam_search(local_slice, beam_width=local_beam_width, top_k_phones=8)

        # Gather unique non-SIL local phoneme strings
        seen_phone_seqs: list[tuple[int, ...]] = []
        seen_set: set[tuple[int, ...]] = set()
        for bh in local_beams[:6]:
            # Both concatenated non-SIL phones (single/compound word) and SIL-separated words
            flat_p = tuple(p for p in bh.phoneme_ids if 0 < p < SIL_ID)
            if flat_p and flat_p not in seen_set:
                seen_set.add(flat_p)
                seen_phone_seqs.append(flat_p)
            for wp in bh.words_by_sil:
                if wp and wp not in seen_set:
                    seen_set.add(wp)
                    seen_phone_seqs.append(wp)

        replacements: list[str] = []
        for pseq in seen_phone_seqs:
            for w, _dist, _pt in trie.find_neighbors(
                pseq, top_k=neighbors_per_phone_seq, max_dist=max_phonetic_dist, word_prior=word_prior
            ):
                replacements.append(w)
            # Also allow 2-word split replacements (e.g., "ash trays", "thunder storm")
            if len(pseq) >= 4:
                for phrase, _dist in trie.find_split_neighbors(
                    pseq, top_k=4, max_dist=min(1.5, max_phonetic_dist), word_prior=word_prior
                ):
                    replacements.append(phrase)

        # Also check compound join if span has 2 words
        if sp.word_end - sp.word_start == 2:
            joined = "".join(sp.words)
            if joined in trie.word_to_prons:
                replacements.append(joined)

        left_ctx = base_words[: sp.word_start]
        right_ctx = base_words[sp.word_end :]
        for rep in dict.fromkeys(replacements):
            cand_sentence = normalize(" ".join([*left_ctx, rep, *right_ctx]))
            if cand_sentence and cand_sentence != base_text and cand_sentence not in proposal_sources:
                proposal_sources[cand_sentence] = f"span_{sp.word_start}_{sp.word_end}_{sp.reason}"

    if include_lexicon_beam:
        lex_hyps = phoneme_lexicon_beam_search(
            arr,
            trie,
            beam_width=lexicon_beam_width,
            word_prior=word_prior,
        )
        for lh in lex_hyps[:lexicon_top_k]:
            cand_sentence = normalize(lh.text)
            if cand_sentence and cand_sentence != base_text and cand_sentence not in proposal_sources:
                proposal_sources[cand_sentence] = "lexicon_beam"

    # Exact full-utterance blank-subtracted CTC scoring on [base_text] + all proposals
    prop_texts = list(proposal_sources.keys())
    all_to_score = [base_text, *prop_texts]
    ctc_scores = score_candidates_ctc(arr, all_to_score, encoder)
    base_ctc = ctc_scores[0]
    base_raw = float(base_ctc["raw_sub"])

    scored_props: list[dict] = []
    for txt, sc in zip(prop_texts, ctc_scores[1:], strict=True):
        if not sc["valid"]:
            continue
        scored_props.append(
            {
                "text": txt,
                "is_novel": txt not in existing_norm,
                "source": proposal_sources[txt],
                "raw_sub": float(sc["raw_sub"]),
                "norm_sub": float(sc["norm_sub"]),
                "log_lik": float(sc["log_lik"]),
                "delta_raw_sub": float(sc["raw_sub"] - base_raw),
                "n_units": int(sc["n_units"]),
            }
        )

    # Sort primarily by full-utterance blank-subtracted CTC score (higher = stronger neural support)
    scored_props.sort(key=lambda r: (-r["raw_sub"], r["text"]))
    scored_props = scored_props[:max_proposals_per_trial]

    return {
        "base_text": base_text,
        "base_ctc": base_ctc,
        "flagged_spans": [
            {
                "word_start": s.word_start,
                "word_end": s.word_end,
                "words": list(s.words),
                "frame_start": s.frame_start,
                "frame_end": s.frame_end,
                "agreement": round(s.agreement, 4),
                "phone_edit_rate": round(s.phone_edit_rate, 4),
                "phone_edits": s.phone_edits,
                "reason": s.reason,
            }
            for s in spans
        ],
        "proposals": scored_props,
    }


def trial_fingerprint(spikes: np.ndarray | Tensor) -> str:
    arr = spikes.detach().cpu().numpy() if isinstance(spikes, Tensor) else np.asarray(spikes)
    return hashlib.sha256(np.ascontiguousarray(arr, dtype="<f4").tobytes()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Track 4.4 Unsupervised Shrinkage Moment Matching (applied before model.day_input)
# ---------------------------------------------------------------------------

def compute_frame_moments(trials: Sequence[Tensor]) -> tuple[Tensor, Tensor]:
    """Compute per-channel mean and population std across a list of [T, C] neural tensors."""
    if not trials:
        raise ValueError("Expected at least one neural trial tensor")
    cat = torch.cat([t.detach().to(dtype=torch.float64, device="cpu") for t in trials], dim=0)
    mean = cat.mean(dim=0)
    var = cat.var(dim=0, unbiased=False).clamp_min(0.0)
    return mean.to(torch.float32), var.sqrt().to(torch.float32)


def compute_shrinkage_affine(
    source_mean: Tensor,
    source_std: Tensor,
    ref_mean: Tensor,
    ref_std: Tensor,
    alpha: float,
) -> tuple[Tensor, Tensor]:
    """Closed-form shrinkage moment-matching affine (gain, bias) matching Track 4.4 bit-for-bit."""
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
    raw: Tensor,
    source_mean: Tensor,
    source_std: Tensor,
    ref_mean: Tensor,
    ref_std: Tensor,
    alpha: float,
) -> Tensor:
    """Apply closed-form shrinkage moment matching to a single [T, C] neural trial tensor."""
    gain, bias = compute_shrinkage_affine(source_mean, source_std, ref_mean, ref_std, alpha)
    dt = torch.float64 if raw.dtype == torch.float64 else torch.float32
    y = raw.to(dt) * gain.to(device=raw.device, dtype=dt) + bias.to(device=raw.device, dtype=dt)
    return y.to(raw.dtype)


def adapt_days39_44_trials(
    trials: Sequence[Tensor],
    days: Sequence[int],
    blocks: Sequence[int],
    phys_trials: Sequence[int],
    train_moments_by_day: Mapping[int, tuple[Tensor, Tensor]],
    *,
    mode: str = "none",
    alpha: float = 0.75,
    min_day: int = 39,
) -> list[Tensor]:
    """Apply Track 4.4 shrinkage moment matching (strictly unlabeled, before `model.day_input`) on days >= `min_day`.

    - `mode="none"`: returns raw trials unchanged.
    - `mode="offline"`: per-block unlabeled target moments (fallback to day-level if a block has < 3 trials).
    - `mode="causal"`: chronologically ordered by `(block, phys_trial, idx)`; trial `t` uses ONLY strictly
      past unlabeled trials `0..t-1` in the same block (`alpha=0` identity on first trial in each block).
    """
    if mode not in ("none", "causal", "offline"):
        raise ValueError(f"Unsupported adapt mode {mode!r} (expected none, causal, offline)")
    out = [t for t in trials]
    if mode == "none":
        return out

    by_day: dict[int, list[int]] = defaultdict(list)
    for idx, d in enumerate(days):
        di = int(d)
        if di >= min_day and di in train_moments_by_day:
            by_day[di].append(idx)

    for d, idxs in by_day.items():
        ref_mean, ref_std = train_moments_by_day[d]
        ordered = sorted(idxs, key=lambda idx: (int(blocks[idx]), int(phys_trials[idx]), int(idx)))
        if mode == "offline":
            by_blk: dict[int, list[int]] = defaultdict(list)
            for idx in ordered:
                by_blk[int(blocks[idx])].append(idx)
            day_mean, day_std = compute_frame_moments([trials[idx] for idx in ordered])
            for b_idxs in by_blk.values():
                if len(b_idxs) >= 3:
                    src_mean, src_std = compute_frame_moments([trials[idx] for idx in b_idxs])
                else:
                    src_mean, src_std = day_mean, day_std
                for idx in b_idxs:
                    out[idx] = transform_with_shrinkage_moments(trials[idx], src_mean, src_std, ref_mean, ref_std, alpha)
        else:
            past_by_blk: dict[int, list[Tensor]] = defaultdict(list)
            for idx in ordered:
                blk = int(blocks[idx])
                past = past_by_blk[blk]
                if past:
                    src_mean, src_std = compute_frame_moments(past)
                    out[idx] = transform_with_shrinkage_moments(trials[idx], src_mean, src_std, ref_mean, ref_std, alpha)
                past.append(trials[idx])
    return out
