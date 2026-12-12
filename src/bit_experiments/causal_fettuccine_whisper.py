"""Strictly causal FETTUCCINE-Whisper with block-causal U-Net, dynamic encoder, and aux char-CTC.

Eliminates all six acausal leaks of FETTUCCINE-Whisper while preserving WhisperDecoder frozen
and adapter.* / LoRA state_dict compatibility:
1. Causal 7-tap half-Gaussian smoothing and nonnegative causal delay jitter in Table 11 augment.
2. Per-frame ChannelGroupNorm (fp32 across channels only, zero cross-time statistics).
3. Block-causal 4-level U-Net (CausalConv1d, quantum = 16 bins = 320 ms) with strict quantum checks.
4. Dynamic-length block-causal WhisperEncoder (no 1500-bin zero padding; transformers 4.48 & 5.20).
5. Layer-level cross-attention mask injection on decoder.layers[l].encoder_attn.
6. Extended frozen analytic sinusoids (max_source_positions=2560, dynamic extension beyond) with
   zero window offset.
"""
from __future__ import annotations

import inspect
import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F
from transformers import WhisperForConditionalGeneration, WhisperTokenizerFast
from transformers.modeling_outputs import BaseModelOutput

from .fettuccine_data import clean_param_name, load_tokenizer, read_run_info
from .fettuccine_streaming import DEFAULT_WHISPER_BASE_EN_ALIGN_HEADS
from .fettuccine_whisper import (
    AUTO_AUGMENT,
    FINETUNES,
    WIDTHS,
    FettuccineTable11Augment,
    InputRecalibration,
    LoRAProjection,
)
from .textmetrics import normalize

QUANTUM_BINS = 16
CTC_BLANK_ID = 0
CTC_SPACE_ID = 1
CTC_VOCAB_SIZE = 28
WHISPER_WAIT_ID = 50361
VALID_LOOKAHEAD_BINS = (0, 16, 32, 64, None)
V2_NEURAL_BINS = 1488
FRAME_CAUSAL_MODES = ("frame_ln", "frame_ln_stationary", "ema_group_unet")
ARCHITECTURE_DEFAULTS = {
    "prefix_sink_bins": 0,
    "unet_causal_mode": "frame",
    "lora_rank": 8,
    "lora_targets": "attn",
    "lora_dropout": 0.25,
    "unfreeze_encoder_ln": False,
    "ctc_tap": "encoder",
}
# Omit disabled additions from legacy manifests so exact resume checks still match.
V2D_DEFAULTS = {
    "causal_norm_tau_bins": 32.0,
    "causal_input_center_tau_bins": 0.0,
    "unet_max_downsample_levels": 4,
    "lora_ffn_rank": None,
    "aux_phoneme_ctc_weight": 0.0,
    "dual_mask_bidir_prob": 0.0,
    "day_input_mode": "none",
    "day_identity_dropout": 0.0,
    "dataset_preset": None,
    "encoder_dropout": 0.0,
    "encoder_layerdrop": 0.0,
    "rezero_masks_after_day_input": False,
    "inter_ctc_layer": 0,
    "inter_ctc_weight": 0.0,
    "neural_entry_mode": "double_gelu",
}


def architecture_options(config):
    options = {key: config.get(key, default) for key, default in ARCHITECTURE_DEFAULTS.items()}
    if options.get("lora_targets") == "attn_mlp":
        options["lora_targets"] = "attn_ffn"
    options.update({k: config[k] for k, v in V2D_DEFAULTS.items() if config.get(k, v) != v})
    return options


def whisper_sinusoids(length: int, channels: int, max_timescale: float = 10000.0) -> torch.Tensor:
    """Analytic sinusoidal positional embeddings matching HF WhisperEncoder.embed_positions."""
    if length < 0:
        raise ValueError(f"length must be non-negative, got {length}")
    if channels <= 0 or channels % 2 != 0:
        raise ValueError(f"channels must be a positive even integer, got {channels}")
    half = channels // 2
    if half == 1:
        inv_timescales = torch.ones(1, dtype=torch.float32)
    else:
        log_timescale_increment = math.log(max_timescale) / (half - 1)
        inv_timescales = torch.exp(-log_timescale_increment * torch.arange(half, dtype=torch.float32))
    scaled_time = torch.arange(length, dtype=torch.float32).view(-1, 1) * inv_timescales.view(1, -1)
    return torch.cat([scaled_time.sin(), scaled_time.cos()], dim=1)


def encode_ctc_words(sentence: str) -> tuple[list[int], list[int]]:
    """Map a transcript to 28-char CTC IDs and word-owner indices, preserving normalized word count.

    Vocab: 0='<blank>', 1=' ', 2..27='a'..'z'.
    Contractions/hyphens are stripped within each textmetrics.normalize(sentence).split() word
    (e.g. "don't" -> "dont"), inserting CTC_SPACE_ID (owner=-1) between words.
    """
    words = normalize(sentence).split()
    ids: list[int] = []
    owners: list[int] = []
    for w_idx, word in enumerate(words):
        letters = [ch for ch in word if "a" <= ch <= "z"]
        if not letters:
            continue
        if ids:
            ids.append(CTC_SPACE_ID)
            owners.append(-1)
        ids.extend(ord(ch) - ord("a") + 2 for ch in letters)
        owners.extend([w_idx] * len(letters))
    return ids, owners


def encode_ctc_text(sentence: str) -> list[int]:
    """Map a transcript to 28-char CTC IDs via contraction-safe word-preserving encoding."""
    return encode_ctc_words(sentence)[0]


def _ctc_prefix_and_full_logprobs(
    frames: torch.Tensor, targets: list[list[int]]
) -> tuple[list[float], list[float]]:
    """Compute exact monotonic CTC prefix forward log-prob and full-utterance CTC log-prob over frames [T, V]."""
    n_cand = len(targets)
    if n_cand == 0:
        return [], []
    t_steps = int(frames.size(0))
    if t_steps == 0:
        partials = [0.0 if len(t) == 0 else -math.inf for t in targets]
        completes = [0.0 if len(t) == 0 else -math.inf for t in targets]
        return partials, completes

    blank_sum = float(frames[:, CTC_BLANK_ID].sum().item())
    partials = [0.0] * n_cand
    completes = [blank_sum] * n_cand
    act_indices = [i for i, t in enumerate(targets) if len(t) > 0]
    if not act_indices:
        return partials, completes

    dev = frames.device
    act_targets = [targets[i] for i in act_indices]
    lengths_list = [len(t) for t in act_targets]
    b_act = len(act_targets)
    l_max = max(lengths_list)
    lengths = torch.tensor(lengths_list, dtype=torch.long, device=dev)
    last_idx = (lengths - 1).unsqueeze(1)
    end_pos = lengths.unsqueeze(1)
    padded = torch.zeros((b_act, l_max), dtype=torch.long, device=dev)
    for row_i, seq in enumerate(act_targets):
        padded[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)

    same_prev = torch.zeros((b_act, l_max), dtype=torch.bool, device=dev)
    if l_max > 1:
        same_prev[:, 1:] = padded[:, 1:] == padded[:, :-1]

    emit_lp = frames[:, padded]  # [T, B_act, L_max]
    blank_lp = frames[:, CTC_BLANK_ID]  # [T]
    neg_inf = -torch.inf

    b_prev = torch.full((b_act, l_max + 1), neg_inf, dtype=torch.float32, device=dev)
    n_prev = torch.full((b_act, l_max + 1), neg_inf, dtype=torch.float32, device=dev)
    b_prev[:, 0] = blank_lp[0]
    n_prev[:, 1] = emit_lp[0, :, 0]
    neg_inf_vec = torch.full((b_act,), neg_inf, dtype=torch.float32, device=dev)
    newly_done = [torch.where(lengths == 1, emit_lp[0, :, 0], neg_inf_vec)]

    for t in range(1, t_steps):
        prev_both = torch.logaddexp(b_prev, n_prev)
        enter = torch.where(same_prev, b_prev[:, :-1], prev_both[:, :-1])
        e_lp = emit_lp[t]
        newly_done.append((enter + e_lp).gather(1, last_idx).squeeze(1))
        n_next_body = torch.logaddexp(n_prev[:, 1:], enter) + e_lp
        b_next_0 = b_prev[:, :1] + blank_lp[t]
        b_next_body = prev_both[:, 1:] + blank_lp[t]
        b_prev = torch.cat((b_next_0, b_next_body), dim=1)
        n_prev = F.pad(n_next_body, (1, 0), value=neg_inf)

    prefix_lp = torch.stack(newly_done, dim=0).logsumexp(dim=0).tolist()
    full_lp = torch.logaddexp(b_prev.gather(1, end_pos), n_prev.gather(1, end_pos)).squeeze(1).tolist()
    for idx, p_val, c_val in zip(act_indices, prefix_lp, full_lp, strict=True):
        partials[idx] = float(p_val)
        completes[idx] = float(c_val)
    return partials, completes


class PrefixBeamScorer:
    """Character CTC forward scores on a single arrived neural prefix."""

    def __init__(self, tokenizer, log_probs, ctc_weight, lexicon, lexicon_penalty, mode="legacy"):
        self.tokenizer = tokenizer
        self.ctc_weight = ctc_weight
        self.lexicon = lexicon
        self.lexicon_penalty = lexicon_penalty
        self.frames = None
        if mode not in ("legacy", "unnorm"):
            raise ValueError("Unknown CTC prefix scorer mode")
        self.mode = mode
        if ctc_weight and mode == "unnorm":
            self.frames = log_probs.float().clamp_min(-30.)
        elif ctc_weight:
            # A high-blank run still separates repeated letters. Represent each
            # run by one forced blank and keep all other frame distributions.
            high_blank = log_probs[:, CTC_BLANK_ID] > math.log(.99)
            first = high_blank & ~F.pad(high_blank[:-1], (1, 0), value=False)
            self.frames = log_probs[~high_blank | first].clone().float()
            forced = self.frames[:, CTC_BLANK_ID] > math.log(.99)
            self.frames[forced] = -torch.inf
            self.frames[forced, CTC_BLANK_ID] = 0
        self.cache = {}

    def score(self, paths, *, terminal):
        missing = list(dict.fromkeys(path for path in paths if path not in self.cache))
        if missing:
            words = [normalize(self.tokenizer.decode(list(p), skip_special_tokens=True)).split() for p in missing]
            partial_bonuses = [0.] * len(missing)
            complete_bonuses = [0.] * len(missing)
            if self.ctc_weight:
                targets = [encode_ctc_text(" ".join(w)) for w in words]
                prefix_lps, full_lps = _ctc_prefix_and_full_logprobs(self.frames, targets)
                partial_bonuses = [
                    float(self.ctc_weight) * plp / (max(1, len(t)) if self.mode == "legacy" else 1)
                    for plp, t in zip(prefix_lps, targets, strict=True)
                ]
                complete_bonuses = [
                    float(self.ctc_weight) * flp / (max(1, len(t)) if self.mode == "legacy" else 1)
                    for flp, t in zip(full_lps, targets, strict=True)
                ]
            for path, ws, p_bonus, c_bonus in zip(missing, words, partial_bonuses, complete_bonuses, strict=True):
                partial, complete = p_bonus, c_bonus
                if self.lexicon_penalty and ws:
                    prefix_pen = self.lexicon_penalty * sum(w not in self.lexicon for w in ws[:-1])
                    partial -= prefix_pen
                    complete -= prefix_pen + self.lexicon_penalty * (ws[-1] not in self.lexicon)
                self.cache[path] = (partial, complete)
        return [self.cache[path][int(terminal)] for path in paths]


def _build_learned_parameters(raw_model) -> tuple[tuple[str, nn.Parameter], ...]:
    entries: list[tuple[str, nn.Parameter]] = []
    for raw_name, param in raw_model.named_parameters():
        name = clean_param_name(raw_name)
        if (
            name.startswith(("adapter.", "ctc_head.", "phoneme_ctc_head.", "inter_ctc_head.", "mode_embedding.", "day_input."))
            or name.endswith((".a.weight", ".b.weight"))
            or name == "prefix_sink"
            or (
                raw_model.unfreeze_encoder_ln
                and name.startswith("whisper.model.encoder.")
                and "_norm." in name
            )
        ):
            entries.append((name, param))
    return tuple(entries)


def learned_parameters(model) -> tuple[tuple[str, nn.Parameter], ...]:
    raw_model = getattr(model, "_orig_mod", model)
    anchor = getattr(getattr(raw_model, "adapter", None), "project", None)
    anchor_w = getattr(anchor, "weight", None)
    unfreeze = bool(getattr(raw_model, "unfreeze_encoder_ln", False))
    cached = getattr(raw_model, "__dict__", {}).get("_learned_parameters_cache")
    if cached is not None and cached[0] == unfreeze and cached[1] is anchor_w:
        return cached[2]
    entries = _build_learned_parameters(raw_model)
    if hasattr(raw_model, "__dict__"):
        raw_model.__dict__["_learned_parameters_cache"] = (unfreeze, anchor_w, entries)
    return entries


def learned_state(model) -> dict[str, torch.Tensor]:
    """Snapshot learned tensors, including LoRA weights during the adapter-only stage."""
    return {
        name: param.detach().cpu().clone()
        for name, param in learned_parameters(model)
    }


def restore(model, state: dict[str, torch.Tensor], *, allow_missing_ctc: bool = False,
            initialize_new_heads: bool = False) -> None:
    """Restore learned_state into model with strict key and shape verification."""
    expected_map = dict(learned_parameters(model))
    expected = set(expected_map)
    clean_state = {clean_param_name(k): v for k, v in state.items()}
    provided = set(clean_state)
    unexpected = provided - expected
    missing = expected - provided
    if initialize_new_heads:
        # A warm start may add complete v2d modules. A partially saved module
        # is still a corrupt checkpoint. Exact resume always requires all keys.
        for prefix in ("phoneme_ctc_head.", "inter_ctc_head.", "mode_embedding.", "day_input."):
            if not any(k.startswith(prefix) for k in provided):
                missing = {k for k in missing if not k.startswith(prefix)}
    if allow_missing_ctc:
        missing = {k for k in missing if not k.startswith("ctc_head.")}
    if unexpected or missing:
        raise ValueError(
            "Checkpoint adapter/LoRA/CTC keys do not match the model "
            f"(missing={sorted(missing)}, unexpected={sorted(unexpected)})"
        )
    for k, v in clean_state.items():
        if expected_map[k].shape != v.shape:
            raise ValueError(
                f"Checkpoint tensor shape mismatch for {k!r}: expected {tuple(expected_map[k].shape)}, got {tuple(v.shape)}"
            )
    with torch.no_grad():
        for k, v in clean_state.items():
            expected_map[k].copy_(v)


def _effective_attn_dtype(x: torch.Tensor) -> torch.dtype:
    if torch.is_autocast_enabled(x.device.type):
        return torch.get_autocast_dtype(x.device.type)
    return x.dtype


class CausalTable11Augment(FettuccineTable11Augment):
    """Causal Table 11 augmentation: 7-tap left-only half-Gaussian and nonnegative delay jitter."""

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
        super().__init__(
            channel_gain_sd=channel_gain_sd,
            channel_offset_sd=channel_offset_sd,
            mask_channel_prob=mask_channel_prob,
            max_masked_channels=max_masked_channels,
            max_channel_masks=max_channel_masks,
            jitter_steps=jitter_steps,
            mask_time_prob=mask_time_prob,
            max_masked_timesteps=max_masked_timesteps,
            max_time_masks=max_time_masks,
            white_noise_sd=white_noise_sd,
            smooth_sd_range=smooth_sd_range,
            eval_smooth_sd=eval_smooth_sd,
        )
        # 7-tap causal half-Gaussian spanning [-120 ms .. 0 ms], zero future taps.
        self.register_buffer("grid", torch.arange(-6, 1).float(), persistent=False)

    def _smooth(self, x: torch.Tensor, pad: torch.Tensor, sd: float) -> torch.Tensor:
        kernel = (-self.grid.square() / (2.0 * sd * sd)).exp()
        kernel = kernel / kernel.sum()
        weight = kernel.to(dtype=x.dtype, device=x.device).expand(x.size(-1), 1, -1)
        left_pad = int(self.grid.numel()) - 1
        padded = F.pad(x.masked_fill(pad, 0).transpose(1, 2), (left_pad, 0))
        out = F.conv1d(padded, weight, padding=0, groups=x.size(-1))
        return out.transpose(1, 2).masked_fill(pad, -100)

    def forward(
        self,
        x: torch.Tensor,
        *,
        apply_jitter: bool = True,
        jitter_mask: torch.Tensor | Sequence[bool] | None = None,
        return_shifts: bool = False,
        return_zero_mask: bool = False,
    ):
        pad = x.eq(-100).all(-1, keepdim=True)
        b, t, c = x.shape
        device, dtype = x.device, x.dtype
        shifts = torch.zeros(b, dtype=torch.long, device=device)
        if not self.training:
            out = self._smooth(x, pad, self.eval_smooth_sd)
            if return_zero_mask:
                return (out, shifts, None) if return_shifts else (out, None)
            return (out, shifts) if return_shifts else out

        y = x.masked_fill(pad, 0)
        if self.channel_gain_sd > 0:
            gain = 1.0 + torch.randn((b, 1, c), device=device, dtype=dtype) * self.channel_gain_sd
            y = y * gain
        if self.channel_offset_sd > 0:
            offset = torch.randn((b, 1, c), device=device, dtype=dtype) * self.channel_offset_sd
            y = y + offset
        if self.white_noise_sd > 0:
            y = y + torch.randn_like(y) * self.white_noise_sd
        sd = float(torch.empty(()).uniform_(*self.smooth_sd_range).item())
        y = self._smooth(y.masked_fill(pad, -100), pad, sd).masked_fill(pad, 0)

        lengths_t = (~pad.squeeze(-1)).sum(dim=1)
        signal_frames = ~pad.squeeze(-1)
        if apply_jitter and self.jitter_steps > 0 and t > 1:
            raw_shifts = torch.randint(0, self.jitter_steps + 1, (b,), device=device)
            max_shift = (lengths_t - 1).clamp_min(0)
            shifts = torch.minimum(raw_shifts, max_shift)
            if jitter_mask is not None:
                jmask = torch.as_tensor(jitter_mask, device=device, dtype=torch.bool)
                if jmask.shape != (b,):
                    raise ValueError(f"Expected jitter_mask of shape ({b},), got {tuple(jmask.shape)}")
                shifts = torch.where(jmask, shifts, torch.zeros_like(shifts))
            pos = torch.arange(t, device=device)[None, :]
            src = pos - shifts[:, None]
            in_bounds = (pos < lengths_t[:, None]) & (src >= 0) & (src < lengths_t[:, None])
            signal_frames = in_bounds
            src_clamped = src.clamp(0, t - 1).unsqueeze(-1).expand(-1, -1, c)
            y = torch.where(in_bounds.unsqueeze(-1), y.gather(1, src_clamped), torch.zeros_like(y))

        cmask: torch.Tensor | None = None
        if self.mask_channel_prob > 0 and self.max_channel_masks > 0:
            m = self.max_channel_masks
            active = torch.rand((b, m), device=device) < self.mask_channel_prob
            widths = torch.randint(1, min(self.max_masked_channels, c) + 1, (b, m), device=device)
            starts = (torch.rand((b, m), device=device) * (c - widths + 1).clamp_min(1)).long()
            c_idx = torch.arange(c, device=device)[None, None, :]
            cmask = (
                active.unsqueeze(-1)
                & (c_idx >= starts.unsqueeze(-1))
                & (c_idx < (starts + widths).unsqueeze(-1))
            ).any(dim=1)
            cmask = cmask & ~cmask.all(dim=1, keepdim=True)
            y = y.masked_fill(cmask.unsqueeze(1), 0)

        tmask: torch.Tensor | None = None
        if self.mask_time_prob > 0 and self.max_time_masks > 0 and t > 1:
            m = self.max_time_masks
            active = (torch.rand((b, m), device=device) < self.mask_time_prob) & (lengths_t[:, None] > 1)
            max_w = lengths_t[:, None].clamp_max(self.max_masked_timesteps).clamp_min(1)
            widths = (torch.rand((b, m), device=device) * max_w).long() + 1
            starts = (torch.rand((b, m), device=device) * (lengths_t[:, None] - widths + 1).clamp_min(1)).long()
            t_idx = torch.arange(t, device=device)[None, None, :]
            tmask = (
                active.unsqueeze(-1)
                & (t_idx >= starts.unsqueeze(-1))
                & (t_idx < (starts + widths).unsqueeze(-1))
            ).any(dim=1)
            tmask = tmask & (signal_frames & ~tmask).any(dim=1, keepdim=True)
            y = y.masked_fill(tmask.unsqueeze(-1), 0)

        out = y.masked_fill(pad, -100)
        if return_zero_mask:
            if cmask is not None and tmask is not None:
                zero_mask: torch.Tensor | None = cmask.unsqueeze(1) | tmask.unsqueeze(-1)
            elif cmask is not None:
                zero_mask = cmask.unsqueeze(1)
            elif tmask is not None:
                zero_mask = tmask.unsqueeze(-1)
            else:
                zero_mask = None
            return (out, shifts, zero_mask) if return_shifts else (out, zero_mask)
        return (out, shifts) if return_shifts else out


class ChannelGroupNorm(nn.GroupNorm):
    """Per-frame GroupNorm across channels only in fp32 (zero cross-time statistics)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        compute_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        if x.ndim == 2:
            with torch.autocast(x.device.type, enabled=False):
                w = self.weight.to(compute_dtype) if self.weight is not None else None
                b = self.bias.to(compute_dtype) if self.bias is not None else None
                out = F.group_norm(x.to(compute_dtype), self.num_groups, w, b, self.eps)
            return out.to(dtype=x.dtype)
        if x.ndim != 3:
            raise ValueError(f"ChannelGroupNorm expects 2D or 3D input, got shape {tuple(x.shape)}")
        bsz, ch, steps = x.shape
        flat = x.transpose(1, 2).reshape(bsz * steps, ch)
        with torch.autocast(x.device.type, enabled=False):
            w = self.weight.to(compute_dtype) if self.weight is not None else None
            b = self.bias.to(compute_dtype) if self.bias is not None else None
            normed = F.group_norm(flat.to(compute_dtype), self.num_groups, w, b, self.eps)
        return normed.to(dtype=x.dtype).reshape(bsz, steps, ch).transpose(1, 2)


class CausalConv1d(nn.Conv1d):
    """Conv1d with left-only causal padding (or symmetric padding when causal=False).

    Subclasses nn.Conv1d directly so adapter.* state_dict parameter keys match FettuccineWhisper.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        causal: bool = True,
    ):
        self.causal = bool(causal)
        if self.causal:
            pad = 0
            self._left_pad = (kernel_size - 1) * dilation
        else:
            pad = ((kernel_size - 1) * dilation) // 2
            self._left_pad = 0
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=pad,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._left_pad > 0:
            x = F.pad(x, (self._left_pad, 0))
        return super().forward(x)


class BlockCausalConv1d(nn.Conv1d):
    """Centered convolution with a past halo and zero right halo at each block edge."""

    def __init__(self, inputs: int, outputs: int, block_bins: int):
        super().__init__(inputs, outputs, 3)
        self.block_bins = block_bins

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        past = F.pad(x, (1, 0))[:, :, :-1]
        next_frame = F.pad(x, (0, 1))[:, :, 1:]
        at_boundary = (torch.arange(x.size(-1), device=x.device) + 1) % self.block_bins == 0
        right = next_frame.masked_fill(at_boundary, 0.0)
        taps = torch.cat((past, x, right), dim=1)
        weights = self.weight.transpose(1, 2).reshape(self.out_channels, 3 * self.in_channels, 1)
        return F.conv1d(taps, weights, self.bias)


class FrameLayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.transpose(1, 2)).transpose(1, 2)


def _ema_prefix(samples, prior, alpha):
    """Exact inclusive first-order IIR via vectorized 2-level chunk-64 causal Toeplitz matmul.

    Zero Python loops over T (torch.compile-friendly and O(1) CUDA kernel launches),
    exact 0.00000000 fp64 causality, and identical single-matmul path for T <= 64 (ANE W8).
    """
    length = samples.shape[-1]
    if length == 0:
        return samples
    decay = 1.0 - float(alpha)
    dtype, device = samples.dtype, samples.device
    weighted = samples * float(alpha)

    def _toeplitz_block(block_len: int):
        idx = torch.arange(block_len, device=device, dtype=torch.int64)
        diff = idx[:, None] - idx[None, :]
        mask = diff >= 0
        # Lower-triangular kernel K[t, k] = decay**(t - k) for k <= t else 0
        kernel = torch.where(mask, torch.pow(torch.tensor(decay, device=device, dtype=dtype), diff.clamp_min(0).to(dtype)), torch.zeros((), device=device, dtype=dtype))
        p_pow = torch.pow(torch.tensor(decay, device=device, dtype=dtype), (idx + 1).to(dtype))
        return kernel, p_pow

    chunk = 64
    if length <= chunk:
        kernel, p_pow = _toeplitz_block(length)
        # [..., T] @ [T, T]^T -> [..., T]
        intra = torch.matmul(weighted, kernel.transpose(0, 1))
        return intra + prior.unsqueeze(-1) * p_pow

    n_chunks = (length + chunk - 1) // chunk
    pad = n_chunks * chunk - length
    if pad:
        weighted_pad = F.pad(weighted, (0, pad))
    else:
        weighted_pad = weighted
    lead = weighted_pad.shape[:-1]
    blocks = weighted_pad.reshape(*lead, n_chunks, chunk)
    kernel, p_pow = _toeplitz_block(chunk)
    intra = torch.matmul(blocks, kernel.transpose(0, 1))  # [..., n_chunks, chunk]

    # Propagate chunk end-states with chunk_decay = decay**chunk
    end_vals = intra[..., -1]  # [..., n_chunks]
    chunk_decay = decay ** chunk
    c_idx = torch.arange(n_chunks, device=device, dtype=torch.int64)
    c_diff = c_idx[:, None] - c_idx[None, :]
    c_mask = c_diff >= 0
    c_kernel = torch.where(
        c_mask,
        torch.pow(torch.tensor(chunk_decay, device=device, dtype=dtype), c_diff.clamp_min(0).to(dtype)),
        torch.zeros((), device=device, dtype=dtype),
    )
    c_pow = torch.pow(torch.tensor(chunk_decay, device=device, dtype=dtype), (c_idx + 1).to(dtype))
    chunk_ends = torch.matmul(end_vals, c_kernel.transpose(0, 1)) + prior.unsqueeze(-1) * c_pow
    chunk_priors = torch.cat((prior.unsqueeze(-1), chunk_ends[..., :-1]), dim=-1)  # [..., n_chunks]
    out = intra + chunk_priors.unsqueeze(-1) * p_pow
    return out.reshape(*lead, n_chunks * chunk)[..., :length]


def center_causal_inputs(raw, tau_bins, prior=None):
    # raw is [B,T,C]. Subtract the previous mean before incorporating this bin.
    samples = raw.transpose(1, 2)
    if samples.dtype in (torch.float16, torch.bfloat16):
        samples = samples.float()
    if prior is None:
        prior = torch.zeros_like(samples[..., :1])
    means = _ema_prefix(samples, prior.squeeze(-1), -math.expm1(-1.0 / tau_bins))
    centered = samples - torch.cat((prior, means[..., :-1]), dim=-1)
    return centered.transpose(1, 2).to(raw.dtype), means[..., -1:]


class CausalGroupEMANorm(nn.Module):
    """EMA of the first two group moments, with unit prior mass at N(0,1)."""

    def __init__(self, num_groups, num_channels, tau_bins=32.0, eps=1e-5):
        super().__init__()
        if num_groups < 1 or num_channels < 1 or num_channels % num_groups:
            raise ValueError("Groups must evenly divide the channels")
        if not 0 < tau_bins < math.inf or not 0 < eps < math.inf:
            raise ValueError("Expected positive finite EMA time constant and epsilon")
        self.num_groups = num_groups
        self.alpha = -math.expm1(-1.0 / tau_bins)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward_state(self, x, state=None):
        grouped = x.reshape(x.shape[0], self.num_groups, -1, x.shape[-1])
        if grouped.dtype in (torch.float16, torch.bfloat16):
            grouped = grouped.float()
        # Store E[x²] minus one so a zero-initialized mobile state has unit variance.
        observations = torch.cat((grouped.mean(2), grouped.square().mean(2) - 1), dim=1)
        if state is None:
            state = torch.zeros_like(observations[..., :1])
        moments = _ema_prefix(observations, state.squeeze(-1), self.alpha)
        mean, second_delta = moments.chunk(2, dim=1)
        var = F.relu(1.0 + second_delta - mean.square())
        normalized = (grouped - mean.unsqueeze(2)) * torch.rsqrt(var + self.eps).unsqueeze(2)
        out = normalized.reshape_as(x) * self.weight[:, None] + self.bias[:, None]
        return out.to(x.dtype), moments[..., -1:]

    def forward(self, x):
        return self.forward_state(x)[0]


def _causal_conv_pair(
    inputs: int, width: int, dropout: float, *, causal: bool = True, block_bins: int | None = None, frame_ln: bool = False
) -> nn.Sequential:
    layers: list[nn.Module] = []
    for channels in (inputs, width):
        layers.extend(
            [
                CausalConv1d(channels, width, 3, causal=causal) if block_bins is None
                else BlockCausalConv1d(channels, width, block_bins),
                ChannelGroupNorm(math.gcd(8, width), width) if block_bins is None and not frame_ln
                else FrameLayerNorm(width),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
        )
    return nn.Sequential(*layers)


class CausalNeuralAdapter(nn.Module):
    """Block-causal 4-level U-Net (quantum = 2**len(widths) = 16 bins = 320 ms)."""

    def __init__(
        self, d_model: int, widths=WIDTHS, in_channels: int = 512, *,
        causal: bool = True, block_bins: int | None = None, frame_ln: bool = False,
    ):
        super().__init__()
        self.causal = bool(causal)
        self.frame_ln = frame_ln
        self.quantum = 2 ** len(widths)
        if block_bins is not None:
            if not causal or block_bins % self.quantum:
                raise ValueError("Block-causal U-Net requires causal convolutions and an aligned chunk size")
            self.quantum = block_bins
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        self.refine = nn.ModuleList()
        channels = in_channels
        for scale, width in enumerate(widths):
            quantum = None if block_bins is None else block_bins // (2 ** scale)
            self.down.append(_causal_conv_pair(channels, width, 0.1, causal=self.causal, block_bins=quantum, frame_ln=frame_ln))
            channels = width
        quantum = None if block_bins is None else block_bins // (2 ** len(widths))
        self.bottleneck = _causal_conv_pair(channels, 2 * channels, 0.25, causal=self.causal, block_bins=quantum, frame_ln=frame_ln)
        channels *= 2
        for scale in reversed(range(len(widths))):
            width = widths[scale]
            quantum = None if block_bins is None else block_bins // (2 ** scale)
            if quantum is None and not frame_ln:
                self.up.append(nn.ConvTranspose1d(channels, width, 2, stride=2))
            else:
                self.up.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv1d(channels, width, 1)))
            self.refine.append(_causal_conv_pair(width * 2, width, 0.1, causal=self.causal, block_bins=quantum, frame_ln=frame_ln))
            channels = width
        self.project = nn.Conv1d(channels, d_model, 1)

    def downsample(self, h):
        # The causal convolutions already mix past frames. Decimate at even
        # indices so upsampling cannot feed an odd frame into its predecessor.
        return h[:, :, ::2] if self.frame_ln else F.max_pool1d(h, 2)

    def _forward_padded(self, h: torch.Tensor) -> torch.Tensor:
        """Pure tensor U-Net core for quantum-aligned [B, C, T_pad] inputs (zero data-dependent pad/slice guards)."""
        exact_pow2 = self.quantum > 0 and (self.quantum % (1 << len(self.down)) == 0)
        skips = []
        for layer in self.down:
            h = layer(h)
            skips.append(h)
            h = self.downsample(h)
        h = self.bottleneck(h)
        for up, refine, skip in zip(self.up, self.refine, reversed(skips), strict=True):
            h = up(h)
            if not exact_pow2 and h.size(-1) != skip.size(-1):
                if h.size(-1) < skip.size(-1):
                    h = F.pad(h, (0, skip.size(-1) - h.size(-1)))
                else:
                    h = h[:, :, : skip.size(-1)]
            h = refine(torch.cat((skip, h), dim=1))
        return self.project(h)

    def forward(self, spikes: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        length = spikes.size(1)
        if length == 0:
            return spikes.new_empty(spikes.size(0), 0, self.project.out_channels)
        padded_len = ((length + self.quantum - 1) // self.quantum) * self.quantum
        h = spikes.transpose(1, 2)
        if padded_len > length:
            h = F.pad(h, (0, padded_len - length))
        core_fn = self.__dict__.get("_compiled_padded_fn") or self._forward_padded
        out = core_fn(h)[:, :, :length].transpose(1, 2)
        if lengths is not None:
            t_idx = torch.arange(length, device=out.device)[None, :]
            valid = t_idx < lengths.to(device=out.device)[:, None]
            out = out.masked_fill(~valid.unsqueeze(-1), 0.0)
        return out


class MultiscaleCausalAdapter(CausalNeuralAdapter):
    """Stationary or learned-stride U-Net with identical batch and streaming operators."""

    def __init__(self, d_model, widths, in_channels, *, mode, tau_bins, max_levels):
        nn.Module.__init__(self)
        stationary = mode == "frame_ln_stationary"
        levels = 0 if stationary else min(len(widths), max_levels)
        self.quantum = 2 ** levels
        self.causal = True

        def block(inputs, width, dilations, dropout, scale):
            # tau is specified in 20-ms input bins at every resolution.
            tau_at_scale = tau_bins / (2 ** min(scale, levels))
            layers = []
            for dilation in dilations:
                norm = (FrameLayerNorm(width) if stationary else
                        CausalGroupEMANorm(math.gcd(16, width), width, tau_at_scale))
                layers.extend((CausalConv1d(inputs, width, 3, dilation=dilation),
                               norm, nn.GELU(), nn.Dropout(dropout)))
                inputs = width
            return nn.Sequential(*layers)

        self.down = nn.ModuleList()
        self.reduce = nn.ModuleList()
        self.up = nn.ModuleList()
        self.refine = nn.ModuleList()
        channels = in_channels
        for i, width in enumerate(widths):
            dilation = 2 ** i if stationary else 1
            self.down.append(block(channels, width, [dilation] * 2, .1, i))
            reducer = nn.Sequential()
            if i < levels:
                filt = CausalConv1d(width, width, 3, groups=width, stride=2, bias=False)
                point = nn.Conv1d(width, width, 1, bias=False)
                with torch.no_grad():
                    filt.weight.copy_(filt.weight.new_tensor([.25, .5, .25]))
                    nn.init.dirac_(point.weight)
                reducer.extend([filt, point])
            self.reduce.append(reducer)
            channels = width
        dilations = [2 ** len(widths)] * 2 if stationary else [1, 2, 4]
        self.bottleneck = block(channels, 2 * channels, dilations, .25, levels)
        channels *= 2
        for i in reversed(range(len(widths))):
            width = widths[i]
            proj = nn.Conv1d(channels, width, 1)
            self.up.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), proj) if i < levels else proj)
            self.refine.append(block(2 * width, width, [2 ** i if stationary else 1] * 2, .1, i))
            channels = width
        self.project = nn.Conv1d(channels, d_model, 1)

    def state_shapes(self):
        shapes = []
        stages = [stage for pair in zip(self.down, self.reduce) for stage in pair]
        for stage in (*stages, self.bottleneck, *self.refine):
            for layer in stage:
                if isinstance(layer, CausalConv1d):
                    shapes.append((layer.in_channels, layer._left_pad))
                elif isinstance(layer, CausalGroupEMANorm):
                    shapes.append((2 * layer.num_groups, 1))
        return shapes

    def run_padded(self, h, state=None):
        updated = []

        def stage_forward(stage, x):
            if state is None:
                return stage(x)
            for layer in stage:
                if isinstance(layer, CausalConv1d):
                    signal = torch.cat((state[len(updated)].to(x), x), dim=-1)
                    updated.append(signal[..., -layer._left_pad:].contiguous())
                    x = F.conv1d(signal, layer.weight, layer.bias, stride=layer.stride,
                                 dilation=layer.dilation, groups=layer.groups)
                elif isinstance(layer, CausalGroupEMANorm):
                    x, moments = layer.forward_state(x, state[len(updated)])
                    updated.append(moments)
                else:
                    x = layer(x)
            return x

        skips = []
        for down, reduce in zip(self.down, self.reduce):
            h = stage_forward(down, h)
            skips.append(h)
            h = stage_forward(reduce, h)
        h = stage_forward(self.bottleneck, h)
        for up, refine, skip in zip(self.up, self.refine, reversed(skips)):
            h = stage_forward(refine, torch.cat((skip, up(h)), dim=1))
        return self.project(h), tuple(updated)

    def _forward_padded(self, h):
        return self.run_padded(h)[0]


@dataclass
class IncrementalEncoderState:
    smooth_halo: torch.Tensor
    unet_halos: tuple[torch.Tensor, ...]
    enc_k_cache: torch.Tensor
    enc_v_cache: torch.Tensor
    sink_hidden: torch.Tensor
    pos_offset: int = 0
    day_id: int | None = None
    pending_chunk: torch.Tensor | None = None


@dataclass
class CausalDecode:
    tokens: list[int]
    mean_logprob: float
    complete: bool
    waited: bool = False
    no_speech_prob: float = 0.0


@dataclass
class StreamingDecodeBatch:
    tokens: list[list[int]]
    logprobs: list[list[float]]
    stop_tokens: list[int]
    stop_logprobs: list[float]
    ended: list[bool]
    waited: list[bool]
    no_speech_probs: list[float]
    attn_peaks_bins: list[list[float]] | None = None
    attn_valid_mass: list[list[float]] | None = None
    nbest: list[list[dict]] | None = None


def _apply_encoder_layerdrop(
    layer_in: torch.Tensor, layer_out: torch.Tensor, layerdrop: float, training: bool
) -> torch.Tensor:
    """Per-sample stochastic depth (0.0 at eval, strictly causal across time, compile-safe)."""
    if not training or layerdrop <= 0.0:
        return layer_out
    keep_prob = 1.0 - float(layerdrop)
    keep = (torch.rand((layer_in.size(0), 1, 1), device=layer_in.device) < keep_prob).to(dtype=layer_out.dtype)
    return layer_in + (layer_out - layer_in) * (keep / keep_prob)


def _forward_fast_frame_ln_layer(
    layer: nn.Module, x: torch.Tensor, *, sink: int, layerdrop: float = 0.0
) -> torch.Tensor:
    """Exact Flash/SDPA fast path for frame_ln + lookahead_bins==0 encoder self-attention.

    Queries 0..sink-1 attend bidirectionally within 0..sink-1; queries >= sink attend
    strictly lower-triangularly (k <= q) across 0..q with attn_mask=None, is_causal=True,
    avoiding any (B, 1, T, T) mask allocation while preserving exact causality.
    """
    layer_in = x
    residual = x
    h = layer.self_attn_layer_norm(x)
    a = layer.self_attn
    bsz, seq_len, embed_dim = h.shape
    q = (a.q_proj(h) * a.scaling).view(bsz, seq_len, a.num_heads, a.head_dim).transpose(1, 2).contiguous()
    k = a.k_proj(h).view(bsz, seq_len, a.num_heads, a.head_dim).transpose(1, 2).contiguous()
    v = a.v_proj(h).view(bsz, seq_len, a.num_heads, a.head_dim).transpose(1, 2).contiguous()
    dp = float(a.dropout) if a.training else 0.0
    if sink > 0 and seq_len > sink:
        out_sink = F.scaled_dot_product_attention(
            q[:, :, :sink, :], k[:, :, :sink, :], v[:, :, :sink, :],
            attn_mask=None, dropout_p=dp, is_causal=False, scale=1.0,
        )
        out_causal = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=dp, is_causal=True, scale=1.0,
        )
        attn_out = torch.cat((out_sink, out_causal[:, :, sink:, :]), dim=2)
    else:
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=dp, is_causal=(sink == 0), scale=1.0,
        )
    attn_out = a.out_proj(attn_out.transpose(1, 2).reshape(bsz, seq_len, embed_dim))
    x = residual + F.dropout(attn_out, p=float(layer.dropout), training=layer.training)
    residual = x
    h = layer.activation_fn(layer.fc1(layer.final_layer_norm(x)))
    h = F.dropout(h, p=float(layer.activation_dropout), training=layer.training)
    h = F.dropout(layer.fc2(h), p=float(layer.dropout), training=layer.training)
    x = residual + h
    x = _apply_encoder_layerdrop(layer_in, x, layerdrop, layer.training)
    if x.dtype == torch.float16:
        clamp_value = torch.finfo(x.dtype).max - 1000
        x = torch.clamp(x, min=-clamp_value, max=clamp_value)
    return x


def _forward_fast_frame_ln_stack(
    encoder: nn.Module,
    x: torch.Tensor,
    *,
    sink: int,
    layerdrop: float = 0.0,
    inter_tap_idx: int | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run all Whisper encoder layers + final LayerNorm in one fused graph for frame_ln + L=0."""
    inter_x: torch.Tensor | None = None
    for idx, layer in enumerate(encoder.layers):
        x = _forward_fast_frame_ln_layer(layer, x, sink=sink, layerdrop=layerdrop)
        if inter_tap_idx is not None and idx == inter_tap_idx:
            inter_x = x
    out = encoder.layer_norm(x)
    if inter_tap_idx is not None:
        assert inter_x is not None
        return out, inter_x
    return out


def can_use_fast_whisper_decoder(whisper: nn.Module) -> bool:
    """True when WhisperDecoder uses standard hook-free SDPA blocks with zero LayerDrop."""
    if getattr(whisper.config, "_attn_implementation", "sdpa") != "sdpa":
        return False
    dec = getattr(getattr(whisper, "model", None), "decoder", None)
    if dec is None or dec._forward_hooks or dec._forward_pre_hooks:
        return False
    if dec.training and float(getattr(dec, "layerdrop", 0.0)) > 0.0:
        return False
    return all(
        hasattr(layer, "self_attn")
        and hasattr(layer, "encoder_attn")
        and hasattr(layer, "fc1")
        and not layer._forward_hooks
        and not layer._forward_pre_hooks
        and not layer.self_attn._forward_hooks
        and not layer.self_attn._forward_pre_hooks
        and not layer.encoder_attn._forward_hooks
        and not layer.encoder_attn._forward_pre_hooks
        for layer in dec.layers
    )


def _forward_fast_whisper_decoder(
    decoder: nn.Module,
    input_ids: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    encoder_attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Hook-free SDPA/FlashAttention-2 teacher-forced WhisperDecoder stack (use_cache=False)."""
    bsz, tgt_len = input_ids.shape
    src_len = encoder_hidden_states.size(1)
    inputs_embeds = decoder.embed_tokens(input_ids)
    pos = decoder.embed_positions.weight[:tgt_len].to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
    x = F.dropout(inputs_embeds + pos, p=float(decoder.dropout), training=decoder.training)
    cross_mask = None
    if encoder_attention_mask is not None:
        cross_mask = encoder_attention_mask.to(device=x.device)
        if cross_mask.dtype != torch.bool:
            cross_mask = cross_mask >= 0
        if not torch.compiler.is_compiling() and x.device.type == "cpu" and bool(cross_mask.all()):
            cross_mask = None
    for layer in decoder.layers:
        residual = x
        h = layer.self_attn_layer_norm(x)
        sa = layer.self_attn
        embed_dim = h.size(-1)
        q = (sa.q_proj(h) * sa.scaling).view(bsz, tgt_len, sa.num_heads, sa.head_dim).transpose(1, 2).contiguous()
        k = sa.k_proj(h).view(bsz, tgt_len, sa.num_heads, sa.head_dim).transpose(1, 2).contiguous()
        v = sa.v_proj(h).view(bsz, tgt_len, sa.num_heads, sa.head_dim).transpose(1, 2).contiguous()
        dp_sa = float(sa.dropout) if sa.training else 0.0
        ao = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dp_sa, is_causal=True, scale=1.0)
        ao = sa.out_proj(ao.transpose(1, 2).reshape(bsz, tgt_len, embed_dim))
        x = residual + F.dropout(ao, p=float(layer.dropout), training=layer.training)

        residual = x
        h = layer.encoder_attn_layer_norm(x)
        ca = layer.encoder_attn
        q = (ca.q_proj(h) * ca.scaling).view(bsz, tgt_len, ca.num_heads, ca.head_dim).transpose(1, 2).contiguous()
        k = ca.k_proj(encoder_hidden_states).view(bsz, src_len, ca.num_heads, ca.head_dim).transpose(1, 2).contiguous()
        v = ca.v_proj(encoder_hidden_states).view(bsz, src_len, ca.num_heads, ca.head_dim).transpose(1, 2).contiguous()
        dp_ca = float(ca.dropout) if ca.training else 0.0
        ao = F.scaled_dot_product_attention(q, k, v, attn_mask=cross_mask, dropout_p=dp_ca, is_causal=False, scale=1.0)
        ao = ca.out_proj(ao.transpose(1, 2).reshape(bsz, tgt_len, embed_dim))
        x = residual + F.dropout(ao, p=float(layer.dropout), training=layer.training)

        residual = x
        h = layer.activation_fn(layer.fc1(layer.final_layer_norm(x)))
        h = F.dropout(h, p=float(layer.activation_dropout), training=layer.training)
        h = F.dropout(layer.fc2(h), p=float(layer.dropout), training=layer.training)
        x = residual + h
    return decoder.layer_norm(x)


def forward_whisper_decoder_hidden(
    owner: nn.Module,
    encoder_outputs: BaseModelOutput,
    decoder_input_ids: torch.Tensor,
    *,
    allow_fast: bool = True,
) -> torch.Tensor:
    """Return teacher-forced WhisperDecoder hidden states [B, L_dec, D] without projecting dead -100 tokens."""
    raw = getattr(owner, "_orig_mod", owner)
    whisper = raw.whisper
    enc_hidden = encoder_outputs.last_hidden_state
    enc_mask = getattr(encoder_outputs, "encoder_attention_mask", None)
    if allow_fast and can_use_fast_whisper_decoder(whisper):
        valid_cpu = getattr(encoder_outputs, "valid_lengths_cpu", None)
        fast_mask = enc_mask
        if (
            fast_mask is not None
            and valid_cpu is not None
            and len(valid_cpu) == enc_hidden.size(0)
            and min(valid_cpu) == enc_hidden.size(1)
            and max(valid_cpu) == enc_hidden.size(1)
        ):
            fast_mask = None
        compiled_dec = raw.__dict__.get("_compiled_fast_decoder")
        if compiled_dec is not None:
            return compiled_dec(decoder_input_ids, enc_hidden, fast_mask)
        return _forward_fast_whisper_decoder(whisper.model.decoder, decoder_input_ids, enc_hidden, fast_mask)
    inject = getattr(raw, "_inject_encoder_attention_mask", None)
    if inject is not None and enc_mask is not None:
        with inject(enc_mask):
            return whisper.model.decoder(
                input_ids=decoder_input_ids, encoder_hidden_states=enc_hidden, use_cache=False
            ).last_hidden_state
    return whisper.model.decoder(
        input_ids=decoder_input_ids, encoder_hidden_states=enc_hidden, use_cache=False
    ).last_hidden_state


class CausalLoRAProjection(LoRAProjection):
    def __init__(self, base, rank: int, dropout: float):
        nn.Module.__init__(self)
        self.base = base
        self.a = nn.Linear(base.in_features, rank, bias=False)
        self.b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.b.weight)
        self.dropout = nn.Dropout(dropout)


class FoldableLoRAProjection(CausalLoRAProjection):
    """Evaluate new target sets with the same single-rounding operator as export."""

    def train(self, mode=True):
        if mode:
            self.__dict__.pop("_fold_cache", None)
        return super().train(mode)

    def forward(self, x):
        if self.training:
            return super().forward(x)
        base, a, b = self.base.weight, self.a.weight, self.b.weight
        # Eval checkpoints may change in place during EMA validation or restore.
        cacheable = (not torch.is_grad_enabled() and not torch.compiler.is_compiling()
                     and not any(w.is_inference() for w in (base, a, b))
                     and not torch.is_autocast_enabled(x.device.type))
        key = None
        if cacheable:
            key = (base.device, base.dtype, base._version, a._version, b._version)
            cache = self.__dict__.get("_fold_cache")
            if cache is not None and cache[0] == key:
                return F.linear(x, cache[1], self.base.bias)
        weight = base + b @ a
        if cacheable:
            self.__dict__["_fold_cache"] = (key, weight)
        return F.linear(x, weight, self.base.bias)


class CausalFettuccineWhisper(nn.Module):
    """Block-causal FETTUCCINE-Whisper with frozen WhisperDecoder and aux 28-char CTC head."""

    def __init__(
        self,
        backbone: WhisperForConditionalGeneration,
        widths=WIDTHS,
        *,
        adapt_augment: str = "auto",
        in_channels: int = 512,
        chunk_bins: int = 16,
        lookahead_bins: int | None = 0,
        stop_mode: str = "eos",
        wait_token_id: int = WHISPER_WAIT_ID,
        max_source_positions: int = 2560,
        causal_unet: bool = True,
        prefix_sink_bins: int = 0,
        unet_causal_mode: str = "frame",
        causal_norm_tau_bins: float = 32.0,
        causal_input_center_tau_bins: float = 0.0,
        unet_max_downsample_levels: int = 4,
        lora_ffn_rank: int | None = None,
        lora_rank: int = 8,
        lora_targets: str = "attn",
        lora_dropout: float = 0.25,
        unfreeze_encoder_ln: bool = False,
        ctc_tap: str = "encoder",
        aux_phoneme_ctc_weight: float = 0.0,
        dual_mask_bidir_prob: float = 0.0,
        dataset_preset: str | None = None,
        day_input_mode: str = "none",
        day_identity_dropout: float = 0.0,
        day_ids: Sequence[int] | None = None,
        encoder_dropout: float = 0.0,
        encoder_layerdrop: float = 0.0,
        rezero_masks_after_day_input: bool = False,
        inter_ctc_layer: int = 0,
        inter_ctc_weight: float = 0.0,
        neural_entry_mode: str = "double_gelu",
        audio_rehearsal: bool = False,
    ):
        super().__init__()
        if lookahead_bins not in VALID_LOOKAHEAD_BINS:
            raise ValueError(f"lookahead_bins must be one of {VALID_LOOKAHEAD_BINS}, got {lookahead_bins}")
        if chunk_bins <= 0:
            raise ValueError(f"chunk_bins must be positive, got {chunk_bins}")
        if stop_mode not in ("eos", "nocaptions"):
            raise ValueError(f"stop_mode must be 'eos' or 'nocaptions', got {stop_mode}")
        if max_source_positions <= 0:
            raise ValueError(f"max_source_positions must be positive, got {max_source_positions}")
        if not 0 <= prefix_sink_bins <= 1500 - V2_NEURAL_BINS:
            raise ValueError("Prefix sinks must fit alongside 1488 neural bins in the 1500-position table")
        if unet_causal_mode in FRAME_CAUSAL_MODES and (not causal_unet or lookahead_bins != 0):
            raise ValueError(f"{unet_causal_mode} requires causal convolutions and zero streaming lookahead")
        if (not 0 <= dual_mask_bidir_prob <= 1 or not 0 <= aux_phoneme_ctc_weight < math.inf
                or not 0 <= day_identity_dropout <= 1 or dataset_preset not in (None, "t12", "t15")):
            raise ValueError("Invalid dual-mask, phoneme CTC, day dropout or dataset preset")
        if not (0.0 <= encoder_dropout < 1.0 and 0.0 <= encoder_layerdrop < 1.0):
            raise ValueError("Expected encoder_dropout and encoder_layerdrop in [0, 1)")
        if inter_ctc_layer < 0 or not 0.0 <= inter_ctc_weight < math.inf:
            raise ValueError("Invalid inter_ctc_layer or inter_ctc_weight")
        if inter_ctc_weight > 0.0 and inter_ctc_layer <= 0:
            raise ValueError("inter_ctc_weight > 0 requires a positive inter_ctc_layer")
        n_enc_layers = len(backbone.model.encoder.layers)
        if inter_ctc_layer > n_enc_layers:
            raise ValueError(f"inter_ctc_layer={inter_ctc_layer} exceeds encoder layers ({n_enc_layers})")
        if unet_causal_mode not in ("frame", "block", *FRAME_CAUSAL_MODES) or ctc_tap not in ("encoder", "adapter"):
            raise ValueError("Invalid U-Net mode or CTC tap")
        if neural_entry_mode not in ("double_gelu", "single_gelu"):
            raise ValueError(f"neural_entry_mode must be 'double_gelu' or 'single_gelu', got {neural_entry_mode!r}")
        if lora_targets == "attn_mlp":
            lora_targets = "attn_ffn"
        if lora_rank < 1 or lora_targets not in ("attn", "attn_ffn", "attn_cross_kv", "attn_cross_all", "attn_ffn_cross_all") or not 0 <= lora_dropout < 1:
            raise ValueError("Invalid encoder LoRA configuration")

        if not (0 < causal_norm_tau_bins < math.inf and 0 <= causal_input_center_tau_bins < math.inf
                and 0 <= unet_max_downsample_levels <= 4):
            raise ValueError("Invalid causal normalization or downsampling configuration")
        if lora_ffn_rank is not None and lora_ffn_rank < 1:
            raise ValueError("Expected positive FFN rank")
        self.causal_input_center_tau_bins = causal_input_center_tau_bins
        self.training_lookahead_bins = 0
        self.in_channels = int(in_channels)
        self.widths = tuple(widths)
        self.chunk_bins = int(chunk_bins)
        self.lookahead_bins = lookahead_bins
        self.stop_mode = stop_mode
        self.wait_token_id = int(wait_token_id)
        self.max_source_positions = int(max_source_positions)
        self.causal_unet = bool(causal_unet)
        self.prefix_sink_bins = prefix_sink_bins
        self.unet_causal_mode = unet_causal_mode
        self.lora_rank = int(lora_rank)
        self.lora_targets = lora_targets
        self.unfreeze_encoder_ln = unfreeze_encoder_ln
        self.ctc_tap = ctc_tap
        self.neural_entry_mode = neural_entry_mode
        self.freeze_lora_ffn = False
        self.encoder_dropout = float(encoder_dropout)
        self.encoder_layerdrop = float(encoder_layerdrop)
        self.rezero_masks_after_day_input = bool(rezero_masks_after_day_input)
        self.inter_ctc_layer = int(inter_ctc_layer)
        self.inter_ctc_weight = float(inter_ctc_weight)
        self._v2_numerics = bool(
            prefix_sink_bins or unet_causal_mode == "block" or lora_rank != 8 or lora_targets != "attn"
            or lora_dropout != 0.25 or unfreeze_encoder_ln or ctc_tap == "adapter"
        )
        self.neural_capacity = None
        if prefix_sink_bins:
            self.neural_capacity = max_source_positions - prefix_sink_bins
            if max_source_positions <= 1500:
                self.neural_capacity = min(self.neural_capacity, V2_NEURAL_BINS)
        self.dual_mask_bidir_prob = dual_mask_bidir_prob
        self.aux_phoneme_ctc_weight = aux_phoneme_ctc_weight
        self.fast_causal_attn = True
        if self.neural_capacity is not None and self.neural_capacity < chunk_bins:
            raise ValueError("Encoder capacity must fit at least one neural chunk and all sinks")

        # Keep Whisper (especially WhisperDecoder & proj_out) 100% frozen.
        self.whisper = backbone.requires_grad_(False)
        encoder = self.whisper.model.encoder
        d_model = int(backbone.config.d_model)
        if self.encoder_dropout > 0.0:
            encoder.dropout = self.encoder_dropout
            for layer in encoder.layers:
                layer.dropout = self.encoder_dropout
        if self.encoder_layerdrop > 0.0:
            encoder.layerdrop = self.encoder_layerdrop

        # Replace mel convolutions with frozen identity pointwise projections (retaining GELUs).
        if audio_rehearsal:
            # Keep the actual pretrained filters before installing the neural identity stem.
            # Deployment loaders omit these modules, even for a rehearsal-trained checkpoint.
            self.audio_stem = nn.ModuleDict({name: getattr(encoder, name) for name in ("conv1", "conv2")})
        for name in ("conv1", "conv2"):
            pointwise = nn.Conv1d(d_model, d_model, 1, bias=False)
            nn.init.dirac_(pointwise.weight)
            setattr(encoder, name, pointwise.requires_grad_(False))

        # Extend frozen sinusoidal positional table while copying 0..orig_len-1 bit-for-bit.
        self._extend_encoder_positions(self.max_source_positions)

        # Wrap encoder self-attention projections (and optional cross-attn K/V) with LoRA.
        projection = FoldableLoRAProjection if lora_targets.endswith("_all") else CausalLoRAProjection
        for layer in encoder.layers:
            for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                setattr(layer.self_attn, name, projection(getattr(layer.self_attn, name), lora_rank, lora_dropout))
            if lora_targets in ("attn_ffn", "attn_ffn_cross_all"):
                for name in ("fc1", "fc2"):
                    setattr(layer, name, projection(getattr(layer, name), lora_ffn_rank or lora_rank, lora_dropout))
        if "cross" in lora_targets:
            names = ("k_proj", "v_proj") if lora_targets == "attn_cross_kv" else ("q_proj", "k_proj", "v_proj", "out_proj")
            for layer in self.whisper.model.decoder.layers:
                for name in names:
                    setattr(
                        layer.encoder_attn,
                        name,
                        projection(getattr(layer.encoder_attn, name), lora_rank, lora_dropout),
                    )

        self._enc_layer_has_head_mask = bool(encoder.layers) and (
            "layer_head_mask" in inspect.signature(encoder.layers[0].forward).parameters
        )

        if unet_causal_mode in ("frame_ln_stationary", "ema_group_unet"):
            self.adapter = MultiscaleCausalAdapter(
                d_model, self.widths, self.in_channels, mode=unet_causal_mode,
                tau_bins=causal_norm_tau_bins, max_levels=unet_max_downsample_levels)
        else:
            self.adapter = CausalNeuralAdapter(
                d_model, self.widths, self.in_channels, causal=self.causal_unet,
                block_bins=chunk_bins if unet_causal_mode == "block" else None,
                frame_ln=unet_causal_mode == "frame_ln",
            )
        if prefix_sink_bins:
            self.prefix_sink = nn.Parameter(torch.empty(1, prefix_sink_bins, d_model))
            nn.init.normal_(self.prefix_sink, std=backbone.config.init_std)
        self.ctc_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, CTC_VOCAB_SIZE))
        self.phoneme_ctc_head = nn.Linear(d_model, 41) if aux_phoneme_ctc_weight else None
        self.inter_ctc_head = (
            nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 41)) if self.inter_ctc_layer > 0 else None
        )
        self.mode_embedding = nn.Embedding(2, d_model) if dual_mask_bidir_prob else None
        if self.mode_embedding is not None:
            nn.init.zeros_(self.mode_embedding.weight)
        self.day_input = None
        if day_input_mode != "none":
            from .word_augmentations import DayInputAlignment
            self.day_input = DayInputAlignment(in_channels, day_ids=day_ids, mode=day_input_mode,
                                               identity_dropout=day_identity_dropout)
        aug_options = {}
        if dataset_preset == "t12":
            aug_options.update(channel_gain_sd=.501, max_channel_masks=11, max_masked_channels=8,
                               max_time_masks=11, jitter_steps=16, white_noise_sd=.594)
        self.augment = CausalTable11Augment(**aug_options)
        self.adapt_augment = "auto"
        self.configure("fettuccine_finetune", adapt_augment)

    def _extend_encoder_positions(self, target_len: int) -> None:
        encoder = self.whisper.model.encoder
        old_emb = encoder.embed_positions
        orig_len, d_model = old_emb.weight.shape
        if target_len <= orig_len:
            old_emb.requires_grad_(False)
            return
        new_emb = nn.Embedding(
            target_len,
            d_model,
            device=old_emb.weight.device,
            dtype=old_emb.weight.dtype,
        )
        with torch.no_grad():
            new_emb.weight[:orig_len].copy_(old_emb.weight)
            ext = whisper_sinusoids(target_len, d_model)[orig_len:].to(
                device=old_emb.weight.device,
                dtype=old_emb.weight.dtype,
            )
            new_emb.weight[orig_len:].copy_(ext)
        new_emb.requires_grad_(False)
        encoder.embed_positions = new_emb
        self.whisper.config.max_source_positions = max(int(self.whisper.config.max_source_positions), target_len)
        encoder.config.max_source_positions = max(int(encoder.config.max_source_positions), target_len)

    def _invalidate_learned_parameters_cache(self) -> None:
        self.__dict__.pop("_learned_parameters_cache", None)

    def _apply(self, fn, recurse: bool = True):
        self._invalidate_learned_parameters_cache()
        return super()._apply(fn, recurse=recurse)

    def set_lora(self, enabled: bool, *, freeze_ffn: bool | None = None) -> None:
        self._invalidate_learned_parameters_cache()
        ffn_frozen = self.freeze_lora_ffn if freeze_ffn is None else bool(freeze_ffn)
        for name, projection in self.whisper.model.named_modules():
            if isinstance(projection, LoRAProjection):
                projection.base.requires_grad_(False)
                active = enabled and not (ffn_frozen and name.endswith((".fc1", ".fc2")))
                projection.a.requires_grad_(active)
                projection.b.requires_grad_(active)
        _build_learned_parameters_entry = learned_parameters(self)
        del _build_learned_parameters_entry

    def configure(self, condition: str, adapt_augment: str | None = None, shuffle_seed: int = 42) -> None:
        self._invalidate_learned_parameters_cache()
        if adapt_augment is None:
            adapt_augment = self.adapt_augment
        if adapt_augment not in ("auto", "on", "off"):
            raise ValueError("adapt_augment must be auto, on or off")
        self.adapt_augment = adapt_augment
        self.condition = condition
        input_condition = condition
        if condition in ("ortho2x128", "shift_scale_ortho2x128"):
            if self.in_channels != 256:
                raise ValueError("Two physical array blocks require 256 input channels")
            # InputRecalibration's legacy name selects the native map by channel count.
            input_condition = condition.replace("2x128", "4x128")
        self.pre_adapter = InputRecalibration(input_condition, shuffle_seed, self.in_channels).to(
            self.adapter.project.weight.device
        )
        finetune = condition in FINETUNES
        self.adapter.requires_grad_(finetune)
        self.ctc_head.requires_grad_(finetune)
        for module in (self.phoneme_ctc_head, self.inter_ctc_head, self.mode_embedding, self.day_input):
            if module is not None:
                module.requires_grad_(finetune)
        if self.prefix_sink_bins:
            self.prefix_sink.requires_grad_(finetune)
        if self.unfreeze_encoder_ln:
            for module in self.whisper.model.encoder.modules():
                if isinstance(module, nn.LayerNorm):
                    module.requires_grad_(finetune)
        # Guarantee all non-LoRA WhisperDecoder parameters stay 100% frozen before enabling any cross-KV LoRAs.
        self.whisper.model.decoder.requires_grad_(False)
        self.set_lora(finetune or condition == "lora_only")
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        self.whisper.eval()
        if self.condition in FINETUNES or self.condition == "lora_only":
            self.whisper.model.encoder.train(mode)
            for projection in self.whisper.model.decoder.modules():
                if isinstance(projection, LoRAProjection):
                    projection.train(mode)
        if self.condition not in FINETUNES:
            self.adapter.eval()
            self.ctc_head.eval()
            if self.inter_ctc_head is not None:
                self.inter_ctc_head.eval()
        augment = self.condition in AUTO_AUGMENT if self.adapt_augment == "auto" else self.adapt_augment == "on"
        self.augment.train(mode and augment)
        return self

    def compile_hot_modules(self, **compile_kwargs) -> None:
        """Compile causal U-Net adapter core, encoder stack, and hook-free SDPA decoder with dynamic=True."""
        compile_kwargs.setdefault("dynamic", True)
        if hasattr(self.adapter, "_forward_padded"):
            compiled_core = torch.compile(self.adapter._forward_padded, **compile_kwargs)
            self.adapter.__dict__["_compiled_padded_fn"] = compiled_core
            self.__dict__["_compiled_adapter_fn"] = compiled_core
        else:
            self.__dict__["_compiled_adapter_fn"] = torch.compile(self.adapter.forward, **compile_kwargs)
        encoder = self.whisper.model.encoder
        for layer in encoder.layers:
            layer.compile(**compile_kwargs)
        inter_tap = (self.inter_ctc_layer - 1) if self.inter_ctc_head is not None else None
        if self.fast_causal_attn and all(hasattr(layer, "self_attn") and hasattr(layer, "fc1") for layer in encoder.layers):
            self.__dict__["_compiled_fast_enc_stack"] = torch.compile(
                partial(
                    _forward_fast_frame_ln_stack,
                    encoder,
                    sink=self.prefix_sink_bins,
                    layerdrop=self.encoder_layerdrop,
                    inter_tap_idx=inter_tap,
                ),
                **compile_kwargs,
            )
            self.__dict__["_compiled_fast_enc_layers"] = [
                torch.compile(
                    partial(
                        _forward_fast_frame_ln_layer,
                        layer,
                        sink=self.prefix_sink_bins,
                        layerdrop=self.encoder_layerdrop,
                    ),
                    **compile_kwargs,
                )
                for layer in encoder.layers
            ]
        else:
            self.__dict__.pop("_compiled_fast_enc_stack", None)
            self.__dict__.pop("_compiled_fast_enc_layers", None)
        if self.fast_causal_attn and can_use_fast_whisper_decoder(self.whisper):
            self.__dict__["_compiled_fast_decoder"] = torch.compile(
                partial(_forward_fast_whisper_decoder, self.whisper.model.decoder), **compile_kwargs
            )
        else:
            self.__dict__.pop("_compiled_fast_decoder", None)

    def _build_encoder_self_attn_mask(
        self,
        valid_lengths: torch.Tensor,
        t_enc: int,
        dtype: torch.dtype,
        *,
        lookahead_bins: int | None = -1,
        frame_causal: bool = False,
    ) -> torch.Tensor:
        device = valid_lengths.device
        bsz = valid_lengths.size(0)
        q_idx = torch.arange(t_enc, device=device)[:, None]
        k_idx = torch.arange(t_enc, device=device)[None, :]
        valid_q = q_idx[None, :, :] < valid_lengths[:, None, None]
        valid_k = k_idx[None, :, :] < valid_lengths[:, None, None]
        la = self.lookahead_bins if lookahead_bins == -1 else lookahead_bins
        if la is None:
            allow = valid_q & valid_k
        else:
            sink = self.prefix_sink_bins
            max_k = (((q_idx - sink) // self.chunk_bins) + 1) * self.chunk_bins + sink + int(la)
            if frame_causal or self.unet_causal_mode in FRAME_CAUSAL_MODES:
                max_k = q_idx + 1 + int(la)
            max_k = torch.where(q_idx < sink, sink, max_k)
            allow = valid_q & valid_k & (k_idx < max_k)[None, :, :]
        # Keep diagonal allowed on padded query rows so softmax never sees an all-masked row.
        diag = (q_idx == k_idx)[None, :, :]
        allow = allow | ((~valid_q) & diag)
        mask_val = torch.finfo(dtype).min
        attn_mask = torch.zeros((bsz, 1, t_enc, t_enc), device=device, dtype=dtype)
        return attn_mask.masked_fill(~allow.unsqueeze(1), mask_val)

    def _build_cross_attn_mask(
        self,
        valid_lengths: torch.Tensor,
        t_enc: int,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        device = valid_lengths.device
        bsz = valid_lengths.size(0)
        k_idx = torch.arange(t_enc, device=device)[None, :]
        valid_k = k_idx < valid_lengths[:, None]
        mask = torch.zeros((bsz, 1, 1, t_enc), device=device, dtype=dtype)
        return mask.masked_fill(~valid_k[:, None, None, :], torch.finfo(dtype).min)

    @contextmanager
    def _inject_encoder_attention_mask(self, enc_attn_mask: torch.Tensor | None):
        if enc_attn_mask is None:
            yield
            return
        decoder = self.whisper.model.decoder
        handles = []
        mask_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

        def _pre_hook(_mod, args, kwargs):
            hidden_states = args[0] if args else kwargs["hidden_states"]
            bsz, tgt_len = hidden_states.shape[0], hidden_states.shape[1]
            target_dtype = _effective_attn_dtype(hidden_states)
            cache_key = (hidden_states.device, target_dtype)
            mask = mask_cache.get(cache_key)
            if mask is None:
                mask = enc_attn_mask.to(device=hidden_states.device)
                if mask.dtype != target_dtype:
                    mask = torch.where(
                        mask < 0,
                        torch.full_like(mask, torch.finfo(target_dtype).min, dtype=target_dtype),
                        torch.zeros_like(mask, dtype=target_dtype),
                    )
                mask_cache[cache_key] = mask
            expanded = mask.expand(bsz, 1, tgt_len, mask.shape[-1])
            if len(args) > 3:
                new_args = list(args)
                new_args[3] = expanded
                return tuple(new_args), kwargs
            new_kwargs = dict(kwargs)
            new_kwargs["attention_mask"] = expanded
            return args, new_kwargs

        for layer in decoder.layers:
            handles.append(layer.encoder_attn.register_forward_pre_hook(_pre_hook, with_kwargs=True))
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    def encode(
        self,
        trials: Sequence[torch.Tensor],
        *,
        apply_jitter: bool = True,
        jitter_mask: torch.Tensor | Sequence[bool] | None = None,
        strict_quantum: bool = False,
        bidirectional: bool = False,
        day_ids: Sequence[int] | None = None,
    ) -> BaseModelOutput:
        if bidirectional and self.mode_embedding is None:
            raise ValueError("Bidirectional revision requires a dual-mask checkpoint")
        if not trials:
            raise ValueError("Expected at least one neural trial")
        for x in trials:
            if x.ndim != 2 or x.shape[1] != self.in_channels or not len(x):
                layout = "T15 bins by 512" if self.in_channels == 512 else f"bins by {self.in_channels}"
                raise ValueError(f"Expected nonempty {layout}, got {tuple(x.shape)}")
            if strict_quantum and self.unet_causal_mode not in FRAME_CAUSAL_MODES and (
                len(x) % QUANTUM_BINS != 0
                or len(x) % self.adapter.quantum != 0
                or len(x) % self.chunk_bins != 0
            ):
                raise ValueError(
                    f"strict_quantum=True requires trial lengths to be multiples of {QUANTUM_BINS} "
                    f"and chunk_bins={self.chunk_bins}, got {len(x)}"
                )

        if self.neural_capacity is not None:
            trials = [trial[:self.neural_capacity] for trial in trials]
        # Single-stream evaluation uses identical chunk kernels in replay and
        # live inference, including the final short chunk. Training and batched
        # evaluation use the equivalent vectorized full-sequence computation.
        if (len(trials) == 1 and not self.training and not bidirectional and self.lookahead_bins == 0
                and self.causal_unet and self.chunk_bins % self.adapter.quantum == 0
                and len(trials[0]) <= (self.neural_capacity or self.max_source_positions)
                and (self.unet_causal_mode in FRAME_CAUSAL_MODES or (self.prefix_sink_bins and self.max_source_positions > 1500))):
            return self._encode_chunks(trials[0], day_ids[0] if day_ids is not None else None)
        device = trials[0].device
        trial_lens = [len(x) for x in trials]
        observed_bins = max(trial_lens)
        valid_lengths = torch.tensor(trial_lens, dtype=torch.long, device=device)
        t_enc = observed_bins

        raw = nn.utils.rnn.pad_sequence(trials, batch_first=True, padding_value=-100.0)
        if raw.dtype == torch.float64 and self.lookahead_bins == 0 and self._v2_numerics and self.unet_causal_mode not in FRAME_CAUSAL_MODES:
            # Hold kernel and reduction dimensions constant for exact double-precision
            # prefix comparisons. The mask still exposes only the arrived causal blocks.
            t_enc = max(t_enc, self.neural_capacity or min(self.max_source_positions, V2_NEURAL_BINS))
            raw = F.pad(raw, (0, 0, 0, t_enc - observed_bins), value=-100.0)
        pad = raw.eq(-100.0).all(-1, keepdim=True)
        if self.condition == "closed_form_shift_scale":
            raw = self.pre_adapter(raw).masked_fill(pad, -100.0)
        zero_mask: torch.Tensor | None = None
        if self.rezero_masks_after_day_input:
            raw, zero_mask = self.augment(
                raw, apply_jitter=apply_jitter, jitter_mask=jitter_mask, return_zero_mask=True
            )
            raw = raw.masked_fill(pad, 0.0)
        else:
            raw = self.augment(raw, apply_jitter=apply_jitter, jitter_mask=jitter_mask).masked_fill(pad, 0.0)
        if self.condition != "closed_form_shift_scale":
            raw = self.pre_adapter(raw).masked_fill(pad, 0.0)
        if self.causal_input_center_tau_bins:
            raw = center_causal_inputs(raw, self.causal_input_center_tau_bins)[0].masked_fill(pad, 0.)
        if self.day_input is not None and day_ids is not None:
            raw = self.day_input(raw, day_ids).masked_fill(pad, 0.0)
        if zero_mask is not None:
            raw = raw.masked_fill(zero_mask, 0.0)
        raw = raw.to(dtype=self.adapter.project.weight.dtype)

        if "_compiled_padded_fn" in self.adapter.__dict__:
            neural = self.adapter(raw, lengths=valid_lengths)
        else:
            adapter_fn = self.__dict__.get("_compiled_adapter_fn") or self.adapter
            neural = adapter_fn(raw, lengths=valid_lengths)

        encoder = self.whisper.model.encoder
        if t_enc > encoder.embed_positions.num_embeddings:
            self._extend_encoder_positions(t_enc)

        if self.neural_entry_mode == "single_gelu":
            inputs_embeds = F.gelu(encoder.conv2(encoder.conv1(neural.transpose(1, 2))))
        else:
            inputs_embeds = F.gelu(encoder.conv1(neural.transpose(1, 2)))
            inputs_embeds = F.gelu(encoder.conv2(inputs_embeds))
        inputs_embeds = inputs_embeds.permute(0, 2, 1)
        out = self._encoder_tail(inputs_embeds, neural, trial_lens, valid_lengths, bidirectional=bidirectional)
        if self.training:
            out.__dict__["stem_embeds"] = inputs_embeds
        return out

    def encode_audio_rehearsal(
        self, mel_list: Sequence[torch.Tensor], *, bidirectional: bool = False, causal_stem: bool = True,
    ) -> BaseModelOutput:
        """Encode normalized 100 Hz Whisper mels with the pretrained stride-two stem."""
        if not hasattr(self, "audio_stem"):
            raise ValueError("Load the training model with audio_rehearsal=True to retain the pretrained stem")
        if bidirectional and self.mode_embedding is None:
            raise ValueError("Bidirectional revision requires a dual-mask checkpoint")
        conv1, conv2 = self.audio_stem["conv1"], self.audio_stem["conv2"]
        if not mel_list or any(m.ndim != 2 or m.size(0) != conv1.in_channels or m.size(1) == 0
                               for m in mel_list):
            raise ValueError(f"Expected nonempty [{conv1.in_channels}, T] mel tensors")
        mel_lens = [m.size(1) for m in mel_list]
        lengths = [(n + 1) // 2 for n in mel_lens]
        if max(lengths) + self.prefix_sink_bins > self.whisper.model.encoder.embed_positions.num_embeddings:
            raise ValueError("Audio utterance exceeds encoder context; lower the cache duration cap")
        padded = nn.utils.rnn.pad_sequence([m.T for m in mel_list], batch_first=True).transpose(1, 2)
        padded = padded.to(conv1.weight)
        # Cache inputs need no autograd graph. Input-gradient audits can differentiate the
        # same frozen operations w.r.t. mels while both convolution weights stay frozen.
        def convolve(x, layer):
            if causal_stem:
                return F.gelu(F.conv1d(F.pad(x, (2, 0)), layer.weight, layer.bias, stride=layer.stride))
            return F.gelu(layer(x))

        with nullcontext() if padded.requires_grad else torch.no_grad():
            x = convolve(padded, conv1)
            # With centered filters, a shorter item must see its own right boundary at both layers.
            if not causal_stem:
                end = torch.tensor(mel_lens, device=x.device)[:, None]
                x = x.masked_fill((torch.arange(x.size(-1), device=x.device) >= end)[:, None], 0)
            x = convolve(x, conv2).transpose(1, 2)
        valid_lengths = torch.tensor(lengths, device=x.device)
        valid = torch.arange(x.size(1), device=x.device) < valid_lengths[:, None]
        x = x.masked_fill(~valid.unsqueeze(-1), 0)
        out = self._encoder_tail(x, x, lengths, valid_lengths, bidirectional=bidirectional, audio=True)
        if self.training:
            out.__dict__["stem_embeds"] = x
        tap = x if self.ctc_tap == "adapter" else out.last_hidden_state[:, self.prefix_sink_bins:]
        out.__dict__["ctc_logits"] = self.ctc_head(tap)
        if self.inter_ctc_head is not None:
            out.__dict__["inter_ctc_logits"] = self.inter_ctc_head(out.inter_hidden)
        return out

    def _encoder_tail(self, inputs_embeds, neural, trial_lens, valid_lengths, *, bidirectional, audio=False):
        encoder = self.whisper.model.encoder
        device = inputs_embeds.device
        t_enc = inputs_embeds.size(1)
        observed_bins = max(trial_lens)
        if self.prefix_sink_bins:
            sink = self.prefix_sink.to(inputs_embeds.dtype).expand(len(trial_lens), -1, -1)
            inputs_embeds = torch.cat((sink, inputs_embeds), dim=1)
            t_enc += self.prefix_sink_bins
            valid_lengths = valid_lengths + self.prefix_sink_bins

        embed_pos = encoder.embed_positions.weight[:t_enc].to(
            device=inputs_embeds.device,
            dtype=inputs_embeds.dtype,
        )
        x = inputs_embeds + embed_pos
        if self.mode_embedding is not None:
            x = x + self.mode_embedding.weight[int(bidirectional)]
        x = F.dropout(x, p=encoder.dropout, training=encoder.training)

        curriculum = self.training_lookahead_bins if self.training and not bidirectional and not audio else 0
        use_fast_frame_ln = (
            not curriculum and
            self.fast_causal_attn
            and (audio or self.unet_causal_mode in FRAME_CAUSAL_MODES)
            and not bidirectional
            and self.lookahead_bins == 0
            and getattr(self.whisper.config, "_attn_implementation", "sdpa") == "sdpa"
            and all(
                hasattr(layer, "self_attn")
                and hasattr(layer, "fc1")
                and not layer._forward_hooks
                and not layer._forward_pre_hooks
                and not layer.self_attn._forward_hooks
                and not layer.self_attn._forward_pre_hooks
                for layer in encoder.layers
            )
        )
        inter_tap = (self.inter_ctc_layer - 1) if self.inter_ctc_head is not None else None
        inter_x: torch.Tensor | None = None
        if use_fast_frame_ln:
            compiled_stack = self.__dict__.get("_compiled_fast_enc_stack")
            if compiled_stack is not None:
                stack_out = compiled_stack(x)
                if inter_tap is not None:
                    x, inter_x = stack_out
                else:
                    x = stack_out
            else:
                compiled_fns = self.__dict__.get("_compiled_fast_enc_layers")
                if compiled_fns is not None and len(compiled_fns) == len(encoder.layers):
                    for idx, fn in enumerate(compiled_fns):
                        x = fn(x)
                        if inter_tap is not None and idx == inter_tap:
                            inter_x = x
                    x = encoder.layer_norm(x)
                else:
                    stack_out = _forward_fast_frame_ln_stack(
                        encoder,
                        x,
                        sink=self.prefix_sink_bins,
                        layerdrop=self.encoder_layerdrop,
                        inter_tap_idx=inter_tap,
                    )
                    if inter_tap is not None:
                        x, inter_x = stack_out
                    else:
                        x = stack_out
        else:
            attn_dtype = _effective_attn_dtype(x)
            # For positive finite lookahead_bins, apply lookahead ONLY on the final encoder layer so
            # total end-to-end lookahead is strictly <= lookahead_bins (not n_layers * lookahead_bins).
            if audio and not bidirectional:
                mask = self._build_encoder_self_attn_mask(valid_lengths, t_enc, attn_dtype,
                                                          lookahead_bins=0, frame_causal=True)
                layer_masks = [mask] * len(encoder.layers)
            elif curriculum:
                mask = self._build_encoder_self_attn_mask(valid_lengths, t_enc, attn_dtype, lookahead_bins=curriculum)
                layer_masks = [mask] * len(encoder.layers)
            elif not bidirectional and self.lookahead_bins is not None and self.lookahead_bins > 0 and len(encoder.layers) > 1:
                base_mask = self._build_encoder_self_attn_mask(valid_lengths, t_enc, attn_dtype, lookahead_bins=0)
                final_mask = self._build_encoder_self_attn_mask(
                    valid_lengths, t_enc, attn_dtype, lookahead_bins=self.lookahead_bins
                )
                layer_masks = [base_mask] * (len(encoder.layers) - 1) + [final_mask]
            elif self.fast_causal_attn and (bidirectional or self.lookahead_bins is None) and getattr(self.whisper.config, "_attn_implementation", "sdpa") == "sdpa":
                attn_mask = None if min(trial_lens) == observed_bins else self._build_cross_attn_mask(valid_lengths, t_enc, dtype=attn_dtype)
                layer_masks = [attn_mask] * len(encoder.layers)
            else:
                attn_mask = self._build_encoder_self_attn_mask(valid_lengths, t_enc, attn_dtype, lookahead_bins=None if bidirectional else -1)
                layer_masks = [attn_mask] * len(encoder.layers)
            for idx, (layer, layer_mask) in enumerate(zip(encoder.layers, layer_masks, strict=True)):
                layer_in = x
                if self._enc_layer_has_head_mask:
                    layer_out = layer(x, attention_mask=layer_mask, layer_head_mask=None)
                else:
                    layer_out = layer(x, attention_mask=layer_mask)
                x = layer_out[0] if isinstance(layer_out, tuple) else layer_out
                x = _apply_encoder_layerdrop(layer_in, x, self.encoder_layerdrop, encoder.training)
                if inter_tap is not None and idx == inter_tap:
                    inter_x = x
            x = encoder.layer_norm(x)
        t_enc = observed_bins + self.prefix_sink_bins
        x = x[:, :t_enc]
        valid_t = torch.arange(t_enc, device=device)[None, :] < valid_lengths[:, None]
        x = x.masked_fill(~valid_t.unsqueeze(-1), 0.0)

        enc_attn_mask = self._build_cross_attn_mask(valid_lengths, t_enc, dtype=torch.float32)
        out = BaseModelOutput(last_hidden_state=x)
        out.__dict__["valid_lengths"] = valid_lengths
        out.__dict__["valid_lengths_cpu"] = [n + self.prefix_sink_bins for n in trial_lens]
        out.__dict__["encoder_attention_mask"] = enc_attn_mask
        out.__dict__["window_offsets"] = torch.zeros(len(trial_lens), dtype=torch.long, device=device)
        if self.ctc_tap == "adapter" or self.phoneme_ctc_head is not None:
            out.__dict__["adapter_out"] = neural[:, :observed_bins]
        if inter_x is not None:
            inter_x = inter_x[:, :t_enc].masked_fill(~valid_t.unsqueeze(-1), 0.0)
            out.__dict__["inter_hidden"] = inter_x[:, self.prefix_sink_bins :]
        return out

    def _incremental_transformer(self, x, keys, values, mask=None, *, return_inter: bool = False):
        encoder = self.whisper.model.encoder
        new_keys, new_values = [], []
        inter_tap = (self.inter_ctc_layer - 1) if (return_inter and self.inter_ctc_head is not None) else None
        inter_h: torch.Tensor | None = None
        for i, layer in enumerate(encoder.layers):
            a = layer.self_attn
            y = layer.self_attn_layer_norm(x)

            def heads(projection):
                return projection(y).reshape(-1, a.num_heads, a.head_dim).transpose(0, 1)

            q, k, v = heads(a.q_proj), heads(a.k_proj), heads(a.v_proj)
            new_keys.append(k)
            new_values.append(v)
            k = torch.cat((keys[i], k), dim=1)
            v = torch.cat((values[i], v), dim=1)
            if mask is None and self.whisper.config._attn_implementation == "sdpa":
                attended = F.scaled_dot_product_attention(
                    q.unsqueeze(0).contiguous(), k.unsqueeze(0), v.unsqueeze(0))
                attended = attended.squeeze(0)
            else:
                scores = (q * a.scaling) @ k.transpose(1, 2)
                if mask is not None:
                    scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
                attended = scores.softmax(-1) @ v
            attended = attended.transpose(0, 1).reshape_as(x)
            x = x + a.out_proj(attended)
            x = x + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(x))))
            if inter_tap is not None and i == inter_tap:
                inter_h = x
        if return_inter:
            return encoder.layer_norm(x), torch.stack(new_keys), torch.stack(new_values), inter_h
        return encoder.layer_norm(x), torch.stack(new_keys), torch.stack(new_values)

    @torch.no_grad()
    def init_incremental_state(self, batch_size=1, max_neural_bins=None, device=None, dtype=None, day_id=None):
        return self._new_incremental_state(batch_size, max_neural_bins, device, dtype, day_id)

    def _new_incremental_state(self, batch_size, max_neural_bins, device, dtype, day_id):
        if self.training or batch_size != 1 or self.lookahead_bins != 0 or not self.adapter.causal:
            raise ValueError("Incremental encoding requires batch-one causal zero-lookahead evaluation")
        encoder = self.whisper.model.encoder
        sink = self.prefix_sink_bins
        capacity = self.neural_capacity or self.max_source_positions
        if max_neural_bins is not None:
            capacity = min(capacity, max_neural_bins)
        if capacity < self.chunk_bins or self.chunk_bins % self.adapter.quantum:
            raise ValueError("Incremental capacity and adapter quantum must fit one chunk")
        weight = self.adapter.project.weight
        options = dict(device=device or weight.device, dtype=dtype or weight.dtype)
        halos = []
        if isinstance(self.adapter, MultiscaleCausalAdapter):
            halos = [torch.zeros(1, c, t, **options) for c, t in self.adapter.state_shapes()]
        else:
            for block in (*self.adapter.down, self.adapter.bottleneck, *self.adapter.refine):
                for conv in (block[0], block[4]):
                    width = 1 if isinstance(conv, BlockCausalConv1d) else conv._left_pad
                    halos.append(torch.zeros(1, conv.in_channels, width, **options))
        if self.causal_input_center_tau_bins:
            halos.append(torch.zeros(1, self.in_channels, 1, **options))
        a = encoder.layers[0].self_attn
        keys = torch.zeros(len(encoder.layers), a.num_heads, sink + capacity, a.head_dim, **options)
        values = torch.zeros_like(keys)
        hidden = weight.new_empty(1, 0, a.num_heads * a.head_dim)
        if sink:
            x = self.prefix_sink + encoder.embed_positions.weight[:sink]
            if self.mode_embedding is not None:
                x = x + self.mode_embedding.weight[0]
            hidden, k, v = self._incremental_transformer(x, keys[:, :, :0], values[:, :, :0])
            keys[:, :, :sink], values[:, :, :sink] = k, v
        return IncrementalEncoderState(
            torch.zeros(1, self.in_channels, self.augment.grid.numel()-1, **options),
            tuple(halos), keys, values, hidden, day_id=day_id,
        )

    def _incremental_frontend(self, raw, smooth_halo, halos, day_id=None):
        pad = raw.eq(-100).all(-1, keepdim=True)
        if self.condition == "closed_form_shift_scale":
            raw = self.pre_adapter(raw)
        signal = torch.cat((smooth_halo.to(raw), raw.masked_fill(pad, 0).transpose(1, 2)), dim=2)
        kernel = (-self.augment.grid.square() / (2 * self.augment.eval_smooth_sd**2)).exp()
        kernel = (kernel / kernel.sum()).to(raw).expand(self.in_channels, 1, -1)
        raw = F.conv1d(signal, kernel, groups=self.in_channels).transpose(1, 2).masked_fill(pad, 0)
        if self.condition != "closed_form_shift_scale":
            raw = self.pre_adapter(raw).masked_fill(pad, 0)
        if self.causal_input_center_tau_bins:
            raw, center_state = center_causal_inputs(raw, self.causal_input_center_tau_bins, halos[-1])
            raw = raw.masked_fill(pad, 0.)
            halos = halos[:-1]
        if self.day_input is not None and day_id is not None:
            raw = self.day_input(raw, [day_id]).masked_fill(pad, 0)
        updated = []

        def pair(block, x):
            for layer in block:
                if isinstance(layer, (CausalConv1d, BlockCausalConv1d)):
                    halo = halos[len(updated)]
                    joined = torch.cat((halo, x), dim=2)
                    updated.append(joined[:, :, -halo.shape[2]:].contiguous())
                    if isinstance(layer, BlockCausalConv1d):
                        # Each call starts on a block boundary at this resolution.
                        right = F.pad(x, (0, 1))[:, :, 1:]
                        edge = (torch.arange(x.shape[2], device=x.device)+1) % layer.block_bins == 0
                        taps = torch.cat((joined[:, :, :-1], x, right.masked_fill(edge, 0)), dim=1)
                        w = layer.weight.transpose(1, 2).reshape(layer.out_channels, -1, 1)
                        x = F.conv1d(taps, w, layer.bias)
                    else:
                        x = F.conv1d(joined, layer.weight, layer.bias)
                else:
                    x = layer(x)
            return x

        h = raw.to(dtype=self.adapter.project.weight.dtype).transpose(1, 2)
        if isinstance(self.adapter, MultiscaleCausalAdapter):
            neural, updated = self.adapter.run_padded(h, halos)
        else:
            skips = []
            for block in self.adapter.down:
                h = pair(block, h)
                skips.append(h)
                h = self.adapter.downsample(h)
            h = pair(self.adapter.bottleneck, h)
            for up, refine, skip in zip(self.adapter.up, self.adapter.refine, reversed(skips)):
                h = pair(refine, torch.cat((skip, up(h)), dim=1))
            neural = self.adapter.project(h)
        if self.causal_input_center_tau_bins:
            updated = (*updated, center_state)
        encoder = self.whisper.model.encoder
        if self.neural_entry_mode == "single_gelu":
            x = F.gelu(encoder.conv2(encoder.conv1(neural))).transpose(1, 2)
        else:
            x = F.gelu(encoder.conv2(F.gelu(encoder.conv1(neural)))).transpose(1, 2)
        return x, neural.transpose(1, 2), signal[:, :, -smooth_halo.shape[2]:].contiguous(), tuple(updated)

    def _encode_block(self, raw, write, smooth, halos, keys, values, day_id, *, return_inter: bool = False):
        n = raw.shape[1]
        padded = F.pad(raw, (0, 0, 0, self.chunk_bins - n), value=-100.) if n < self.chunk_bins else raw
        x, neural, smooth, halos = self._incremental_frontend(padded, smooth, halos, day_id)
        # Always use the same query width in frame mode, including mid-chunk
        # prefixes. Masked padding has no influence and fixes reduction order.
        width = self.chunk_bins if self.unet_causal_mode in FRAME_CAUSAL_MODES else n
        pos = self.whisper.model.encoder.embed_positions.weight[write:write + width]
        if len(pos) < width:
            pos = F.pad(pos, (0, 0, 0, width - len(pos)))
        x = x[:, :width] + pos
        if self.mode_embedding is not None:
            x = x + self.mode_embedding.weight[0]
        mask = None
        if self.unet_causal_mode in FRAME_CAUSAL_MODES:
            mask = torch.arange(write + width, device=x.device) <= torch.arange(write, write + width, device=x.device)[:, None]
        if return_inter:
            hidden, k, v, inter_h = self._incremental_transformer(x, keys, values, mask, return_inter=True)
            inter_slice = inter_h[:, :n] if inter_h is not None else None
            return hidden[:, :n], neural[:, :n], smooth, halos, k[:, :, :n], v[:, :, :n], inter_slice
        hidden, k, v = self._incremental_transformer(x, keys, values, mask)
        return hidden[:, :n], neural[:, :n], smooth, halos, k[:, :, :n], v[:, :, :n]

    def _encode_chunks(self, trial, day_id):
        # Training uses the vectorized encoder. For gradient probes keep a
        # functional KV history; inference can write directly into one cache.
        autograd = torch.is_grad_enabled()
        capacity = self.chunk_bins if autograd else max(self.chunk_bins, len(trial))
        state = self._new_incremental_state(1, capacity, trial.device, None, day_id)
        keys = state.enc_k_cache[:, :, :self.prefix_sink_bins]
        values = state.enc_v_cache[:, :, :self.prefix_sink_bins]
        hidden, adapters, inters = [state.sink_hidden], [], []
        need_inter = self.inter_ctc_head is not None
        smooth, halos = state.smooth_halo, state.unet_halos
        for raw in trial.split(self.chunk_bins):
            if need_inter:
                h, a, smooth, halos, k, v, ih = self._encode_block(
                    raw.unsqueeze(0), keys.shape[2], smooth, halos, keys, values, day_id, return_inter=True
                )
                if ih is not None:
                    inters.append(ih)
            else:
                h, a, smooth, halos, k, v = self._encode_block(
                    raw.unsqueeze(0), keys.shape[2], smooth, halos, keys, values, day_id
                )
            hidden.append(h)
            adapters.append(a)
            if autograd:
                keys, values = torch.cat((keys, k), dim=2), torch.cat((values, v), dim=2)
            else:
                start = keys.shape[2]
                end = start + len(raw)
                state.enc_k_cache[:, :, start:end], state.enc_v_cache[:, :, start:end] = k, v
                keys, values = state.enc_k_cache[:, :, :end], state.enc_v_cache[:, :, :end]
        out = BaseModelOutput(last_hidden_state=torch.cat(hidden, dim=1))
        size = len(trial) + self.prefix_sink_bins
        lengths = torch.tensor([size], device=trial.device)
        out.__dict__.update(valid_lengths=lengths, valid_lengths_cpu=[size],
                            encoder_attention_mask=self._build_cross_attn_mask(lengths, size),
                            window_offsets=torch.zeros_like(lengths))
        if self.ctc_tap == "adapter" or self.phoneme_ctc_head is not None:
            out.__dict__["adapter_out"] = torch.cat(adapters, dim=1)
        if need_inter and inters:
            out.__dict__["inter_hidden"] = torch.cat(inters, dim=1)
        return out

    @torch.no_grad()
    def encode_chunk_incremental(self, chunk_16_bins, state, *, final=False):
        raw = chunk_16_bins
        if raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[2] != self.in_channels or not 0 < raw.shape[1] <= self.chunk_bins:
            raise ValueError("Expected up to one neural chunk")
        if self.unet_causal_mode not in FRAME_CAUSAL_MODES and (state.pos_offset % self.chunk_bins or
                                                    (raw.shape[1] != self.chunk_bins and not final)):
            raise ValueError("Block attention requires a complete chunk except on final flush")
        if self.prefix_sink_bins + state.pos_offset + raw.shape[1] > state.enc_k_cache.shape[2]:
            raise ValueError("Incremental encoder capacity exceeded")
        outputs, logits = [], []
        while raw.shape[1]:
            pending = state.pending_chunk
            old = pending.shape[1] if pending is not None else 0
            take = min(self.chunk_bins - old, raw.shape[1])
            block = raw[:, :take] if pending is None else torch.cat((pending, raw[:, :take]), dim=1)
            write = self.prefix_sink_bins + state.pos_offset - old
            end = write + block.shape[1]
            h, a, smooth, halos, k, v = self._encode_block(block, write, state.smooth_halo, state.unet_halos,
                state.enc_k_cache[:, :, :write], state.enc_v_cache[:, :, :write], state.day_id)
            outputs.append(h[:, old:])
            logits.append(self.ctc_head(a if self.ctc_tap == "adapter" else h)[:, old:])
            state.enc_k_cache[:, :, write:end], state.enc_v_cache[:, :, write:end] = k, v
            state.pos_offset += take
            if block.shape[1] == self.chunk_bins:
                state.smooth_halo, state.unet_halos, state.pending_chunk = smooth, halos, None
            else:
                state.pending_chunk = block.clone()
            raw = raw[:, take:]
        return torch.cat(outputs, 1), torch.cat(logits, 1), state

    def ctc_log_probs(self, encoder_outputs: BaseModelOutput) -> tuple[torch.Tensor, torch.LongTensor]:
        hidden = (
            encoder_outputs.adapter_out if self.ctc_tap == "adapter"
            else encoder_outputs.last_hidden_state[:, self.prefix_sink_bins:]
        )
        logits = self.ctc_head(hidden).float()
        log_probs = F.log_softmax(logits, dim=-1)
        valid_lengths = getattr(encoder_outputs, "valid_lengths", None)
        if valid_lengths is None:
            valid_lengths = torch.full(
                (hidden.size(0),),
                hidden.size(1),
                dtype=torch.long,
                device=hidden.device,
            )
        else:
            valid_lengths = valid_lengths - self.prefix_sink_bins
        return log_probs, valid_lengths

    def ctc_loss_from_encoder(
        self,
        encoder_outputs: BaseModelOutput,
        ctc_targets: Sequence[Sequence[int]],
        *,
        silence_ctc_weight: float = 0.2,
        staged_ctc: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        log_probs, valid_lengths = self.ctc_log_probs(encoder_outputs)
        enc_cpu = getattr(encoder_outputs, "valid_lengths_cpu", None)
        valid_cpu = [n - self.prefix_sink_bins for n in enc_cpu] if enc_cpu is not None else None
        return self._ctc_loss(
            log_probs, valid_lengths, ctc_targets, silence_ctc_weight, valid_lens_cpu=valid_cpu, staged_ctc=staged_ctc
        )

    def phoneme_loss_from_encoder(self, encoder, targets, silence_ctc_weight, *, staged_ctc=None):
        if self.phoneme_ctc_head is None or targets is None:
            raise ValueError("Adapter phoneme CTC requires an enabled head and aligned transcript targets")
        probs = self.phoneme_ctc_head(encoder.adapter_out).float().log_softmax(-1)
        enc_cpu = getattr(encoder, "valid_lengths_cpu", None)
        valid_cpu = [n - self.prefix_sink_bins for n in enc_cpu] if enc_cpu is not None else None
        return self._ctc_loss(
            probs,
            encoder.valid_lengths - self.prefix_sink_bins,
            targets,
            silence_ctc_weight,
            valid_lens_cpu=valid_cpu,
            staged_ctc=staged_ctc,
        )

    def inter_phoneme_loss_from_encoder(self, encoder, targets, silence_ctc_weight, *, staged_ctc=None):
        if self.inter_ctc_head is None or targets is None:
            raise ValueError("Intermediate phoneme CTC requires an enabled head and aligned transcript targets")
        probs = self.inter_ctc_head(encoder.inter_hidden).float().log_softmax(-1)
        enc_cpu = getattr(encoder, "valid_lengths_cpu", None)
        valid_cpu = [n - self.prefix_sink_bins for n in enc_cpu] if enc_cpu is not None else None
        return self._ctc_loss(
            probs,
            encoder.valid_lengths - self.prefix_sink_bins,
            targets,
            silence_ctc_weight,
            valid_lens_cpu=valid_cpu,
            staged_ctc=staged_ctc,
        )

    @staticmethod
    def _ctc_loss(log_probs, valid_lengths, ctc_targets, silence_ctc_weight, *, valid_lens_cpu=None, staged_ctc=None):
        bsz = log_probs.size(0)
        if len(ctc_targets) != bsz:
            raise ValueError(f"Expected {bsz} CTC targets, got {len(ctc_targets)}")
        if bsz == 0:
            return log_probs.sum() * 0.0

        if valid_lens_cpu is None:
            valid_lens_cpu = valid_lengths.detach().cpu().tolist()
        active_idx = []
        for i, tgt in enumerate(ctc_targets):
            if len(tgt) > 0:
                repeats = sum(1 for a, b in zip(tgt, tgt[1:]) if a == b)
                if len(tgt) + repeats <= int(valid_lens_cpu[i]):
                    active_idx.append(i)
        silent_idx = [i for i, tgt in enumerate(ctc_targets) if len(tgt) == 0]
        denom = len(active_idx) + len(silent_idx)
        if denom == 0:
            return log_probs.sum() * 0.0

        total_loss = log_probs.sum() * 0.0
        if active_idx:
            dev = log_probs.device
            all_active = len(active_idx) == bsz
            if all_active:
                lp_act = log_probs.transpose(0, 1)  # (T, B, V) - zero-copy view
                in_lens = torch.tensor([int(v) for v in valid_lens_cpu], dtype=torch.long)
            else:
                act_t = torch.tensor(active_idx, dtype=torch.long, device=dev)
                lp_act = log_probs.index_select(0, act_t).transpose(0, 1)  # (T, N_act, V)
                in_lens = torch.tensor([int(valid_lens_cpu[i]) for i in active_idx], dtype=torch.long)
            if staged_ctc is not None and all_active:
                flat_cpu, tgt_lens, tgt_lens_f_cpu = staged_ctc
                flat_tgts = flat_cpu.to(dev, non_blocking=True)
                tgt_lens_dev = tgt_lens_f_cpu.to(dev, non_blocking=True)
            else:
                tgt_lens = torch.tensor([len(ctc_targets[i]) for i in active_idx], dtype=torch.long)
                flat_tgts = torch.tensor(
                    [tok for i in active_idx for tok in ctc_targets[i]],
                    dtype=torch.long,
                    device=dev,
                )
                tgt_lens_dev = tgt_lens.to(dev).float()
            raw_ctc = F.ctc_loss(
                lp_act,
                flat_tgts,
                in_lens,
                tgt_lens,
                blank=CTC_BLANK_ID,
                reduction="none",
                zero_infinity=True,
            )
            total_loss = total_loss + (raw_ctc / tgt_lens_dev).sum()

        if silent_idx and silence_ctc_weight != 0.0:
            silent_terms = []
            for b_idx in silent_idx:
                length_b = int(valid_lens_cpu[b_idx])
                silent_terms.append(-log_probs[b_idx, :length_b, CTC_BLANK_ID].mean())
            total_loss = total_loss + float(silence_ctc_weight) * torch.stack(silent_terms).sum()

        return total_loss / float(denom)

    def forward(
        self,
        trials: Sequence[torch.Tensor],
        decoder_input_ids: torch.Tensor,
        *,
        apply_jitter: bool = True,
        jitter_mask: torch.Tensor | Sequence[bool] | None = None,
    ) -> torch.Tensor:
        """Teacher-forced logits given unpadded 50 Hz neural trials and decoder inputs."""
        encoder_outputs = self.encode(trials, apply_jitter=apply_jitter, jitter_mask=jitter_mask)
        with self._inject_encoder_attention_mask(encoder_outputs.encoder_attention_mask):
            return self.whisper(
                encoder_outputs=encoder_outputs,
                decoder_input_ids=decoder_input_ids,
                use_cache=False,
            ).logits

    def loss_with_parts(
        self,
        trials: Sequence[torch.Tensor],
        targets: Sequence[Sequence[int]],
        prompt: Sequence[int],
        *,
        ctc_targets: Sequence[Sequence[int]] | None = None,
        phoneme_targets: Sequence[Sequence[int]] | None = None,
        label_smoothing: float = 0.0,
        day_ids: Sequence[int] | None = None,
        lambda_ctc: float = 0.3,
        silence_ctc_weight: float = 0.2,
        ce_weight: float = 1.0,
        ctc_weight: float = 1.0,
        apply_jitter: bool = True,
        jitter_mask: torch.Tensor | Sequence[bool] | None = None,
        staged_decoder: torch.Tensor | None = None,
        sync_parts: bool = True,
    ) -> tuple[torch.Tensor, dict]:
        if len(trials) != len(targets):
            raise ValueError(f"Expected {len(trials)} targets, got {len(targets)}")
        cfg = self.whisper.config
        encoder_outputs = self.encode(trials, apply_jitter=apply_jitter, jitter_mask=jitter_mask, day_ids=day_ids)
        device = encoder_outputs.last_hidden_state.device
        if staged_decoder is not None:
            dec_in, lbl = staged_decoder.to(device, non_blocking=True).unbind(0)
        else:
            inputs = [list(prompt) + list(y[:-1]) for y in targets]
            labels = [[-100] * (len(prompt) - 1) + list(y) for y in targets]
            length = max(map(len, inputs))
            if length > cfg.max_target_positions:
                raise ValueError("Transcription exceeds Whisper decoder context")
            pad_id = int(cfg.pad_token_id)
            pair = torch.tensor(
                [[row + [pad_id] * (length - len(row)) for row in inputs],
                 [row + [-100] * (length - len(row)) for row in labels]],
                dtype=torch.long,
            ).to(device)
            dec_in, lbl = pair.unbind(0)

        dec_hidden = forward_whisper_decoder_hidden(
            self, encoder_outputs, dec_in, allow_fast=bool(self.fast_causal_attn)
        )
        valid_mask = lbl.ne(-100)
        valid_logits = self.whisper.proj_out(dec_hidden[valid_mask])
        ce_loss = F.cross_entropy(valid_logits.float(), lbl[valid_mask], label_smoothing=label_smoothing)
        zero = ce_loss.new_zeros(())

        if ctc_targets is not None and lambda_ctc > 0:
            ctc_loss = self.ctc_loss_from_encoder(
                encoder_outputs,
                ctc_targets,
                silence_ctc_weight=silence_ctc_weight,
            )
            total = float(ce_weight) * ce_loss + float(ctc_weight) * float(lambda_ctc) * ctc_loss
            ctc_detached = ctc_loss.detach()
        else:
            total = float(ce_weight) * ce_loss
            ctc_detached = zero

        phoneme_loss = None
        if self.aux_phoneme_ctc_weight:
            phoneme_loss = self.phoneme_loss_from_encoder(encoder_outputs, phoneme_targets, silence_ctc_weight)
            total = total + ctc_weight * self.aux_phoneme_ctc_weight * phoneme_loss

        inter_loss = None
        if self.inter_ctc_weight and self.inter_ctc_head is not None:
            inter_loss = self.inter_phoneme_loss_from_encoder(encoder_outputs, phoneme_targets, silence_ctc_weight)
            total = total + ctc_weight * self.inter_ctc_weight * inter_loss

        if not sync_parts:
            parts_t = {
                "total": total.detach(),
                "ce": ce_loss.detach(),
                "ctc": ctc_detached,
            }
            if phoneme_loss is not None:
                parts_t["phoneme_ctc"] = phoneme_loss.detach()
            if inter_loss is not None:
                parts_t["inter_ctc"] = inter_loss.detach()
            return total, parts_t

        parts = {
            "total": float(total.detach().item()),
            "ce": float(ce_loss.detach().item()),
            "ctc": float(ctc_detached.item()) if ctc_targets is not None and lambda_ctc > 0 else 0.0,
        }
        if phoneme_loss is not None:
            parts["phoneme_ctc"] = phoneme_loss.detach().item()
        if inter_loss is not None:
            parts["inter_ctc"] = inter_loss.detach().item()
        return total, parts

    def loss(self, trials, targets, prompt, **kwargs) -> torch.Tensor:
        return self.loss_with_parts(trials, targets, prompt, **kwargs)[0]

    def _select_alignment_heads(self) -> tuple[list[int], dict[int, list[int]]]:
        decoder = self.whisper.model.decoder
        n_layers = len(decoder.layers)
        n_heads = int(getattr(decoder.layers[0].encoder_attn, "num_heads", self.whisper.config.decoder_attention_heads))
        raw_heads = getattr(self.whisper.generation_config, "alignment_heads", None)
        cand = [tuple(int(x) for x in h) for h in raw_heads] if raw_heads else list(DEFAULT_WHISPER_BASE_EN_ALIGN_HEADS)
        filtered = [(l_idx, h_idx) for l_idx, h_idx in cand if 0 <= l_idx < n_layers and 0 <= h_idx < n_heads]
        if not filtered:
            filtered = [(n_layers - 1, h_idx) for h_idx in range(n_heads)]
        heads_by_layer: dict[int, list[int]] = {}
        for l_idx, h_idx in filtered:
            heads_by_layer.setdefault(l_idx, []).append(h_idx)
        return sorted(heads_by_layer), heads_by_layer

    def _no_speech_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        probs = logits.float().softmax(-1)
        eos = int(self.whisper.config.eos_token_id)
        wait = self.wait_token_id
        has_wait = 0 <= wait < probs.shape[-1]
        if self.stop_mode == "eos":
            return probs[:, eos] + probs[:, wait] if has_wait and wait != eos else probs[:, eos]
        return probs[:, wait] if has_wait else probs.new_zeros(len(probs))

    @torch.no_grad()
    def no_speech_probability(self, encoder_outputs, prefix_tokens: Sequence[int]) -> list[float]:
        hidden = encoder_outputs.last_hidden_state
        ids = torch.tensor(prefix_tokens, device=hidden.device).expand(hidden.size(0), -1)
        with self._inject_encoder_attention_mask(getattr(encoder_outputs, "encoder_attention_mask", None)):
            out = self.whisper(encoder_outputs=encoder_outputs, decoder_input_ids=ids, use_cache=False)
        return self._no_speech_from_logits(out.logits[:, -1]).tolist()

    @torch.no_grad()
    def streaming_greedy(
        self,
        encoder_outputs: BaseModelOutput,
        prompt: Sequence[int],
        committed_batch: Sequence[Sequence[int]],
        max_tokens: int,
        *,
        allow_empty_start: bool = True,
        allow_wait: bool = False,
        return_attn_peaks: bool = False,
    ) -> StreamingDecodeBatch:
        hidden = encoder_outputs.last_hidden_state
        device = hidden.device
        batch_size = len(committed_batch)
        if batch_size != hidden.size(0):
            raise ValueError(
                f"committed_batch length ({batch_size}) != encoder_outputs batch ({hidden.size(0)})"
            )
        if batch_size == 0:
            return StreamingDecodeBatch(
                tokens=[],
                logprobs=[],
                stop_tokens=[],
                stop_logprobs=[],
                ended=[],
                waited=[],
                no_speech_probs=[],
                attn_peaks_bins=[] if return_attn_peaks else None,
                attn_valid_mass=[] if return_attn_peaks else None,
            )

        cfg = self.whisper.generation_config
        eos = int(self.whisper.config.eos_token_id)
        wait_id = int(self.wait_token_id)
        max_pos = int(self.whisper.config.max_target_positions)
        vocab_size = int(self.whisper.config.vocab_size)
        use_wait = bool(allow_wait and 0 <= wait_id < vocab_size and wait_id != eos)

        enc_mask = getattr(encoder_outputs, "encoder_attention_mask", None)
        valid_lengths = getattr(encoder_outputs, "valid_lengths", None)
        if valid_lengths is None:
            valid_lengths = torch.full((batch_size,), hidden.size(1), dtype=torch.long, device=device)

        suppress = [int(t) for t in (cfg.suppress_tokens or []) if 0 <= int(t) < vocab_size]
        begin_suppress = [int(t) for t in (cfg.begin_suppress_tokens or []) if 0 <= int(t) < vocab_size]
        if allow_empty_start or use_wait:
            suppress = [t for t in suppress if t != eos]
            begin_suppress = [t for t in begin_suppress if t != eos]
        if use_wait:
            suppress = [t for t in suppress if t != wait_id]
            begin_suppress = [t for t in begin_suppress if t != wait_id]

        if use_wait:
            high_mask = torch.ones(vocab_size, dtype=torch.bool, device=device)
            high_mask[: eos + 1] = False
            high_mask[wait_id] = False
        else:
            high_mask = None
        suppress_t = torch.tensor(suppress, dtype=torch.long, device=device) if suppress else None
        begin_suppress_t = torch.tensor(begin_suppress, dtype=torch.long, device=device) if begin_suppress else None

        groups: dict[int, list[int]] = {}
        for i, comm in enumerate(committed_batch):
            groups.setdefault(len(comm), []).append(i)

        out_tokens: list[list[int]] = [[] for _ in range(batch_size)]
        out_lps: list[list[float]] = [[] for _ in range(batch_size)]
        out_stop_tokens: list[int] = [int(wait_id if use_wait else eos) for _ in range(batch_size)]
        out_stop_lps: list[float] = [0.0 for _ in range(batch_size)]
        out_ended: list[bool] = [False for _ in range(batch_size)]
        out_waited: list[bool] = [False for _ in range(batch_size)]
        out_no_speech: list[float] = [0.0 for _ in range(batch_size)]
        out_peaks: list[list[float]] | None = [[] for _ in range(batch_size)] if return_attn_peaks else None
        out_mass: list[list[float]] | None = [[] for _ in range(batch_size)] if return_attn_peaks else None

        decoder = self.whisper.model.decoder
        captured_q: dict[int, torch.Tensor] = {}
        align_hooks = []
        align_layer_idxs: list[int] = []
        heads_by_layer: dict[int, list[int]] = {}
        enc_k_proj: dict[int, torch.Tensor] = {}

        try:
            if return_attn_peaks:
                align_layer_idxs, heads_by_layer = self._select_alignment_heads()

                def _make_q_hook(layer_idx: int):
                    def _hook(_mod, args, kwargs, _out):
                        h = args[0] if args else kwargs["hidden_states"]
                        captured_q[layer_idx] = h.detach()

                    return _hook

                for l_idx in align_layer_idxs:
                    layer = decoder.layers[l_idx]
                    align_hooks.append(layer.encoder_attn.register_forward_hook(_make_q_hook(l_idx), with_kwargs=True))
                    enc_k_proj[l_idx] = layer.encoder_attn.k_proj(hidden).detach()

            for c_len, idxs in groups.items():
                idx_t = torch.tensor(idxs, device=device, dtype=torch.long)
                sub_hidden = hidden.index_select(0, idx_t)
                sub_enc = BaseModelOutput(last_hidden_state=sub_hidden)
                sub_mask = enc_mask.index_select(0, idx_t) if enc_mask is not None else None
                prefix_rows = [list(prompt) + list(committed_batch[i]) for i in idxs]
                ids = torch.tensor(prefix_rows, device=device, dtype=torch.long)
                finished = torch.zeros(len(idxs), dtype=torch.bool, device=device)
                steps: list[torch.Tensor] = []
                scores: list[torch.Tensor] = []
                peaks_steps: list[list[float]] = []
                mass_steps: list[list[float]] = []
                step0_ns = [0.0] * len(idxs)
                cache = None
                max_new = max(0, min(max_tokens - c_len, max_pos - ids.shape[1] + 1))
                sub_k = {l_idx: k.index_select(0, idx_t) for l_idx, k in enc_k_proj.items()} if return_attn_peaks else {}

                with self._inject_encoder_attention_mask(sub_mask):
                    for step in range(max_new):
                        captured_q.clear()
                        out = self.whisper(
                            encoder_outputs=sub_enc,
                            decoder_input_ids=ids,
                            past_key_values=cache,
                            use_cache=True,
                        )
                        raw_logits = out.logits[:, -1].float()
                        if step == 0 and c_len == 0:
                            step0_ns = self._no_speech_from_logits(raw_logits).tolist()

                        logits = raw_logits.clone()
                        lp = raw_logits.log_softmax(-1)
                        if high_mask is not None:
                            logits[:, high_mask] = -torch.inf
                        else:
                            logits[:, eos + 1 :] = -torch.inf
                        if suppress_t is not None:
                            logits[:, suppress_t] = -torch.inf
                        if step == 0 and c_len == 0 and begin_suppress_t is not None:
                            logits[:, begin_suppress_t] = -torch.inf

                        next_ids = logits.argmax(-1, keepdim=True)
                        steps.append(next_ids[:, 0])
                        scores.append(lp.gather(1, next_ids)[:, 0])

                        if return_attn_peaks and captured_q:
                            full_prob_sum = None
                            raw_score_sum = None
                            n_selected_heads = 0
                            for l_idx in align_layer_idxs:
                                ea = decoder.layers[l_idx].encoder_attn
                                n_heads = int(getattr(ea, "num_heads", self.whisper.config.decoder_attention_heads))
                                q_raw = ea.q_proj(captured_q[l_idx][:, -1:, :])
                                bsz_sub, _, dim = q_raw.shape
                                hdim = dim // n_heads
                                scaling = float(getattr(ea, "scaling", hdim ** -0.5))
                                q = q_raw * scaling
                                qh = q.view(bsz_sub, 1, n_heads, hdim).transpose(1, 2)
                                kh = sub_k[l_idx].view(bsz_sub, -1, n_heads, hdim).transpose(1, 2)
                                sel = torch.tensor(heads_by_layer[l_idx], device=device, dtype=torch.long)
                                qh_sel = qh.index_select(1, sel)
                                kh_sel = kh.index_select(1, sel)
                                sc = torch.matmul(qh_sel, kh_sel.transpose(-2, -1)).float().squeeze(2)
                                if sub_mask is not None:
                                    sc_masked = sc + sub_mask[:, :, 0, :].to(device=sc.device, dtype=sc.dtype)
                                else:
                                    sc_masked = sc
                                pr = sc_masked.softmax(dim=-1)
                                full_prob_sum = pr.sum(dim=1) if full_prob_sum is None else full_prob_sum + pr.sum(dim=1)
                                raw_score_sum = sc.sum(dim=1) if raw_score_sum is None else raw_score_sum + sc.sum(dim=1)
                                n_selected_heads += len(heads_by_layer[l_idx])

                            full_prob_mean = full_prob_sum / max(1, n_selected_heads)
                            raw_score_mean = raw_score_sum / max(1, n_selected_heads)

                            step_peaks: list[float] = []
                            step_mass: list[float] = []
                            for bi, orig_i in enumerate(idxs):
                                vf = int(valid_lengths[orig_i].item())
                                vf = max(1, min(vf, raw_score_mean.shape[-1]))
                                valid_mass = float(full_prob_mean[bi, :vf].sum().item())
                                w_masked = raw_score_mean[bi, :vf].softmax(dim=-1)
                                step_peaks.append(float(int(w_masked.argmax()) - self.prefix_sink_bins))
                                step_mass.append(valid_mass)
                            peaks_steps.append(step_peaks)
                            mass_steps.append(step_mass)

                        is_stop = next_ids[:, 0].eq(eos)
                        if use_wait:
                            is_stop = is_stop | next_ids[:, 0].eq(wait_id)
                        finished |= is_stop
                        if finished.all():
                            break
                        ids = next_ids
                        cache = out.past_key_values

                gen_toks = torch.stack(steps, 1).tolist() if steps else [[] for _ in idxs]
                gen_lps = torch.stack(scores, 1).tolist() if scores else [[] for _ in idxs]
                for bi, orig_i in enumerate(idxs):
                    row_t = gen_toks[bi]
                    row_lp = gen_lps[bi]
                    stop_pos = None
                    for pos_i, tok in enumerate(row_t):
                        if tok == eos or (use_wait and tok == wait_id):
                            stop_pos = pos_i
                            break
                    comm = list(committed_batch[orig_i])
                    if stop_pos is not None:
                        stop_tok = int(row_t[stop_pos])
                        n = stop_pos
                        out_stop_tokens[orig_i] = stop_tok
                        out_stop_lps[orig_i] = float(row_lp[stop_pos])
                        out_ended[orig_i] = bool(stop_tok == eos)
                        out_waited[orig_i] = bool(use_wait and stop_tok == wait_id)
                    else:
                        n = len(row_t)
                        out_stop_tokens[orig_i] = int(wait_id if use_wait else eos)
                        out_stop_lps[orig_i] = 0.0
                        out_ended[orig_i] = False
                        out_waited[orig_i] = False

                    out_tokens[orig_i] = comm + row_t[:n]
                    out_lps[orig_i] = [0.0] * len(comm) + row_lp[:n]
                    out_no_speech[orig_i] = float(step0_ns[bi])
                    if out_peaks is not None and out_mass is not None:
                        out_peaks[orig_i] = [0.0] * len(comm) + [peaks_steps[s][bi] for s in range(n)]
                        out_mass[orig_i] = [1.0] * len(comm) + [mass_steps[s][bi] for s in range(n)]
        finally:
            for handle in align_hooks:
                handle.remove()

        return StreamingDecodeBatch(
            tokens=out_tokens,
            logprobs=out_lps,
            stop_tokens=out_stop_tokens,
            stop_logprobs=out_stop_lps,
            ended=out_ended,
            waited=out_waited,
            no_speech_probs=out_no_speech,
            attn_peaks_bins=out_peaks,
            attn_valid_mass=out_mass,
        )

    @torch.no_grad()
    def streaming_beam(
        self,
        encoder_outputs: BaseModelOutput,
        prefix_tokens: Sequence[int],
        committed_tokens: Sequence[Sequence[int]],
        max_new_tokens: int,
        *,
        beam_size: int = 2,
        ctc_scorer_mode: str = "legacy",
        save_nbest: int = 0,
        length_penalty: float = 0.6,
        tokenizer=None,
        ctc_beam_weight: float = 0.0,
        bpe_lexicon_penalty: float = 0.0,
        lexicon: set[str] | None = None,
        allow_empty_start: bool = True,
        allow_wait: bool = False,
        suppress_tokens: Sequence[int] | None = None,
        begin_suppress_tokens: Sequence[int] | None = None,
        max_total_tokens: int | None = None,
    ) -> StreamingDecodeBatch:
        """Score live beams in one decoder batch per step and rank stopped hypotheses separately."""
        hidden = encoder_outputs.last_hidden_state
        if len(committed_tokens) != hidden.size(0) or not prefix_tokens:
            raise ValueError("Beam search requires a prompt and one committed prefix per encoder row")
        if save_nbest < 0 or ctc_scorer_mode not in ("legacy", "unnorm"):
            raise ValueError("Invalid N-best size or CTC scorer mode")
        if beam_size < 1 or max_new_tokens < 0 or not math.isfinite(length_penalty) or length_penalty < 0:
            raise ValueError("Invalid beam size, generation length, or length penalty")
        cfg = self.whisper.config
        gen = self.whisper.generation_config
        eos, wait = int(cfg.eos_token_id), self.wait_token_id
        use_wait = allow_wait and 0 <= wait < cfg.vocab_size and wait != eos
        permitted_stops = (eos, wait) if use_wait else (eos,)
        default_stop = wait if use_wait else eos
        raw_suppress = gen.suppress_tokens if suppress_tokens is None else suppress_tokens
        raw_begin = gen.begin_suppress_tokens if begin_suppress_tokens is None else begin_suppress_tokens
        always_allowed = ({eos} if allow_empty_start or use_wait else set()) | ({wait} if use_wait else set())
        suppress = [t for t in (raw_suppress or ()) if 0 <= t < cfg.vocab_size and t not in always_allowed]
        begin = [t for t in (raw_begin or ()) if 0 <= t < cfg.vocab_size and t not in always_allowed]
        allowed = torch.arange(cfg.vocab_size, device=hidden.device) <= eos
        if use_wait:
            allowed[wait] = True
        allowed[suppress] = False

        scorers = []
        if ctc_beam_weight or bpe_lexicon_penalty:
            if (not 0 <= ctc_beam_weight < math.inf or not 0 <= bpe_lexicon_penalty < math.inf
                    or tokenizer is None or (bpe_lexicon_penalty and not lexicon)):
                raise ValueError("Hybrid decoding requires finite nonnegative weights, tokenizer and requested lexicon")
            if ctc_beam_weight:
                probs, lengths = self.ctc_log_probs(encoder_outputs)
            for row in range(hidden.size(0)):
                frames = probs[row, :int(lengths[row])] if ctc_beam_weight else None
                scorers.append(PrefixBeamScorer(tokenizer, frames, ctc_beam_weight, lexicon, bpe_lexicon_penalty, ctc_scorer_mode))
        ns = [0.0 for _ in committed_tokens]
        mask = getattr(encoder_outputs, "encoder_attention_mask", None)
        nbest = [[] for _ in committed_tokens] if save_nbest else None
        paths = [[] for _ in committed_tokens]
        scores = [[] for _ in committed_tokens]
        stops = [default_stop for _ in committed_tokens]
        stop_scores = [0.0 for _ in committed_tokens]
        ended = [False for _ in committed_tokens]
        waited = [False for _ in committed_tokens]
        groups: dict[int, list[int]] = {}
        for row, comm in enumerate(committed_tokens):
            groups.setdefault(len(comm), []).append(row)

        for comm_len, rows in groups.items():
            count = min(max_new_tokens, int(cfg.max_target_positions) - len(prefix_tokens) - comm_len + 1)
            if max_total_tokens is not None:
                count = min(count, max_total_tokens - comm_len)
            if count <= 0:
                continue
            live = {row: [(0.0, (), (), 0)] for row in rows}
            # Each terminal stores (length-normalized score, path, log-probs, stop, stop log-prob).
            best: dict[int, tuple] = {}
            finished = {row: [] for row in rows} if save_nbest else {}
            cache = None
            max_penalty = count ** length_penalty
            for step in range(count):
                items = [(row, path) for row, beams in live.items() for path in beams]
                if not items:
                    break
                select = torch.tensor([row for row, _ in items], device=hidden.device)
                ids = torch.tensor(
                    [[path[1][-1]] if cache is not None else
                     list(prefix_tokens) + list(committed_tokens[row]) + list(path[1]) for row, path in items],
                    device=hidden.device,
                )
                sub = BaseModelOutput(last_hidden_state=hidden.index_select(0, select))
                with self._inject_encoder_attention_mask(mask.index_select(0, select) if mask is not None else None):
                    out = self.whisper(
                        encoder_outputs=sub, decoder_input_ids=ids, past_key_values=cache, use_cache=True
                    )
                raw_logits = out.logits[:, -1].float()
                lp = raw_logits.log_softmax(-1).masked_fill(~allowed, -torch.inf)
                if step == 0 and comm_len == 0:
                    for row, probability in zip(rows, self._no_speech_from_logits(raw_logits).tolist(), strict=True):
                        ns[row] = probability
                    lp[:, begin] = -torch.inf
                terminal = lp[:, list(permitted_stops)].tolist()
                lp[:, list(permitted_stops)] = -torch.inf
                shortlist = 4 * beam_size if scorers else beam_size
                value, token = lp.topk(min(shortlist, cfg.vocab_size), dim=-1)
                next_live: dict[int, list] = {}
                penalty = (step + 1) ** length_penalty
                for parent, ((row, (acc, path, lps, _)), values, tokens, stop_lps) in enumerate(zip(
                    items, value.tolist(), token.tolist(), terminal, strict=True,
                )):
                    terminal_bonus = 0.0
                    if scorers:
                        absolute_path = (*committed_tokens[row], *path)
                        terminal_bonus = scorers[row].score([absolute_path], terminal=True)[0]
                    for stop, stop_lp in zip(permitted_stops, stop_lps, strict=True):
                        if math.isfinite(stop_lp):
                            candidate = ((acc + stop_lp) / penalty + terminal_bonus, path, lps, stop, stop_lp)
                            if save_nbest and math.isfinite(candidate[0]):
                                # EOS and WAIT can finish the same token sequence. Keep its better stop.
                                ranked = finished[row]
                                if not ranked or len(ranked) < save_nbest or candidate[0] > ranked[-1][0]:
                                    duplicate = next((c for c in ranked if c[1] == path), None)
                                    if duplicate is None or candidate[0] > duplicate[0]:
                                        if duplicate is not None:
                                            ranked.remove(duplicate)
                                        ranked.append(candidate)
                                        ranked.sort(key=lambda c: c[0], reverse=True)
                                        del ranked[save_nbest:]
                            if row not in best or candidate[0] > best[row][0]:
                                best[row] = candidate
                    for prob, tok in zip(values, tokens, strict=True):
                        if math.isfinite(prob):
                            next_live.setdefault(row, []).append((acc + prob, (*path, tok), (*lps, prob), parent))
                live = {}
                for row, beams in next_live.items():
                    if scorers:
                        bonuses = scorers[row].score([(*committed_tokens[row], *b[1]) for b in beams], terminal=False)
                        ranked = sorted(zip(beams, bonuses), key=lambda pair: pair[0][0]/penalty + pair[1],
                                        reverse=True)
                        live[row] = [b for b, _ in ranked[:beam_size]]
                    else:
                        live[row] = sorted(beams, key=lambda b: b[0], reverse=True)[:beam_size]
                # CTC and partial-word bonuses can improve as a path grows.
                if not scorers and save_nbest:
                    live = {row: beams for row, beams in live.items()
                            if len(finished[row]) < save_nbest or beams[0][0] / max_penalty > finished[row][-1][0]}
                elif not scorers:
                    live = {row: beams for row, beams in live.items()
                            if row not in best or beams[0][0] / max_penalty > best[row][0]}
                if step + 1 < count and live and out.past_key_values is not None:
                    parents = torch.tensor(
                        [beam[3] for beams in live.values() for beam in beams], device=hidden.device
                    )
                    cache = out.past_key_values
                    if hasattr(cache, "reorder_cache"):
                        cache.reorder_cache(parents)
                    else:
                        cache = tuple(tuple(t.index_select(0, parents) for t in layer) for layer in cache)

            for row in rows:
                if nbest is not None:
                    nbest[row] = [dict(tokens=[*committed_tokens[row], *path], score=score, stop_token=stop)
                                  for score, path, _, stop, _ in finished[row]]
                result = best.get(row, (-math.inf, (), (), None, 0.0))
                if row in live:
                    remaining = live[row] if scorers else live[row][:1]
                    bonuses = (scorers[row].score([(*committed_tokens[row], *b[1]) for b in remaining],
                                                  terminal=True) if scorers else [0.0])
                    for (acc, path, lps, _), bonus in zip(remaining, bonuses, strict=True):
                        score = acc / (len(path) ** length_penalty) + bonus
                        if score > result[0]:
                            result = (score, path, lps, None, 0.0)
                _, path, lps, stop, stop_lp = result
                paths[row], scores[row] = list(path), list(lps)
                if stop is not None:
                    stops[row], stop_scores[row] = stop, stop_lp
                    ended[row], waited[row] = stop == eos, use_wait and stop == wait

        return StreamingDecodeBatch(
            tokens=[list(comm) + path for comm, path in zip(committed_tokens, paths, strict=True)],
            logprobs=[[0.0] * len(comm) + score for comm, score in zip(committed_tokens, scores, strict=True)],
            stop_tokens=stops, stop_logprobs=stop_scores, ended=ended, waited=waited, no_speech_probs=ns, nbest=nbest,
        )

    @torch.no_grad()
    def greedy(
        self,
        trials: Sequence[torch.Tensor],
        prompt: Sequence[int],
        max_tokens: int,
        *,
        allow_empty_start: bool = False,
        allow_wait: bool = False,
        day_ids: Sequence[int] | None = None,
        bidirectional: bool = False,
    ) -> list[CausalDecode]:
        self.eval()
        encoder_outputs = self.encode(trials, apply_jitter=False, day_ids=day_ids, bidirectional=bidirectional)
        batch = self.streaming_greedy(
            encoder_outputs,
            prompt,
            [[] for _ in trials],
            max_tokens,
            allow_empty_start=allow_empty_start,
            allow_wait=allow_wait,
            return_attn_peaks=False,
        )
        results: list[CausalDecode] = []
        for toks, lps, ended, waited, ns in zip(
            batch.tokens,
            batch.logprobs,
            batch.ended,
            batch.waited,
            batch.no_speech_probs,
            strict=True,
        ):
            n = len(toks)
            mean_lp = sum(lps) / n if n else -math.inf
            results.append(
                CausalDecode(
                    tokens=toks,
                    mean_logprob=float(mean_lp),
                    complete=bool(ended),
                    waited=bool(waited),
                    no_speech_prob=float(ns),
                )
            )
        return results

    @torch.no_grad()
    def score_tails_from_encoder(
        self,
        encoder_outputs: BaseModelOutput,
        row_indices: Sequence[int],
        prompt: Sequence[int],
        committed_batch: Sequence[Sequence[int]],
        tail_batch: Sequence[Sequence[int]],
        stop_tokens: Sequence[int],
    ) -> list[float]:
        """Parallel 1-pass teacher-forced mean log-prob over tail + [stop_token] given prompt + committed."""
        n_items = len(row_indices)
        if not (len(committed_batch) == len(tail_batch) == len(stop_tokens) == n_items):
            raise ValueError("row_indices, committed_batch, tail_batch, and stop_tokens must have equal length")
        if n_items == 0:
            return []
        if not prompt:
            raise ValueError("prompt must be non-empty")

        hidden = encoder_outputs.last_hidden_state
        device = hidden.device
        cfg = self.whisper.config
        pad_id = int(cfg.pad_token_id)

        dec_rows: list[list[int]] = []
        start_positions: list[int] = []
        target_seqs: list[list[int]] = []
        for comm, tail, stop_tok in zip(committed_batch, tail_batch, stop_tokens, strict=True):
            prefix = list(prompt) + list(comm)
            tgt = list(tail) + [int(stop_tok)]
            dec_rows.append(prefix + tgt[:-1])
            start_positions.append(len(prefix) - 1)
            target_seqs.append(tgt)

        max_len = max(len(r) for r in dec_rows)
        if max_len > cfg.max_target_positions:
            raise ValueError(f"Tail scoring sequence length {max_len} exceeds Whisper max_target_positions")

        dec_in = torch.tensor(
            [row + [pad_id] * (max_len - len(row)) for row in dec_rows],
            dtype=torch.long,
            device=device,
        )
        idx_t = torch.tensor([int(i) for i in row_indices], dtype=torch.long, device=device)
        sub_enc = BaseModelOutput(last_hidden_state=hidden.index_select(0, idx_t))
        enc_mask = getattr(encoder_outputs, "encoder_attention_mask", None)
        sub_mask = enc_mask.index_select(0, idx_t) if enc_mask is not None else None

        with self._inject_encoder_attention_mask(sub_mask):
            logits = self.whisper(
                encoder_outputs=sub_enc,
                decoder_input_ids=dec_in,
                use_cache=False,
            ).logits.float()

        log_probs = logits.log_softmax(dim=-1)
        scores: list[float] = []
        for i, (start_pos, tgt) in enumerate(zip(start_positions, target_seqs, strict=True)):
            pos_t = torch.arange(start_pos, start_pos + len(tgt), device=device, dtype=torch.long)
            tgt_t = torch.tensor(tgt, device=device, dtype=torch.long)
            scores.append(float(log_probs[i, pos_t, tgt_t].mean().item()))
        return scores


def load_causal_model(directory: Path, *, max_source_positions: int | None = None,
                      audio_rehearsal: bool = False) -> tuple[CausalFettuccineWhisper, WhisperTokenizerFast]:
    """Load a CausalFettuccineWhisper architecture and tokenizer from a run directory."""
    directory = Path(directory)
    info = read_run_info(directory)
    local = directory / "backbone"
    source = local if local.is_dir() else info.get("settings", {}).get("hf_model", local)
    backbone = WhisperForConditionalGeneration.from_pretrained(source, local_files_only=True)
    tokenizer = load_tokenizer(source)
    config = {**info.get("settings", {}), **info, **info.get("config", {})}
    widths = config.get("adapter_widths", config.get("widths", WIDTHS))
    if isinstance(widths, str):
        widths = widths.split(",")
    widths = tuple(map(int, widths))
    if len(widths) != 4 or min(widths) < 1:
        raise ValueError("Expected four positive adapter widths in checkpoint metadata")
    model = CausalFettuccineWhisper(
        backbone,
        widths=widths,
        adapt_augment=str(info.get("adapt_augment", "auto")),
        in_channels=int(info["in_channels"]),
        chunk_bins=int(info.get("chunk_bins", QUANTUM_BINS)),
        lookahead_bins=info.get("lookahead_bins", 0),
        stop_mode=str(info.get("stop_mode", "eos")),
        wait_token_id=int(info.get("wait_token_id", WHISPER_WAIT_ID)),
        max_source_positions=int(info.get("max_source_positions", 2560) if max_source_positions is None else max_source_positions),
        causal_unet=bool(info.get("causal_unet", True)),
        audio_rehearsal=audio_rehearsal,
        day_ids=(info.get("manifest", {}).get("past", []) + info["extra_day_ids"] if info.get("extra_day_ids")
                 else info.get("manifest", {}).get("past")),
        **architecture_options(config),
    )
    model.dataset = info["dataset"]
    return model, tokenizer
