"""Offline, training-only calibration for causal SIRLOIN Metal packs.

The deployment units are the *packed* matrices, not individual PyTorch
parameters. In particular the three self projections share a bit width, as
do all decoder cross K/V projections. Scales are consumed at export time.
No activation observers, calibration data or new operators go on the phone.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import h5py
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import causal_fettuccine_whisper as cw
from . import coreml_ane_metal as metal
from . import coreml_ane_v2d as ane
from . import fettuccine_data as fd

GROUP = 32
BITS = ("w4", "w6", "w8")
CLIPS = tuple(i / 100 for i in range(100, 79, -2))
ALPHAS = (0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0)


def stable_json(data) -> str:
    return json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"


def sha256(path: Path) -> str:
    """For generated artifacts only. Never hash a multi-split HDF5 file."""
    if path.suffix.lower() in {".h5", ".hdf5"}:
        raise ValueError("Use the training index signature, never a whole cache digest")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Geometry:
    d: int
    enc: int
    dec: int
    heads: int
    enc_ff: int
    dec_ff: int
    widths: tuple[int, ...]
    vocab: int = 51864
    channels: int = 512
    classes: int = 28
    capacity: int = 2560

    @classmethod
    def whisper(cls, size: str, *, decoder_layers: int | None = None):
        d, n = {"small": (768, 12), "medium": (1024, 24)}[size]
        if decoder_layers is not None and not 1 <= decoder_layers <= n:
            raise ValueError("Invalid decoder depth")
        return cls(d, n, decoder_layers or n, d // 64, 4 * d, 4 * d, (d, d // 2, d // 4, d // 8))

    @classmethod
    def from_model(cls, model):
        cfg = model.whisper.config
        return cls(
            cfg.d_model,
            len(model.whisper.model.encoder.layers),
            len(model.whisper.model.decoder.layers),
            cfg.encoder_attention_heads,
            cfg.encoder_ffn_dim,
            cfg.decoder_ffn_dim,
            tuple(model.widths),
            cfg.vocab_size,
            model.in_channels,
            model.ctc_head[1].out_features,
            model.max_source_positions,
        )

    def tensors(self):
        """Schema-3 write order. Raw entries have no descriptors, padding or bias."""
        d = self.d

        def layers(prefix, count, ff):
            for i in range(count):
                key = f"{prefix}.{i}."
                yield key + "self_ln", (2, d, True)
                yield key + "qkv", (3 * d, d, False)
                yield key + "out", (d, d, False)
                if prefix == "dec":
                    yield key + "cross_ln", (2, d, True)
                    yield key + "cross_q", (d, d, False)
                    yield key + "cross_out", (d, d, False)
                yield key + "ff_ln", (2, d, True)
                yield key + "fc1", (ff, d, False)
                yield key + "fc2", (d, ff, False)
            yield prefix + ".ln", (2, d, True)

        def pair(prefix, inputs, width):
            for i, c in enumerate((inputs, width)):
                yield f"{prefix}.{i}", (width, 3 * c, False)
                yield f"{prefix}.{i}.ln", (2, width, True)

        yield "vocab", (self.vocab, d, False)
        yield from layers("dec", self.dec, self.dec_ff)
        yield "smooth", (1, 7, True)
        c = self.channels
        for i, width in enumerate(self.widths):
            yield from pair(f"down.{i}", c, width)
            c = width
        yield from pair("mid", c, 2 * c)
        c *= 2
        for i, width in enumerate(reversed(self.widths)):
            yield f"up.{i}", (width, c, False)
            yield from pair(f"refine.{i}", 2 * width, width)
            c = width
        yield "project", (d, c, False)
        yield "ctc.ln", (2, d, True)
        yield "ctc", (self.classes, d, False)
        yield from layers("enc", self.enc, self.enc_ff)
        yield "cross_kv", (2 * d * self.dec, d, False)

    @property
    def matrices(self):
        return {key: (r, c) for key, (r, c, raw) in self.tensors() if not raw and key != "ctc"}

    def profile(self, mode: str):
        if mode not in (*BITS, "fp16"):
            raise ValueError("Unknown precision")
        return {k: mode for k in self.matrices}

    def validate(self, profile: Mapping[str, str]):
        if set(profile) != set(self.matrices) or not set(profile.values()) <= set(BITS):
            raise ValueError("Expected one w4/w6/w8 entry for every packed matrix")

    def size(self, profile: str | Mapping[str, str]):
        """Exact bytes and an explicit cold-read model, excluding sidecars."""
        if isinstance(profile, str):
            profile = self.profile(profile)
        else:
            self.validate(profile)
        offset = count = code_bits = desc = 0
        traffic = {"encoder": 0, "decoder": 0, "vocab": 0}
        counts = defaultdict(int)
        for name, (r, c, raw) in self.tensors():
            bits = metal.QUANTS[profile.get(name, "fp16")]
            stride = math.ceil(c / GROUP) * GROUP
            groups = stride // GROUP if bits < 8 else int(bits == 8)
            n = r * c * 2 if raw else r * (stride * bits // 8 + groups * 4 + 2)
            offset = math.ceil(offset / 256) * 256 + n
            if name in profile:
                count += r * c
                code_bits += r * c * bits
                desc += 4 * r * groups
                counts[profile[name]] += r * c
            part = "vocab" if name == "vocab" else ("decoder" if name.startswith("dec.") else "encoder")
            traffic[part] += n
        total = math.ceil(offset / metal.PAGE) * metal.PAGE
        return dict(
            weight_bytes=total,
            before_page_alignment=offset,
            matrix_parameters=count,
            by_precision=dict(counts),
            nominal_bits=code_bits / count,
            packed_bits=8 * total / count,
            descriptor_bytes=desc,
            encoder_bytes_per_chunk=traffic["encoder"],
            decoder_bytes_per_pass=traffic["decoder"],
            vocab_bytes_per_projection=traffic["vocab"],
            cold_read_bytes=sum(traffic.values()),
            cold_read_bytes_per_second_at_one_pass_per_chunk=sum(traffic.values()) * 1000 / 320,
        )

    def kv_bytes(self, *, frames=None, beams=3, tokens=128):
        """Per-head, per-frame FP16 scales shared by 64 signed K or V bytes."""
        if self.d % self.heads:
            raise ValueError("Nonintegral head dimension")
        n = self.capacity if frames is None else frames
        result = {}
        for key, vectors in (
            ("encoder", self.enc * n),
            ("cross", self.dec * n),
            ("self", self.dec * beams * tokens),
        ):
            result[key] = dict(fp16=4 * vectors * self.d, q8=2 * vectors * (self.d + 2 * self.heads))
        return result


def local_split(cache, split):
    """Open the named local group without following any links to other data."""
    if split not in ("train", "val"):
        raise ValueError("Only training and validation groups are permitted")
    if isinstance(cache, h5py.File):
        if not isinstance(cache.get(split, getlink=True), h5py.HardLink):
            raise ValueError("Expected a local training or validation group")
        group = cache[split]
        if not isinstance(group, h5py.Group) or h5py.h5o.get_info(group.id).rc != 1:
            raise ValueError("Expected a single local group")
        for key in ("day_idx", "block", "trial_num", "trial", "offsets", "day", "sentence", "spikes"):
            link = group.get(key, getlink=True)
            if link is None and key in ("trial", "trial_num"):
                continue
            if not isinstance(link, h5py.HardLink):
                raise ValueError(f"Refusing nonlocal split field {key}")
            dataset = group[key]
            if (
                not isinstance(dataset, h5py.Dataset)
                or h5py.h5o.get_info(dataset.id).rc != 1
                or dataset.is_virtual
                or dataset.external
            ):
                raise ValueError(f"Refusing indirect split field {key}")
    return fd.CacheSplit(cache, split)


def train_view(cache, expected_signature: str, *, split: str = "train"):
    """Reject unintended split requests *before* asking HDF5 for any group."""
    if split != "train" or not expected_signature:
        raise ValueError("Calibration requires the training split and its index digest")
    data = local_split(cache, "train")
    if data.signature() != expected_signature or data.dataset != "brandman_2024_text":
        raise ValueError("Training index or dataset mismatch")
    return data


def training_ids(data, days: Sequence[int], trials: int, seed: int):
    """Draw without replacement, balancing recording days before duration sorting."""
    if data.group.name != "/train":
        raise ValueError("Expected /train")
    rng = np.random.default_rng(seed)
    pools = [rng.permutation(np.flatnonzero(data.days == day)).tolist() for day in sorted(set(days))]
    if not 1 <= trials <= sum(map(len, pools)) or not all(pools):
        raise ValueError("Invalid training trial count or recording days")
    result = []
    while len(result) < trials:
        for i in rng.permutation(len(pools)):
            if pools[i]:
                result.append(pools[i].pop())
            if len(result) == trials:
                break
    return result


@dataclass
class Projection:
    name: str
    packed: str
    layer: nn.Module
    source: nn.Module | None = None  # exact fold into a norm or a value projection

    def matrix(self):
        w = self.layer.weight.detach()
        return w.transpose(1, 2).flatten(1) if w.ndim == 3 else w


def projections(model) -> list[Projection]:
    """Enumerate every deployable matrix after LoRA folding, in packed row order."""
    if (
        model.training
        or model.lookahead_bins != 0
        or model.chunk_bins != 16
        or model.unet_causal_mode not in ("frame_ln_stationary", "frame_ln")
        or model.neural_entry_mode not in ("single_gelu", "double_gelu")
    ):
        raise ValueError("Expected an evaluation-mode, frame-causal, zero-lookahead checkpoint")
    if not torch.equal(model.whisper.proj_out.weight, model.whisper.model.decoder.embed_tokens.weight):
        raise ValueError("The deployment vocabulary must be tied")
    ops = []

    def add(name, layer, source=None, packed=None):
        if not isinstance(layer, (nn.Linear, nn.Conv1d)):
            raise ValueError(f"Fold LoRA before calibration of {name}")
        ops.append(Projection(name, packed or name, layer, source))

    def pair(key, block):
        for j in range(2):
            add(f"{key}.{j}", block[4 * j])

    a = model.adapter
    for i, down in enumerate(a.down):
        pair(f"down.{i}", down)
    pair("mid", a.bottleneck)
    for i, (up, refine) in enumerate(zip(a.up, a.refine, strict=True)):
        add(f"up.{i}", up if isinstance(up, nn.Conv1d) else up[1])
        pair(f"refine.{i}", refine)
    add("project", a.project)
    for prefix, stack in (("enc", model.whisper.model.encoder), ("dec", model.whisper.model.decoder)):
        for i, layer in enumerate(stack.layers):
            key = f"{prefix}.{i}."
            attn = layer.self_attn
            for kind in ("q_proj", "k_proj", "v_proj"):
                add(key + kind, getattr(attn, kind), layer.self_attn_layer_norm, key + "qkv")
            add(key + "out", attn.out_proj, attn.v_proj)
            if prefix == "dec":
                cross = layer.encoder_attn
                add(key + "cross_q", cross.q_proj, layer.encoder_attn_layer_norm)
                for kind in ("k_proj", "v_proj"):
                    add(key + "cross_" + kind, getattr(cross, kind), packed="cross_kv")
                add(key + "cross_out", cross.out_proj, cross.v_proj)
            add(key + "fc1", layer.fc1, layer.final_layer_norm)
            # GELU is not homogeneous. Leave its input untouched.
            add(key + "fc2", layer.fc2)
    # The same table supplies the input embeddings. Scaling it through the
    # final decoder norm alone would silently change those embeddings.
    add("proj_out", model.whisper.proj_out, packed="vocab")
    shapes = defaultdict(list)
    for p in ops:
        shapes[p.packed].append(tuple(p.matrix().shape))
    if {k: (sum(s[0] for s in v), v[0][1]) for k, v in shapes.items()} != Geometry.from_model(model).matrices:
        raise ValueError("Incompatible packed matrix geometry")
    return ops


def conv_inputs(layer: nn.Conv1d, x: Tensor, batch: Tensor, positions: Tensor):
    """Sample exact causal tap-major rows without materializing a full im2col."""
    k, dilation = layer.kernel_size[0], layer.dilation[0]
    if (
        layer.stride != (1,)
        or layer.groups != 1
        or layer.padding != (0,)
        or getattr(layer, "_left_pad", 0) != dilation * (k - 1)
    ):
        raise ValueError("Unsupported convolution")
    taps = positions[:, None] + (torch.arange(k, device=x.device) - k + 1) * dilation
    rows = x.transpose(1, 2)[batch[:, None], taps.clamp_min(0)]
    return rows.masked_fill((taps < 0).unsqueeze(-1), 0).flatten(1)


@torch.no_grad()
def capture(model, tokenizer, data, ids: Sequence[int], frames: int, seed: int):
    """Sample unpadded frames and teacher-forced tokens only from /train.

    Use two examples for the vectorized causal path (the single-example
    incremental path bypasses adapter modules). The duplicate in an odd last
    batch contributes no observations. Decoder prompts see an early prefix
    as well as the full training sentence. Cross K/V have a shared input.
    """
    if (
        data.group.name != "/train"
        or not ids
        or len(set(ids)) != len(ids)
        or min(ids) < 0
        or max(ids) >= len(data.days)
        or frames < 1
    ):
        raise ValueError("Expected unique, valid training trials and positive frame count")
    ops = projections(model)
    # Hook only the first input in each physically fused matrix.
    unique = {p.packed: p for p in reversed(ops)}
    batches = defaultdict(list)
    handles = []
    generator = torch.Generator().manual_seed(seed)
    device = model.adapter.project.weight.device
    sink = model.prefix_sink_bins
    by_length = sorted(ids, key=lambda i: int(data.offsets[i + 1] - data.offsets[i]))

    def save(name):
        def sample(layer, inputs):
            x = inputs[0]
            if isinstance(layer, nn.Conv1d):
                padded = math.ceil(max(lengths) / model.adapter.quantum) * model.adapter.quantum
                stride = padded // x.shape[-1]
                if not stride or stride * x.shape[-1] != padded:
                    raise ValueError("Adapter timestep does not divide the padded length")
                val = conv_inputs(layer, x, rows, times // stride)
            elif name.startswith("enc."):
                val = x[rows, times + sink]
            elif name == "cross_kv":
                if early:
                    return
                val = x[0, times[rows == batch_row] + sink]
            else:
                val = x.flatten(0, 1)
            batches[name].append(val.detach().float().cpu().clone())

        return sample

    try:
        for name, p in unique.items():
            if name != "vocab":
                handles.append(p.layer.register_forward_pre_hook(save(name)))
        for start in range(0, len(by_length), 2):
            pair = by_length[start : start + 2]
            signals = [data.spikes(i)[: model.neural_capacity].float().to(device) for i in pair]
            lengths = [len(x) for x in signals]
            rows = torch.cat(
                [torch.full((min(n, frames),), j, dtype=torch.long) for j, n in enumerate(lengths)]
            ).to(device)
            times = torch.cat([torch.randperm(n, generator=generator)[:frames] for n in lengths]).to(device)
            days = [int(data.days[i]) for i in pair]
            enc = model.encode(
                signals if len(pair) == 2 else signals * 2,
                apply_jitter=False,
                day_ids=days if len(pair) == 2 else days * 2,
            )
            for batch_row, i in enumerate(pair):
                hidden = enc.last_hidden_state[batch_row : batch_row + 1, : lengths[batch_row] + sink]
                prompt = list(tokenizer.prefix_tokens)
                text = tokenizer(data.reference(i), add_special_tokens=False).input_ids
                full = (prompt + list(text))[: model.whisper.config.max_target_positions]
                for early in (True, False):
                    src = hidden[:, : sink + min(96, max(1, lengths[batch_row] // 4))] if early else hidden
                    tokens = torch.tensor([prompt if early else full], device=device)
                    output = cw._forward_fast_whisper_decoder(model.whisper.model.decoder, tokens, src)
                    batches["vocab"].append(output[0].float().cpu())
    finally:
        for hook in handles:
            hook.remove()
    if set(batches) != set(unique):
        raise RuntimeError("Missing activation observers")
    return {name: torch.cat(values) for name, values in batches.items()}


@torch.no_grad()
def fold_scale(source: nn.Module, consumers: Sequence[nn.Linear], scale: Tensor):
    """Replace z by z/s and W by W diag(s) on an entire fan-out.

    Only valid for an affine norm immediately before linear projections, or
    V immediately before the attention-weighted sum and output projection.
    The sum is linear in V at fixed Q and K. No fold crosses GELU or a skip.
    """
    if (
        not isinstance(source, (nn.LayerNorm, nn.Linear))
        or source.weight is None
        or scale.ndim != 1
        or scale.numel() != source.weight.shape[0]
        or not torch.isfinite(scale).all()
        or (scale <= 0).any()
        or not consumers
        or len({id(c.weight) for c in consumers}) != len(consumers)
        or any(
            not isinstance(c, nn.Linear) or c.in_features != len(scale) or c.weight is source.weight
            for c in consumers
        )
    ):
        raise ValueError("Invalid affine fold")
    source.weight.div_(scale if isinstance(source, nn.LayerNorm) else scale[:, None])
    if source.bias is not None:
        source.bias.div_(scale)
    for op in consumers:
        op.weight.mul_(scale[None, :])


def _groups(weight):
    w = weight.half().float()
    return torch.cat((w, w[:, -1:].expand(-1, -w.size(1) % GROUP)), dim=1).view(len(w), -1, GROUP)


def _codes(w, step, offset, levels):
    return ((w - offset) / torch.where(step == 0, 1.0, step)).round().clamp_(0, levels)


def _affine(w, lo, span, ratio, levels):
    offset = (lo + span * ((1 - ratio) / 2)).half().float()
    step = (span * ratio / levels).half().float()
    code = _codes(w, step, offset, levels)
    return code, step, offset


def _roundtrip(code, step, offset):
    return (code * step + offset).half().float()


def naive_groupwise(weight: Tensor, bits=4):
    w = _groups(weight)
    lo = w.amin(-1, keepdim=True)
    q = _affine(w, lo, w.amax(-1, keepdim=True) - lo, 1.0, (1 << bits) - 1)
    return _roundtrip(*q).flatten(1)[:, : weight.size(1)]


def _sample(x, n):
    return x if len(x) <= n else x[torch.linspace(0, len(x) - 1, n, device=x.device).long()]


def scale_search(weight: Tensor, x: Tensor, *, bits=4, alphas=ALPHAS, samples=256, dyadic=False):
    """Minimize full-output MSE, sharing a single transform across a fused QKV."""
    if (
        bits not in (4, 6)
        or samples < 1
        or x.ndim != 2
        or not len(x)
        or x.shape[1] != weight.shape[1]
        or not torch.isfinite(x).all()
        or not torch.isfinite(weight).all()
        or not all(0 <= a <= 1 for a in alphas)
    ):
        raise ValueError("Invalid calibration grid or observations")
    xmax = x.abs().amax(0).clamp_min(1e-6)
    wmax = weight.abs().amax(0).clamp_min(1e-6)
    xmean = x.abs().mean(0).clamp_min(1e-6)
    x = _sample(x, samples)
    candidates = [("identity", None, torch.ones_like(xmax))]
    for a in alphas:
        candidates.append(("smoothquant", a, xmax**a / wmax ** (1 - a)))
        if a > 0:
            candidates.append(("awq", a, xmean**a))
    best, scores = None, []
    for method, alpha, s in candidates:
        # The global factor is free. Bound the dynamic range at FP16 export.
        s = (s / s.log().mean().exp()).clamp(0.01, 100.0)
        if dyadic:
            # In ordinary FP32 ranges scaling by a power of two only moves the exponent.
            s = torch.exp2(s.log2().round())
        delta = naive_groupwise(weight * s, bits) / s - weight
        error = float((x @ delta.T).square().mean())
        scores.append(error)
        if math.isfinite(error) and (best is None or error < best[0]):
            best = error, method, alpha, s
    if best is None:
        raise ValueError("No finite scaling candidate")
    return best[3], dict(
        method=best[1], alpha=best[2], mse=best[0], identity_mse=scores[0], observations=len(x)
    )


@torch.no_grad()
def awq_fold(ops: Sequence[Projection], activations: Mapping[str, Tensor], *, samples=256, dyadic=False):
    """Apply all exact scale pairs and return transformed calibration inputs."""
    grouped = defaultdict(list)
    for p in ops:
        if p.source is not None:
            grouped[p.packed].append(p)
    scaled, report = dict(activations), {}
    for name, members in grouped.items():
        if len({id(p.source) for p in members}) != 1:
            raise ValueError("A fused projection must have a shared input")
        weight = torch.cat([p.matrix() for p in members])
        s, report[name] = scale_search(weight, activations[name], samples=samples, dyadic=dyadic)
        fold_scale(members[0].source, [p.layer for p in members], s)
        scaled[name] = activations[name] / s
    return scaled, report


@dataclass
class Quantized:
    codes: Tensor  # [rows, groups, 32] uint8 for W4/W6
    step: Tensor  # [rows, groups, 1] float32 rounded to fp16
    offset: Tensor
    bits: int
    columns: int

    def values(self):
        return _roundtrip(self.codes.float(), self.step, self.offset).flatten(1)[:, : self.columns]

    def pack(self):
        codes = self.codes.numpy().reshape(len(self.codes), -1)
        if self.bits == 4:
            packed = codes[:, ::2] | (codes[:, 1::2] << 4)
        elif self.bits == 6:
            a, b, c, d = (codes[:, j::4] for j in range(4))
            packed = np.stack((a | (b << 6), (b >> 2) | (c << 4), (c >> 4) | (d << 2)), -1)
        else:
            raise ValueError("Expected W4 or W6")
        params = torch.cat((self.step, self.offset), -1).half().numpy()
        return packed.reshape(len(codes), -1), params


def group_gram(x: Tensor):
    padded = F.pad(x, (0, -x.shape[1] % GROUP))
    z = padded.view(len(x), -1, GROUP).transpose(0, 1).contiguous()
    return z.transpose(1, 2).bmm(z) / len(x)


def _group_loss(error, gram):
    # e^T X^T X e / n retains correlations *within* each group.
    delta = error.transpose(0, 1)
    return (delta.bmm(gram) * delta).sum(-1).T.unsqueeze(-1)


def clip_search(weight: Tensor, x: Tensor, bits=4, *, ratios=CLIPS):
    """Exact grid minimum per affine group in the Metal FP16 arithmetic.

    The error metric is the MSE of the group's contribution to the output.
    It is not a claim of global optimality across correlated groups.
    """
    if (
        bits not in (4, 6)
        or weight.ndim != 2
        or x.ndim != 2
        or x.size(1) != weight.size(1)
        or not len(x)
        or not all(weight.shape)
        or not ratios
        or 1.0 not in ratios
        or not all(0.8 <= r <= 1.0 for r in ratios)
        or not torch.isfinite(x).all()
        or not torch.isfinite(weight.half()).all()
    ):
        raise ValueError("Invalid activations, weights, bits or clipping ratios")
    gram = group_gram(x.float())
    histogram = torch.zeros(len(ratios), dtype=torch.long)
    pieces = []
    # Bound scratch for the tied vocabulary. Fitting a group is independent of
    # every other row, including absent/padded final columns.
    for tile in weight.split(max(1, 1048576 // weight.shape[1])):
        w = _groups(tile)
        target = F.pad(tile.float(), (0, -weight.shape[1] % GROUP)).view_as(w)
        lo = w.amin(-1, keepdim=True)
        span = w.amax(-1, keepdim=True) - lo
        best = torch.full_like(lo, torch.inf)
        index = torch.zeros_like(lo, dtype=torch.long)
        for j, ratio in enumerate(ratios):
            values = _roundtrip(*_affine(w, lo, span, ratio, (1 << bits) - 1))
            error = _group_loss(values - target, gram)
            better = error < best
            index = torch.where(better, j, index)
            best = torch.minimum(best, error)
        histogram += torch.bincount(index.flatten(), minlength=len(ratios))
        ratio = torch.as_tensor(ratios, dtype=w.dtype)[index]
        # Recompute with the same arithmetic as the scalar grid, including
        # Python -> float32 conversion of (1-ratio)/2 for half-way cases.
        offset = (
            (lo + span * torch.tensor([(1 - r) / 2 for r in ratios], dtype=w.dtype)[index]).half().float()
        )
        step = (span * ratio / ((1 << bits) - 1)).half().float()
        if not torch.isfinite(best).all() or not torch.isfinite(step).all():
            raise ValueError("Nonfinite group reconstruction")
        pieces.append((_codes(w, step, offset, (1 << bits) - 1).byte(), step, offset))
    q = Quantized(*(torch.cat(t) for t in zip(*pieces, strict=True)), bits, weight.size(1))
    return q, {str(r): int(h) for r, h in zip(ratios, histogram, strict=True)}


def _kl(log_p, log_q):
    return (log_p.exp() * (log_p - log_q)).sum(-1).mean().clamp_min(0)


def sensitivity(weight: Tensor, quantized: Tensor, x: Tensor, bias=None, *, samples=512):
    """Per-projection empirical output distortion on captured training rows.

    KL compares distributions over the module's output channels, including
    the shared bias. Only for proj_out are these vocabulary distributions.
    """
    x = _sample(x, samples)
    y = F.linear(x, weight, bias)
    yq = F.linear(x, quantized, bias)
    mse = (y - yq).square().mean().item()
    kl = _kl(y.log_softmax(-1), yq.log_softmax(-1)).item()
    return dict(mse=mse, relative_mse=mse / max(y.square().mean().item(), 1e-20), kl=kl, observations=len(x))


def _refine_grid(weight, h, q, block):
    """Refit the FP16 offsets jointly, then descend once over integer codes.

    With group indicators A, the least-squares offset correction for error E
    is -E H A (A' H A)^-1. Group sums form HA without allocating A. This
    preserves the chosen clip widths and storage. Never pay for an offset
    table at runtime beyond the one already present in the affine format.
    """
    n = q.columns
    pad = -n % GROUP
    ha = F.pad(h, (0, pad)).view(n, -1, GROUP).sum(2)
    system = F.pad(ha, (0, 0, 0, pad)).view(-1, GROUP, ha.size(1)).sum(1)
    correction = torch.linalg.solve(system.double(), ha.T.double()).T.float()
    original = q.values()
    shift = ((weight - original) @ correction).unsqueeze(2)
    offset = torch.where(q.step == 0, q.offset, q.offset + shift).half().float()
    new = Quantized(q.codes.clone(), q.step, offset, q.bits, q.columns)
    residual = new.values() - weight
    for start in range(0, n, block):
        end = min(n, start + block)
        grad = residual @ h[:, start:end]
        for j in range(start, end):
            g, col = divmod(j, GROUP)
            old = residual[:, j] + weight[:, j]
            step, zero = q.step[:, g, 0], offset[:, g, 0]
            ideal = old - grad[:, j - start] / h[j, j]
            code = _codes(ideal, step, zero, (1 << q.bits) - 1)
            change = _roundtrip(code, step, zero) - old
            new.codes[:, g, col] = code.byte()
            residual[:, j].add_(change)
            if j + 1 < end:
                grad[:, j - start + 1 :].addr_(change, h[j, j + 1 : end])

    def loss(delta):
        return ((delta @ h) * delta).sum(-1)

    improve = loss(new.values() - weight) < loss(original - weight)
    new.codes[~improve] = q.codes[~improve]
    new.offset[~improve] = q.offset[~improve]
    return new


def feedback_round(weight: Tensor, x: Tensor, q: Quantized, *, damping=0.02, block=128, refine=True):
    """Optional GPTQ error feedback using only the training Gram matrix.

    Hold the grid-selected affine parameters fixed. Process columns in their
    original order, including a partial last group. A damped row loss guard
    protects against making a row worse than independent rounding. The packed
    format and all inference operations stay the same.
    """
    if not 0 < damping <= 1 or block < 1 or x.shape[1] != weight.shape[1]:
        raise ValueError("Invalid damping, block size or shape")
    h = x.T @ x / len(x)
    h.diagonal().add_(max(1e-8, float(h.diagonal().mean()) * damping))
    # Use double precision for factorization even when activations are FP32.
    upper = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(h.double())), upper=True
    ).float()
    original = q.values()
    levels = (1 << q.bits) - 1
    proposed = q.codes.clone()
    work = weight.clone()
    for start in range(0, q.columns, block):
        end = min(q.columns, start + block)
        panel = work[:, start:end].contiguous()
        errors = torch.empty_like(panel)
        for j in range(start, end):
            k = j - start
            step, offset = q.step[:, j // GROUP, 0], q.offset[:, j // GROUP, 0]
            code = _codes(panel[:, k], step, offset, levels)
            proposed[:, j // GROUP, j % GROUP] = code.byte()
            delta = (panel[:, k] - _roundtrip(code, step, offset)) / upper[j, j]
            errors[:, k] = delta
            panel[:, k:].addr_(delta, upper[j, j:end], alpha=-1.0)
        if end < q.columns:
            work[:, end:].addmm_(errors, upper[start:end, end:], alpha=-1.0)
    candidate = Quantized(proposed, q.step, q.offset, q.bits, q.columns)

    def loss(w):
        e = w - weight
        return ((e @ h) * e).sum(-1)

    accept = loss(candidate.values()) < loss(original)
    candidate.codes[~accept] = q.codes[~accept]
    return _refine_grid(weight, h, candidate, block) if refine else candidate


def _replace(layer, values):
    if layer.weight.ndim == 3:
        values = values.view(layer.out_channels, -1, layer.in_channels).transpose(1, 2)
    layer.weight.copy_(values)


def allocate(
    geometry: Geometry,
    scores: Mapping[str, Mapping[str, float]],
    budget: float,
    *,
    modes: Sequence[str] = BITS,
) -> dict[str, str]:
    """Exact multiple-choice knapsack under a nominal parameter-weighted bit cap.

    Costs are additional bits over W4 in units of twice the GCD of matrix
    sizes. For odd toy models the frontier only retains non-dominated states.
    Lexical ordering and first-wins ties make the map independent of input order.
    """
    matrices = geometry.matrices
    if (
        not 4 <= budget <= 8
        or set(scores) != set(matrices)
        or "w4" not in modes
        or not set(modes) <= set(BITS)
    ):
        raise ValueError("Invalid sensitivity map, precision set or budget")
    sizes = {k: r * c for k, (r, c) in matrices.items()}
    unit = 2 * math.gcd(*sizes.values())
    cap = math.floor((budget - 4) * sum(sizes.values()) / unit + 1e-9)
    costs = {name: {m: (metal.QUANTS[m] - 4) * n // unit for m in modes} for name, n in sizes.items()}
    return _allocate_costs(scores, costs, cap, modes)


def allocate_bytes(geometry: Geometry, scores, byte_limit: int, *, modes=BITS):
    """Optimize additive training KL with a hard cap on page-aligned deployed bytes."""
    if (
        set(scores) != set(geometry.matrices)
        or byte_limit < geometry.size("w4")["weight_bytes"]
        or "w4" not in modes
        or not set(modes) <= set(BITS)
    ):
        raise ValueError("Infeasible weight cap, scores or precisions")
    # All entries begin on a 256-byte boundary. Intermediate tensor costs
    # include their padding, while the final tensor uses the global page pad.
    last = list(geometry.tensors())[-1][0]
    costs = {}
    for name, (rows, cols) in geometry.matrices.items():
        stride = math.ceil(cols / GROUP) * GROUP
        sizes = {}
        for mode in modes:
            bits = metal.QUANTS[mode]
            n = rows * (stride * bits // 8 + (4 if bits == 8 else stride // 8) + 2)
            sizes[mode] = n if name == last else math.ceil(n / 256) * 256
        costs[name] = {m: sizes[m] - sizes["w4"] for m in modes}
    cap = byte_limit // metal.PAGE * metal.PAGE - geometry.size("w4")["before_page_alignment"]
    result = _allocate_costs(scores, costs, cap, modes)
    if geometry.size(result)["weight_bytes"] > byte_limit:
        raise RuntimeError("Precision allocation exceeded physical byte limit")
    return result


def _allocate_costs(scores, costs, cap, modes):
    names = sorted(costs)
    choices = sorted(set(modes))
    # Assigning W4 everywhere is always feasible.
    states = {0: (0.0, b"")}
    for name in names:
        updated = {}
        for i, mode in enumerate(choices):
            cost = costs[name][mode]
            penalty = scores[name][mode]
            if not math.isfinite(penalty) or penalty < 0:
                raise ValueError("Invalid quantization penalty")
            for left, (total, trace) in states.items():
                right = left + cost
                if right > cap:
                    break
                if right not in updated or total + penalty < updated[right][0]:
                    updated[right] = (total + penalty, trace + bytes([i]))
        best = math.inf
        states = {}
        for used in sorted(updated):
            if updated[used][0] < best:
                states[used] = updated[used]
                best = updated[used][0]
    trace = min(states.values(), key=lambda pair: pair[0])[1]
    return {name: choices[index] for name, index in zip(names, trace, strict=True)}


def _packed_members(ops):
    groups = defaultdict(list)
    for p in ops:
        groups[p.packed].append(p)
    return groups


def _encode_rows(weight, x, mode, *, feedback):
    if mode == "w8":
        packed, params, _ = metal.pack_matrix(weight, mode)
        values = torch.from_numpy(metal.unpack_matrix(packed, params, 8, weight.shape[1])).float()
        return packed, params, values, {}
    q, hist = clip_search(weight, x, bits=metal.QUANTS[mode])
    if feedback:
        q = feedback_round(weight, x, q, refine=feedback != "basic")
    return *q.pack(), q.values(), hist


@torch.inference_mode()
def build_bank(ops, activations, directory: Path, *, feedback=True, progress=None):
    """Cache codes/descriptors once for all profiles, not one external model per trial."""
    directory.mkdir(parents=True, exist_ok=False)
    for mode in BITS:
        (directory / mode).mkdir()
    scores = {}
    for name, members in _packed_members(ops).items():
        x = activations[name]
        for mode in BITS:
            codes, params = [], []
            for p in members:
                w = p.matrix()
                packed, desc, values, hist = _encode_rows(w, x, mode, feedback=feedback)
                codes.append(packed)
                params.append(desc)
                record = scores.setdefault(p.name, {"packed": name})
                record[mode] = sensitivity(w, values, x, p.layer.bias)
                if hist:
                    record[mode]["clip_counts"] = hist
            with (directory / mode / name).open("xb") as file:
                for array in (*codes, *params):
                    array.tofile(file)
        if progress:
            progress(name)
    return scores


def bank_values(directory, name, mode, shape):
    """Read back the exact encoded matrix, including binary16 dequantization."""
    r, c = shape
    bits = metal.QUANTS[mode]
    stride = math.ceil(c / GROUP) * GROUP
    groups = stride // GROUP if bits < 8 else 1
    codes = r * stride * bits // 8
    path = directory / mode / name
    if path.stat().st_size != codes + r * groups * 4:
        raise ValueError("Malformed quantized matrix")
    with path.open("rb") as f:
        b = np.fromfile(f, dtype="u1", count=codes).reshape(r, -1)
        params = np.fromfile(f, dtype="<f2").reshape(r, groups, 2)
    return _unpack(b, params, bits, c)


def _unpack(b, params, bits, c):
    r, groups, _ = params.shape
    # A bytewise decode avoids the reference unpacker's one-float-per-bit
    # temporary and a large matrix multiply for the tied vocabulary.
    if bits == 4:
        codes = np.stack((b & 15, b >> 4), -1)
    elif bits == 6:
        a, middle, z = (b[:, j::3] for j in range(3))
        codes = np.stack(
            (a & 63, (a >> 6) | ((middle & 15) << 2), (middle >> 4) | ((z & 3) << 4), z >> 2), -1
        )
    elif bits == 8:
        codes = b.view("i1")
    else:
        raise ValueError("Expected W4, W6 or W8 codes")
    code = torch.from_numpy(codes.reshape(r, groups, -1)).float()
    pair = torch.from_numpy(params).float()
    return _roundtrip(code, pair[..., :1], pair[..., 1:]).flatten(1)[:, :c]


def train_batch(model, tokenizer, data, ids):
    """Teacher-forced training inputs for end-to-end KL sensitivity."""
    if data.group.name != "/train" or len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError("Use at least two distinct training examples")
    signals = [data.spikes(i)[: model.neural_capacity].float() for i in ids]
    days = [int(data.days[i]) for i in ids]
    tokens = [
        list(tokenizer.prefix_tokens) + tokenizer(data.reference(i), add_special_tokens=False).input_ids
        for i in ids
    ]
    limit = model.whisper.config.max_target_positions
    return signals, days, [torch.tensor(row[:limit]) for row in tokens], len(tokenizer.prefix_tokens)


def teacher_probes(model, batch):
    """Return two closures for a fixed training batch, so decoder probes can reuse the encoder."""
    signals, days, tokens, prefix = batch
    decoder = model.whisper.model.decoder
    padded = nn.utils.rnn.pad_sequence(tokens, batch_first=True)
    valid = torch.arange(padded.shape[1])[None, :] < torch.tensor([len(t) for t in tokens])[:, None]
    valid[:, : prefix - 1] = False  # no lexical predictions for the earlier prompt IDs
    # Pair a half-utterance prompt with the complete teacher-forced example.
    # The early prompt has no lexical input and only sees an arrived prefix.
    half = torch.tensor([len(s) // 2 + model.prefix_sink_bins for s in signals])
    src = torch.arange(max(map(len, signals)) + model.prefix_sink_bins)
    early_mask = (src[None, :] < half[:, None])[:, None, None, :]

    def encode():
        return model.encode(signals, apply_jitter=False, day_ids=days)

    def predict(enc):
        hidden = cw._forward_fast_whisper_decoder(
            decoder, padded, enc.last_hidden_state, enc.encoder_attention_mask
        )
        early = cw._forward_fast_whisper_decoder(
            decoder, padded[:, :prefix], enc.last_hidden_state, early_mask
        )
        logits = model.whisper.proj_out(torch.cat((hidden[valid], early[:, -1])))
        return logits.double().log_softmax(-1)

    return encode, predict


@torch.inference_mode()
def pruning_preview(model, fit_batches, held_batches, *, drop_counts=None):
    """Rank leave-one-out decoder effects, then probe joint removals on disjoint training data.

    The ranker has no access to held-out outcomes. These are full-vocabulary
    teacher-forced perturbations, not greedy or beam decoding, and each call
    restores the original module list, even if a probe raises.
    """
    decoder = model.whisper.model.decoder
    layers = decoder.layers
    depth = len(layers)
    if drop_counts is None:
        drop_counts = sorted({1, depth // 4, depth // 2, 3 * depth // 4} - {0})
    if not fit_batches or not held_batches or not all(0 < k < depth for k in drop_counts):
        raise ValueError("Pruning requires two nonempty training subsets and a retained layer")

    def sweep(batches, ablations):
        totals = {key: dict(positions=0, top1_changes=0, kl=0.0) for key in ablations}
        for batch in batches:
            encode, predict = teacher_probes(model, batch)
            encoded = encode()
            target = predict(encoded)
            try:
                for key, dropped in ablations.items():
                    decoder.layers = nn.ModuleList(
                        layer for i, layer in enumerate(layers) if i not in dropped
                    )
                    estimate = predict(encoded)
                    t = totals[key]
                    t["positions"] += len(target)
                    t["kl"] += len(target) * float(_kl(target, estimate))
                    t["top1_changes"] += int((target.argmax(-1) != estimate.argmax(-1)).sum())
            finally:
                decoder.layers = layers
        for record in totals.values():
            record["kl"] /= record["positions"]
        return totals

    individual = sweep(fit_batches, {i: {i} for i in range(depth)})
    order = sorted(range(depth), key=lambda i: individual[i]["kl"])
    sets = {str(k): sorted(order[:k]) for k in drop_counts}
    held = sweep(held_batches, sets)
    return dict(
        decoder_layers=depth,
        split="train",
        individual={str(i): v for i, v in individual.items()},
        ranked_layers=order,
        joint={k: dict(record, dropped=sets[k]) for k, record in held.items()},
    )


@torch.inference_mode()
def task_sensitivity(model, ops, batch, directory, *, progress=None):
    """Perturb exactly one packed tensor; measure KL at the full vocabulary.

    Keep the same teacher-forced /train inputs for every intervention. Reuse
    the encoder only for decoder-only perturbations. The tied table is
    changed for *both* embedding lookup and projection. No validation WER
    enters ranking or allocation.
    """
    encode, predict = teacher_probes(model, batch)
    geometry = Geometry.from_model(model)
    decoder = model.whisper.model.decoder
    tied = decoder.embed_tokens.weight
    projection = model.whisper.proj_out.weight
    base = encode()
    target = predict(base)
    scores = {}
    for name, members in _packed_members(ops).items():
        original = [p.matrix().clone() for p in members]
        scores[name] = {}
        try:
            for mode in BITS:
                w = bank_values(directory, name, mode, geometry.matrices[name])
                for p, values in zip(members, w.split([len(t) for t in original]), strict=True):
                    _replace(p.layer, values)
                if name == "vocab":
                    tied.copy_(projection)
                enc = base if name.startswith("dec.") or name in ("vocab", "cross_kv") else encode()
                scores[name][mode] = _kl(target, predict(enc)).item()
        finally:
            for p, t in zip(members, original, strict=True):
                _replace(p.layer, t)
            if name == "vocab":
                tied.copy_(projection)
        if progress:
            progress(name)
    return scores


def make_profiles(
    geometry, scores, checkpoint_sha256, train_index_sha256, *, budgets=(4.5, 4.75, 5.0), save_percent=()
):
    """Checkpoint-bound JSON accepted by the Metal --quant-profile option."""
    if not checkpoint_sha256 or not train_index_sha256:
        raise ValueError("Missing training provenance")
    result = {"pure_w4_awq": geometry.profile("w4")}
    for b in budgets:
        result[f"budget_{float(b)}bit"] = allocate(geometry, scores, b, modes=("w4", "w6"))
    for percent in save_percent:
        if not 0 <= percent < 100:
            raise ValueError("Expected a percentage in [0,100)")
        limit = math.floor(geometry.size("w8")["weight_bytes"] * (100 - percent) / 100)
        result[f"save_{percent:g}pct"] = allocate_bytes(geometry, scores, limit)
    result["budget_4.75bit_w8_allowed"] = allocate(geometry, scores, 4.75)
    return {
        name: {
            "split": "train",
            "checkpoint_sha256": checkpoint_sha256,
            "train_index_sha256": train_index_sha256,
            "tensors": profile,
        }
        for name, profile in result.items()
    }


def estimate_at_depth(source: Geometry, target: Geometry, scores):
    """Transfer KL per weight at matching relative depth for a *cost preview*.

    The output is never a calibrated target-model profile. Use target-model
    training activations and interventions before making accuracy claims.
    """
    src = source.matrices
    if set(scores) != set(src):
        raise ValueError("Expected the complete source sensitivity map")
    estimated = {}
    for key, (rows, columns) in target.matrices.items():
        name = key
        if key.startswith(("enc.", "dec.")):
            stack, index, op = key.split(".")
            i = int(index) * getattr(source, stack) // getattr(target, stack)
            name = f"{stack}.{i}.{op}"
        scale = rows * columns / math.prod(src[name])
        estimated[key] = {mode: scale * scores[name][mode] for mode in BITS}
    return estimated


def materialize(geometry: Geometry, bank: Path, spec: dict, out: Path, *, expand_fp16=False):
    """Emit calibrated bytes. Re-quantizing a dequantized tensor loses fitted grids.

    The FP16 template supplies the mathematically folded norms, biases and
    pre-quantization sink states. The optional expanded control stores the
    *same* decoded coefficients for a runtime that only accepts uniform bits.
    """
    import os
    import shutil
    import tempfile

    profile = spec["tensors"]
    geometry.validate(profile)
    template = bank / "template"
    manifest = json.loads((template / "bundle_manifest.json").read_text())
    meta = manifest["metal"]
    if (
        manifest["split"] != "val"
        or spec.get("split") != "train"
        or spec.get("checkpoint_sha256") != manifest["checkpoint_sha256"]
        or not spec.get("train_index_sha256")
        or manifest["quant"] != "fp16"
        or meta["weight_sha256"] != sha256(template / metal.WEIGHTS)
        or any(sha256(template / file) != meta["sidecar_sha256"][file] for file in metal.SIDECARS)
    ):
        raise ValueError("Mismatched training profile or template")
    modes = set(profile.values())
    mixed = len(modes) > 1 and not expand_fp16
    quant = "fp16" if expand_fp16 else ("mixed_w4_w6" if mixed else next(iter(modes)))
    manifest["quant"] = meta["quant_mode"] = meta["encoder_quant"] = quant
    if mixed or meta["version"] >= 2:
        meta.update(
            version=2,
            kv_cache="fp16",
            quant_overrides={k: metal.QUANTS[profile[k]] for k in sorted(profile) if mixed},
        )
    manifest["calibration"] = dict(
        split="train",
        train_index_sha256=spec["train_index_sha256"],
        profile_sha256=hashlib.sha256(stable_json(spec).encode()).hexdigest(),
        expanded_fp16=expand_fp16,
        packed_bytes=geometry.size(profile)["weight_bytes"],
    )
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        dest = Path(temp) / "pack"
        dest.mkdir()
        for file in metal.SIDECARS:
            shutil.copyfile(template / file, dest / file)
        with (template / metal.WEIGHTS).open("rb") as source, (dest / metal.WEIGHTS).open("xb") as f:
            writer = metal.Writer(f, quant)
            for key, (rows, cols, raw) in geometry.tensors():
                entry = meta["tensors"][key]
                if (entry["rows"], entry["cols"], entry["raw"], entry["bits"]) != (rows, cols, raw, 16):
                    raise ValueError(f"Incompatible template tensor {key}")
                writer.align(256)
                offset = f.tell()
                if key not in profile:
                    source.seek(entry["offset"])
                    writer.write(source.read(entry["bytes"]))
                else:
                    mode = profile[key]
                    if expand_fp16:
                        values = bank_values(bank, key, mode, (rows, cols))
                        writer.write(metal.pack_matrix(values, "fp16")[0])
                    else:
                        bits = metal.QUANTS[mode]
                        stride = math.ceil(cols / GROUP) * GROUP
                        group = stride if bits == 8 else GROUP
                        data = (bank / mode / key).read_bytes()
                        if len(data) != rows * (stride * bits // 8 + stride // group * 4):
                            raise ValueError(f"Incorrect code/descriptor size for {key}")
                        writer.write(data)
                        entry.update(bits=bits, group=group)
                    source.seek(entry["offset"] + entry["bytes"] - 2 * rows)
                    writer.write(source.read(2 * rows))
                entry.update(offset=offset, bytes=f.tell() - offset)
            writer.align(metal.PAGE)
            meta.update(weight_bytes=f.tell(), weight_sha256=writer.sha.hexdigest())
            if f.tell() != geometry.size("fp16" if expand_fp16 else profile)["weight_bytes"]:
                raise ValueError("Geometry and packed weight bytes disagree")
        (dest / "bundle_manifest.json").write_text(stable_json(manifest))
        os.replace(dest, out)
    return manifest


def q8_head_frame(x: Tensor, *, return_storage=False):
    """Symmetric signed INT8 and one binary16 scale for each [..., head_dim] vector."""
    if x.ndim < 2 or not x.shape[-1] or not torch.isfinite(x).all():
        raise ValueError("Invalid KV tensor")
    scale = (x.float().abs().amax(-1, keepdim=True) / 127.0).half()
    if not torch.isfinite(scale).all():
        raise ValueError("Nonfinite Q8 scale")
    codes = (x.float() / torch.where(scale == 0, 1.0, scale.float())).round().clamp(-127, 127).to(torch.int8)
    if return_storage:
        return codes, scale
    return (codes.float() * scale.float()).half().to(x.dtype)


def cache_parity(reference: Sequence[Tensor], candidate: Sequence[Tensor]):
    """Compare binary16 cache payloads, including the sign bit of zero."""
    elements = changed = vectors = changed_vectors = 0
    squared = peak = 0.0
    for a, b in zip(reference, candidate, strict=True):
        if a.shape != b.shape or a.ndim < 2:
            raise ValueError("Unpaired cache tensors")
        a, b = a.half().contiguous(), b.half().contiguous()
        unequal = a.view(torch.int16) != b.view(torch.int16)
        diff = (a.float() - b.float()).abs()
        elements += a.numel()
        vectors += a.numel() // a.shape[-1]
        changed += int(unequal.sum())
        changed_vectors += int(unequal.any(-1).sum())
        squared += diff.square().sum(dtype=torch.float64).item()
        peak = max(peak, float(diff.max()))
    return dict(
        elements=elements,
        changed=changed,
        vectors=vectors,
        changed_vectors=changed_vectors,
        squared_error=squared,
        max_abs=peak,
    )


def ctc_wake(blank: Tensor, *, threshold=0.35, minimum=2):
    """The conversational gate's last 32 arrived frames, never future bins."""
    if not 1 <= minimum <= 32 or not 0 <= threshold <= 1 or blank.ndim != 1:
        raise ValueError("Invalid wake settings")
    return bool(((1 - blank[-32:]) >= threshold).sum() >= minimum)


# The following diagnostics operate only on a *frozen* model. They have no
# path back into calibration, the clipping grid or the precision map.
TAUS = (0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99)


@dataclass
class Work:
    skipped: int = 0
    prefill: int = 0
    prompt_rows: int = 0
    b1: int = 0
    b3: int = 0
    forced_calls: int = 0
    forced_passes: int = 0
    forced_rows: int = 0
    forced_logits: int = 0
    prefill_self_pairs: int = 0
    prefill_cross_pairs: int = 0
    prefill_cross_frames: int = 0
    incremental_self_pairs: int = 0
    incremental_cross_pairs: int = 0
    incremental_cross_frames: int = 0
    forced_self_pairs: int = 0
    forced_cross_pairs: int = 0
    forced_cross_frames: int = 0

    def prompt(self, n, source):
        self.prefill += 1
        self.prompt_rows += n
        self.prefill_self_pairs += n * (n + 1) // 2
        self.prefill_cross_pairs += n * source
        self.prefill_cross_frames += source

    def step(self, width, length, source):
        if width == 1:
            self.b1 += 1
        elif width == 3:
            self.b3 += 1
        else:
            raise ValueError("Expected a greedy or three-way incremental step")
        self.incremental_self_pairs += width * length
        self.incremental_cross_pairs += width * source
        self.incremental_cross_frames += source

    def tail(self, prompt, extra, source):
        n = prompt + extra
        self.forced_calls += 1
        self.forced_passes += math.ceil((extra + 1) / 8)
        self.forced_rows += n
        self.forced_logits += extra + 1
        self.forced_self_pairs += n * (n + 1) // 2
        self.forced_cross_pairs += n * source
        self.forced_cross_frames += source


def work_totals(rows):
    """Count logical, unpadded search work. No inference about elapsed time."""
    total = {k: sum(row[k] for row in rows) for k in Work.__annotations__}
    steps = total["b1"] + total["b3"]
    candidates = total["b1"] + 3 * total["b3"]
    return dict(
        **total,
        steps=steps,
        singleton_share=total["b1"] / steps if steps else None,
        candidate_rows=candidates,
        transformer_rows=total["prompt_rows"] + candidates + total["forced_rows"],
        projection_rows=total["prefill"] + candidates + total["forced_logits"],
    )


def cross_fit(rows, *, taus=TAUS):
    """Select by savings among non-worsening policies on one parity only.

    Include unchanged beam three so there is a valid fallback. Carry the
    selected policy into the other parity without a second choice there.
    """
    ids = [r["trial"] for r in rows]
    if len(set(ids)) != len(ids) or {i % 2 for i in ids} != {0, 1}:
        raise ValueError("Both disjoint trial parities are required")
    labels = ["beam3", *(str(t) for t in taus)]
    if any(set(labels) - row["arms"].keys() for row in rows):
        raise ValueError("Incomplete paired sweep")
    result, paired = [], []
    for parity in (0, 1):
        fit = [row for row in rows if row["trial"] % 2 == parity]
        held = [row for row in rows if row["trial"] % 2 != parity]

        def objective(name, fit=fit):
            arm = [r["arms"][name] for r in fit]
            edits = sum(r["edits"] for r in arm)
            work = work_totals(arm)
            return edits, work["transformer_rows"]

        baseline = objective("beam3")[0]
        eligible = [key for key in labels if objective(key)[0] <= baseline]
        winner = min(eligible, key=lambda k: (objective(k)[1], objective(k)[0], labels.index(k)))
        selected = [r["arms"][winner] for r in held]
        paired.extend((r, r["arms"][winner]) for r in held)
        result.append(
            dict(
                fit_parity=parity,
                evaluated_parity=1 - parity,
                selected=winner,
                fit_count=len(fit),
                fit_delta=objective(winner)[0] - baseline,
                trials=len(held),
                reference_words=sum(r["words"] for r in held),
                edits=sum(s["edits"] for s in selected),
                baseline_edits=sum(r["arms"]["beam3"]["edits"] for r in held),
                work=work_totals(selected),
            )
        )
    return result, paired


@dataclass
class _Node:
    history: tuple[Tensor, Tensor]
    lp: Tensor
    top: list[tuple[float, int]]
    pruned: Tensor | None
    pruned_top: list[tuple[float, int]] | None


@dataclass
class CertificateCounts:
    """Post-search proof checks for the optional exact adaptive policy."""

    arrivals: int = 0
    narrowed: int = 0
    certified: int = 0
    fallbacks: int = 0
    fallback_changes: int = 0
    accepted_singletons: int = 0
    discarded_singletons: int = 0
    replay_steps: int = 0


def lexical_masks(meta, size):
    eos, wait = meta["eos_id"], meta["wait_id"]
    if not 0 < eos < wait < size:
        raise ValueError("Invalid stop IDs")
    allowed = torch.arange(size) < eos
    allowed[[i for i in meta["suppress_tokens"] if 0 <= i < size]] = False
    first = allowed.clone()
    first[[i for i in meta["begin_suppress_tokens"] if 0 <= i < size]] = False
    permanent = allowed.clone()
    permanent[[eos, wait]] = True
    return first, allowed, permanent


class DecoderTree:
    """Exact prefix sharing *within* an arrival for counterfactual replays.

    A new tree is required for every new slice of cross attention. Parent
    histories are indexed by the complete token tuple, so a narrow search
    can expand back to three children or diverge from the baseline. Work
    counts are per policy as if each replay had run independently.
    """

    def __init__(self, decoder, positions, cross, meta, *, static=False, self_q8=False):
        self.dec = decoder
        self.positions = positions
        self.k, self.v = cross
        self.source = self.k.shape[2] if self.k is not None else 0
        self.eos, self.wait = meta["eos_id"], meta["wait_id"]
        self.prompt = tuple(meta["prefix_tokens"])
        self.nodes = {}
        self.self_q8 = self_q8
        self.static = static
        self.first, self.allowed, self.permanent = lexical_masks(meta, decoder.vocabulary.vocab)
        self.examined = self.changed = 0
        self.max_lp_delta = 0.0

    def _evaluate(self, paths, prefill):
        """Batched logits for uncached parents. Project the last position only."""
        begin = 0 if prefill else len(paths[0]) - 1
        ids = torch.tensor([p[begin:] for p in paths])
        x = self.dec.vocabulary.embed(ids) + self.positions[begin : len(paths[0])][None]
        mask = torch.full((ids.size(1), ids.size(1)), -10000.0).triu(1)[None, None] if prefill else 0.0
        history = None
        if not prefill:
            history = [torch.stack([self.nodes[p[:-1]].history[i] for p in paths], 1) for i in (0, 1)]
        keys, values = [], []
        for j, layer in enumerate(self.dec.layers):
            h = layer.self_norm(x)
            k, v = layer.self_attn.kv(h)
            if self.self_q8:
                k, v = q8_head_frame(k), q8_head_frame(v)
            else:
                k, v = k.half().float(), v.half().float()
            if history is not None:
                k = torch.cat((history[0][j], k), 2)
                v = torch.cat((history[1][j], v), 2)
            keys.append(k)
            values.append(v)
            x = x + layer.self_attn(h, k, v, mask)
            # Each parent attends independently to the very same encoder.
            h = layer.cross_norm(x).reshape(1, -1, x.size(-1))
            attended = layer.cross_attn(h, self.k[j : j + 1], self.v[j : j + 1], 0.0)
            x = layer.ffn(x + attended.view_as(x))
        hidden = self.dec.norm(x[:, -1:])
        logits = self.dec.vocabulary(hidden)[:, 0].half().float()
        lp = logits.log_softmax(-1)
        allowed = self.first if len(paths[0]) == len(self.prompt) else self.allowed

        def top_three(log_p):
            value, token = log_p.masked_fill(~allowed, -torch.inf).topk(3)
            return [list(zip(v, t, strict=True)) for v, t in zip(value.tolist(), token.tolist(), strict=True)]

        top = top_three(lp)
        pruned = pruned_top = None
        if self.static:
            # Remove only permanently ineligible rows. Begin-only exclusions,
            # WAIT and EOS stay. The tied prompt embeddings still have to exist.
            pruned = torch.full_like(lp, -torch.inf)
            pruned[:, self.permanent] = logits[:, self.permanent].log_softmax(-1)
            diff = (lp[:, self.permanent] - pruned[:, self.permanent]).abs().amax(1)
            self.examined += len(paths)
            self.changed += int(diff.ne(0).sum())
            self.max_lp_delta = max(self.max_lp_delta, float(diff.max()))
            pruned_top = top_three(pruned)
        ks, vs = torch.stack(keys), torch.stack(values)
        for i, p in enumerate(paths):
            self.nodes[p] = _Node(
                (ks[:, i], vs[:, i]),
                lp[i],
                top[i],
                pruned[i] if self.static else None,
                pruned_top[i] if self.static else None,
            )

    def lookup(self, paths, *, prefill=False):
        missing = list(dict.fromkeys(p for p in paths if p not in self.nodes))
        if missing:
            self._evaluate(missing, prefill)
        return [self.nodes[p] for p in paths]

    def search(self, committed, final, work, *, tau=None, prune=False, max_tokens=48, certificate=None):
        """Keep terminal hypotheses separate and use the repository's 0.2 bound.

        A confident winning live token retains one child. All retained parents
        are rescored at the next step, so uncertain continuations can branch.
        The probability is the original full-softmax probability, before masks.

        With a certificate, bound every omitted child by its cumulative log
        probability divided by the largest possible length penalty. Future
        log probabilities cannot be positive. If the winning normalized
        score strictly beats this bound, a dropped path can neither win nor
        displace a winning prefix from the beam. Otherwise re-run the whole
        prompt at width three, counting both attempts. Ties always fall back.
        """
        if tau is not None and not 0 <= tau <= 1:
            raise ValueError("Expected a probability")
        prefix = self.prompt + tuple(committed)
        count = max_tokens - len(committed)
        before = work.b1
        omitted = -math.inf
        at_limit = False
        best = (-math.inf, (), ())
        live = [(0.0, (), ())]
        for t in range(count):
            if not t:
                work.prompt(len(prefix), self.source)
            else:
                work.step(len(live), len(prefix) + t, self.source)
            nodes = self.lookup([prefix + path for _, path, _ in live], prefill=not t)
            candidates = []
            for (score, path, probs), node in zip(live, nodes, strict=True):
                lp = node.pruned if prune else node.lp
                stop = float(lp[self.eos]) if final else max(float(lp[self.eos]), float(lp[self.wait]))
                terminal = (score + stop) / (t + 1) ** 0.2
                if terminal > best[0]:
                    best = (terminal, path, probs)
                for prob, token in node.pruned_top if prune else node.top:
                    if math.isfinite(prob):
                        candidates.append((score + prob, path + (token,), probs + (prob,)))
            candidates.sort(key=lambda item: item[0], reverse=True)
            if not candidates or candidates[0][0] / count**0.2 <= best[0]:
                break
            if t + 1 == count:
                best = candidates[0]
                at_limit = True
                break
            narrow = tau is not None and math.exp(candidates[0][2][-1]) >= tau
            if certificate is not None and narrow and len(candidates) > 1:
                omitted = max(omitted, candidates[1][0] / count**0.2)
            live = candidates[: 1 if narrow else 3]
        winner = tuple(committed) + best[1], (0.0,) * len(committed) + best[2]
        if certificate is not None:
            certificate.arrivals += 1
            if work.b1 > before:
                certificate.narrowed += 1
                score = best[0] / count**0.2 if at_limit else best[0]
                if omitted >= score:
                    certificate.fallbacks += 1
                    certificate.discarded_singletons += work.b1 - before
                    start = work.b3
                    replay = self.search(committed, final, work, prune=prune, max_tokens=max_tokens)
                    certificate.replay_steps += work.b3 - start
                    certificate.fallback_changes += int(replay != winner)
                    return replay
                certificate.certified += 1
                certificate.accepted_singletons += work.b1 - before
        return winner

    def tail(self, committed, tail, work, *, prune=False):
        path = self.prompt + tuple(committed)
        work.tail(len(path), len(tail), self.source)
        score = 0.0
        for i, token in enumerate((*tail, self.wait)):
            node = self.lookup([path], prefill=not i)[0]
            score += float((node.pruned if prune else node.lp)[token])
            path += (token,)
        return score / (len(tail) + 1)


def conversation_savings(records: Iterable[dict]):
    """Recover exact gap calls. A wake chunk is counted as idle AND runs decode."""
    groups = defaultdict(lambda: dict(clips=0, quanta=0, idle=0, wakes=0))
    for r in records:
        if (
            r["wake_mode"] != "ctc_gated_decoder"
            or r["arm"] != "rolling_controller"
            or r["suite"] not in ("pure_silence", "pause_sweep")
        ):
            continue
        key = r["suite"] + (f"_{r['condition']}s" if r["condition"] else "")
        group = groups[key]
        total, idle, wakes = r["silence_quanta"], r["idle_quanta"], r["false_wakes"]
        if not 0 <= wakes <= idle <= total:
            raise ValueError("Inconsistent gate counts")
        group["clips"] += 1
        group["quanta"] += total
        group["idle"] += idle
        group["wakes"] += wakes
    for g in groups.values():
        g["skipped"] = g["idle"] - g["wakes"]
        g["skip_share"] = g["skipped"] / g["quanta"] if g["quanta"] else None
    return dict(groups)


def verify_payload(directory: Path, manifest):
    """Fail before replay if any file changed, including the rounded sink states."""
    m = manifest["metal"]
    weights = directory / metal.WEIGHTS
    if (
        weights.is_symlink()
        or weights.stat().st_size != m["weight_bytes"]
        or sha256(weights) != m["weight_sha256"]
        or any(
            (directory / p).is_symlink() or sha256(directory / p) != m["sidecar_sha256"][p]
            for p in metal.SIDECARS
        )
    ):
        raise ValueError("Changed packed weights or sidecars")


class _PackReader:
    """Inverse of the Metal writer, using exactly its module traversal order."""

    transformer = metal.Writer.transformer
    frontend = metal.Writer.frontend

    def __init__(self, stream, entries):
        self.stream = stream
        self.entries = dict(entries)

    def get(self, name, shape, *, raw=False):
        m = self.entries.pop(name)
        r, c = shape
        stride = math.ceil(c / GROUP) * GROUP
        bits = m["bits"]
        if (
            (r, c, raw) != (m["rows"], m["cols"], m["raw"])
            or m["offset"] % 256
            or bits not in (4, 6, 8, 16)
            or (raw and bits != 16)
            or m["group"] != (0 if bits == 16 else stride if bits == 8 else GROUP)
        ):
            raise ValueError(f"Incompatible packed entry {name}")
        end = m["offset"] + m["bytes"]
        f = self.stream
        f.seek(m["offset"])
        if bits == 16:
            width = c if raw else stride
            a = np.fromfile(f, dtype="<f2", count=r * width).reshape(r, width)
            matrix = torch.from_numpy(a[:, :c]).float()
        else:
            groups = 1 if bits == 8 else stride // GROUP
            b = np.fromfile(f, dtype="u1", count=r * stride * bits // 8).reshape(r, -1)
            params = np.fromfile(f, dtype="<f2", count=2 * r * groups).reshape(r, groups, 2)
            matrix = _unpack(b, params, bits, c)
        bias = None if raw else torch.from_numpy(np.fromfile(f, dtype="<f2", count=r)).float()
        if (
            f.tell() != end
            or not torch.isfinite(matrix).all()
            or (not raw and not torch.isfinite(bias).all())
        ):
            raise ValueError(f"Malformed packed entry {name}")
        return matrix, bias

    def add(self, name, weight, *, raw):
        if name != "smooth" or not raw:
            raise ValueError("Unexpected frontend tensor")
        self.smooth = self.get(name, weight.shape, raw=True)[0]

    def norm(self, name, norm):
        w, b = self.get(name, (2, norm.weight.numel()), raw=True)[0]
        norm.weight.copy_(w)
        norm.bias.copy_(b)

    def linear(self, name, *layers, fp16=False):
        if fp16 and self.entries[name]["bits"] != 16:
            raise ValueError("The CTC projection must remain FP16")
        sizes = [op.weight.shape[0] for op in layers]
        w, b = self.get(name, (sum(sizes), layers[0].weight[0].numel()))
        for op, matrix, bias in zip(layers, w.split(sizes), b.split(sizes), strict=True):
            _replace(op, matrix)
            if op.bias is not None:
                op.bias.copy_(bias)
            elif bias.any():
                raise ValueError("Unexpected bias on a bias-free projection")


@torch.inference_mode()
def packed_networks(model, directory: Path, provenance):
    """Read a checked, frozen pack back into a fresh CPU checkpoint for parity.

    Mutates the supplied model. The day transforms and position embeddings
    come from its matching checkpoint and are checked against the sidecars.
    """
    bundle = json.loads((directory / "bundle_manifest.json").read_text())
    m = bundle["metal"]
    weights = directory / metal.WEIGHTS
    if (
        bundle["split"] != "val"
        or m["lookahead_bins"]
        or model.lookahead_bins
        or bundle["checkpoint_sha256"] != provenance["checkpoint_sha256"]
        or bundle["val_index_sha256"] != provenance["val_index_sha256"]
        or m.get("neural_entry_mode", "double_gelu") != model.neural_entry_mode
        or m["unet_causal_mode"] != model.unet_causal_mode
    ):
        raise ValueError("Expected a frozen, checkpoint-matched validation pack")
    verify_payload(directory, bundle)
    with np.load(directory / "sink_states.npz", allow_pickle=False) as state:
        for name, expected in ane.position_tables(model).items():
            if not np.array_equal(state[name], expected):
                raise ValueError("Position table and checkpoint differ")
        seeds = {k: torch.from_numpy(state[k]).half().float() for k in state if k.endswith("_cache")}
    with (directory / "day_affines.bin").open("rb") as f:
        for day in bundle["day_affines"]["day_ids"]:
            for t in ane.day_affine(model, day):
                expected = t.half().contiguous().numpy().tobytes()
                if f.read(len(expected)) != expected:
                    raise ValueError("Day transform and checkpoint differ")
        if f.read(1):
            raise ValueError("Unexpected extra day transform")
    ane.fold_lora_modules(model)
    encoder, decoder = model.whisper.model.encoder, model.whisper.model.decoder
    with weights.open("rb") as f:
        reader = _PackReader(f, m["tensors"])
        reader.linear("vocab", model.whisper.proj_out)
        decoder.embed_tokens.weight.copy_(model.whisper.proj_out.weight)
        reader.transformer("dec", decoder, True)
        reader.frontend(model)
        reader.transformer("enc", encoder, False)
        reader.linear(
            "cross_kv",
            *(
                proj
                for layer in decoder.layers
                for proj in (layer.encoder_attn.k_proj, layer.encoder_attn.v_proj)
            ),
        )
        if reader.entries:
            raise ValueError("Unexpected additional packed tensors")
    enc = ane.Encoder(model, False, "matmul4d").eval()
    enc.frontend.smooth.copy_(reader.smooth)
    dec = ane.Decoder(model, False, "matmul4d").eval()
    return enc, dec, seeds, decoder.embed_positions.weight.half().float()


@torch.inference_mode()
def w8_networks(model):
    """Frozen CPU W8 decoder reference, with unfused FP32 K/V before storage."""
    enc = ane.Encoder(model, False, "matmul4d").eval()
    dec = ane.Decoder(model, False, "matmul4d").eval()
    seeds = {k: v.half().float() for k, v in enc.sinks().items()}
    positions = model.whisper.model.decoder.embed_positions.weight.half().float()
    for network in (enc, dec):
        for name, w in network.named_parameters():
            if w.ndim >= 2 and name.endswith("weight") and not name.startswith("ctc_head"):
                matrix = w.flatten(1)
                codes, params, _ = metal.pack_matrix(matrix, "w8")
                values = metal.unpack_matrix(codes, params, 8, matrix.shape[1])
                w.copy_(torch.from_numpy(values).reshape_as(w))
            else:
                w.copy_(w.half().float())
    enc.frontend.smooth.copy_(enc.frontend.smooth.half().float())
    return enc, dec, seeds, positions


def frozen_features(model, enc, seeds, raw, day, *, encoder_q8=False):
    """Vectorized lower-triangular reference. Decoder observes only arrived K/V."""
    n, s = len(raw), model.prefix_sink_bins
    cap = model.neural_capacity
    if not 0 < n <= cap:
        raise ValueError("Cued signal exceeds the positional table")
    pad = -n % 16
    valid = F.pad((raw != -100).any(1).float(), (0, pad)).view(1, 1, 1, -1)
    affine = [x.half().float() for x in ane.day_affine(model, day)]
    x = F.pad(raw.half().float(), (0, 0, 0, pad))[None]
    neural = enc.frontend(x, valid, *affine)[:, :n]
    x = F.gelu(neural)
    if not enc.single_gelu:
        x = F.gelu(x)
    x = x + (enc.embed_positions[s : s + n] + enc.mode_embedding[0]).half().float()
    row, col = torch.arange(n)[:, None], torch.arange(-s, n)[None, :]
    visible = (col < 0) | ((col <= row) & (col >= (row // 16 + 1) * 16 - cap))
    mask = (~visible).float()[None, None] * -10000.0
    store = q8_head_frame if encoder_q8 else lambda t: t.half().float()
    for i, layer in enumerate(enc.layers):
        h = layer.self_norm(x)
        k, v = layer.self_attn.kv(h)
        k = store(torch.cat((seeds["enc_k_cache"][i : i + 1], k), 2))
        v = store(torch.cat((seeds["enc_v_cache"][i : i + 1], v), 2))
        x = layer.ffn(x + layer.self_attn(h, k, v, mask))
    hidden = enc.norm(x)
    blank = enc.ctc_head(neural if enc.adapter_ctc else hidden).softmax(-1)[0, :, 0].half().float()
    cross = tuple(
        torch.cat((seeds["cross_" + key + "_cache"], value), 2)
        for key, value in zip(("k", "v"), enc.cross(hidden), strict=True)
    )
    return blank, cross


def arrived(x, seen, sink, capacity):
    # The ring allocates a full 16 slots before writing even a partial tail.
    first = max(0, math.ceil(seen / 16) * 16 - capacity)
    if first:
        return torch.cat((x[:, :, :sink], x[:, :, sink + first : sink + seen]), 2)
    return x[:, :, : sink + seen]


@dataclass
class EncoderWork:
    calls: int = 0
    valid_frames: int = 0
    self_pairs: int = 0
    visible_frames: int = 0
    arrivals: int = 0
    recording_bins: int = 0
    max_visible: int = 0

    def append(self, start, n, *, capacity=2556, sink=4):
        """Sixteen query rows are submitted even for a partially padded last tile."""
        if start < 0 or start % 16 or not 1 <= n <= 16 or start + n > capacity:
            raise ValueError("Invalid encoder append")
        before = start + sink - max(0, start + 16 - capacity)
        self.calls += 1
        self.valid_frames += n
        self.self_pairs += 16 * before + n * (n + 1) // 2 + (16 - n) * n
        self.visible_frames += before + n
        self.max_visible = max(self.max_visible, before + n)


def recording_work(lengths, *, capacity=2556, sink=4, flush=24):
    work = EncoderWork()
    for n in lengths:
        if n < 1 or flush < 0:
            raise ValueError("Invalid recording or flush length")
        work.recording_bins += n
        work.arrivals += math.ceil(n / 16)
        finish = min(n + flush, capacity)
        for start in range(0, finish, 16):
            work.append(start, min(16, finish - start), capacity=capacity, sink=sink)
    return work


def work_from_trace(
    trace, trials, *, flush=24, capacity=2556, sink=4, prefix=2, max_tokens=48, full_only=False
):
    """Validate all arrival sizes, optionally counting just the nonfinal timing sample."""
    enc = EncoderWork()
    dec = Work()
    stream = iter(trace)
    for trial in trials:
        n = trial["bins"]
        if not full_only:
            enc.recording_bins += n
        cursor = 0
        for start in range(0, n, 16):
            row = next(stream, None)
            if not row or len(row) not in (6, 8) or not all(type(v) is int and v >= 0 for v in row):
                raise ValueError("Missing or invalid arrival work trace")
            index, end, finish, prompt, prefill, steps, *tails = row
            final = start + 16 >= n
            if (
                index != trial["trial_id"]
                or end != min(n, start + 16)
                or finish != (min(n + flush, capacity) if final else min(end, capacity // 16 * 16))
                or not prefix <= prompt <= prefix + max_tokens
                or prefill not in (0, 1)
                or steps + prefill + prompt > max_tokens + prefix
                or any(prompt + t > max_tokens + prefix for t in tails)
                or (not prefill and (steps or tails or final or prompt != prefix))
            ):
                raise ValueError("Unpaired or inconsistent work trace")
            if full_only:
                if final or finish - cursor != 16:
                    cursor = finish
                    continue
                enc.recording_bins += 16
            enc.arrivals += 1
            while cursor < finish:
                count = min(16, finish - cursor)
                enc.append(cursor, count, capacity=capacity, sink=sink)
                cursor += count
            if not prefill:
                dec.skipped += 1
                continue
            source = sink + finish - max(0, math.ceil(finish / 16) * 16 - capacity)
            dec.prompt(prompt, source)
            for t in range(1, steps + 1):
                dec.step(3, prompt + t, source)
            for extra in tails:
                dec.tail(prompt, extra, source)
    if next(stream, None) is not None:
        raise ValueError("Extra arrival in work trace")
    return enc, work_totals([vars(dec)])


def _kv_widths(g, kv):
    if kv not in ("fp16", "q8_0", "q8_decoder", "cross", "q8_cross", "q8_source"):
        raise ValueError("Unknown KV precision")
    half = 4 * g.d
    q8 = 2 * g.d + 4 * g.heads
    return (
        q8 if kv in ("q8_0", "q8_source") else half,
        q8 if kv in ("q8_0", "q8_decoder") else half,
        q8 if kv != "fp16" else half,
    )


def footprint(geometry, profile, kv="fp16", *, frames=None, tokens=128, beams=3):
    """Payload bytes, without host buffers, page tables, or Metal workspace."""
    g = geometry
    frames = g.capacity if frames is None else frames
    if min(beams, tokens, frames) < 1 or frames > g.capacity:
        raise ValueError("Invalid cache capacity")
    e, s, c = _kv_widths(g, kv)
    k = dict(encoder=g.enc * frames * e, decoder_self=g.dec * tokens * beams * s, cross=g.dec * frames * c)
    weight = g.size(profile)["weight_bytes"]
    return dict(
        weight_bytes=weight,
        kv=k,
        kv_bytes=sum(k.values()),
        total_bytes=weight + sum(k.values()),
        source_capacity=frames,
        token_capacity=tokens,
        beams=beams,
    )


def _operations(macs, weights, pairs, grouped, writes):
    """Exact integers under the stated dense MAC and two K/V reuse conventions."""
    return dict(
        macs=macs,
        flops=2 * macs,
        weight_bytes=weights,
        kv_bytes=pairs,
        combined_bytes=weights + pairs,
        shared_kv_bytes=grouped,
        shared_combined_bytes=weights + grouped,
        kv_write_bytes=writes,
    )


def _sum_ops(*records):
    return {k: sum(r[k] for r in records) for k in records[0]}


def _per_op(row, n):
    return {k: v / n for k, v in row.items()} if n else None


def operation_counts(
    geometry, profile, enc: EncoderWork, work, *, kv="fp16", frontend="frame_ln_stationary", vocab_rows=None
):
    """Dense math and logical reads, invariant to timing and DVFS.

    Count one MAC per dot-product term, including attention QK and AV,
    causal filter, centering FMA, day map, convolution, CTC and vocabulary.
    Count the weight blob's active arrays once per batched invocation, one
    embedding and positional row per token and one physical day map per
    encoder call. Byte counts include FP16 biases and all scale descriptors.
    The primary cache count charges one K/V row per visible query-key pair.
    Also report an explicit reuse convention that shares source rows across
    a batch and self rows across a prefill, but charges separate beam paths.
    """
    g = geometry
    if frontend not in ("frame_ln", "frame_ln_stationary"):
        raise ValueError("Unknown frontend")
    rows = g.vocab if vocab_rows is None else vocab_rows
    if not 1 <= rows <= g.vocab:
        raise ValueError("Invalid number of projected vocabulary rows")
    sizes = g.size(profile)
    enc_width, self_width, cross_width = _kv_widths(g, kv)
    # One row contains the codes, affine descriptors and an FP16 output bias.
    vocab_stride = sizes["vocab_bytes_per_projection"] // g.vocab
    token_bytes = vocab_stride - 2 + 2 * g.d
    encoder_dense = 16 * (g.channels * (7 + 1 + 128) + g.classes * g.d)
    decoder_dense = 0
    for name, (r, c) in g.matrices.items():
        if name == "vocab":
            continue
        if name.startswith("dec."):
            decoder_dense += r * c
            continue
        n = 16
        if frontend == "frame_ln":
            if name.startswith("down."):
                n >>= int(name.split(".")[1])
            elif name.startswith("mid."):
                n >>= len(g.widths)
            elif name.startswith(("up.", "refine.")):
                n >>= len(g.widths) - int(name.split(".")[1]) - int(name.startswith("refine."))
        encoder_dense += n * r * c
    # Day transform and already summed position + mode are FP16 sidecar inputs.
    extra = 2 * (129 * g.channels + 16 * g.d)
    encoder = _operations(
        enc.calls * encoder_dense + 2 * g.enc * g.d * enc.self_pairs,
        enc.calls * (sizes["encoder_bytes_per_chunk"] + extra),
        enc.self_pairs * g.enc * enc_width,
        enc.visible_frames * g.enc * enc_width,
        enc.calls * 16 * (g.enc * enc_width + g.dec * cross_width),
    )

    def phase(name, passes, n, outputs, vocab_passes, shared_self):
        self_pairs = work[name + "_self_pairs"]
        cross_pairs = work[name + "_cross_pairs"]
        macs = n * decoder_dense + outputs * rows * g.d + 2 * g.dec * g.d * (self_pairs + cross_pairs)
        weights = (
            passes * sizes["decoder_bytes_per_pass"] + vocab_passes * rows * vocab_stride + n * token_bytes
        )
        cache = g.dec * (self_pairs * self_width + cross_pairs * cross_width)
        shared = g.dec * (shared_self * self_width + work[name + "_cross_frames"] * cross_width)
        return _operations(macs, weights, cache, shared, n * g.dec * self_width)

    p = work["prefill"]
    steps = work["steps"]
    b = work["candidate_rows"]
    prompt = phase("prefill", p, work["prompt_rows"], p, p, work["prompt_rows"])
    incremental = phase("incremental", steps, b, b, steps, work["incremental_self_pairs"])
    forced = phase(
        "forced",
        work["forced_calls"],
        work["forced_rows"],
        work["forced_logits"],
        work["forced_passes"],
        work["forced_rows"],
    )
    decoder = _sum_ops(prompt, incremental, forced)
    total = _sum_ops(encoder, decoder)
    return dict(
        kv=kv,
        frontend=frontend,
        vocab_rows=rows,
        encoder=encoder,
        prefill=prompt,
        incremental=incremental,
        forced=forced,
        decoder=decoder,
        total=total,
        per_encoder_call=_per_op(encoder, enc.calls),
        per_incremental_step=_per_op(incremental, steps),
        per_decoder_arrival=_per_op(decoder, enc.arrivals),
        per_arrival=_per_op(total, enc.arrivals),
        per_signal_second=_per_op(total, enc.recording_bins / 50),
    )


def reference_cost(geometry, profile, *, source_bins=1024, token_count=16, beam=3, kv="fp16", sink=4):
    """One 16-bin encoder append and one incremental beam step at fixed lengths."""
    if (
        source_bins < 16
        or source_bins % 16
        or not 1 <= token_count <= 128
        or source_bins + sink > geometry.capacity
    ):
        raise ValueError("Invalid reference context or position")
    enc = EncoderWork(arrivals=1, recording_bins=16)
    enc.append(source_bins - 16, 16, capacity=geometry.capacity - sink, sink=sink)
    step = Work()
    step.step(beam, token_count, source_bins + sink)
    counts = operation_counts(geometry, profile, enc, work_totals([vars(step)]), kv=kv)
    return dict(
        source_bins=source_bins,
        source_positions=source_bins + sink,
        token_count=token_count,
        beam=beam,
        kv=kv,
        encoder_chunk=counts["encoder"],
        incremental_step=counts["incremental"],
        footprint=footprint(geometry, profile, kv, beams=beam),
    )


def workload_bytes(geometry, profile, work, *, encoder_calls, recording_bins):
    """Cold logical weight traffic at the given stream's natural duration.

    Count one read per operator invocation for a whole GEMM batch. In the
    Metal search a forced score uses one teacher-forced decoder call and
    groups its vocab projections by eight. Token lookups read individual
    tied rows, without the output bias. Excludes cache I/O, sidecars, tile
    reloads and cache hits. This is a model, not a hardware counter.
    """
    if encoder_calls < 1 or recording_bins < 1:
        raise ValueError("A nonempty stream is required")
    sizes = geometry.size(profile)
    decoder_passes = work["prefill"] + work["steps"] + work["forced_calls"]
    vocab_passes = work["prefill"] + work["steps"] + work["forced_passes"]
    token_row = sizes["vocab_bytes_per_projection"] // geometry.vocab - 2
    total = (
        encoder_calls * sizes["encoder_bytes_per_chunk"]
        + decoder_passes * sizes["decoder_bytes_per_pass"]
        + vocab_passes * sizes["vocab_bytes_per_projection"]
        + work["transformer_rows"] * token_row
    )
    return dict(
        encoder_calls=encoder_calls,
        decoder_passes=decoder_passes,
        vocab_passes=vocab_passes,
        token_lookups=work["transformer_rows"],
        logical_bytes=total,
        bytes_per_second=50 * total / recording_bins,
    )


def controller_work(events, quanta):
    """Reconstruct rolling-controller state from archived 16-bin events.

    A wake decodes its own quantum. A return to idle takes effect on the
    following quantum. A rollover invokes one additional overlap decode.
    """
    active, previous, calls, rollovers = False, 0, 0, 0
    for kind, end in events:
        if kind not in {"wake", "endpoint", "false_wake", "rollover"} or end % 16:
            raise ValueError("Unexpected controller event")
        t = end // 16
        if not max(1, previous) <= t <= quanta:
            raise ValueError("Event outside stream")
        if active:
            calls += t - previous
        if kind == "wake":
            if active:
                raise ValueError("Duplicate wake")
            active = True
            calls += 1
        elif kind == "rollover":
            if not active:
                raise ValueError("Idle rollover")
            rollovers += 1
        else:
            active = False
        previous = t
    if active:
        calls += quanta - previous
    return dict(
        quanta=quanta, skipped=quanta - calls, rollover_decodes=rollovers, decoder_calls=calls + rollovers
    )


def controller_sessions(records, lengths, *, tail_bins=200):
    """Count full single, chain and midpause calls, not just the gap slices."""
    keys = ("quanta", "skipped", "rollover_decodes", "decoder_calls")
    totals = defaultdict(lambda: dict(clips=0, **dict.fromkeys(keys, 0)))
    for row in records:
        if row["wake_mode"] != "ctc_gated_decoder" or row["arm"] != "rolling_controller":
            continue
        suite = row["suite"]
        if suite == "pure_silence":
            n = row["silence_quanta"]
        elif suite in ("uncued_single", "chains", "midpause"):
            bins = sum(lengths[i] for i in row["trial_ids"]) + tail_bins
            if suite == "midpause":
                bins += round(float(row["condition"]) * 50)
            n = bins // 16
        else:
            continue
        m = controller_work(row["events"], n)
        if suite == "pure_silence" and m["skipped"] != row["idle_quanta"] - row["false_wakes"]:
            raise ValueError("Activity trace disagrees with gap summary")
        result = totals[suite]
        result["clips"] += 1
        for k in keys:
            result[k] += m[k]
    for record in totals.values():
        record["skip_share"] = record["skipped"] / record["quanta"]
    return dict(totals)
