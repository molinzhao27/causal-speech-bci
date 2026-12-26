#!/usr/bin/env python3
"""Validation-only offline FETTUCCINE export and standalone PyTorch pack reader.

The matrix container reuses SIRLOIN's row-major format. Conv1d columns follow
[tap, input], and ConvTranspose1d rows follow [phase, output]. The pre-adapter
can be replaced without touching the U-Net. A gain denotes shift/scale BEFORE
the rotation, otherwise a bias is added AFTER the affine map. Biases and gains
always use native order. Only the block matrices use physical channel order.

A real export accepts a local run directory containing run.json, BEST.pt and
backbone/. For a fitted daily arm, pass --adapter with a torch.save dictionary
containing split, val_index_sha256, checkpoint_sha256, condition, pre_adapter
and latent_adapter (both state_dicts). A day or day_id becomes adapter_day.
Finetune and LoRA conditions require a full model_state_dict instead of
adapter-only states. No neural recordings are read.

    python export_fettuccine_pack.py --val-only --checkpoint-dir RUN --quant w8 --out PACK --verify
    python export_fettuccine_pack.py --val-only --synthetic tiny --channels 256 --condition ortho4x128 --out PACK
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import WhisperConfig, WhisperForConditionalGeneration

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).resolve().parent)]
from pack_io import (
    check_hash,
    new_directory,
    read_json,
    sha256,
    validation,
    verify_file,
    write_json,
)

from bit_experiments import coreml_ane_metal as metal
from bit_experiments import coreml_ane_v2d as ane
from bit_experiments import fettuccine_data as fd
from bit_experiments import fettuccine_whisper as fw

MANIFEST = "fettuccine_manifest.json"
WEIGHTS = "fettuccine_weights.bin"
SIDECARS = "fettuccine_sidecars.npz"
TOKENIZER = "tokenizer_meta.json"
DAYS = "day_affines.bin"
CAPACITY = 1500
SHAPES = {
    # d_model, layers, attention heads, ffn, vocabulary, U-Net widths
    "tiny": (32, 1, 2, 67, 263, (16, 12, 8, 6)),
    "base": (512, 6, 8, 2048, 51864, (512, 256, 128, 64)),
    "small": (768, 12, 12, 3072, 51864, (768, 384, 192, 96)),
}


class Writer(metal.Writer):
    def fp32(self, name, value):
        if name in self.entries:
            raise ValueError(f"Duplicate tensor {name}")
        self.align(256)
        offset = self.file.tell()
        array = metal._floating(value, "<f4")
        rows, cols = array.shape
        self.write(array)
        self.entries[name] = {
            "offset": offset,
            "bytes": array.nbytes,
            "rows": rows,
            "cols": cols,
            "bits": 32,
            "raw": True,
            "group": 0,
        }

    def frontend(self, model):
        a = model.adapter
        grid = model.augment.grid.float()
        if model.augment.eval_smooth_sd != 1.25 or not torch.equal(grid.cpu(), torch.arange(-6, 7).float()):
            raise ValueError("Expected centered 13-tap eval smoothing at SD 1.25")
        smooth = (-grid.square() / (2 * 1.25**2)).exp()
        self.fp32("smooth", (smooth / smooth.sum())[None])

        def pair(key, block):
            for j in range(2):
                conv, norm = block[4 * j : 4 * j + 2]
                if (
                    conv.kernel_size != (3,)
                    or conv.dilation != (1,)
                    or conv.padding != (1,)
                    or not isinstance(norm, torch.nn.GroupNorm)
                    or norm.num_groups != math.gcd(8, conv.out_channels)
                    or norm.eps != 1e-5
                ):
                    raise ValueError(f"Invalid offline conv pair {key}")
                self.linear(f"{key}.{j}", conv)
                self.norm(f"{key}.{j}.ln", norm)

        for i, down in enumerate(a.down):
            pair(f"down.{i}", down)
        pair("mid", a.bottleneck)
        for i, (up, refine) in enumerate(zip(a.up, a.refine, strict=True)):
            if (
                not isinstance(up, torch.nn.ConvTranspose1d)
                or up.kernel_size != (2,)
                or up.stride != (2,)
                or up.groups != 1
                or up.padding != (0,)
                or up.output_padding != (0,)
                or up.dilation != (1,)
            ):
                raise ValueError("Expected a stride-2 two-tap transposed convolution")
            # Two non-overlapping phases, both seeing the same input row.
            self.add(f"up.{i}", up.weight.permute(2, 1, 0).flatten(0, 1), up.bias.repeat(2))
            pair(f"refine.{i}", refine)
        self.linear("project", a.project)

    def recalibration(self, model):
        pre = model.pre_adapter
        c = model.in_channels
        kind = 0
        eye = torch.eye(c, device=model.adapter.project.weight.device)
        if hasattr(pre, "skew_raw"):
            weight = pre.rotations()
        elif hasattr(pre, "block_delta"):
            weight = pre.block_delta.float() + eye[:128, :128]
        elif hasattr(pre, "delta_weight"):
            weight = eye + pre.delta_weight.float()
        elif hasattr(pre, "u"):
            weight = eye + pre.u.float() @ (pre.v0.float() + pre.delta_v.float()).T
        elif hasattr(pre, "delta_gain"):
            weight = eye
        else:
            weight = None
        if weight is not None:
            if weight.ndim == 3 and not torch.equal(pre.order.cpu(), fw.array_channel_groups(c).flatten()):
                # Shuffled controls cannot be represented by physical blocks.
                dense = torch.block_diag(*weight.unbind())
                weight = dense[pre.inverse][:, pre.inverse]
            kind = 1 if weight.ndim == 3 else 2
            self.fp32("pre_adapter.weight", weight.reshape(c, -1))
            if hasattr(pre, "delta_gain"):
                self.fp32("pre_adapter.gain", (1 + pre.delta_gain.float())[None])
            if hasattr(pre, "bias"):
                self.fp32("pre_adapter.bias", pre.bias[None])
        latent = model.latent_adapter
        if latent.active:
            self.fp32("latent_adapter.weight", latent.rotation())
            if hasattr(latent, "delta_gain"):
                self.fp32("latent_adapter.gain", (1 + latent.delta_gain.float())[None])
                self.fp32("latent_adapter.bias", latent.bias[None])
        return kind


def _tokens(meta, cfg):
    meta = dict(meta, wait_id=-1)
    eos = meta.get("eos_id")
    prefix = meta.get("prefix_tokens")
    if (
        eos != cfg.eos_token_id
        or not 0 < eos < cfg.vocab_size
        or not isinstance(prefix, list)
        or not 0 < len(prefix) <= cfg.max_target_positions
        or meta.get("tokenizer", {}).get("decoder", {}).get("type") != "ByteLevel"
    ):
        raise ValueError("Incompatible English Whisper tokenizer or prefix")
    for k in ("prefix_tokens", "suppress_tokens", "begin_suppress_tokens"):
        ids = meta.get(k)
        if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < cfg.vocab_size for i in ids):
            raise ValueError(f"Invalid tokenizer {k}")
    return meta


@torch.inference_mode()
def export_pack(model, tokenizer_meta, provenance, directory, *, quant="w8", val_only, verify=False, seed=42):
    """Serialize an eval model. Optional pre-publication verification consumes the model."""
    if not val_only or model.training or model.augment.training or quant not in metal.PACK_QUANTS:
        raise ValueError("Expected --val-only, an eval model and a supported quantization")
    index = validation(provenance)
    if model.condition not in fw.CONDITIONS:
        raise ValueError("Unknown FETTUCCINE condition")
    checkpoint = check_hash(provenance.get("checkpoint_sha256"), "checkpoint_sha256")
    cfg = model.whisper.config
    enc, dec = model.whisper.model.encoder, model.whisper.model.decoder
    channels = model.in_channels
    widths = [block[0].out_channels for block in model.adapter.down]
    if (
        type(provenance.get("is_architecture_stub")) is not bool
        or len(widths) != 4
        or channels not in (128, 256, 512)
        or enc.embed_positions.num_embeddings != CAPACITY
        or cfg.encoder_attention_heads != cfg.decoder_attention_heads
        or cfg.activation_function != "gelu"
        or cfg.scale_embedding
        or not torch.equal(model.whisper.proj_out.weight, dec.embed_tokens.weight)
    ):
        raise ValueError("Unsupported offline geometry, activation or untied vocabulary")
    ane.assert_identity_stem(enc)
    meta = _tokens(tokenizer_meta, cfg)
    metadata = json.dumps(meta).encode()
    byte_decoder = metal._lexical_table(meta, metadata)
    order = fw.array_channel_groups(channels).flatten().tolist()
    manifest = {
        "schema_version": 1,
        "split": "val",
        "checkpoint_sha256": checkpoint,
        "val_index_sha256": index,
        "is_architecture_stub": provenance["is_architecture_stub"],
        "condition": model.condition,
        "d_model": cfg.d_model,
        "n_enc_layers": len(enc.layers),
        "n_dec_layers": len(dec.layers),
        "n_heads": cfg.encoder_attention_heads,
        "enc_ffn_dim": cfg.encoder_ffn_dim,
        "dec_ffn_dim": cfg.decoder_ffn_dim,
        "in_channels": channels,
        "capacity_bins": CAPACITY,
        "max_target_positions": cfg.max_target_positions,
        "vocab_size": cfg.vocab_size,
        "eval_smooth_sd": 1.25,
        "smooth_taps": 13,
        "group_norm_eps": 1e-5,
        "widths": widths,
        "quant_mode": quant,
        "has_day_input": model.day_input is not None,
        "has_latent_adapter": model.latent_adapter.active,
        "channel_order": order,
    }
    if "adapter_sha256" in provenance:
        manifest["adapter_sha256"] = check_hash(provenance["adapter_sha256"])
    if "adapter_day" in provenance:
        day = provenance["adapter_day"]
        if type(day) is not int or day < 0:
            raise ValueError("Expected a nonnegative adapter_day")
        manifest["adapter_day"] = day
    with new_directory(directory) as root:
        (root / TOKENIZER).write_bytes(metadata)
        np.savez(
            root / SIDECARS,
            byte_decoder=byte_decoder,
            enc_embed_positions=metal._floating(enc.embed_positions.weight, "<f4"),
            dec_embed_positions=metal._floating(dec.embed_positions.weight, "<f4"),
        )
        files = [TOKENIZER, SIDECARS]
        if model.day_input is not None:
            days = list(model.day_input.day_ids)
            if not days or min(days) < 0:
                raise ValueError("Day -1 is reserved for unseen-day identity")
            manifest["day_affines"] = {"day_ids": days, "channel_order": order, "dtype": "<f4"}
            with (root / DAYS).open("wb") as file:
                for day in days:
                    for tensor in ane.day_affine(model, day):
                        metal._floating(tensor, "<f4").tofile(file)
            files.append(DAYS)
        with (root / WEIGHTS).open("wb") as file:
            writer = Writer(file, quant)
            manifest["pre_adapter_kind"] = writer.recalibration(model)
            writer.frontend(model)
            writer.transformer("enc", enc, False)
            writer.add("vocab", dec.embed_tokens.weight)
            writer.transformer("dec", dec, True)
            writer.linear(
                "cross_kv",
                *(op for layer in dec.layers for op in (layer.encoder_attn.k_proj, layer.encoder_attn.v_proj)),
            )
            writer.align(metal.PAGE)
            manifest.update(tensors=writer.entries, weight_bytes=file.tell(), weight_sha256=writer.sha.hexdigest())
        manifest["sidecar_sha256"] = {name: sha256(root / name) for name in files}
        write_json(root / MANIFEST, manifest)
        if verify:
            summary = verify_roundtrip(model, root, val_only=val_only, seed=seed)
    if verify:
        print(json.dumps(summary))
    return manifest


def _unpack(blob, entry):
    rows, cols, bits = (entry[k] for k in ("rows", "cols", "bits"))
    if entry["raw"]:
        if bits not in (16, 32) or entry["group"]:
            raise ValueError("Invalid raw tensor metadata")
        dtype = "<f4" if bits == 32 else "<f2"
        return torch.from_numpy(blob.view(dtype).reshape(rows, cols).astype("f4"))
    width = (cols + 31) // 32 * 32
    group = {4: 32, 6: 32, 8: width, 16: 0}[bits]
    groups = width // group if group else 0
    code_bytes = rows * width * bits // 8
    if group != entry["group"] or len(blob) != code_bytes + rows * (4 * groups + 2):
        raise ValueError("Invalid packed tensor size or stride")
    packed = blob[:code_bytes].view("<f2" if bits == 16 else "u1").reshape(rows, -1)
    params = blob[code_bytes : -2 * rows].view("<f2").reshape(rows, groups, 2)
    bias = blob[-2 * rows :].view("<f2").astype("f4")
    value = torch.empty(rows, cols, dtype=torch.float32)
    # Bound np.unpackbits scratch for the tied 51,864-row vocabulary.
    for first in range(0, rows, 256):
        sl = slice(first, first + 256)
        value[sl].copy_(torch.from_numpy(metal.unpack_matrix(packed[sl], params[sl], bits, cols).copy()))
    return value, torch.from_numpy(bias)


class FettuccineSimulator:
    """Independent functional PyTorch forward from pack bytes alone, no HF snapshot."""

    def __init__(self, directory, *, val_only, val_index_sha256=None):
        if not val_only:
            raise ValueError("Expected --val-only")
        root = Path(directory)
        m = self.manifest = read_json(root / MANIFEST)
        validation(m, val_index_sha256)
        check_hash(m["checkpoint_sha256"])
        self.channels = c = m["in_channels"]
        self.heads = m["n_heads"]
        if (
            m["schema_version"] != 1
            or m["capacity_bins"] != CAPACITY
            or len(m["widths"]) != 4
            or m["smooth_taps"] != 13
            or m["eval_smooth_sd"] != 1.25
            or m["group_norm_eps"] != 1e-5
            or m["pre_adapter_kind"] not in (0, 1, 2)
            or m["channel_order"] != fw.array_channel_groups(c).flatten().tolist()
        ):
            raise ValueError("Invalid FETTUCCINE schema or geometry")
        self.order = torch.tensor(m["channel_order"])
        self.inverse = self.order.argsort()
        for name in [TOKENIZER, SIDECARS] + ([DAYS] if m["has_day_input"] else []):
            verify_file(root / name, m["sidecar_sha256"][name])
        verify_file(root / WEIGHTS, m["weight_sha256"], m["weight_bytes"])
        self.tokens = read_json(root / TOKENIZER)
        with np.load(root / SIDECARS, allow_pickle=False) as data:
            table = metal._lexical_table(self.tokens, (root / TOKENIZER).read_bytes())
            if not np.array_equal(table, data["byte_decoder"]):
                raise ValueError("Inconsistent byte decoder")
            self.positions = {}
            for stack, length in [("enc", CAPACITY), ("dec", m["max_target_positions"])]:
                array = data[stack + "_embed_positions"]
                if array.shape != (length, m["d_model"]) or array.dtype != "<f4" or not np.isfinite(array).all():
                    raise ValueError(f"Invalid {stack} positions")
                self.positions[stack] = torch.from_numpy(array)
        self.days = {}
        if m["has_day_input"]:
            spec = m["day_affines"]
            if spec["dtype"] != "<f4" or spec["channel_order"] != m["channel_order"]:
                raise ValueError("Invalid day affine layout")
            affines = np.fromfile(root / DAYS, "<f4").reshape(len(spec["day_ids"]), -1)
            if affines.shape[1] != c * 129 or not np.isfinite(affines).all():
                raise ValueError("Invalid day coefficients")
            for day, row in zip(spec["day_ids"], torch.from_numpy(affines), strict=True):
                self.days[day] = row[:-c].reshape(-1, 128, 128), row[-c:]
        weights = np.memmap(root / WEIGHTS, mode="r", dtype="u1")
        self.data = {}
        end = 0
        for name, entry in sorted(m["tensors"].items(), key=lambda item: item[1]["offset"]):
            start = entry["offset"]
            if (
                start % 256
                or start < end
                or min(entry["rows"], entry["cols"], entry["bytes"]) < 1
                or start + entry["bytes"] > len(weights)
            ):
                raise ValueError(f"Invalid range for {name}")
            end = start + entry["bytes"]
            self.data[name] = _unpack(weights[start:end], entry)
        self.pre_adapter = self._adapter(self.data, "pre_adapter", m["pre_adapter_kind"], c)
        self.adapter_day = m.get("adapter_day")
        self.latent_adapter = self._adapter(
            self.data, "latent_adapter", 2 if m["has_latent_adapter"] else 0, m["d_model"]
        )

    @staticmethod
    def _adapter(data, name, kind, size):
        if not kind:
            if any(key.startswith(name + ".") for key in data):
                raise ValueError(f"Unexpected {name} coefficients")
            return None
        w = data.get(name + ".weight")
        gain, bias = (data.get(name + "." + k) for k in ("gain", "bias"))
        if (
            kind not in (1, 2)
            or not isinstance(w, torch.Tensor)
            or w.shape != (size, 128 if kind == 1 else size)
            or any(
                v is not None and (not isinstance(v, torch.Tensor) or not v.isfinite().all()) for v in (w, gain, bias)
            )
            or any(v is not None and v.shape != (1, size) for v in (gain, bias))
        ):
            raise ValueError(f"Invalid {name} shape")
        return (w.reshape(-1, 128, 128) if kind == 1 else w), gain, bias

    def set_pre_adapter(self, directory, *, val_only):
        """Switch just the raw daily coefficients. None restores the original arm."""
        from replay_cases import load_pack

        if not val_only:
            raise ValueError("Expected --val-only")
        base = self.manifest
        if directory is None:
            self.pre_adapter = self._adapter(self.data, "pre_adapter", base["pre_adapter_kind"], self.channels)
            self.adapter_day = base.get("adapter_day")
            return
        root = Path(directory)
        donor, _ = load_pack("fettuccine", root, validation(base), val_only=True)
        for key in (
            "checkpoint_sha256",
            "is_architecture_stub",
            "in_channels",
            "channel_order",
            "d_model",
            "widths",
            "n_enc_layers",
            "n_dec_layers",
            "n_heads",
            "has_day_input",
        ):
            if donor[key] != base[key]:
                raise ValueError(f"Daily adapter mismatch on {key}")
        if donor["has_latent_adapter"] or base["has_latent_adapter"]:
            raise ValueError("A latent adapter requires the full fitted pack")
        # Keep the original backbone resident. Read at most a single dense
        # [channels, channels] matrix and two vectors from the donor pack.
        data = {}
        with (root / WEIGHTS).open("rb") as file:
            for name, entry in donor["tensors"].items():
                if not name.startswith("pre_adapter."):
                    continue
                n = entry["bytes"]
                if (
                    not entry["raw"]
                    or entry["bits"] != 32
                    or entry["offset"] % 256
                    or not 0 < n <= 4 * self.channels**2
                    or entry["offset"] + n > donor["weight_bytes"]
                ):
                    raise ValueError(f"Invalid daily adapter tensor {name}")
                file.seek(entry["offset"])
                data[name] = _unpack(np.frombuffer(file.read(n), "u1"), entry)
        self.pre_adapter = self._adapter(data, "pre_adapter", donor["pre_adapter_kind"], self.channels)
        self.adapter_day = donor.get("adapter_day")

    def _blocks(self, x, weight):
        native = x.index_select(-1, self.order).unflatten(-1, (-1, 128))
        rotated = torch.einsum("...bi,bji->...bj", native, weight)
        return rotated.flatten(-2).index_select(-1, self.inverse)

    def _apply(self, x, adapter):
        if adapter is None:
            return x
        w, gain, bias = adapter
        if gain is not None:
            x = x * gain + (0 if bias is None else bias)
        x = self._blocks(x, w) if w.ndim == 3 else F.linear(x, w)
        return x + bias if gain is None and bias is not None else x

    def preprocess(self, x, day):
        if self.adapter_day is not None and day != self.adapter_day:
            raise ValueError("Daily adapter and recording day differ")
        x = torch.as_tensor(x, dtype=torch.float32, device="cpu")
        if x.ndim != 2 or x.shape[1] != self.channels or not len(x) or not x.isfinite().all():
            raise ValueError("Expected finite nonempty [T,C] spikes")
        pad = (x == -100).all(-1, keepdim=True)
        x = self._apply(x, self.pre_adapter).masked_fill(pad, -100)
        if day in self.days:
            weight, bias = self.days[day]
            x = (self._blocks(x, weight) + bias).masked_fill(pad, -100)
        taps = self.data["smooth"].expand(self.channels, 1, -1)
        h = F.conv1d(x.masked_fill(pad, 0).T[None], taps, padding=6, groups=self.channels)[0]
        h = h.masked_fill(pad.T, 0)
        return F.adaptive_avg_pool1d(h, CAPACITY) if len(x) > CAPACITY else F.pad(h, (0, CAPACITY - len(x)))

    def _pair(self, key, h):
        for j in range(2):
            name = f"{key}.{j}"
            w, b = self.data[name]
            # Restore Conv1d's contiguous [out, in, tap] layout. A strided
            # weight changes FP32 reduction order on the trained Small model.
            conv = w.reshape(len(w), 3, -1).transpose(1, 2).contiguous()
            h = F.conv1d(h, conv, b, padding=1)
            scale, shift = self.data[name + ".ln"]
            h = F.gelu(F.group_norm(h, math.gcd(8, len(w)), scale, shift, self.manifest["group_norm_eps"]))
        return h

    def adapter_features(self, trials, day_ids):
        h = torch.stack([self.preprocess(x, int(day)) for x, day in zip(trials, day_ids, strict=True)])
        skips = []
        for i in range(4):
            h = self._pair(f"down.{i}", h)
            skips.append(h)
            h = F.max_pool1d(h, 2)
        h = self._pair("mid", h)
        for i, skip in enumerate(reversed(skips)):
            w, b = self.data[f"up.{i}"]
            # Evaluate both phases independently of PyTorch ConvTranspose1d.
            h = F.linear(h.transpose(1, 2), w, b).reshape(len(h), 2 * h.size(-1), -1).transpose(1, 2)
            h = F.pad(h, (0, skip.size(-1) - h.size(-1)))
            h = self._pair(f"refine.{i}", torch.cat((skip, h), dim=1))
        w, b = self.data["project"]
        return F.conv1d(h, w.unsqueeze(-1), b).transpose(1, 2)

    def _norm(self, x, name):
        return F.layer_norm(x, (x.size(-1),), *self.data[name])

    def _attention(self, q, k, v, causal=False):
        def heads(x):
            return x.reshape(len(x), x.size(1), self.heads, -1).transpose(1, 2)

        out = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), is_causal=causal)
        return out.transpose(1, 2).reshape_as(q)

    def _stack(self, stack, x, cross=None):
        for layer in range(self.manifest[f"n_{stack}_layers"]):
            key = f"{stack}.{layer}."
            norm = self._norm(x, key + "self_ln")
            qkv = F.linear(norm, *self.data[key + "qkv"]).chunk(3, -1)
            h = self._attention(*qkv, causal=cross is not None)
            x = x + F.linear(h, *self.data[key + "out"])
            if cross is not None:
                q = F.linear(self._norm(x, key + "cross_ln"), *self.data[key + "cross_q"])
                h = self._attention(q, *cross[2 * layer : 2 * layer + 2])
                x = x + F.linear(h, *self.data[key + "cross_out"])
            h = F.gelu(F.linear(self._norm(x, key + "ff_ln"), *self.data[key + "fc1"]))
            x = x + F.linear(h, *self.data[key + "fc2"])
        return self._norm(x, stack + ".ln")

    @torch.inference_mode()
    def encode(self, trials, day_ids=None):
        if day_ids is None:
            day_ids = [self.adapter_day if self.adapter_day is not None else -1] * len(trials)
        z = self._apply(self.adapter_features(trials, day_ids), self.latent_adapter)
        # The two frozen identity convolutions in the reference each feed
        # GELU with a contiguous [batch, channels, time] activation.
        h = F.gelu(F.gelu(z.transpose(1, 2).contiguous())).transpose(1, 2)
        return self._stack("enc", h + self.positions["enc"])

    def _cross(self, hidden):
        return F.linear(hidden, *self.data["cross_kv"]).split(self.manifest["d_model"], -1)

    def logits(self, ids, cross, *, last_only=False):
        ids = torch.as_tensor(ids, dtype=torch.long)
        if ids.ndim != 2 or not 0 < ids.shape[1] <= len(self.positions["dec"]):
            raise ValueError("Decoder IDs must fit the position table")
        vocab, bias = self.data["vocab"]
        x = F.embedding(ids, vocab) + self.positions["dec"][: ids.size(1)]
        hidden = self._stack("dec", x, cross)
        return F.linear(hidden[:, -1] if last_only else hidden, vocab, bias)

    @torch.inference_mode()
    def greedy(self, cross, max_tokens=96):
        meta = self.tokens
        ids = torch.tensor(meta["prefix_tokens"])[None].expand(len(cross[0]), -1)
        eos = meta["eos_id"]
        tokens = [[] for _ in range(len(ids))]
        finished = torch.zeros(len(ids), dtype=torch.bool)
        for step in range(min(max_tokens, len(self.positions["dec"]) - ids.size(1) + 1)):
            row = self.logits(ids, cross, last_only=True)
            row[:, eos + 1 :] = -torch.inf
            row[:, meta["suppress_tokens"]] = -torch.inf
            if step == 0:
                row[:, meta["begin_suppress_tokens"]] = -torch.inf
            chosen = row.argmax(-1)
            finished |= chosen == eos
            for i in (~finished).nonzero().flatten().tolist():
                tokens[i].append(int(chosen[i]))
            if finished.all():
                break
            ids = torch.cat((ids, chosen[:, None]), -1)
        return tokens

    @torch.inference_mode()
    def probe(self, trials, decoder_input_ids, *, day_ids=None, max_tokens=96):
        hidden = self.encode(trials, day_ids)
        cross = self._cross(hidden)
        return {
            "encoder_hidden": hidden,
            "logits": self.logits(decoder_input_ids, cross),
            "greedy_ids": self.greedy(cross, max_tokens),
        }


def simulate_fettuccine_pack(
    directory, trials, decoder_input_ids, *, val_only, day_ids=None, max_tokens=96, val_index_sha256=None
):
    """Return encoder_hidden, logits and greedy_ids for a batch of unpadded [T,C] trials."""
    simulator = FettuccineSimulator(directory, val_only=val_only, val_index_sha256=val_index_sha256)
    return simulator.probe(trials, decoder_input_ids, day_ids=day_ids, max_tokens=max_tokens)


def model_fingerprint(model, *, include_recalibration=True):
    digest = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        if not include_recalibration and key.startswith(("pre_adapter.", "latent_adapter.")):
            continue
        digest.update(key.encode())
        digest.update(memoryview(tensor.detach().cpu().contiguous().numpy()).cast("B"))
    return digest.hexdigest()


def synthetic_tokens(eos, prefix, wait=-1):
    return {
        "prefix_tokens": prefix,
        "eos_id": eos,
        "wait_id": wait,
        "suppress_tokens": [1, 2, 3],
        "begin_suppress_tokens": [0],
        "tokenizer": {"decoder": {"type": "ByteLevel"}, "model": {"vocab": {f"v{i}": i for i in range(eos)}}},
    }


@torch.no_grad()
def make_synthetic(arch="tiny", channels=512, condition="zero_shot", *, seed=42, day_input=False):
    """Nontrivial LoRA, affine and rotation coefficients exercise every folded path."""
    d, layers, heads, ff, vocab, widths = SHAPES[arch]
    eos = 50256 if vocab == 51864 else vocab - 7
    prefix = [eos + 1, 50362 if vocab == 51864 else eos + 2]
    cfg = WhisperConfig(
        d_model=d,
        encoder_layers=layers,
        decoder_layers=layers,
        encoder_attention_heads=heads,
        decoder_attention_heads=heads,
        encoder_ffn_dim=ff,
        decoder_ffn_dim=ff,
        vocab_size=vocab,
        max_source_positions=CAPACITY,
        max_target_positions=448,
        pad_token_id=eos,
        eos_token_id=eos,
        bos_token_id=eos + 1,
        decoder_start_token_id=eos + 1,
        suppress_tokens=[1, 2, 3],
        begin_suppress_tokens=[0],
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = fw.FettuccineWhisper(
            WhisperForConditionalGeneration(cfg),
            widths,
            in_channels=channels,
            lora_rank=4 if arch == "tiny" else 8,
            day_ids=[3, 8] if day_input else None,
            day_input_mode="shift_scale_ortho" if day_input else "none",
        )
        # Finish the shared backbone before a daily arm can consume RNG state.
        for name, p in model.named_parameters():
            if name.endswith(".b.weight"):
                p.normal_(std=0.004)
            elif name.startswith("day_input."):
                p.normal_(std=0.025 if name.endswith(("bias", "delta_gain")) else 0.008)
        model.configure(condition, "off")
        model.eval().requires_grad_(False)
        for name, p in model.named_parameters():
            if name.startswith(("pre_adapter.", "latent_adapter.")):
                p.normal_(std=0.025 if name.endswith(("bias", "delta_gain")) else 0.008)
    return model, synthetic_tokens(eos, prefix)


def _restore_daily(model, daily):
    condition = daily.get("condition")
    if condition not in fw.CONDITIONS:
        raise ValueError("Missing or unknown FETTUCCINE condition")
    full = condition in (*fw.FINETUNES, "lora_only")
    if full and "model_state_dict" not in daily:
        raise ValueError(f"{condition} requires a full model_state_dict, not a daily input map")
    day_keys = {"day", "day_id"} & daily.keys()
    if len(day_keys) != 1:
        raise ValueError("Expected a single daily adapter ID")
    day = daily[next(iter(day_keys))]
    if type(day) is not int or day < 0:
        raise ValueError("Invalid daily adapter ID")
    keys = {"split", "val_index_sha256", "checkpoint_sha256", "condition"} | day_keys
    keys |= {"model_state_dict"} if full else {"pre_adapter", "latent_adapter"}
    if daily.keys() != keys:
        raise ValueError("Unknown or missing daily adapter keys")
    model.configure(condition, "off")
    modules = (
        {"model_state_dict": model}
        if full
        else {
            "pre_adapter": model.pre_adapter,
            "latent_adapter": model.latent_adapter,
        }
    )
    for key, module in modules.items():
        state = daily[key]
        expected = module.state_dict()
        if not isinstance(state, dict) or state.keys() != expected.keys():
            raise ValueError(f"Unknown or missing {key} state keys")
        for name, template in expected.items():
            value = state[name]
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != template.shape
                or value.dtype != template.dtype
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"Invalid {key} tensor {name}")
        if "order" in state:
            order = state["order"]
            if (
                not torch.equal(order.sort().values, torch.arange(len(order)))
                or not torch.equal(order.argsort(), state["inverse"])
                or (not condition.endswith("_shuffled") and not torch.equal(order, expected["order"]))
            ):
                raise ValueError("Invalid array channel permutation")
        module.load_state_dict(state, strict=True)
    return day


def load_checkpoint(checkpoint, *, val_only, adapter=None, backbone=None):
    """Restore the training manifest and local backbone before applying any daily state."""
    if not val_only:
        raise ValueError("Expected --val-only")
    path = Path(checkpoint)
    if path.is_dir():
        path /= "BEST.pt"
    info = read_json(path.parent / "run.json")
    saved, digest = fd.load_checkpoint(path)
    split = saved["manifest"]
    # The trainer records split in run.json settings, not in the chronological
    # index. Accept the explicit top-level spelling too, but never infer a split.
    records = (info, info.get("settings", {}), saved, split)
    declared = [record["split"] for record in records if "split" in record]
    if not declared or any(value != "val" for value in declared):
        raise ValueError("Only checkpoints explicitly marked split=val are supported")
    if split != info.get("manifest") or any(
        k in saved and k in info and saved[k] != info[k] for k in ("run_id", "architecture", "in_channels")
    ):
        raise ValueError("FETTUCCINE checkpoint and run.json differ")
    index = check_hash(split.get("val_index_sha256"), "val_index_sha256")
    info.update({k: saved[k] for k in ("in_channels", "architecture") if k in saved})
    source = Path(backbone) if backbone is not None else path.parent / "backbone"
    model = fd.teacher_from_metadata(
        WhisperForConditionalGeneration.from_pretrained(source, local_files_only=True), info
    )
    tokenizer = fd.load_tokenizer(source)
    fd.restore(model, saved["model"])
    provenance = {
        "split": "val",
        "val_index_sha256": index,
        "checkpoint_sha256": digest,
        "is_architecture_stub": bool(saved.get("is_architecture_stub") or info.get("is_architecture_stub")),
    }
    if adapter is not None:
        daily, provenance["adapter_sha256"] = fd.load_checkpoint(Path(adapter))
        validation(daily, index)
        if daily.get("checkpoint_sha256") != digest:
            raise ValueError("Recalibration and checkpoint differ")
        provenance["adapter_day"] = _restore_daily(model, daily)
    else:
        model.configure("zero_shot", "off")
    model.eval().requires_grad_(False)
    generation = model.whisper.generation_config
    meta = {
        "prefix_tokens": list(tokenizer.prefix_tokens),
        "eos_id": tokenizer.eos_token_id,
        "wait_id": -1,
        "suppress_tokens": generation.suppress_tokens or [],
        "begin_suppress_tokens": generation.begin_suppress_tokens or [],
        "tokenizer": json.loads(tokenizer.backend_tokenizer.to_str()),
    }
    return model, meta, provenance


@torch.no_grad()
def quantized_reference(model, quant):
    """Quantize the original model in-place independently of the container, for QA only."""
    ios = str(ROOT / "mobile/iphone_causal_bci/Verification")
    if ios not in sys.path:
        sys.path.insert(0, ios)
    from metal_parity import simulate

    ane.fold_lora_modules(model)
    for name, layer in model.named_modules():
        if not name.startswith(("adapter.", "whisper.model.")) or name.endswith("embed_positions"):
            continue
        if isinstance(layer, torch.nn.ConvTranspose1d):
            w = layer.weight.permute(2, 1, 0).flatten(0, 1)
            layer.weight.copy_(
                simulate(w, metal.tensor_quant(name, quant)).reshape(2, layer.out_channels, -1).permute(2, 1, 0)
            )
        elif isinstance(layer, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Embedding)):
            if name in ("whisper.model.encoder.conv1", "whisper.model.encoder.conv2"):
                continue
            for block in layer.weight.split(512):
                block.copy_(simulate(block, metal.tensor_quant(name, quant)))
        elif isinstance(layer, (torch.nn.GroupNorm, torch.nn.LayerNorm)):
            layer.weight.copy_(layer.weight.half())
        else:
            continue
        if getattr(layer, "bias", None) is not None:
            layer.bias.copy_(layer.bias.half())
    return model


@torch.inference_mode()
def verify_roundtrip(model, directory, *, val_only, seed=42, max_tokens=6):
    """Check the unpacked implementation against a separately quantized HF forward.

    Consumes the supplied model, so a Small checkpoint needs no additional
    FP32 backbone copy.
    """
    simulator = FettuccineSimulator(directory, val_only=val_only)
    m = simulator.manifest
    gen = torch.Generator().manual_seed(seed)
    trials = [torch.randn(n, model.in_channels, generator=gen) for n in (320, 1500, 1723)]
    trials[0][17] = -100
    days = [min(simulator.days, default=-1), -1, max(simulator.days, default=-1)]
    if "adapter_day" in m:
        days = [m["adapter_day"]] * len(trials)
    prefix = simulator.tokens["prefix_tokens"]
    ids = torch.tensor([prefix + [4, 5]] * len(trials))
    got = simulator.probe(trials, ids, day_ids=days, max_tokens=max_tokens)
    quantized_reference(model, m["quant_mode"])
    enc = model.encode(trials, day_ids=days)
    logits = model.whisper(encoder_outputs=enc, decoder_input_ids=ids, use_cache=False).logits
    decoded = model.greedy(trials, prefix, max_tokens, day_ids=days)
    if got["greedy_ids"] != [row.tokens for row in decoded]:
        raise ValueError("FETTUCCINE greedy IDs differ from PyTorch")
    summary = {}
    for key, target in (("encoder_hidden", enc.last_hidden_state), ("logits", logits)):
        torch.testing.assert_close(got[key], target, atol=0.0005, rtol=0.0001)
        summary[key + "_max_abs"] = (got[key] - target).abs().max().item()
    return dict(summary, bins=[len(x) for x in trials], greedy_equal=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--val-only", required=True, action="store_true")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", "--checkpoint-dir", type=Path)
    group.add_argument("--synthetic", nargs="?", const="tiny", choices=SHAPES)
    parser.add_argument("--adapter", type=Path, help="Validation-bound daily calibration state dicts")
    parser.add_argument("--backbone", type=Path, help="Local pretrained Whisper directory")
    parser.add_argument("--channels", "--in-channels", type=int, choices=(128, 256, 512), default=512)
    parser.add_argument("--condition", choices=fw.CONDITIONS, default="zero_shot")
    parser.add_argument("--day-input", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quant", choices=metal.PACK_QUANTS, default="w8")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="Run the 320/1500/1723-bin PyTorch round trip")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.synthetic:
        if args.adapter or args.backbone:
            parser.error("--adapter and --backbone require a checkpoint")
        model, tokens = make_synthetic(
            args.synthetic, args.channels, args.condition, day_input=args.day_input, seed=args.seed
        )
        fixture = f"synthetic-val-{args.seed}-{args.channels}-320-1500-1723"
        provenance = {
            "split": "val",
            "checkpoint_sha256": model_fingerprint(model, include_recalibration=False),
            "val_index_sha256": hashlib.sha256(fixture.encode()).hexdigest(),
            "is_architecture_stub": True,
        }
    else:
        if args.condition != "zero_shot" or args.day_input:
            parser.error("Real conditions come from --adapter and day maps from the checkpoint")
        model, tokens, provenance = load_checkpoint(
            args.checkpoint, val_only=args.val_only, adapter=args.adapter, backbone=args.backbone
        )
    manifest = export_pack(
        model,
        tokens,
        provenance,
        args.out,
        val_only=args.val_only,
        quant=args.quant,
        verify=args.verify,
        seed=args.seed,
    )
    print(args.out / MANIFEST, manifest["weight_bytes"], manifest["weight_sha256"])


if __name__ == "__main__":
    main()
