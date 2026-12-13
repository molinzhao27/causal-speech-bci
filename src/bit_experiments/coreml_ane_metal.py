"""Validation-only SIRLOIN Metal weights. No Core ML conversion or GPU required.

Each matrix is stored once in output-major order, including the tied vocabulary.
Four consecutive codes always start on a byte boundary. Scale/offset pairs and
biases follow the codes. All dimensions in the JSON refer to *unpadded* values.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import causal_fettuccine_whisper as cw
from . import coreml_ane_v2d as ane
from .fettuccine_whisper import array_channel_groups

QUANTS = {"fp16": 16, "w8": 8, "w6": 6, "w4": 4}
PACK_QUANTS = (*QUANTS, "mixed_w4_w6")
KV_MODES = ("fp16", "q8_0", "q8_decoder", "q8_source", "q8_cross", "q8_cross_blocks", "q11_0")
PAGE = 16384
WEIGHTS = "metal_weights.bin"
SIDECARS = ("day_affines.bin", "tokenizer_meta.json", "sink_states.npz")


def _align(n, alignment):
    return (n + alignment - 1) // alignment * alignment


def _floating(x, precision):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().float().numpy()
    a = np.ascontiguousarray(x, dtype=precision)
    if not np.isfinite(a).all():
        raise ValueError(f"Nonfinite or out-of-range FP{a.itemsize * 8} tensor")
    return a


def _half(x):
    return _floating(x, "<f2")


def pack_matrix(weight, quant):
    """Return packed rows, FP16 (scale, offset) and the group width.

    W8 matches the Core ML per-output-channel symmetric recipe, including
    binary16 rounding of codes. W6 and W4 use affine groups of 32 inputs.
    Padding is excluded from fitting the final group, even for constant rows.
    """
    bits = QUANTS[quant]
    w = _half(weight)
    if w.ndim != 2 or not all(w.shape):
        raise ValueError("Expected a nonempty matrix")
    rows, cols = w.shape
    width = _align(cols, 32)
    if bits == 16:
        return np.pad(w, ((0, 0), (0, width - cols))), np.empty((rows, 0, 2), "<f2"), 0
    if bits == 8:
        maximum = np.abs(w).max(axis=1, keepdims=True)
        scale = (maximum + maximum) / np.float16(254)
        if not np.isfinite(scale).all():
            raise ValueError("Nonfinite W8 scale")
        code = np.rint(np.divide(w, scale, out=np.zeros_like(w), where=scale != 0))
        code = np.pad(code.clip(-127, 127).astype("i1"), ((0, 0), (0, width - cols)))
        return code, np.stack((scale, np.zeros_like(scale)), axis=-1), width

    # Replicate the last value instead of including an artificial zero in
    # the extrema. The GPU predicates K, so the replicated codes are unused.
    groups = np.pad(w, ((0, 0), (0, width - cols)), mode="edge").reshape(rows, -1, 32).astype("f4")
    lo, hi = groups.min(-1), groups.max(-1)
    scale = ((hi - lo) / ((1 << bits) - 1)).astype("<f2")
    if not np.isfinite(scale).all():
        raise ValueError("Nonfinite group scale")
    codes = np.divide(
        groups - lo[..., None],
        scale[..., None],
        out=np.zeros_like(groups),
        where=scale[..., None] != 0,
    )
    codes = np.rint(codes).clip(0, (1 << bits) - 1).astype("u1").reshape(rows, -1)
    if bits == 4:
        packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    else:
        a, b, c, d = (codes[:, i::4] for i in range(4))
        packed = np.stack((a | (b << 6), (b >> 2) | (c << 4), (c >> 4) | (d << 2)), -1)
    return packed.reshape(rows, -1), np.stack((scale, lo), -1).astype("<f2"), 32


def unpack_matrix(packed, params, bits, cols):
    """Independent reference for the shader's dequantization, including tail columns."""
    rows = len(packed)
    if bits == 16:
        return np.asarray(packed, dtype="<f2")[:, :cols]
    if bits == 8:
        codes = packed.view("i1").astype("f4")
    else:
        binary = np.unpackbits(packed.view("u1"), axis=-1, bitorder="little")
        codes = binary.reshape(rows, -1, bits).astype("f4") @ (2.0 ** np.arange(bits, dtype="f4"))
    values = codes.reshape(rows, params.shape[1], -1) * params[..., :1] + params[..., 1:]
    return values.reshape(rows, -1)[:, :cols].astype("<f2")


def tensor_quant(name, quant, overrides=None):
    """Resolve a packed matrix, after Q/K/V stacking and LoRA folding."""
    if overrides and name in overrides:
        return overrides[name]
    if quant == "mixed_w4_w6":
        return "w4" if name.endswith((".fc1", ".fc2")) else "w6"
    return quant


def quant_overrides(profile, provenance):
    """Read a name -> precision map or its checkpoint-bound training envelope."""
    if profile is None:
        return {}
    if isinstance(profile, (str, Path)):

        def unique(pairs):
            if len(dict(pairs)) != len(pairs):
                raise ValueError("Duplicate quantization profile key")
            return dict(pairs)

        profile = json.loads(Path(profile).read_text(), object_pairs_hook=unique)
    if not isinstance(profile, dict) or not profile:
        raise ValueError("Expected a nonempty quantization profile")
    if "tensors" in profile:
        if profile.get("split") != "train":
            raise ValueError("Calibration profiles must be training-only")
        if profile.get("checkpoint_sha256") != provenance["checkpoint_sha256"]:
            raise ValueError("Quantization profile and checkpoint differ")
        if "train_index_sha256" in profile:
            index = profile["train_index_sha256"]
            if (
                not isinstance(index, str)
                or len(index) != 64
                or any(c not in "0123456789abcdef" for c in index)
                or index != provenance.get("train_index_sha256")
            ):
                raise ValueError("Quantization profile and training index differ")
        profile = profile["tensors"]
    if not isinstance(profile, dict) or not profile:
        raise ValueError("Missing quantization profile tensors")
    result = {}
    for name, mode in profile.items():
        if type(mode) is int:
            mode = "fp16" if mode == 16 else f"w{mode}"
        if not isinstance(name, str) or not isinstance(mode, str) or mode not in QUANTS:
            raise ValueError(f"Invalid packed quantization profile entry {name!r}")
        result[name] = mode
    return result


class Writer:
    def __init__(self, handle, quant, overrides=None):
        self.file = handle
        self.quant = quant
        self.overrides = overrides or {}
        self.fp32_preprocess = False
        self.entries = {}
        self.sha = hashlib.sha256()

    def write(self, array):
        data = memoryview(np.ascontiguousarray(array)).cast("B") if isinstance(array, np.ndarray) else array
        self.file.write(data)
        self.sha.update(data)

    def align(self, alignment):
        self.write(bytes(-self.file.tell() % alignment))

    def add(self, name, weight, bias=None, *, raw=False, fp16=False):
        if name in self.entries:
            raise ValueError(f"Duplicate tensor {name}")
        self.align(256)
        offset = self.file.tell()
        rows, cols = weight.shape
        fp32_taps = raw and name == "smooth" and self.fp32_preprocess
        if (raw or fp16) and name in self.overrides:
            raise ValueError(f"Cannot override protected FP16 tensor {name}")
        quant = "fp16" if raw or fp16 else tensor_quant(name, self.quant, self.overrides)
        group = 0
        if raw:
            self.write(_floating(weight, "<f4" if fp32_taps else "<f2"))
        else:
            # Keep peak scratch independent of vocabulary size. All code rows
            # precede the (much smaller) per-group descriptors.
            params = []
            for start in range(0, rows, 512):
                code, scales, group = pack_matrix(weight[start : start + 512], quant)
                self.write(code)
                if scales.size:
                    params.append(scales)
            for scales in params:
                self.write(scales)
            self.write(_half(bias) if bias is not None else np.zeros(rows, "<f2"))
        self.entries[name] = {
            "offset": offset,
            "bytes": self.file.tell() - offset,
            "rows": rows,
            "cols": cols,
            "bits": 32 if fp32_taps else QUANTS[quant],
            "group": group,
            "raw": raw,
        }

    def linear(self, name, *layers, fp16=False):
        weights, biases = [], []
        for layer in layers:
            weight, bias = ane._folded_weight(layer)
            if isinstance(layer, nn.Conv1d):
                # Causal convolution is a matrix over [tap,channel] samples.
                if layer.groups != 1 or layer.stride != (1,):
                    raise ValueError("Expected full-width stationary convolution")
                weight = weight.transpose(1, 2).flatten(1)
            weights.append(weight)
            biases.append(bias if bias is not None else weight.new_zeros(len(weight)))
        self.add(name, torch.cat(weights), torch.cat(biases), fp16=fp16)

    def norm(self, name, op):
        if not math.isclose(op.eps, 1e-5):
            raise ValueError("Unsupported layer norm epsilon")
        self.add(name, torch.stack((op.weight, op.bias)), raw=True)

    def transformer(self, prefix, stack, decoder):
        for i, layer in enumerate(stack.layers):
            key = f"{prefix}.{i}."
            attn = layer.self_attn
            self.norm(key + "self_ln", layer.self_attn_layer_norm)
            self.linear(key + "qkv", attn.q_proj, attn.k_proj, attn.v_proj)
            self.linear(key + "out", attn.out_proj)
            if decoder:
                self.norm(key + "cross_ln", layer.encoder_attn_layer_norm)
                self.linear(key + "cross_q", layer.encoder_attn.q_proj)
                self.linear(key + "cross_out", layer.encoder_attn.out_proj)
            self.norm(key + "ff_ln", layer.final_layer_norm)
            self.linear(key + "fc1", layer.fc1)
            self.linear(key + "fc2", layer.fc2)
        self.norm(prefix + ".ln", stack.layer_norm)

    def frontend(self, model):
        adapter = model.adapter
        grid = model.augment.grid
        smooth = (-grid.square() / (2 * model.augment.eval_smooth_sd**2)).exp()
        if smooth.numel() != 7:
            raise ValueError("Expected the seven-tap causal smoothing kernel")
        self.add("smooth", (smooth / smooth.sum()).reshape(1, -1), raw=True)
        stationary = model.unet_causal_mode == "frame_ln_stationary"

        def pair(key, block, dilation):
            for j in range(2):
                op = block[4 * j]
                if op.kernel_size != (3,) or op.dilation != (dilation,):
                    raise ValueError(f"Unexpected causal convolution in {key}")
                self.linear(f"{key}.{j}", op)
                self.norm(f"{key}.{j}.ln", block[4 * j + 1])

        for i, down in enumerate(adapter.down):
            pair(f"down.{i}", down, 2**i if stationary else 1)
        pair("mid", adapter.bottleneck, 2 ** len(adapter.down) if stationary else 1)
        for i, (up, refine) in enumerate(zip(adapter.up, adapter.refine, strict=True)):
            self.linear(f"up.{i}", up if stationary else up[1])
            pair(
                f"refine.{i}",
                refine,
                2 ** (len(adapter.down) - 1 - i) if stationary else 1,
            )
        self.linear("project", adapter.project)
        self.norm("ctc.ln", model.ctc_head[0])
        self.linear("ctc", model.ctc_head[1], fp16=True)


def _seeds(model):
    state = model.init_incremental_state(max_neural_bins=16)
    n = model.prefix_sink_bins
    seeds = {
        "enc_k_cache": state.enc_k_cache[:, :, :n],
        "enc_v_cache": state.enc_v_cache[:, :, :n],
    }
    for key in ("k", "v"):
        projected = []
        for layer in model.whisper.model.decoder.layers:
            attn = layer.encoder_attn
            out = getattr(attn, key + "_proj")(state.sink_hidden)
            projected.append(out.reshape(n, attn.num_heads, attn.head_dim).transpose(0, 1))
        seeds[f"cross_{key}_cache"] = torch.stack(projected)
    return {k: _half(v) for k, v in seeds.items()}


def _hybrid(out, directory, manifest, tokens):
    source = Path(directory)
    old = json.loads((source / "bundle_manifest.json").read_text())
    keys = (
        "split",
        "checkpoint_sha256",
        "val_index_sha256",
        "d_model",
        "n_layers",
        "n_heads",
        "in_channels",
        "max_source_positions",
        "prefix_sink_bins",
        "vocab_size",
        "chunk_bins",
        "is_architecture_stub",
    )
    if (
        any(old.get(k) != manifest[k] for k in keys)
        or old["schema_version"] != 2
        or old["arch_variant"] != "ane_bc1s"
        or old["attn_impl"] != "matmul4d"
        or old.get("quant") not in ane.QUANTIZATIONS
        or any(
            old.get("functions", {}).get(k, {}).get("package") != ane.ENCODER
            for k in ("causal_step", "pass2_bidir")
        )
        or manifest["metal"]["n_dec_layers"] != manifest["n_layers"]
        or any(
            old["day_affines"].get(k) != manifest["day_affines"][k]
            for k in ("day_ids", "channel_order", "dtype")
        )
        or json.loads((source / "tokenizer_meta.json").read_text()) != tokens
    ):
        raise ValueError("Hybrid encoder and decoder provenance or ABI mismatch")
    for name in SIDECARS:
        shutil.copyfile(source / name, out / name)
    shutil.copytree(source / ane.ENCODER, out / ane.ENCODER)
    manifest.update(
        arch_variant="ane_bc1s",
        attn_impl=old["attn_impl"],
        pass2_max_bins=old["pass2_max_bins"],
        functions={k: old["functions"][k] for k in ("causal_step", "pass2_bidir")},
    )
    manifest["metal"]["encoder_quant"] = old["quant"]


def _lexical_table(tokens: dict, metadata: bytes) -> np.ndarray:
    """Encode the byte-level decoder once, binding it to the original HF metadata."""
    vocab = tokens.get("tokenizer", {}).get("model", {}).get("vocab")
    if not isinstance(vocab, dict):
        raise TypeError("Missing byte-level BPE vocabulary")
    inverse = {}
    escape = 256
    for byte in range(256):
        if 33 <= byte <= 126 or 161 <= byte <= 172 or byte >= 174:
            inverse[chr(byte)] = byte
        else:
            inverse[chr(escape)] = byte
            escape += 1
    entries = [None] * tokens["eos_id"]
    for piece, index in vocab.items():
        if type(index) is not int or index < 0:
            raise ValueError("Invalid BPE vocabulary ID")
        if index >= len(entries):
            continue
        if not isinstance(piece, str) or not 0 < len(piece) <= 65535 or entries[index] is not None:
            raise ValueError("Invalid or duplicate byte-level BPE piece")
        try:
            entries[index] = len(piece).to_bytes(2, "little") + bytes(inverse[x] for x in piece)
        except KeyError as exc:
            raise ValueError("Invalid byte-level BPE piece") from exc
    if any(x is None for x in entries):
        raise ValueError("Incomplete byte-level BPE vocabulary")
    header = {
        key: tokens[key]
        for key in ("prefix_tokens", "eos_id", "wait_id", "suppress_tokens", "begin_suppress_tokens")
    }
    header["tokenizer_sha256"] = hashlib.sha256(metadata).hexdigest()
    blob = json.dumps(header, separators=(",", ":")).encode() + b"\0" + b"".join(entries)
    return np.frombuffer(blob, dtype=np.uint8)


@torch.inference_mode()
def export_pack(
    model,
    tokenizer_meta,
    provenance,
    directory,
    *,
    quant,
    val_only,
    hybrid_encoder=None,
    build_hybrid_encoder=None,
    cache_size=128,
    quant_profile=None,
    kv_cache="fp16",
    fp32_preprocess=False,
):
    """Export an atomic standalone pack. Hybrid mode copies only the Core ML encoder."""
    if not val_only or model.training or model.condition != "zero_shot":
        raise ValueError("Expected validation-only zero-shot evaluation")
    if quant not in PACK_QUANTS:
        raise ValueError("Unknown Metal quantization")
    if kv_cache not in KV_MODES:
        raise ValueError("Unknown Metal KV cache mode")
    cfg = model.whisper.config
    enc, dec = model.whisper.model.encoder, model.whisper.model.decoder
    hybrid = hybrid_encoder is not None or build_hybrid_encoder is not None
    if fp32_preprocess and hybrid:
        raise ValueError("FP32 preprocessing requires a standalone Metal pack")
    if build_hybrid_encoder is not None and (
        hybrid_encoder is not None or build_hybrid_encoder not in ane.QUANTIZATIONS
    ):
        raise ValueError("Select a single valid Core ML encoder source")
    if hybrid and (
        model.prefix_sink_bins != 4 or len(enc.layers) != len(dec.layers) or model.mode_embedding is None
    ):
        raise ValueError("Hybrid packs require a four-sink dual-mode checkpoint with equal layer counts")
    if (
        model.lookahead_bins != 0
        or model.chunk_bins != 16
        or not model.causal_unet
        or getattr(model, "neural_entry_mode", "double_gelu") not in ("single_gelu", "double_gelu")
        or model.unet_causal_mode not in ("frame_ln_stationary", "frame_ln")
        or not 1 <= model.prefix_sink_bins <= 16
        or not 1 <= cache_size <= cfg.max_target_positions
        or cfg.encoder_attention_heads != cfg.decoder_attention_heads
        or cfg.activation_function != "gelu"
        or not torch.equal(model.whisper.proj_out.weight, dec.embed_tokens.weight)
        or model.max_source_positions < model.prefix_sink_bins + 16
        or not (1 <= len(model.widths) <= 4)
    ):
        raise ValueError("Unsupported geometry, activation, untied vocabulary or noncausal frontend")
    if (
        provenance.get("split", "val") != "val"
        or any(not provenance.get(k) for k in ("checkpoint_sha256", "val_index_sha256"))
        or type(provenance.get("is_architecture_stub")) is not bool
    ):
        raise ValueError("Missing or incompatible checkpoint and validation provenance")
    if (
        model.day_input is None
        or model.day_input.mode not in ("shift_scale_ortho", "ortho")
        or not len(model.day_input.day_ids)
        or model.stop_mode != "nocaptions"
    ):
        raise ValueError("Expected a physical day map and a trained WAIT token")
    d, h = cfg.d_model, cfg.encoder_attention_heads
    if kv_cache in ("q11_0", "q8_cross_blocks") and d != 64 * h:
        raise ValueError("Q11 and grouped cross KV require 64-wide attention heads")
    if (
        model.in_channels not in (128, 256, 512)
        or not 2 <= d <= 2048
        or d % 2
        or d % h
        or d // h > 256
        or not 1 <= len(enc.layers) <= 32
        or not 1 <= len(dec.layers) <= 64
        or not 4 <= cfg.vocab_size <= 131072
        or not 1 <= cfg.encoder_ffn_dim <= 16384
        or not 1 <= cfg.decoder_ffn_dim <= 16384
        or not all(1 <= w <= 4096 for w in model.widths)
        or model.max_source_positions > 32768
        or cache_size > 2048
        or 2 * model.max_source_positions * d * max(len(enc.layers), len(dec.layers)) > 2**32
        or not 1 <= model.ctc_head[1].out_features <= 4096
    ):
        raise ValueError("Model geometry exceeds the Metal 3 tensor limits")
    prefix = tokenizer_meta.get("prefix_tokens", [])
    eos, wait = tokenizer_meta.get("eos_id", -1), tokenizer_meta.get("wait_id", -1)
    if (
        not 0 < eos < wait < cfg.vocab_size
        or wait != model.wait_token_id
        or eos != cfg.eos_token_id
        or not 0 < len(prefix) < cache_size
        or not all(0 <= i < cfg.vocab_size for i in prefix)
        or tokenizer_meta.get("tokenizer", {}).get("decoder", {}).get("type") != "ByteLevel"
        or not all(
            isinstance(tokenizer_meta.get(key), list) for key in ("suppress_tokens", "begin_suppress_tokens")
        )
    ):
        raise ValueError("Incompatible prompt, WAIT/EOS token IDs or tokenizer")
    ane.assert_identity_stem(enc)
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Output directory is occupied: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    days = list(model.day_input.day_ids) if model.day_input is not None else []
    c, d = model.in_channels, cfg.d_model
    overrides = quant_overrides(quant_profile, provenance)
    native_revision = not hybrid and model.mode_embedding is not None
    metal = {
        "version": 2,
        "kv_cache": kv_cache,
        "quant_overrides": {name: QUANTS[q] for name, q in sorted(overrides.items())},
        "n_enc_layers": len(enc.layers),
        "n_dec_layers": len(dec.layers),
        "ffn_dim": cfg.encoder_ffn_dim,
        "decoder_ffn_dim": cfg.decoder_ffn_dim,
        "quant_mode": quant,
        "encoder_quant": quant,
        "unet_causal_mode": model.unet_causal_mode,
        **(
            {"neural_entry_mode": model.neural_entry_mode}
            if getattr(model, "neural_entry_mode", "double_gelu") != "double_gelu"
            else {}
        ),
        "widths": list(model.widths),
        "ctc_tap": model.ctc_tap,
        "ctc_classes": model.ctc_head[1].out_features,
        "blank_id": cw.CTC_BLANK_ID,
        "center_tau": float(model.causal_input_center_tau_bins),
        "lookahead_bins": 0,
    }
    manifest = dict(provenance)
    # Packs may travel to a different device. Keep the digest, not the source path.
    manifest.pop("checkpoint_dir", None)
    manifest.update(
        schema_version=3,
        split="val",
        arch_variant="metal",
        attn_impl="flash",
        quant=quant,
        functions={},
        d_model=d,
        n_layers=len(enc.layers),
        n_heads=cfg.encoder_attention_heads,
        in_channels=c,
        chunk_bins=16,
        prefix_sink_bins=model.prefix_sink_bins,
        max_source_positions=model.max_source_positions,
        neural_capacity=model.max_source_positions - model.prefix_sink_bins,
        pass2_max_bins=model.max_source_positions - model.prefix_sink_bins if native_revision else 0,
        prefill_len=min(32, cache_size),
        cache_size=cache_size,
        vocab_size=cfg.vocab_size,
        day_affines={
            "day_ids": days,
            "dtype": "<f4" if fp32_preprocess else "<f2",
            "channel_order": array_channel_groups(c).flatten().tolist(),
        },
        metal=metal,
    )
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        out = Path(tmp) / "pack"
        out.mkdir()
        if build_hybrid_encoder is not None:
            # Materialize only the two ANE functions, even for large decoders.
            hybrid_encoder = Path(tmp) / "encoder"
            ane.export_bundle(
                model,
                hybrid_encoder,
                tokenizer_meta,
                provenance,
                quant=build_hybrid_encoder,
                pass2_bins=min(1536, (model.max_source_positions - 4) // 16 * 16),
                prefill_len=min(32, cache_size),
                cache_size=cache_size,
                encoder_only=True,
            )
        if hybrid:
            _hybrid(out, hybrid_encoder, manifest, tokenizer_meta)
        else:
            # A live sink KV is already contextualized and cannot be used as a
            # bidirectional input. Store just the uncontextualized prefix once.
            revision = (
                {"prefix_sink": model.prefix_sink[0].detach().cpu().float().numpy()}
                if native_revision
                else {}
            )
            if revision and not np.isfinite(revision["prefix_sink"]).all():
                raise ValueError("Nonfinite revision prefix")
            # Keep the original tokenizer verbatim for portable consumers.
            # The optional decoder table is protected by the same NPZ digest.
            metadata = json.dumps(tokenizer_meta).encode()
            np.savez(
                out / "sink_states.npz",
                byte_decoder=_lexical_table(tokenizer_meta, metadata),
                **ane.position_tables(model),
                **_seeds(model),
                **revision,
            )
            with (out / "day_affines.bin").open("wb") as handle:
                for day in days:
                    for tensor in ane.day_affine(model, day):
                        _floating(tensor, manifest["day_affines"]["dtype"]).tofile(handle)
            (out / "tokenizer_meta.json").write_bytes(metadata)
        with (out / WEIGHTS).open("wb") as handle:
            writer = Writer(handle, quant, overrides)
            writer.fp32_preprocess = fp32_preprocess
            writer.add("vocab", dec.embed_tokens.weight)
            writer.transformer("dec", dec, True)
            if not hybrid:
                writer.frontend(model)
                writer.transformer("enc", enc, False)
                writer.linear(
                    "cross_kv",
                    *(
                        op
                        for layer in dec.layers
                        for op in (layer.encoder_attn.k_proj, layer.encoder_attn.v_proj)
                    ),
                )
            unknown = set(overrides) - set(writer.entries)
            if unknown:
                raise ValueError(f"Unknown packed quantization profile tensors {sorted(unknown)}")
            writer.align(PAGE)
            metal.update(
                tensors=writer.entries,
                weight_bytes=handle.tell(),
                weight_sha256=writer.sha.hexdigest(),
            )
        if metal["weight_bytes"] >= 2**32:
            raise ValueError("Packed weights exceed the schema-3 byte limit")
        metal["sidecar_sha256"] = {
            name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in SIDECARS
        }
        (out / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
        os.replace(out, directory)
    return manifest
