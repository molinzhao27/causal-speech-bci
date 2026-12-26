#!/usr/bin/env python3
"""Export the text decoder from a cached Qwen3.5 Base snapshot for Metal or Android.

Read only text weights, including the independent LM head on 9B.
No calibration text, network, vision model or chat template is needed.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

# Preserve the original 24-layer Metal model set for existing callers.
MODELS = {"Qwen/Qwen3.5-0.8B-Base": (1024, 3584), "Qwen/Qwen3.5-2B-Base": (2048, 6144)}
UNTIED_MODEL = "Qwen/Qwen3.5-9B-Base"
LARGE_MODELS = {"Qwen/Qwen3.5-4B-Base": (2560, 9216), UNTIED_MODEL: (4096, 12288)}
SUPPORTED_MODELS = (*MODELS, *LARGE_MODELS)
BITS = (4, 6, 8, 16)
PAGE = 16384
VOCAB = 248320
BLOCK = ["linear_attention"] * 3 + ["full_attention"]
LAYERS = BLOCK * 6
LARGE_LAYERS = BLOCK * 8
PREFIX = "model.language_model."
# The text model itself sees no neural data. Bind Android packs to the same
# validation index as results/paper1/gate1_alignments/t15_past33_gru_align.json.
T15_VAL_INDEX_SHA256 = "bc7c6edc8f21d94bc0191062d2f3bcfe5c10c4f7b05fab462b8f3aa3b2dc10f4"
LAYOUTS = ("metal_simd", "linear")


def model_config(model):
    """Supported text geometry. Head counts are independent of residual width."""
    if model not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported Qwen3.5 model {model}")
    large = model in LARGE_MODELS
    d, ff = (LARGE_MODELS if large else MODELS)[model]
    return {
        "model_type": "qwen3_5_text",
        "hidden_size": d,
        "intermediate_size": ff,
        "num_hidden_layers": 32 if large else 24,
        "layer_types": LARGE_LAYERS if large else LAYERS,
        "hidden_act": "silu",
        "attention_bias": False,
        "attn_output_gate": True,
        "num_attention_heads": 16 if large else 8,
        "num_key_value_heads": 4 if large else 2,
        "head_dim": 256,
        "rms_norm_eps": 1e-6,
        "vocab_size": VOCAB,
        "linear_conv_kernel_dim": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32 if large else 16,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "tie_word_embeddings": model != UNTIED_MODEL,
        "eos_token_id": 248044,
    }


def validate_config(model, cfg, *, tie_word_embeddings=None):
    # The 9B snapshot specifies false only in the outer multimodal config.
    expected = model_config(model)
    tied = expected["tie_word_embeddings"]
    if tie_word_embeddings is not None and tie_word_embeddings is not tied:
        raise ValueError(f"Unsupported tie_word_embeddings for {model}")
    for name, val in expected.items():
        if name == "tie_word_embeddings" and not tied and name not in cfg:
            continue
        value = cfg.get(name)
        if value != val or (isinstance(val, (bool, int)) and type(value) is not type(val)):
            raise ValueError(f"Unsupported {name} for {model}: expected {val}, got {value}")
    rope = cfg.get("rope_parameters", {})
    if (rope.get("rope_type"), rope.get("rope_theta"), rope.get("partial_rotary_factor")) != (
        "default",
        10_000_000,
        0.25,
    ):
        raise ValueError("Unsupported text RoPE")


def head_metadata(cfg):
    """Extra fields for grouped DeltaNet packs. Legacy manifests stay unchanged."""
    return {
        "linearNumKeyHeads": cfg["linear_num_key_heads"],
        "linearNumValueHeads": cfg["linear_num_value_heads"],
        "linearKeyHeadDim": cfg["linear_key_head_dim"],
        "linearValueHeadDim": cfg["linear_value_head_dim"],
        "numAttentionHeads": cfg["num_attention_heads"],
        "numKeyValueHeads": cfg["num_key_value_heads"],
        "headDim": cfg["head_dim"],
        "tieWordEmbeddings": cfg.get("tie_word_embeddings", False),
    }


def tokenizer_pack(source):
    """Resolve byte and merge strings to integer ids once, offline."""
    t = json.loads(source.read_bytes())
    m = t["model"]
    split, byte_level = t["pre_tokenizer"]["pretokenizers"]
    if not (m["type"] == "BPE" and not m.get("dropout") and not m.get("byte_fallback")
            and t["normalizer"] == {"type": "NFC"} and split["type"] == "Split"
            and split["behavior"] == "Isolated" and not split["invert"]
            and byte_level["type"] == "ByteLevel" and not byte_level["use_regex"]
            and not byte_level["add_prefix_space"]):
        raise ValueError("Unexpected tokenizer")
    vocab = m["vocab"]
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    escaped = iter(range(256, 512))
    byte_ids = [vocab[chr(b if b in direct else next(escaped))] for b in range(256)]
    records = []
    for pair in m["merges"]:
        a, b = pair.split(" ") if isinstance(pair, str) else pair
        records.append((vocab[a], vocab[b], vocab[a + b]))
    added = {}
    for item in t["added_tokens"]:
        if any(item[k] for k in ("single_word", "lstrip", "rstrip", "normalized")):
            raise ValueError("Unsupported added token behavior")
        added[item["content"]] = item["id"]
    if added.get("<|endoftext|>") != 248044:
        raise ValueError("Unexpected BOS fallback")
    return dict(schema=1, bos=248044, regex=split["pattern"]["Regex"], byteIDs=byte_ids,
                added=added, merges=base64.b64encode(np.asarray(records, dtype="<u4")).decode("ascii"))


def quantize(x, bits, refine):
    """One scale per 32 input channels. W4/W6 use an affine minimum.

    Alternate rounding with a least-squares fit of the two affine coefficients.
    This is data-free. Fit only nonconstant blocks and round the stored
    parameters before the last assignment of integer codes.
    """
    x = x.float().reshape(-1, 32)
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite matrix")
    if bits == 16:
        return x.half().numpy(), None
    if bits == 8:
        scale = (x.abs().amax(dim=1, keepdim=True) / 127).half().clamp_min_(2**-24)
        q = torch.round(x / scale.float()).clamp_(-127, 127).to(torch.int8)
        return q.numpy().view(np.uint8), scale.numpy()
    levels = (1 << bits) - 1
    bias = x.amin(dim=1, keepdim=True)
    scale = ((x.amax(dim=1, keepdim=True) - bias) / levels).clamp_min_(2**-24)
    if refine:
        mean = x.mean(dim=1, keepdim=True)
        for _ in range(refine):
            q = ((x - bias) / scale).round_().clamp_(0, levels)
            center = q.mean(dim=1, keepdim=True)
            q -= center
            var = q.square().sum(dim=1, keepdim=True)
            fitted = (q * x).sum(dim=1, keepdim=True) / var.clamp_min_(1e-6)
            scale = torch.where(var > 0, fitted, scale).clamp_min_(2**-24)
            bias = mean - center * scale
    scale, bias = scale.half(), bias.half()
    q = ((x - bias.float()) / scale.float()).round_().clamp_(0, levels)
    return q.byte().numpy(), torch.cat((scale, bias), dim=1).numpy()


def pack_matrix(w, bits, refine=2):
    """Tile by [8 output, 32 input]. Each 32-lane SIMD group reads one tile.

    Each lane has a pair of adjacent outputs for k, k+8, k+16, k+24.
    The order matches Metal's 8x8 operand layout on 32-lane Apple GPUs.
    Parameters follow the codes, ordered [scale0, scale1, bias0, bias1].
    """
    rows, cols = w.shape
    if rows % 8 or cols % 32 or bits not in BITS:
        raise ValueError("Unsupported matrix dimensions or precision")
    q, params = quantize(w, bits, refine)
    q = q.reshape(rows // 8, 2, 2, 2, cols // 32, 4, 2, 4)
    q = np.ascontiguousarray(q.transpose(0, 4, 6, 1, 7, 2, 5, 3)).reshape(-1, 32, 8)
    if bits == 16:
        return q.view(np.uint8).reshape(-1, 512)
    params = params.reshape(rows // 8, 4, 2, cols // 32, -1).transpose(0, 3, 1, 4, 2)
    meta = np.ascontiguousarray(params).view(np.uint8).reshape(len(q), -1)
    if bits == 8:
        return np.concatenate((q.reshape(-1, 256), meta), axis=1)
    lo = ((q[..., ::2] & 15) | (q[..., 1::2] << 4)).reshape(-1, 128)
    if bits == 4:
        return np.concatenate((lo, meta), axis=1)
    hi = (q.reshape(-1, 32, 2, 4) >> 4) << np.array([0, 2, 4, 6], np.uint8)
    return np.concatenate((lo, np.bitwise_or.reduce(hi, axis=-1).reshape(-1, 64), meta), axis=1)


def linear_manifest(manifest, val_index_sha256=T15_VAL_INDEX_SHA256):
    """Describe the two contiguous planes of each schema-2 matrix."""
    if (not isinstance(val_index_sha256, str) or len(val_index_sha256) != 64
            or any(c not in "0123456789abcdef" for c in val_index_sha256)):
        raise ValueError("Expected a validation index SHA-256")
    return dict(manifest, schema=2, layout="linear", split="val",
                val_index_sha256=val_index_sha256, linearLayout={
                    "alignment": 256, "endianness": "little", "groupSize": 32,
                    "order": "All codes [rows, cols] first, then all parameters [rows, cols/32]. "
                             "Each plane is row-major with no internal padding or trailing bias.",
                    "0": "Raw FP32 coefficients, no parameters",
                    "16": "FP16 weights, no parameters",
                    "8": "Signed int8 codes, each group followed in the parameter plane by FP16 scale",
                    "4/6": "Unsigned contiguous codes, least significant bits first. "
                           "Each group has FP16 scale then FP16 offset in the parameter plane.",
                })


def linear_planes(q, params, bits):
    """Serialize quantize() groups without changing any code or parameter."""
    if bits == 16:
        return np.ascontiguousarray(q, dtype="<f2").view(np.uint8), b""
    if bits == 8:
        codes = q.view(np.uint8)
    elif bits == 4:
        codes = q[:, ::2] | (q[:, 1::2] << 4)
    elif bits == 6:
        a, b, c, d = (q[:, i::4] for i in range(4))
        codes = np.stack((a | (b << 6), (b >> 2) | (c << 4), (c >> 4) | (d << 2)), -1)
    else:
        raise ValueError("Unsupported linear precision")
    return np.ascontiguousarray(codes), np.ascontiguousarray(params, dtype="<f2").view(np.uint8)


def pack_linear(w, bits, refine=2):
    """One complete row-major matrix, for small fixtures and individual shards."""
    if w.ndim != 2 or not all(w.shape) or w.shape[1] % 32 or bits not in BITS:
        raise ValueError("Unsupported matrix dimensions or precision")
    codes, meta = linear_planes(*quantize(w, bits, refine), bits)
    return np.frombuffer(bytes(codes) + bytes(meta), np.uint8)


class Writer:
    def __init__(self, file, layout="metal_simd", *, max_block_elements=None):
        if layout not in LAYOUTS:
            raise ValueError("Unknown Qwen3.5 layout")
        self.layout = layout
        self.max_block_elements = max_block_elements
        self.file, self.sha, self.tensors = file, hashlib.sha256(), {}

    def write(self, data):
        self.file.write(data)
        self.sha.update(data)

    def align(self, align):
        self.write(bytes(-self.file.tell() % align))

    def linear_blocks(self, blocks, bits):
        # Parameter rows of the tied vocabulary can exceed 60 MiB. Spool only
        # this plane and stream it behind the codes, even for multi-GB packs.
        with tempfile.SpooledTemporaryFile(max_size=1 << 20) as meta:
            for q, params in blocks:
                codes, scales = linear_planes(q, params, bits)
                self.write(codes)
                meta.write(scales)
            meta.seek(0)
            for chunk in iter(lambda: meta.read(1 << 20), b""):
                self.write(chunk)

    def tensor(self, name, x, bits=0, refine=2):
        self.align(256)
        start = self.file.tell()
        if bits:
            if x.ndim != 2 or not all(x.shape) or x.shape[1] % 32 or bits not in BITS:
                raise ValueError("Unsupported matrix dimensions or precision")
            # Keep the historical 2,048-row panels for the original models.
            # Limit scratch for 12,288-wide FFNs to a whole number of Metal tiles.
            rows = 2048
            if self.max_block_elements:
                rows = min(rows, max(8, self.max_block_elements // x.shape[1] // 8 * 8))
            blocks = x.split(rows)
            if self.layout == "linear":
                self.linear_blocks((quantize(block, bits, refine) for block in blocks), bits)
            else:
                for block in blocks:
                    self.write(pack_matrix(block, bits, refine))
        else:
            if not torch.isfinite(x).all():
                raise ValueError(f"Nonfinite coefficients in {name}")
            self.write(x.float().contiguous().numpy())
        rows, cols = x.shape if x.ndim == 2 else (1, x.numel())
        self.tensors[name] = dict(offset=start, bytes=self.file.tell() - start,
                                  rows=rows, cols=cols, bits=bits)


def export(args):
    if not getattr(args, "val_only", False):
        raise ValueError("Expected --val-only")
    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download(args.model, local_files_only=True))
    config = json.loads((snapshot / "config.json").read_bytes())
    cfg = config["text_config"]
    validate_config(args.model, cfg, tie_word_embeddings=config.get("tie_word_embeddings"))
    d, ff, layers = cfg["hidden_size"], cfg["intermediate_size"], cfg["layer_types"]
    large = args.model in LARGE_MODELS
    key_dim = cfg["linear_num_key_heads"] * cfg["linear_key_head_dim"]
    value_heads, value_size = cfg["linear_num_value_heads"], cfg["linear_value_head_dim"]
    value_dim = value_heads * value_size
    qkv_dim = 2 * key_dim + value_dim
    head_dim = cfg["head_dim"]
    q_dim = cfg["num_attention_heads"] * head_dim
    kv_dim = cfg["num_key_value_heads"] * head_dim
    index = json.loads((snapshot / "model.safetensors.index.json").read_bytes())["weight_map"]
    remaining = {k: v for k, v in index.items() if k.startswith(PREFIX) or k == "lm_head.weight"}
    if ("lm_head.weight" in remaining) != (args.model == UNTIED_MODEL):
        raise ValueError(f"Unexpected or missing lm_head.weight for {args.model}")
    tok = tokenizer_pack(snapshot / "tokenizer.json")
    tok_bytes = json.dumps(tok, sort_keys=True, separators=(",", ":")).encode()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(f"Choose a fresh output directory: {args.out}")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        root = Path(temp)
        (root / "qwen35_tokenizer.json").write_bytes(tok_bytes)
        with (root / "qwen35_weights.bin").open("wb") as file:
            layout = getattr(args, "layout", "metal_simd")
            writer = Writer(file, layout, max_block_elements=(1 << 20) if large else None)

            def get(name, *shape):
                key = name if name == "lm_head.weight" else PREFIX + name
                if key not in remaining:
                    raise ValueError(f"Missing tensor {key}")
                path = snapshot / remaining.pop(key)
                with safe_open(path, framework="pt", device="cpu") as src:
                    value = src.get_tensor(key)
                if tuple(value.shape) != shape:
                    raise ValueError(f"Wrong shape for {key}: expected {shape}, got {tuple(value.shape)}")
                return value

            def matrix(name, x, bits=args.bits):
                writer.tensor(name, x, bits, args.refine)

            vocab_bits = args.embedding_bits or args.bits
            matrix("vocab", get("embed_tokens.weight", VOCAB, d), vocab_bits)
            if args.model == UNTIED_MODEL:
                matrix("lm_head", get("lm_head.weight", VOCAB, d), vocab_bits)
            writer.tensor("norm", 1 + get("norm.weight", d).float())
            for i, kind in enumerate(layers):
                base = f"layers.{i}."
                dst = f"{i}."
                writer.tensor(dst + "pre", 1 + get(base + "input_layernorm.weight", d).float())
                writer.tensor(dst + "post", 1 + get(base + "post_attention_layernorm.weight", d).float())
                attn_bits = args.attention_bits or args.bits
                if kind == "linear_attention":
                    a = base + "linear_attn."
                    # Store Q, K, V, Z exactly once. On 4B/9B repeat each of the
                    # 16 convolved Q/K heads for two consecutive V heads at inference.
                    matrix(dst + "in", torch.cat([get(a + "in_proj_qkv.weight", qkv_dim, d),
                                                  get(a + "in_proj_z.weight", value_dim, d)]), attn_bits)
                    matrix(dst + "out", get(a + "out_proj.weight", d, value_dim), attn_bits)
                    # Per-head a, b projections stay full precision, as do all
                    # convolution and gate parameters. This norm is NOT offset.
                    writer.tensor(dst + "ab", torch.cat([get(a + "in_proj_a.weight", value_heads, d),
                                                         get(a + "in_proj_b.weight", value_heads, d)]))
                    kernel = cfg["linear_conv_kernel_dim"]
                    writer.tensor(dst + "conv", get(a + "conv1d.weight", qkv_dim, 1, kernel).squeeze(1).T)
                    writer.tensor(dst + "gate", torch.cat([get(a + "A_log", value_heads).float(),
                                                           get(a + "dt_bias", value_heads).float(),
                                                           get(a + "norm.weight", value_size).float()]))
                else:
                    a = base + "self_attn."
                    matrix(dst + "in", torch.cat([get(a + k + "_proj.weight", width, d)
                                                  for k, width in [("q", 2 * q_dim), ("k", kv_dim), ("v", kv_dim)]]),
                           attn_bits)
                    matrix(dst + "out", get(a + "o_proj.weight", d, q_dim), attn_bits)
                    writer.tensor(dst + "qk", 1 + torch.cat([get(a + k + "_norm.weight", head_dim)
                                                             for k in ("q", "k")]).float())
                mlp = base + "mlp."
                matrix(dst + "ff", torch.stack([get(mlp + k + "_proj.weight", ff, d)
                                                for k in ("gate", "up")], dim=1).flatten(0, 1))
                matrix(dst + "down", get(mlp + "down_proj.weight", d, ff))
                print(f"Layer {i + 1:2d}/{len(layers)}  {file.tell():,} bytes", flush=True)
            if remaining:
                raise ValueError(f"Unused text tensors: {sorted(remaining)}")
            writer.align(PAGE)
            manifest = dict(schema=1, modelName=args.model, revision=snapshot.name, hidden=d,
                            intermediate=ff, vocabulary=VOCAB, groupSize=32, layerTypes=layers,
                            tensors=writer.tensors, weightBytes=file.tell(), weightSHA256=writer.sha.hexdigest(),
                            tokenizerSHA256=hashlib.sha256(tok_bytes).hexdigest(), refine=args.refine)
            if large:
                manifest.update(head_metadata(cfg))
            if layout == "linear":
                manifest = linear_manifest(manifest, getattr(args, "val_index_sha256", T15_VAL_INDEX_SHA256))
        (root / "qwen35_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(root, args.out)
    print(f"{args.model}  {manifest['weightBytes']:,} bytes  {manifest['weightSHA256']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--val-only", action="store_true", required=True)
    ap.add_argument("--layout", choices=LAYOUTS, default="metal_simd")
    ap.add_argument("--val-index-sha256", default=T15_VAL_INDEX_SHA256,
                    help="Bind a linear pack to this validation corpus (default T15)")
    ap.add_argument("--model", choices=SUPPORTED_MODELS, default=SUPPORTED_MODELS[0])
    ap.add_argument("--bits", type=int, choices=BITS, default=8)
    ap.add_argument("--embedding-bits", type=int, choices=BITS, help="Vocabulary and, on 9B, independent LM head")
    ap.add_argument("--attention-bits", type=int, choices=BITS)
    ap.add_argument("--refine", type=int, choices=range(5), default=2)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 6))
    export(args)


if __name__ == "__main__":
    main()
