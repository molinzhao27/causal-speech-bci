"""Small Qwen3.5 Base fixture with real DeltaNet and GQA head geometry.

Only the residual width, vocabulary, MLP and layer count shrink. Both branches
of the PyTorch scorer use the same arithmetic, with and without prefix sharing.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import sys
import unicodedata
from itertools import pairwise
from pathlib import Path

import numpy as np
import regex
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "scripts"),
    str(ROOT / "mobile/iphone_causal_bci/Verification"),
    str(Path(__file__).resolve().parent),
]
import export_qwen35_metal as q35
from convert_qwen35_linear import (
    MANIFEST,
    TOKENIZER,
    WEIGHTS,
    _validate,
    panel_rows,
    unpack_linear,
    unpack_metal,
    validate_model,
)
from pack_io import new_directory, read_json, validation, verify_file, write_json
from qwen35_reference import FORMATS, tokenize

D, FF, V = 64, 128, 320
LAYERS = ["linear_attention", "full_attention"]
# Keep the repeating candidate across the CLI's 16-item batch boundary.
CANDIDATES = [
    "",
    "yes",
    "yes please",
    "yes please go",
    "i'm here and i'll go",
    "i won’t!",
    "e\u0301🚀中文 — ñ",
    "é🚀中文 — ñ",
    "  007\tHi!\r\n  ",
    "a-a a",
    "aaaaa",
    "<|endoftext|>hi<|im_end|>",
    "i'd go...",
    "go?!",
    "i'm",
    "go\nnow",
    "  42",
    "x\u0301y",  # The mark survives NFC and participates in the BPE merge below.
    "हिन्दी 中文\u0301!",
    "\u0301a \u0301\u0301b",
    "yes",
]
SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
    r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def tokenizer_spec():
    records = [
        (121, 101, 256),
        (256, 115, 257),
        (32, 112, 258),
        (258, 108, 259),
        (97, 97, 260),
        (260, 97, 261),
        (39, 109, 262),
        (195, 169, 263),
        (46, 34, 264),
        (32, 103, 265),
        (265, 111, 266),
        (204, 129, 267),
        (120, 267, 268),
        (268, 121, 269),
    ]
    merges = base64.b64encode(np.asarray(records, dtype="<u4")).decode()
    return {
        "schema": 1,
        "bos": V - 2,
        "byteIDs": list(range(256)),
        "regex": SPLIT,
        "merges": merges,
        "added": {"<|endoftext|>": V - 2, "<|im_end|>": V - 1},
    }


class Tokenizer:
    """Use the reference regex and NFC rather than the Android branch scanner."""

    def __init__(self, spec):
        self.bos_token_id = spec["bos"]
        self.byte_ids = spec["byteIDs"]
        self.added = spec["added"]
        self.special = regex.compile("(" + "|".join(map(regex.escape, sorted(self.added, key=len, reverse=True))) + ")")
        self.split = regex.compile(spec["regex"])
        records = np.frombuffer(base64.b64decode(spec["merges"]), "<u4").reshape(-1, 3)
        self.ranks = {(a, b): (i, c) for i, (a, b, c) in enumerate(records.tolist())}

    def encode(self, text, *, add_special_tokens=False):
        if add_special_tokens:
            raise ValueError("Prompt components require independent BPE")
        ids = []
        for part in self.special.split(text):
            if part in self.added:
                ids.append(self.added[part])
                continue
            for piece in self.split.findall(unicodedata.normalize("NFC", part)):
                row = [self.byte_ids[b] for b in piece.encode()]
                while len(row) > 1:
                    matches = ((self.ranks[pair], i) for i, pair in enumerate(pairwise(row)) if pair in self.ranks)
                    best = min(matches, default=None)
                    if best is None:
                        break
                    (_, merged), i = best
                    row[i : i + 2] = [merged]
                ids.extend(row)
        return ids


def weights(seed, *, model=None):
    """Shrink the residual and MLP while preserving both attention layouts."""
    rng = torch.Generator().manual_seed(seed)
    cfg = q35.model_config(model or q35.SUPPORTED_MODELS[0])
    k = cfg["linear_num_key_heads"] * cfg["linear_key_head_dim"]
    heads = cfg["linear_num_value_heads"]
    v = heads * cfg["linear_value_head_dim"]
    q = cfg["num_attention_heads"] * cfg["head_dim"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    bits = 4 if model in q35.LARGE_MODELS else 8

    def rand(*shape, std=0.023):
        return torch.randn(*shape, generator=rng) * std

    # bits=0 retains unquantized FP32. Gate norm is already an un-offset scale.
    tensors = {"vocab": (rand(V, D), 8), "norm": (1 + rand(D), 0)}
    if not cfg["tie_word_embeddings"]:
        tensors["lm_head"] = (rand(V, D), 8)
    for i, kind in enumerate(LAYERS):
        p = f"{i}."
        tensors[p + "pre"] = (1 + rand(D), 0)
        tensors[p + "post"] = (1 + rand(D), 0)
        if kind == "linear_attention":
            tensors[p + "in"] = (rand(2 * k + 2 * v, D), bits)
            tensors[p + "ab"] = (rand(2 * heads, D), 0)
            tensors[p + "conv"] = (rand(4, 2 * k + v, std=0.25), 0)
            tensors[p + "gate"] = (torch.cat([rand(heads), rand(heads) - 1, 1 + rand(128)]), 0)
        else:
            tensors[p + "in"] = (rand(2 * (q + kv), D), bits)
            tensors[p + "qk"] = (1 + rand(512), 0)
        tensors[p + "out"] = (rand(D, v if kind == "linear_attention" else q, std=0.006), bits)
        tensors[p + "ff"] = (rand(2 * FF, D), bits)
        tensors[p + "down"] = (rand(D, FF), bits)
    return tensors


def write_pack(directory, tensors, layout, index, *, val_only, model=None):
    if not val_only:
        raise ValueError("Expected --val-only")
    validation({"split": "val", "val_index_sha256": index})
    tok = json.dumps(tokenizer_spec(), sort_keys=True, separators=(",", ":")).encode()
    with new_directory(directory) as root:
        (root / TOKENIZER).write_bytes(tok)
        with (root / WEIGHTS).open("wb") as file:
            writer = q35.Writer(file, layout)
            for key, (w, bits) in tensors.items():
                writer.tensor(key, w, bits)
            writer.align(q35.PAGE)
            manifest = {
                "schema": 1,
                "modelName": "synthetic/Qwen3.5-tiny-Base",
                "revision": "fixture-v1",
                "hidden": D,
                "intermediate": FF,
                "vocabulary": V,
                "groupSize": 32,
                "layerTypes": LAYERS,
                "tensors": writer.tensors,
                "weightBytes": file.tell(),
                "weightSHA256": writer.sha.hexdigest(),
                "tokenizerSHA256": hashlib.sha256(tok).hexdigest(),
                "refine": 2,
                "is_architecture_stub": True,
                "split": "val",
                "val_index_sha256": index,
            }
            if model in q35.LARGE_MODELS:
                manifest["modelName"] = "synthetic/" + model.split("/")[1].replace("-Base", "-tiny-Base")
                manifest.update(q35.head_metadata(q35.model_config(model)))
        if layout == "linear":
            manifest = q35.linear_manifest(manifest, index)
        write_json(root / MANIFEST, manifest)
    return manifest


def load_tiny(directory, index, *, val_only):
    manifest = read_json(directory / MANIFEST)
    validation(manifest, index)
    if (
        not val_only
        or not manifest["is_architecture_stub"]
        or manifest["hidden"] != D
        or manifest["vocabulary"] != V
        or manifest["layerTypes"] != LAYERS
    ):
        raise ValueError("Expected a synthetic validation pack")
    verify_file(directory / WEIGHTS, manifest["weightSHA256"], manifest["weightBytes"])
    verify_file(directory / TOKENIZER, manifest["tokenizerSHA256"])
    return _unpack_tensors(directory, manifest)


class _PackedWeights:
    """Project from disk in row panels without a ~36 GB FP32 copy of 9B."""

    def __init__(self, directory, manifest):
        self.path = directory / WEIGHTS
        self.entries = manifest["tensors"]
        self.linear = manifest["schema"] == 2
        if (manifest["schema"], manifest.get("layout", "metal_simd")) not in ((1, "metal_simd"), (2, "linear")):
            raise ValueError("Invalid Qwen schema or layout")
        tied = "lm_head" not in self.entries
        if manifest.get("tieWordEmbeddings", tied) is not tied:
            raise ValueError("Qwen output head disagrees with tieWordEmbeddings")
        _validate(self.entries, manifest["weightBytes"])

    def __contains__(self, name):
        return name in self.entries

    def _panel(self, file, name, start, count):
        entry = self.entries[name]
        base, rows, cols, bits = (entry[k] for k in ("offset", "rows", "cols", "bits"))
        stride = entry["bytes"] // rows
        # Schema 2 stores every group's metadata after the entire code plane.
        codes = cols * bits // 8 if self.linear and bits in (4, 6, 8) else stride
        meta = stride - codes
        file.seek(base + start * codes)
        block = file.read(count * codes)
        if meta:
            file.seek(base + rows * codes + start * meta)
            block += file.read(count * meta)
        unpack = unpack_linear if self.linear else unpack_metal
        panel = unpack(block, bits, count, cols)
        if not np.isfinite(panel).all():
            raise ValueError(f"Nonfinite Qwen tensor {name}")
        return torch.from_numpy(panel.astype("f4"))

    def panels(self, name):
        entry = self.entries[name]
        rows = entry["rows"]
        step = panel_rows(entry["cols"], 1024)
        with self.path.open("rb") as file:
            for start in range(0, rows, step):
                yield start, self._panel(file, name, start, min(rows - start, step))

    def __getitem__(self, name):
        # The streamed scorer only requests complete, small FP32 coefficients.
        entry = self.entries[name]
        w = torch.empty(entry["rows"], entry["cols"], dtype=torch.float32)
        for start, panel in self.panels(name):
            w[start : start + len(panel)].copy_(panel)
        return w

    def embed(self, tokens):
        # One Metal tile covers eight adjacent tokens. Read each touched tile once.
        ids = tokens.tolist()
        with self.path.open("rb") as file:
            tiles = {i: self._panel(file, "vocab", 8 * i, 8) for i in {token // 8 for token in ids}}
        return torch.stack([tiles[token // 8][token % 8] for token in ids])


def _linear(x, weights, name):
    # A tiny trie can switch BLAS from GEMM to a different reduction kernel
    # than the flat batch. Stabilize ties before the next FP16 rounding.
    count = len(x)
    if count < 8 and name not in ("vocab", "lm_head"):
        x = F.pad(x, (0, 0, 0, 8 - count))
    if not isinstance(weights, _PackedWeights):
        return F.linear(x, weights[name])[:count]
    out = x.new_empty((len(x), weights.entries[name]["rows"]))
    for start, panel in weights.panels(name):
        out[:, start : start + len(panel)] = F.linear(x, panel)
    return out[:count]


def _unpack_tensors(directory, manifest):
    reader = _PackedWeights(directory, manifest)
    return {name: reader[name] for name in reader.entries}


@torch.inference_mode()
def packed_reference(directory, manifest, corpus, *, val_only):
    """PyTorch parity target in addition to the original unquantized BF16 oracle."""
    if not val_only:
        raise ValueError("Expected --val-only")
    index = validation(corpus)
    if manifest["schema"] != 1 or "split" in manifest or "val_index_sha256" in manifest:
        validation(manifest, index)
    if manifest.get("is_architecture_stub"):
        packed = load_tiny(directory, index, val_only=True)
    else:
        validate_model(manifest)
        if manifest["modelName"] in q35.LARGE_MODELS:
            packed = _PackedWeights(directory, manifest)
        else:
            packed = _unpack_tensors(directory, manifest)
    tok = Tokenizer(read_json(directory / TOKENIZER))
    rows, values, batch = [], [], []

    # Bound the ancestor tensor and projection footprint for long candidates.
    def flush():
        scores, tokens = score(packed, batch, trie=True, layers=manifest["layerTypes"])
        rows.extend(tokens)
        values.extend(scores)
        batch.clear()

    for text in corpus["candidates"]:
        item = tokenize(tok, corpus["format"], text)
        if len(item[0]) > 257:
            raise ValueError("Qwen candidate exceeds 256 edges")
        if batch and (len(batch) >= 16 or sum(len(ids) for ids, _ in batch) + len(item[0]) > 256):
            flush()
        batch.append(item)
    if batch:
        flush()
    return {"scores": values, "token_scores": rows}


def _tree(sequences, share):
    parents, tokens, depths, paths = [], [], [], []
    nodes = {}
    for ids, first in sequences:
        parent = -1
        path = []
        for depth, token in enumerate(ids):
            if depth >= first:
                path.append((parent, token))
            if depth == len(ids) - 1:
                break
            if not share or (parent, token) not in nodes:
                nodes[parent, token] = len(tokens)
                parents.append(parent)
                tokens.append(token)
                depths.append(depth)
            parent = nodes[parent, token]
        paths.append(path)
    return torch.tensor(tokens), torch.tensor(parents), torch.tensor(depths), paths


def _rms(x, weight):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight


def _delta(mixed, x, parents, depths, w, p):
    n = len(x)
    conv, ab = w[p + "conv"], w[p + "ab"]
    qkv_dim = conv.shape[-1]
    heads = ab.shape[0] // 2
    value_dim = mixed.shape[-1] - qkv_dim
    key_dim = (qkv_dim - value_dim) // 2
    key_heads = key_dim // 128
    if key_heads == 0 or heads % key_heads or value_dim != heads * 128:
        raise ValueError("Invalid grouped DeltaNet geometry")
    convolved = torch.zeros(n, qkv_dim)
    ancestor = torch.arange(n)
    for tap in reversed(conv):
        convolved += mixed[ancestor, :qkv_dim] * tap * (ancestor >= 0)[:, None]
        ancestor = torch.where(ancestor >= 0, parents[ancestor], -1)
    q, k, v = F.silu(convolved).split([key_dim, key_dim, value_dim], -1)
    q, k, v = (t.reshape(n, -1, 128) for t in (q, k, v))
    if heads != key_heads:
        # V heads 2i and 2i+1 share Q/K head i, but have separate recurrent states.
        q = q.repeat_interleave(heads // key_heads, dim=1)
        k = k.repeat_interleave(heads // key_heads, dim=1)
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) / math.sqrt(128)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    a, b = F.linear(x, ab).chunk(2, -1)
    log_a, bias, norm = w[p + "gate"].flatten().split([heads, heads, 128])
    decay = (-log_a.exp() * F.softplus(a + bias)).exp()
    beta = b.sigmoid()
    # Each query walks the ancestor chain independently. No dense recurrent
    # state is copied when two candidate strings fork.
    y = torch.zeros_like(q)
    ancestor = torch.arange(n)
    for _ in range(int(depths.max()) + 1):
        alive = ancestor >= 0
        keys = k[ancestor]
        coeff = ((q * keys).sum(-1) * beta[ancestor] * alive[:, None])[..., None]
        y += coeff * v[ancestor]
        q = decay[ancestor, :, None] * (q - coeff * keys)
        ancestor = torch.where(alive, parents[ancestor], -1)
    return _rms(y, norm).flatten(1) * F.silu(mixed[:, qkv_dim:])


def _gqa(mixed, parents, depths, w, p):
    n = len(mixed)
    # Each KV head serves four gated queries, all with 256 channels.
    kv_heads = mixed.shape[-1] // (10 * 256)
    q_width = 4 * kv_heads * 512
    q, gate = mixed[:, :q_width].reshape(n, 4 * kv_heads, 512).chunk(2, -1)
    k, v = mixed[:, q_width:].reshape(n, 2, kv_heads, 256).unbind(1)
    qnorm, knorm = w[p + "qk"].flatten().chunk(2)
    angle = depths[:, None, None] * 1e7 ** (-torch.arange(32).float() / 32)

    def rotary(t):
        a, b = t[..., :64].chunk(2, -1)
        return torch.cat((a * angle.cos() - b * angle.sin(), b * angle.cos() + a * angle.sin(), t[..., 64:]), -1)

    q, k = rotary(_rms(q, qnorm)), rotary(_rms(k, knorm))
    # Pack each row's own ancestor chain in reverse order. Reductions depend
    # only on depth, even when the trie and flat representations have different sizes.
    row = torch.arange(n)
    ancestors = []
    for _ in range(int(depths.max()) + 1):
        ancestors.append(row)
        row = torch.where(row >= 0, parents[row], -1)
    ancestor = torch.stack(ancestors, dim=1)
    output = torch.empty_like(q)
    # A 256-token path across 16 heads would otherwise gather 1 GiB per operand.
    batch = max(1, (1 << 22) // (ancestor.shape[1] * q.shape[1] * 256))
    for start in range(0, n, batch):
        rows = slice(start, start + batch)
        path = ancestor[rows]
        logits = (q[rows, None] * k[path].repeat_interleave(4, dim=2)).sum(-1) / 16
        probs = logits.masked_fill(path[:, :, None] < 0, -torch.inf).softmax(1)
        output[rows] = (probs[..., None] * v[path].repeat_interleave(4, dim=2)).sum(1)
    return (output * gate.sigmoid()).flatten(1)


@torch.inference_mode()
def score(weights, sequences, *, trie, dtype=torch.float16, layers=LAYERS):
    """Score tokens after the shared prompt. Empty rawLower gets the -50 sentinel."""
    tokens, parents, depths, paths = _tree(sequences, trie)
    if not len(tokens):
        return [-50.0] * len(paths), [[] for _ in paths]
    x = weights.embed(tokens) if isinstance(weights, _PackedWeights) else weights["vocab"][tokens]
    for i, layer in enumerate(layers):
        p = f"{i}."
        norm = _rms(x, weights[p + "pre"]).to(dtype).float()
        mixed = _linear(norm, weights, p + "in")
        if layer == "linear_attention":
            attention = _delta(mixed, norm, parents, depths, weights, p)
        else:
            attention = _gqa(mixed, parents, depths, weights, p)
        x = x + _linear(attention.to(dtype).float(), weights, p + "out")
        norm = _rms(x, weights[p + "post"]).to(dtype).float()
        up = _linear(norm, weights, p + "ff")
        h = F.silu(up[:, ::2]) * up[:, 1::2]
        x = x + _linear(h.to(dtype).float(), weights, p + "down")
    norm = _rms(x, weights["norm"]).to(dtype).float()
    scores = {}
    for start in range(0, len(norm), 32):
        logits = _linear(norm[start : start + 32], weights, "lm_head" if "lm_head" in weights else "vocab")
        logp = logits.log_softmax(-1)
        for path in paths:
            for node, token in path:
                if start <= node < start + len(logp):
                    scores[node, token] = float(logp[node - start, token])
    rows = [[scores[edge] for edge in path] for path in paths]
    return [sum(row) if row else -50.0 for row in rows], rows


def golden(w, original, tokenizer, fmt, candidates):
    if fmt not in FORMATS:
        raise ValueError("Unknown candidate prompt format")
    sequences = [tokenize(tokenizer, fmt, s) for s in candidates]
    trie, per_token = score(w, sequences, trie=True)
    flat, flat_tokens = score(w, sequences, trie=False)
    torch.testing.assert_close(
        torch.tensor(trie, dtype=torch.float64), torch.tensor(flat, dtype=torch.float64), rtol=0, atol=1e-5
    )
    for left, right in zip(per_token, flat_tokens, strict=True):
        torch.testing.assert_close(torch.tensor(left), torch.tensor(right), rtol=0, atol=1e-5)
    # Compare to the same synthetic checkpoint before integer quantization.
    bf16 = {k: value.bfloat16().float() if bits else value for k, (value, bits) in original.items()}
    baseline, baseline_tokens = score(bf16, sequences, trie=False, dtype=torch.bfloat16)
    return {
        "format": fmt,
        "candidates": candidates,
        "ids": [ids for ids, _ in sequences],
        "starts": [n for _, n in sequences],
        "scores": trie,
        "token_scores": per_token,
        "flat_scores": flat,
        "flat_token_scores": flat_tokens,
        "bf16_scores": baseline,
        "bf16_token_scores": baseline_tokens,
    }
