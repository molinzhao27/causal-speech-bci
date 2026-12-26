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
    unpack_linear,
    unpack_metal,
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


def weights(seed):
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape, std=0.023):
        return torch.randn(*shape, generator=rng) * std

    # bits=0 retains unquantized FP32. Gate norm is already an un-offset scale.
    tensors = {"vocab": (rand(V, D), 8), "norm": (1 + rand(D), 0)}
    for i, kind in enumerate(LAYERS):
        p = f"{i}."
        tensors[p + "pre"] = (1 + rand(D), 0)
        tensors[p + "post"] = (1 + rand(D), 0)
        if kind == "linear_attention":
            tensors[p + "in"] = (rand(8192, D), 8)
            tensors[p + "ab"] = (rand(32, D), 0)
            tensors[p + "conv"] = (rand(4, 6144, std=0.25), 0)
            tensors[p + "gate"] = (torch.cat([rand(16), rand(16) - 1, 1 + rand(128)]), 0)
        else:
            tensors[p + "in"] = (rand(5120, D), 8)
            tensors[p + "qk"] = (1 + rand(512), 0)
        tensors[p + "out"] = (rand(D, 2048, std=0.006), 8)
        tensors[p + "ff"] = (rand(2 * FF, D), 8)
        tensors[p + "down"] = (rand(D, FF), 8)
    return tensors


def write_pack(directory, tensors, layout, index, *, val_only):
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


def _unpack_tensors(directory, manifest):
    """Convert to FP32 in bounded panels, including the tied 248k-token head."""
    _validate(manifest["tensors"], manifest["weightBytes"])
    linear = manifest["schema"] == 2
    unpack = unpack_linear if linear else unpack_metal
    arrays = {}
    with (directory / WEIGHTS).open("rb") as file:
        for name, entry in manifest["tensors"].items():
            base, rows, cols, bits = (entry[k] for k in ("offset", "rows", "cols", "bits"))
            stride = entry["bytes"] // rows
            # Schema 2 stores every group's metadata after the entire code plane.
            codes = cols * bits // 8 if linear and bits in (4, 6, 8) else stride
            meta = stride - codes
            w = torch.empty(rows, cols, dtype=torch.float32)
            for start in range(0, rows, 1024):
                n = min(rows - start, 1024)
                file.seek(base + start * codes)
                block = file.read(n * codes)
                if meta:
                    file.seek(base + rows * codes + start * meta)
                    block += file.read(n * meta)
                panel = unpack(block, bits, n, cols)
                if not np.isfinite(panel).all():
                    raise ValueError(f"Nonfinite Qwen tensor {name}")
                w[start : start + n].copy_(torch.from_numpy(panel.astype("f4")))
            arrays[name] = w
    return arrays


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
        if (
            q35.MODELS.get(manifest["modelName"]) != (manifest["hidden"], manifest["intermediate"])
            or manifest["layerTypes"] != q35.LAYERS
            or manifest["vocabulary"] != q35.VOCAB
        ):
            raise ValueError("Unexpected Qwen architecture")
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
    convolved = torch.zeros(n, 6144)
    ancestor = torch.arange(n)
    for tap in reversed(w[p + "conv"]):
        convolved += mixed[ancestor, :6144] * tap * (ancestor >= 0)[:, None]
        ancestor = torch.where(ancestor >= 0, parents[ancestor], -1)
    q, k, v = F.silu(convolved).reshape(n, 3, 16, 128).unbind(1)
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) / math.sqrt(128)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    a, b = F.linear(x, w[p + "ab"]).chunk(2, -1)
    log_a, bias, norm = w[p + "gate"].flatten().split([16, 16, 128])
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
    return _rms(y, norm).flatten(1) * F.silu(mixed[:, 6144:])


def _gqa(mixed, parents, depths, w, p):
    n = len(mixed)
    q, gate = mixed[:, :4096].reshape(n, 8, 512).chunk(2, -1)
    k, v = mixed[:, 4096:].reshape(n, 2, 2, 256).unbind(1)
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
    k = k[ancestor].repeat_interleave(4, dim=2)
    v = v[ancestor].repeat_interleave(4, dim=2)
    logits = (q[:, None] * k).sum(-1) / 16
    probs = logits.masked_fill(ancestor[:, :, None] < 0, -torch.inf).softmax(1)
    return ((probs[..., None] * v).sum(1) * gate.sigmoid()).flatten(1)


@torch.inference_mode()
def score(weights, sequences, *, trie, dtype=torch.float16, layers=LAYERS):
    """Score tokens after the shared prompt. Empty rawLower gets the -50 sentinel."""
    tokens, parents, depths, paths = _tree(sequences, trie)
    if not len(tokens):
        return [-50.0] * len(paths), [[] for _ in paths]
    x = weights["vocab"][tokens]
    for i, layer in enumerate(layers):
        p = f"{i}."
        norm = _rms(x, weights[p + "pre"]).to(dtype).float()
        mixed = F.linear(norm, weights[p + "in"])
        if layer == "linear_attention":
            attention = _delta(mixed, norm, parents, depths, weights, p)
        else:
            attention = _gqa(mixed, parents, depths, weights, p)
        x = x + F.linear(attention.to(dtype).float(), weights[p + "out"])
        norm = _rms(x, weights[p + "post"]).to(dtype).float()
        up = F.linear(norm, weights[p + "ff"])
        h = F.silu(up[:, ::2]) * up[:, 1::2]
        x = x + F.linear(h.to(dtype).float(), weights[p + "down"])
    norm = _rms(x, weights["norm"]).to(dtype).float()
    scores = {}
    for start in range(0, len(norm), 32):
        logits = F.linear(norm[start : start + 32], weights["vocab"])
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
