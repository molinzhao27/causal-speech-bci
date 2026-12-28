#!/usr/bin/env python3
"""Export a local OLMo-2-0425-1B snapshot to schema-2 SIMD or linear weights."""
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

if __package__:
    from . import export_qwen35_metal as pack
else:
    import export_qwen35_metal as pack

MODEL = "allenai/OLMo-2-0425-1B"
D, FF, VOCAB, EOS, LAYERS = 2048, 8192, 100352, 100257, 16


def validate_config(cfg):
    expected = dict(model_type="olmo2", hidden_size=D, intermediate_size=FF, num_hidden_layers=LAYERS,
                    num_attention_heads=16, num_key_value_heads=16, vocab_size=VOCAB,
                    eos_token_id=EOS, hidden_act="silu", tie_word_embeddings=False,
                    attention_bias=False, rms_norm_eps=1e-6, rope_theta=500000, rope_scaling=None)
    for key, value in expected.items():
        if cfg.get(key) != value or (isinstance(value, bool) and cfg[key] is not value):
            raise ValueError(f"Unexpected OLMo-2 {key}")
    if cfg.get("head_dim", 128) != 128 or cfg.get("partial_rotary_factor", 1) != 1:
        raise ValueError("Expected full 128-dimensional RoPE")


def tokenizer_pack(source):
    t = json.loads(source.read_bytes())
    m = t["model"]
    split, byte_level = t["pre_tokenizer"]["pretokenizers"]
    if not (m["type"] == "BPE" and not m.get("dropout") and not m.get("byte_fallback")
            and t["normalizer"] is None and split["type"] == "Split"
            and split["behavior"] == "Removed" and split["invert"]
            and byte_level["type"] == "ByteLevel" and not byte_level["use_regex"]
            and not byte_level["add_prefix_space"]):
        raise ValueError("Unexpected cl100k pre-tokenizer")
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
    if added.get("<|endoftext|>") != EOS or len(records) != 100000 or max(vocab.values()) >= VOCAB:
        raise ValueError("Unexpected OLMo-2 vocabulary")
    return dict(schema=1, bos=EOS, regex=split["pattern"]["Regex"], byteIDs=byte_ids,
                added=added, merges=base64.b64encode(np.asarray(records, dtype="<u4")).decode("ascii"))


def export(args):
    if not args.val_only:
        raise ValueError("Expected --val-only")
    snapshot = args.snapshot
    if snapshot is None:
        from huggingface_hub import snapshot_download

        snapshot = Path(snapshot_download(MODEL, local_files_only=True))
    validate_config(json.loads((snapshot / "config.json").read_bytes()))
    index = snapshot / "model.safetensors.index.json"
    if index.exists():
        remaining = json.loads(index.read_bytes())["weight_map"]
    else:
        with safe_open(snapshot / "model.safetensors", framework="pt") as f:
            remaining = dict.fromkeys(f.keys(), "model.safetensors")

    def get(name, *shape):
        key = name + ".weight"
        if key != "lm_head.weight":
            key = "model." + key
        with safe_open(snapshot / remaining.pop(key), framework="pt", device="cpu") as f:
            x = f.get_tensor(key)
        if tuple(x.shape) != shape:
            raise ValueError(f"Invalid shape for {key}")
        return x

    tok = json.dumps(tokenizer_pack(snapshot / "tokenizer.json"), sort_keys=True, separators=(",", ":")).encode()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        root = Path(temp)
        (root / "olmo2_tokenizer.json").write_bytes(tok)
        with (root / "olmo2_weights.bin").open("wb") as file:
            writer = pack.Writer(file, args.layout, max_block_elements=1 << 21)

            def matrix(key, x, bits=args.bits):
                writer.tensor(key, x, bits, args.refine)

            matrix("vocab", get("embed_tokens", VOCAB, D), 8)
            matrix("lm_head", get("lm_head", VOCAB, D), 8)
            writer.tensor("norm", get("norm", D))
            for i in range(LAYERS):
                src, dst = f"layers.{i}.", f"{i}."
                attn, mlp = src + "self_attn.", src + "mlp."
                writer.tensor(dst + "post_attention", get(src + "post_attention_layernorm", D))
                writer.tensor(dst + "post_feedforward", get(src + "post_feedforward_layernorm", D))
                matrix(dst + "in", torch.cat([get(attn + k + "_proj", D, D) for k in "qkv"]))
                matrix(dst + "out", get(attn + "o_proj", D, D))
                writer.tensor(dst + "qk", torch.cat([get(attn + k + "_norm", D) for k in "qk"]))
                matrix(dst + "ff", torch.stack([get(mlp + k + "_proj", FF, D)
                                                for k in ("gate", "up")], dim=1).flatten(0, 1))
                matrix(dst + "down", get(mlp + "down_proj", D, FF))
            if remaining:
                raise ValueError(f"Unused weights: {sorted(remaining)}")
            writer.align(pack.PAGE)
            manifest = dict(schema=2, layout=args.layout, split="val", val_index_sha256=pack.T15_VAL_INDEX_SHA256,
                            modelName=MODEL, revision=snapshot.name, hidden=D, intermediate=FF, vocabulary=VOCAB,
                            groupSize=32, layerTypes=["full_attention"] * LAYERS, numAttentionHeads=16,
                            numKeyValueHeads=16, headDim=128, ropeTheta=500000, partialRotaryFactor=1.0,
                            rmsNormEps=1e-6, qkNormDim=D, postNorm=True, tieWordEmbeddings=False, eosTokenId=EOS,
                            tensors=writer.tensors, weightBytes=file.tell(), weightSHA256=writer.sha.hexdigest(),
                            tokenizerSHA256=hashlib.sha256(tok).hexdigest(), refine=args.refine)
            if args.layout == "linear":
                manifest = pack.linear_manifest(manifest)
        (root / "olmo2_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(root, args.out)
    print(args.out, manifest["weightBytes"], manifest["weightSHA256"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--val-only", action="store_true", required=True)
    ap.add_argument("--model", choices=[MODEL], default=MODEL)
    ap.add_argument("--snapshot", type=Path, help="Local snapshot directory, defaults to the HF cache")
    ap.add_argument("--layout", choices=pack.LAYOUTS, default="metal_simd")
    ap.add_argument("--bits", type=int, choices=(4, 8), default=8)
    ap.add_argument("--embedding-bits", type=int, choices=(8,), default=8, help="Both vocabulary matrices use W8")
    ap.add_argument("--refine", type=int, choices=range(5), default=2)
    ap.add_argument("--out", type=Path, required=True)
    torch.set_num_threads(min(torch.get_num_threads(), 6))
    export(ap.parse_args())
