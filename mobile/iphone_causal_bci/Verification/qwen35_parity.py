#!/usr/bin/env python3
"""Isolate packing and Metal error from quantization using two HF forwards."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from qwen35_reference import MODELS, NBEST, tokenize


def unpack(blob, bits, rows, cols):
    """Independent inverse by logical row and input-channel coordinates."""
    if bits == 0:
        return np.frombuffer(blob, dtype="<f4").reshape(rows, cols)
    if bits not in (4, 6, 8, 16):
        raise ValueError("Bad weight precision")
    tiles = np.frombuffer(blob, dtype=np.uint8).reshape(-1, {4: 160, 6: 224, 8: 272, 16: 512}[bits])
    lane = np.arange(32)
    k = ((lane & 16) >> 2) + ((lane & 6) >> 1)
    out = ((lane & 8) >> 1) + ((lane & 1) << 1)
    if bits == 16:
        values = tiles.view("<f2").reshape(-1, 32, 4, 2)
    elif bits == 8:
        values = tiles[:, :256].view(np.int8).reshape(-1, 32, 4, 2)
    else:
        low = tiles[:, :128].reshape(-1, 32, 4, 1)
        values = (low >> np.array([0, 4], np.uint8)) & 15
        if bits == 6:
            high = tiles[:, 128:192].copy().view("<u2")
            shift = np.arange(0, 16, 2, dtype=np.uint16).reshape(4, 2)
            values |= (((high[:, :, None, None] >> shift) & 3) << 4).astype(np.uint8)
    weights = np.empty((len(tiles), 8, 32), dtype=np.float32)
    for i in (0, 1):
        for j in range(4):
            weights[:, out + i, k + 8 * j] = values[:, :, j, i]
    if bits == 8:
        weights *= tiles[:, 256:].view("<f2")[:, :, None]
    elif bits != 16:
        p = tiles[:, 32 * bits:].view("<f2").reshape(-1, 4, 2, 2)
        weights *= p[:, :, 0].reshape(-1, 8, 1)
        weights += p[:, :, 1].reshape(-1, 8, 1)
    # MSL dequantizes by a single half FMA, immediately before matrix MAC.
    return weights.astype(np.float16).reshape(rows // 8, cols // 32, 8, 32).transpose(0, 2, 1, 3).reshape(rows, cols)


@torch.no_grad()
def install(model, pack, manifest):
    """Copy each independently unpacked matrix into the original HF modules."""
    weights = np.memmap(pack / "qwen35_weights.bin", mode="r", dtype=np.uint8)
    if hashlib.sha256(weights).hexdigest() != manifest["weightSHA256"]:
        raise ValueError("Bad weights")
    seen = set()

    def get(name):
        t = manifest["tensors"][name]
        seen.add(name)
        value = unpack(weights[t["offset"]:t["offset"] + t["bytes"]], t["bits"], t["rows"], t["cols"])
        return torch.from_numpy(value.copy()).float()

    def vector(name):
        return get(name).flatten()

    # Unpack the tied head in bounded blocks to avoid allocating a second
    # full vocabulary on top of PyTorch's FP32 parameters.
    emb = model.model.embed_tokens.weight
    t = manifest["tensors"]["vocab"]
    seen.add("vocab")
    stride = t["bytes"] // t["rows"]
    for start, block in zip(range(0, t["rows"], 1024), emb.split(1024), strict=True):
        a = t["offset"] + start * stride
        chunk = weights[a:a + len(block) * stride]
        block.copy_(torch.from_numpy(unpack(chunk, t["bits"], len(block), t["cols"])))
    model.tie_weights()
    if model.lm_head.weight.data_ptr() != emb.data_ptr():
        raise ValueError("Untied head")
    model.model.norm.weight.copy_(vector("norm") - 1)
    for i, layer in enumerate(model.model.layers):
        p = f"{i}."
        layer.input_layernorm.weight.copy_(vector(p + "pre") - 1)
        layer.post_attention_layernorm.weight.copy_(vector(p + "post") - 1)
        qkv = get(p + "in")
        if i % 4 == 3:
            a = layer.self_attn
            a.q_proj.weight.copy_(qkv[:4096])
            a.k_proj.weight.copy_(qkv[4096:4608])
            a.v_proj.weight.copy_(qkv[4608:])
            a.o_proj.weight.copy_(get(p + "out"))
            qk = vector(p + "qk") - 1
            a.q_norm.weight.copy_(qk[:256])
            a.k_norm.weight.copy_(qk[256:])
        else:
            a = layer.linear_attn
            a.in_proj_qkv.weight.copy_(qkv[:6144])
            a.in_proj_z.weight.copy_(qkv[6144:])
            a.out_proj.weight.copy_(get(p + "out"))
            a.conv1d.weight.copy_(get(p + "conv").T[:, None, :])
            ab = get(p + "ab")
            a.in_proj_a.weight.copy_(ab[:16])
            a.in_proj_b.weight.copy_(ab[16:])
            gate = vector(p + "gate")
            a.A_log.copy_(gate[:16])
            a.dt_bias.copy_(gate[16:32])
            a.norm.weight.copy_(gate[32:])
        ff = get(p + "ff")
        layer.mlp.gate_proj.weight.copy_(ff[0::2])
        layer.mlp.up_proj.weight.copy_(ff[1::2])
        layer.mlp.down_proj.weight.copy_(get(p + "down"))
    if seen != manifest["tensors"].keys():
        raise ValueError("Unconsumed weights")


@torch.inference_mode()
def trace(model, probe, half_inputs=False):
    layers, hooks = [], []
    for module in [model.model.embed_tokens, *model.model.layers]:
        hooks.append(module.register_forward_hook(lambda m, x, y: layers.append(y)))
    if half_inputs:
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                hooks.append(module.register_forward_pre_hook(lambda m, x: (x[0].half().float(),)))
    try:
        ids = torch.tensor([probe["ids"]], device=model.device)
        logits = model(ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
        logp = torch.log_softmax(logits[0, :-1].float(), dim=-1).gather(1, ids[0, 1:, None]).flatten()
        return (torch.stack(layers)[:, 0, :-1].float().cpu().numpy(),
                logp[probe["start"] - 1:].cpu().numpy())
    finally:
        for hook in hooks:
            hook.remove()


def compare(reference, observed):
    x, lp = reference
    y, metal_lp = observed
    layers = []
    for a, b in zip(x, y, strict=True):
        a, b = a.astype(np.float64), b.astype(np.float64)
        layers.append(dict(rmse=float(np.sqrt(np.mean((a - b)**2))),
                           relative_l2=float(np.linalg.norm(a - b) / np.linalg.norm(a)),
                           cosine=float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))))
    return dict(layers=layers, token_rmse=float(np.sqrt(np.mean((metal_lp - lp)**2))),
                logp_delta=float(metal_lp.sum() - lp.sum()), reference_logp=float(lp.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--val-only", action="store_true", required=True)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--probe", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    probe = json.loads(args.probe.read_bytes())
    manifest = json.loads((args.pack / "qwen35_manifest.json").read_bytes())
    if (probe["source"] != NBEST or probe["split"] != "val" or probe["model"] != manifest["modelName"]
            or probe["weightSHA256"] != manifest["weightSHA256"]
            or probe["model"] not in MODELS):
        raise ValueError("Wrong probe or pack")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(6)
    tok = AutoTokenizer.from_pretrained(probe["model"], local_files_only=True)
    if tokenize(tok, probe["format"], probe["text"]) != (probe["ids"], probe["start"]):
        raise ValueError("Mismatched trace prompt")
    model = AutoModelForCausalLM.from_pretrained(probe["model"], dtype=torch.bfloat16,
                                                 local_files_only=True).to("mps").eval()
    layers = np.fromfile(str(args.probe) + ".f32", dtype="<f4").reshape(25, len(probe["ids"]) - 1,
                                                                      manifest["hidden"])
    metal = layers, np.array(probe["tokens"])
    bf = compare(trace(model, probe), metal)
    model = model.cpu().float()
    torch.mps.empty_cache()
    install(model, args.pack, manifest)
    kernel = compare(trace(model, probe, half_inputs=True), metal)
    out = dict(model=probe["model"], format=probe["format"], checksum=manifest["weightSHA256"],
               bf16=bf, unpacked=kernel, metal_logp=probe["score"])
    args.out.write_text(json.dumps(out, allow_nan=False, indent=2) + "\n")
    for label in ("bf16", "unpacked"):
        report = out[label]
        print(label, "max layer relative L2", max(t["relative_l2"] for t in report["layers"]),
              "token RMSE", report["token_rmse"], "logp delta", report["logp_delta"])
    if kernel["token_rmse"] > .02 or max(t["relative_l2"] for t in kernel["layers"]) > .02:
        raise ValueError("Metal did not match the independently unpacked model")


if __name__ == "__main__":
    main()
