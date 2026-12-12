#!/usr/bin/env python3
"""Export a validation-only dual-mode T15 Whisper checkpoint to fixed iOS 18 functions."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import coreml_ane_v2d as ane
from bit_experiments import fettuccine_data as fd


def load_checkpoint(directory, *, metal=False):
    directory = Path(directory)
    path = directory/"BEST.pt" if directory.is_dir() else directory
    directory = path.parent
    info = json.loads((directory/"run.json").read_text())
    ckpt, digest = fd.load_checkpoint(path)
    if ckpt.get("manifest") != info.get("manifest") or ckpt.get("config") != info.get("config"):
        raise ValueError("Checkpoint and run.json architecture or training manifest differ")
    model, tokenizer = cw.load_causal_model(directory)
    cw.restore(model, ckpt["model"])
    model.configure("zero_shot", "off")
    model.eval().requires_grad_(False)
    cfg = model.whisper.config
    geometry = {512: (6, 8, (512, 256, 128, 64)), 768: (12, 12, (768, 384, 192, 96))}
    if not metal and ((cfg.encoder_layers, cfg.encoder_attention_heads, model.widths) != geometry.get(cfg.d_model)
            or model.max_source_positions != 2560 or model.in_channels != 512 or model.stop_mode != "nocaptions"
            or model.day_input is None or model.day_input.mode != "shift_scale_ortho"):
        raise ValueError("Expected a 2,560-position T15 Base or Small v2d checkpoint")
    gen = model.whisper.generation_config
    meta = dict(prefix_tokens=tokenizer.prefix_tokens, eos_id=tokenizer.eos_token_id,
                wait_id=model.wait_token_id, no_speech_id=model.wait_token_id,
                suppress_tokens=gen.suppress_tokens, begin_suppress_tokens=gen.begin_suppress_tokens,
                tokenizer=json.loads(tokenizer.backend_tokenizer.to_str()))
    provenance = dict(checkpoint_sha256=digest, checkpoint_dir=str(directory.resolve()),
                      val_index_sha256=info["manifest"]["val_index_sha256"],
                      is_architecture_stub=bool(info.get("is_architecture_stub") or ckpt.get("is_architecture_stub")))
    return model, meta, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", "--checkpoint-dir", "--ckpt-dir", type=Path, required=True)
    parser.add_argument("--out", "--output-dir", type=Path, required=True)
    parser.add_argument("--val-only", action="store_true", required=True)
    parser.add_argument("--arch-variant", choices=ane.ARCHITECTURES, default="ane_bc1s")
    parser.add_argument("--attn-impl", choices=ane.ATTENTIONS, default="matmul4d")
    parser.add_argument("--quant", choices=ane.QUANTIZATIONS, default="fp16")
    args = parser.parse_args()
    with torch.inference_mode():
        model, meta, provenance = load_checkpoint(args.checkpoint)
        ane.export_bundle(model, args.out, meta, provenance, arch_variant=args.arch_variant,
                          attn_impl=args.attn_impl, quant=args.quant)
    print(args.out/"bundle_manifest.json")


if __name__ == "__main__":
    main()
