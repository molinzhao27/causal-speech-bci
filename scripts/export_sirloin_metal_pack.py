#!/usr/bin/env python3
"""Export a trained zero-lookahead SIRLOIN Metal or hybrid validation pack."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from export_causal_v2d_ane import load_checkpoint

from bit_experiments.coreml_ane_metal import QUANTS, export_pack
from bit_experiments.coreml_ane_v2d import QUANTIZATIONS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val-only", action="store_true", required=True)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--quant", choices=QUANTS, default="w8")
    p.add_argument("--cache-size", type=int, default=128)
    hybrid = p.add_mutually_exclusive_group()
    hybrid.add_argument("--hybrid-encoder", type=Path, help="Matching schema-2 ANE validation export")
    hybrid.add_argument(
        "--build-hybrid-encoder",
        choices=QUANTIZATIONS,
        help="Convert the two Core ML encoder functions directly from the checkpoint",
    )
    args = p.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with torch.inference_mode():
        model, meta, provenance = load_checkpoint(args.checkpoint_dir, metal=True)
        manifest = export_pack(
            model,
            meta,
            provenance,
            args.out,
            quant=args.quant,
            val_only=args.val_only,
            hybrid_encoder=args.hybrid_encoder,
            build_hybrid_encoder=args.build_hybrid_encoder,
            cache_size=args.cache_size,
        )
    print(args.out / "bundle_manifest.json", manifest["metal"]["weight_bytes"], "packed bytes")


if __name__ == "__main__":
    main()
