#!/usr/bin/env python3
"""Export a trained zero-lookahead SIRLOIN Metal or hybrid validation pack."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from export_causal_v2d_ane import load_checkpoint

from bit_experiments.coreml_ane_metal import KV_MODES, PACK_QUANTS, export_pack
from bit_experiments.coreml_ane_v2d import QUANTIZATIONS


def load_metal_checkpoint(path, *, with_training_index=False):
    """Use the same verified run manifest for export and both fitted-weight CPU references."""
    if not with_training_index:
        return load_checkpoint(path, metal=True)
    directory = Path(path)
    run = (directory if directory.is_dir() else directory.parent) / "run.json"
    snapshot = run.read_bytes()
    # The shared loader verifies the full run manifest against the checkpoint,
    # but returns only its validation index. Keep the training digest for fitted packs.
    model, meta, provenance = load_checkpoint(path, metal=True)
    if snapshot != run.read_bytes():
        raise ValueError("Training manifest changed during checkpoint loading")
    index = json.loads(snapshot)["manifest"].get("train_index_sha256")
    if index:
        provenance["train_index_sha256"] = index
    return model, meta, provenance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val-only", action="store_true", required=True)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--quant", choices=PACK_QUANTS, default="w8")
    p.add_argument(
        "--fp32-preprocess",
        action="store_true",
        help="Keep smoothing taps and day calibration in FP32 for live and native revision",
    )
    p.add_argument(
        "--quant-profile",
        type=Path,
        help="Training profile or JSON map of packed tensor names to bit widths",
    )
    p.add_argument(
        "--kv-cache",
        choices=KV_MODES,
        default="fp16",
        help="Default cache mode for this pack",
    )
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
        model, meta, provenance = load_metal_checkpoint(
            args.checkpoint_dir, with_training_index=bool(args.quant_profile)
        )
        manifest = export_pack(
            model,
            meta,
            provenance,
            args.out,
            quant=args.quant,
            quant_profile=args.quant_profile,
            kv_cache=args.kv_cache,
            fp32_preprocess=args.fp32_preprocess,
            val_only=args.val_only,
            hybrid_encoder=args.hybrid_encoder,
            build_hybrid_encoder=args.build_hybrid_encoder,
            cache_size=args.cache_size,
        )
    print(
        args.out / "bundle_manifest.json",
        manifest["metal"]["weight_bytes"],
        "packed bytes",
    )


if __name__ == "__main__":
    main()
