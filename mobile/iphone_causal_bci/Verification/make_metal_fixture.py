#!/usr/bin/env python3
"""Deterministic validation-only SIRLOIN fixtures for transport and timing.

The random models are explicitly marked as architecture stubs. Neither the
dummy vocabulary nor the random inputs are suitable for measuring accuracy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import coreml_ane_metal as metal
from bit_experiments import coreml_ane_v2d as ane

# width, encoder and decoder layers, heads, FFN widths, vocab, U-Net, max source, sinks
SHAPES = {
    "tiny": (48, 2, 3, 3, 99, 133, 263, (23, 17, 11, 7), 52, 4),
    "odd": (70, 1, 2, 5, 127, 197, 277, (27, 18, 11, 6), 63, 3),
    # A single array, two frontend levels and 193-wide attention heads
    # exercise the scalar tail of the general Flash decoder.
    "asymmetric": (386, 2, 1, 2, 601, 647, 1031, (129, 79), 41, 1),
    # T12 channel order, nonidentity day transform and 64-wide attention
    # heads exercise the transition from matrix tiles to a wrapped FIFO.
    "wrapped": (128, 2, 3, 2, 256, 384, 317, (64, 32, 16, 8), 96, 5),
    # In a shallow U-Net the middle layer can outgrow both the transformer
    # and the 1,024-channel stationary normalization fast path.
    "wide_mid": (128, 1, 2, 2, 256, 384, 317, (528,), 96, 4),
    # A Base-width decoder with short stacks exercises verified proposals
    # in both the vector and the split matrix/vector projection grids.
    "branch": (512, 2, 2, 8, 896, 768, 317, (128, 64, 32, 16), 256, 4),
    "base": (512, 6, 6, 8, 2048, 2048, 51864, (512, 256, 128, 64), 2560, 4),
    "small": (768, 12, 12, 12, 3072, 3072, 51864, (768, 384, 192, 96), 2560, 4),
    "medium": (1024, 24, 24, 16, 4096, 4096, 51864, (1024, 512, 256, 128), 2560, 4),
}


def make_model(arch, seed=42, mode="frame_ln_stationary", entry="double_gelu", channels=None):
    torch.manual_seed(seed)
    d, e, l, heads, fe, fd, v, widths, length, sinks = SHAPES[arch]
    eos = 50256 if v == 51864 else v - 7
    wait = 50361 if v == 51864 else v - 2
    cfg = WhisperConfig(
        d_model=d,
        encoder_layers=e,
        decoder_layers=l,
        encoder_attention_heads=heads,
        decoder_attention_heads=heads,
        encoder_ffn_dim=fe,
        decoder_ffn_dim=fd,
        vocab_size=v,
        max_source_positions=length,
        max_target_positions=128,
        pad_token_id=eos,
        eos_token_id=eos,
        decoder_start_token_id=eos + 1,
        bos_token_id=eos + 1,
        suppress_tokens=[1, 2, 3],
        begin_suppress_tokens=[0],
    )
    model = cw.CausalFettuccineWhisper(
        WhisperForConditionalGeneration(cfg),
        widths=widths,
        in_channels=channels or {"wrapped": 256, "asymmetric": 128, "wide_mid": 128}.get(arch, 512),
        ctc_tap="adapter" if arch == "asymmetric" else "encoder",
        prefix_sink_bins=sinks,
        dual_mask_bidir_prob=0.15,
        max_source_positions=length,
        unet_causal_mode=mode,
        neural_entry_mode=entry,
        lora_rank=8,
        day_input_mode="shift_scale_ortho",
        day_ids=[0],
        stop_mode="nocaptions",
        wait_token_id=wait,
        causal_input_center_tau_bins=9.5 if arch == "tiny" else 0.0,
    )
    model.configure("zero_shot", "off")
    model.eval().requires_grad_(False)
    if arch == "branch":
        # The random tied logits are nearly uniform. A stronger lexical
        # signal keeps all three parents alive until the fourth proposal,
        # without changing the production length bound or WAIT handling.
        model.whisper.model.decoder.embed_tokens.weight.mul_(2.0)
    if arch == "wrapped" or model.in_channels == 256:
        adapter = model.day_input.maps["0"]
        adapter.skew_raw.normal_(std=0.015)
        adapter.delta_gain.normal_(std=0.05)
        adapter.bias.normal_(std=0.12)
    tokens = {f"v{i}": i for i in range(eos)}
    meta = {
        "prefix_tokens": [eos + 1, wait + 1],
        "eos_id": eos,
        "wait_id": wait,
        "suppress_tokens": [1, 2, 3],
        "begin_suppress_tokens": [0],
        "tokenizer": {"model": {"vocab": tokens}, "decoder": {"type": "ByteLevel"}},
    }
    return model, meta


def model_fingerprint(model):
    fingerprint = hashlib.sha256()
    for name, t in model.state_dict().items():
        fingerprint.update(name.encode())
        fingerprint.update(memoryview(t.contiguous().numpy()).cast("B"))
    return fingerprint.hexdigest()


@torch.inference_mode()
def create(args):
    if not args.val_only:
        raise ValueError("Only validation fixtures are supported")
    model, tokens = make_model(args.arch, args.seed, args.frontend, args.neural_entry_mode, args.channels)
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(args.out)
    args.out.mkdir(exist_ok=True, parents=True)
    x = np.random.default_rng(args.seed).normal(size=(args.bins, model.in_channels)).astype("<f4")
    x[9] = -100
    spike_dir = args.out / "Spikes"
    spike_dir.mkdir()
    x.tofile(spike_dir / "trial_0.bin")
    index_sha = hashlib.sha256(x.tobytes()).hexdigest()
    corpus = {
        "split": "val",
        "val_index_sha256": index_sha,
        "chunk_bins": 16,
        "bin_ms": 20,
        "flush_bins": 0,
        "config": {"clean_up_tokenization_spaces": False},
        "dtype": "fp32",
        "trials": [
            {
                "trial_id": 0,
                "day": 0,
                "bins": len(x),
                "ref": "synthetic",
                "spikes_file": "Spikes/trial_0.bin",
            }
        ],
    }
    (args.out / "iphone_benchmark_bundle.json").write_text(json.dumps(corpus))
    provenance = {
        "is_architecture_stub": True,
        "checkpoint_sha256": model_fingerprint(model),
        "val_index_sha256": index_sha,
        "fixture_arch": args.arch,
        "fixture_seed": args.seed,
    }
    for mode in args.quant:
        out = args.out / mode
        if mode.startswith("coreml-"):
            if args.fp32_preprocess:
                raise ValueError("FP32 preprocessing requires standalone Metal")
            ane.export_bundle(model, out, tokens, provenance, quant=mode.removeprefix("coreml-"))
        else:
            metal.export_pack(
                model,
                tokens,
                provenance,
                out,
                quant=mode,
                val_only=True,
                kv_cache=args.kv_cache,
                fp32_preprocess=args.fp32_preprocess,
                quant_profile=args.quant_profile,
            )
        print(
            out,
            sum(f.stat().st_size for f in out.rglob("*") if f.is_file()),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-only", action="store_true", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arch", choices=SHAPES, required=True)
    parser.add_argument("--channels", type=int, choices=(128, 256, 512))
    parser.add_argument("--fp32-preprocess", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--frontend",
        choices=["frame_ln", "frame_ln_stationary"],
        default="frame_ln_stationary",
    )
    parser.add_argument(
        "--quant",
        choices=[*metal.PACK_QUANTS, "coreml-w8", "coreml-w4_linear"],
        nargs="+",
        default=["w8", "w4"],
    )
    parser.add_argument(
        "--neural-entry-mode",
        choices=("single_gelu", "double_gelu"),
        default="double_gelu",
    )
    parser.add_argument("--kv-cache", choices=metal.KV_MODES, default="fp16")
    parser.add_argument("--quant-profile", type=Path)
    parser.add_argument("--bins", type=int, default=1031)
    args = parser.parse_args()
    if args.bins < 32 or len(set(args.quant)) != len(args.quant):
        parser.error("Use at least 32 input bins and distinct weight modes")
    torch.set_num_threads(3)
    create(args)
