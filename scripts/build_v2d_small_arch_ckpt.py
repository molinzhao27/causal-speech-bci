#!/usr/bin/env python3
"""Build a CPU-only, untrained Whisper-Small v2d fixture for export verification."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bit_experiments import causal_fettuccine_whisper as cw, fettuccine_data as fd

BASE = ROOT / "checkpoints/pilot2_causal_l0_v2d_base_s42_hillclimb"
OUTPUT = ROOT / "checkpoints/pilot2_causal_l0_v2d_small_arch_hillclimb"
HF_MODEL = "openai/whisper-small.en"
# Immutable public pretrained English Small snapshot.
REVISION = "e8727524f962ee844a7319d92be39ac1bd25655a"


def run_info(base_dir, nonzero_lora_b):
    base = fd.read_run_info(base_dir)
    manifest = base["manifest"]
    if manifest["past"] != list(range(34)) or base["dataset"] != "brandman_2024_text":
        raise ValueError("Expected historical T15 days 0..33")
    config = dict(adapter_widths=[768, 384, 192, 96], prefix_sink_bins=4,
                  unet_causal_mode="frame_ln", lora_rank=16, lora_targets="attn",
                  lora_dropout=.25, unfreeze_encoder_ln=False, ctc_tap="encoder",
                  aux_phoneme_ctc_weight=.2, dual_mask_bidir_prob=.15, dataset_preset="t15",
                  day_input_mode="shift_scale_ortho", day_identity_dropout=.1)
    return dict(model_kind="causal_fettuccine_whisper", dataset=base["dataset"],
                is_architecture_stub=True, trained_epochs=0, hf_revision=REVISION,
                in_channels=512, chunk_bins=16, lookahead_bins=0, stop_mode="nocaptions",
                wait_token_id=50361, max_source_positions=2560, causal_unet=True, n_days=34,
                config=config, manifest=manifest, n_val=base["n_val"],
                settings=dict(seed=42, hf_model=HF_MODEL, pretrain_max_day=33, split="val",
                              allow_test=False, final_flush_pad_ms=480),
                perturbation_std=dict(lora_b=.001 if nonzero_lora_b else 0., day_input=.001))


def parameter_counts(model):
    """Count unique parameter elements. Dense identity convs fold into the GELUs."""
    total = sum(p.numel() for p in model.parameters())
    lora = sum(p.numel() for n, p in model.named_parameters() if n.endswith((".a.weight", ".b.weight")))
    encoder = model.whisper.model.encoder
    identity = sum(m.weight.numel() for m in (encoder.conv1, encoder.conv2))
    day = sum(p.numel() for p in model.day_input.parameters())
    core = total-lora-identity-day
    auxiliary = sum(p.numel() for p in model.phoneme_ctc_head.parameters())
    return dict(total=total, deployed_including_ctc_heads=core,
                deployed=core-auxiliary, training_only_phoneme_head=auxiliary,
                merged_lora=lora, folded_identity_convs=identity, external_day_parameters=day)


def pin_backbone(source, destination):
    """Package a portable backbone, sharing cached file storage where possible."""
    destination.mkdir()
    for path in Path(source).iterdir():
        if path.suffix == ".json" or path.name in ("merges.txt", "model.safetensors"):
            try:
                os.link(path.resolve(strict=True), destination/path.name)
            except OSError:
                shutil.copy2(path, destination/path.name)


def build(output=OUTPUT, *, base_dir=BASE, nonzero_lora_b=True):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Checkpoint directory already exists: {output}")
    info = run_info(base_dir, nonzero_lora_b)
    # Keep the frozen backbone out of the BEST payload just like a trained checkpoint.
    # The local backbone pins the revision even if the Hub's main ref advances.
    try:
        source = snapshot_download(HF_MODEL, revision=REVISION, local_files_only=True)
        if not all((Path(source) / name).is_file() for name in
                   ("model.safetensors", "tokenizer.json", "tokenizer_config.json", "config.json", "generation_config.json")):
            raise FileNotFoundError("Incomplete cached backbone")
    except FileNotFoundError:
        source = snapshot_download(HF_MODEL, revision=REVISION, allow_patterns=["*.json", "merges.txt", "model.safetensors"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "stub"
        stage.mkdir()
        pin_backbone(source, stage / "backbone")
        fd.write_json(stage / "run.json", info)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(42)
            model, _ = cw.load_causal_model(stage)
            for name, param in cw.learned_parameters(model):
                if (nonzero_lora_b and name.endswith(".b.weight")) or name.startswith("day_input."):
                    param.normal_(std=.001)
        info["parameter_counts"] = parameter_counts(model)
        fd.write_json(stage / "run.json", info)
        fd.save_checkpoint(stage / "BEST.pt", dict(model=cw.learned_state(model), epoch=-1,
                           config=info["config"], manifest=info["manifest"], is_architecture_stub=True))
        restored, _ = cw.load_causal_model(stage)
        checkpoint, _ = fd.load_checkpoint(stage / "BEST.pt")
        cw.restore(restored, checkpoint["model"])
        expected, actual = model.state_dict(), restored.state_dict()
        if expected.keys() != actual.keys():
            raise RuntimeError("Roundtrip state keys differ")
        for key, tensor in expected.items():
            if not torch.equal(tensor.contiguous().view(torch.uint8), actual[key].contiguous().view(torch.uint8)):
                raise RuntimeError(f"Roundtrip mismatch in {key}")
        info["roundtrip_state_tensors"] = len(expected)
        fd.write_json(stage / "run.json", info)
        stage.rename(output)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-only", action="store_true", required=True)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--nonzero-lora-b", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    print(json.dumps(build(args.out, nonzero_lora_b=args.nonzero_lora_b)["parameter_counts"], indent=2))
