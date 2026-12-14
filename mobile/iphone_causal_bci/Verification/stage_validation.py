#!/usr/bin/env python3
"""Stage an explicit selection of validation recordings and model sidecars."""

import argparse
import json
import shutil
from pathlib import Path

from compare_metal import FILES, digest


def validation_signals(manifest, index, corpus):
    """Check each recording against the exact model that will decode it."""
    if (
        manifest["split"] != "val"
        or index["split"] != "val"
        or not manifest["val_index_sha256"]
        or index["val_index_sha256"] != manifest["val_index_sha256"]
        or not index["trials"]
        or index["bin_ms"] != 20
        or index["chunk_bins"] != 16
        or not 0 <= index["flush_bins"] <= manifest["neural_capacity"]
    ):
        raise ValueError("Expected a matching validation-only corpus")

    days = set(manifest["day_affines"]["day_ids"])
    stride = manifest["in_channels"] * {"fp16": 2, "fp32": 4}[index.get("dtype", "fp16")]
    selected = {}
    for row in index["trials"]:
        trial, bins = row["trial_id"], row["bins"]
        name = f"Spikes/trial_{trial}.bin"
        if (
            type(trial) is not int
            or trial < 0
            or name in selected
            or type(bins) is not int
            or bins < 1
            or row["day"] not in days
            or row["spikes_file"] != name
        ):
            raise ValueError("Invalid validation trial, day or relative path")
        path = corpus / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != stride * bins:
            raise ValueError("Missing or invalid validation signal")
        selected[name] = path
    return selected


def stage(export, corpus, destination):
    manifest = json.loads((export / FILES[0]).read_bytes())
    source = corpus / "iphone_benchmark_bundle.json"
    selected = validation_signals(manifest, json.loads(source.read_bytes()), corpus)

    # A fresh private directory prevents stale compiled models and extra
    # recordings from an earlier run entering the payload.
    destination.mkdir()
    for name in FILES:
        shutil.copyfile(export / name, destination / name)
    if manifest["schema_version"] == 3:
        spec = manifest["metal"]
        for name in FILES[1:]:
            if digest(destination / name) != spec["sidecar_sha256"][name]:
                raise ValueError("Damaged Metal sidecar")
        packed = destination / "metal_weights.bin"
        shutil.copyfile(export / packed.name, packed)
        if packed.stat().st_size != spec["weight_bytes"] or digest(packed) != spec["weight_sha256"]:
            raise ValueError("Damaged Metal weights")
    shutil.copyfile(source, destination / source.name)
    (destination / "Spikes").mkdir()
    for name, path in selected.items():
        shutil.copyfile(path, destination / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-only", action="store_true", required=True)
    for argument in ("export", "corpus", "destination"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    try:
        stage(args.export, args.corpus, args.destination)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
