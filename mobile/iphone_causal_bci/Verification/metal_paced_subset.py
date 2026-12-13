#!/usr/bin/env python3
"""Select validation recordings by duration only, before reading predictions."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path


def select(corpus, count=8, *, unpaced_pass2_limit=None):
    rows = corpus.get("trials", [])
    if (
        corpus.get("split") != "val"
        or not corpus.get("val_index_sha256")
        or corpus.get("chunk_bins") != 16
        or corpus.get("bin_ms") != 20
        or not rows
    ):
        raise ValueError("Expected a validation corpus with 320 ms chunks")
    ids = set()
    for r in rows:
        i = r["trial_id"]
        if (
            type(i) is not int
            or i < 0
            or i in ids
            or type(r["bins"]) is not int
            or r["bins"] <= 0
            or r["spikes_file"] != f"Spikes/trial_{i}.bin"
        ):
            raise ValueError("Invalid or duplicated trial")
        ids.add(i)
    if unpaced_pass2_limit is not None:
        # Compare identical arrived turns, excluding both the causal
        # fallback and flush-only padding. Preserve original corpus order.
        if type(unpaced_pass2_limit) is not int or not 1 <= unpaced_pass2_limit <= 32768:
            raise ValueError("Invalid unpaced revision limit")
        eligible = [r for r in rows if r["bins"] <= unpaced_pass2_limit]
        if not eligible:
            raise ValueError("No eligible revision trials")
        return {**corpus, "trials": eligible}
    if type(count) is not int or not 1 <= count <= min(len(rows), 16):
        raise ValueError("Choose 1 to 16 eligible recordings for pacing")
    ordered = sorted(rows, key=lambda r: (r["bins"], r["trial_id"]))
    indices = [(2 * j + 1) * len(rows) // (2 * count) for j in range(count)]
    subset = sorted((ordered[j] for j in indices), key=lambda r: r["trial_id"])
    return {**corpus, "trials": subset}


def stage(corpus_path: Path, output: Path, count: int, *, unpaced_pass2_limit=None):
    if output.exists():
        raise FileExistsError(output)
    cohort = select(json.loads(corpus_path.read_bytes()), count, unpaced_pass2_limit=unpaced_pass2_limit)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "subset"
        (dest / "Spikes").mkdir(parents=True)
        for r in cohort["trials"]:
            path = corpus_path.parent / r["spikes_file"]
            if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
                raise ValueError("Missing or redirected validation signal")
            shutil.copyfile(path, dest / r["spikes_file"])
        (dest / "iphone_benchmark_bundle.json").write_text(json.dumps(cohort, sort_keys=True))
        dest.rename(output)
    return cohort


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val-only", action="store_true", required=True)
    p.add_argument("--corpus", type=Path, required=True)
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--count", type=int, choices=range(1, 17), default=8)
    choice.add_argument("--unpaced-pass2-limit", type=int, help="Common revision capacity in arrived bins")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    chosen = stage(args.corpus, args.out, args.count, unpaced_pass2_limit=args.unpaced_pass2_limit)
    if args.unpaced_pass2_limit is None:
        print([(r["trial_id"], r["bins"], r["day"]) for r in chosen["trials"]])
        print("Paced seconds", 0.32 * sum((r["bins"] + 15) // 16 for r in chosen["trials"]))
    else:
        print("Unpaced Pass-2 trials", len(chosen["trials"]))
