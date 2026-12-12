#!/usr/bin/env python3
"""Pair two validation replays and export aggregate measurements only.

Model storage is the logical size of the files an uncompiled bundle needs.
Peak footprint is the OS process ledger in decimal MB. These are different
measurements, especially when the driver maps weight pages from a file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

PERCENTILES = ("p50", "p95", "p99")
IDENTITY = ("checkpoint_sha256", "val_index_sha256", "is_architecture_stub", "d_model", "n_layers", "n_heads")
PROTOCOL = ("policy", "max_tokens", "final_flush_bins", "pacing_mode", "device_model", "os")
FILES = ("bundle_manifest.json", "tokenizer_meta.json", "sink_states.npz", "day_affines.bin")


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            sha.update(block)
    return sha.hexdigest()


def sizes(root, report):
    manifest = json.loads((root / FILES[0]).read_text())
    if manifest["split"] != "val" or any(
        report[k] != manifest[k] for k in (*IDENTITY, "arch_variant", "quant", "attn_impl")
    ):
        raise ValueError("Report does not match the validation bundle")
    paths = [root / name for name in FILES]
    weights = []
    packages = {entry["package"] for entry in manifest["functions"].values()}
    for name in sorted(packages):
        if name not in ("CausalV2dEncoder.mlpackage", "WhisperV2dDecoder.mlpackage"):
            raise ValueError("Invalid package name")
        package = root / name
        if not package.is_dir():
            raise ValueError("Compare source packages before device compilation")
        entries = [p for p in package.rglob("*") if p.is_file() and not p.name.startswith(".")]
        paths.extend(entries)
        weights.extend(p for p in entries if p.name == "weight.bin")
    if "metal" in manifest:
        metal = manifest["metal"]
        packed = root / "metal_weights.bin"
        if (
            digest(packed) != metal["weight_sha256"]
            or metal["weight_sha256"] != report["kernels"]["weight_sha256"]
            or packed.stat().st_size != metal["weight_bytes"]
        ):
            raise ValueError("Incorrect packed weights")
        for path in paths[1:4]:
            if digest(path) != metal["sidecar_sha256"][path.name]:
                raise ValueError("Incorrect sidecar")
        paths.append(packed)
        weights.append(packed)
    if not weights:
        raise ValueError("No weights in bundle")
    return {
        "bundle_bytes": sum(p.stat().st_size for p in paths),
        "weight_blob_bytes": sum(p.stat().st_size for p in weights),
    }


def validate(report):
    if report.get("split") != "val" or report.get("completed") is not True or not report.get("trials"):
        raise ValueError("A completed validation report is required")
    rows = report["trials"]
    index = {(r["mode"], r["trial"]): r for r in rows}
    if len(rows) != len(index):
        raise ValueError("Duplicate validation rows")
    if set(report["modes"]) != {r["mode"] for r in rows}:
        raise ValueError("Invalid replay modes")
    for mode, summary in report["modes"].items():
        for key in ("reference_words", "word_edits"):
            if sum(r[key] for r in rows if r["mode"] == mode) != summary[key]:
                raise ValueError("Inconsistent edit totals")
    return index


def summary(report):
    out = {
        k: report[k]
        for k in (
            "quant",
            "arch_variant",
            "compute_units",
            "initial_thermal_state",
            "max_thermal_state",
            "low_power_mode",
            "chunks_over_320ms",
            "live_chunks_measured",
            "run_peak_phys_footprint_mb",
            "process_peak_phys_footprint_mb",
        )
    }
    out["latency_ms"] = {k: v for k, v in report["latency_ms"].items() if v["count"]}
    if "kernels" in report:
        out["kernels"] = report["kernels"]
    if "task_work" in report:
        out["task_work"] = report["task_work"]
    if not report["is_architecture_stub"]:
        out["modes"] = report["modes"]
    return out


def paired_edits(before, after, keys, *, draws=10_000, seed=42):
    """Describe after-minus-before changes, resampling intact recording days.

    Each replicate pools edits and reference words over the sampled days.
    The interval is descriptive for this validation replay, never a
    non-inferiority test. A single day gives no estimate of between-day spread.
    """
    daily = defaultdict(lambda: [0, 0])
    better = worse = 0
    for i in keys:
        delta = after[i]["word_edits"] - before[i]["word_edits"]
        better += delta < 0
        worse += delta > 0
        day = daily[before[i]["day"]]
        day[0] += delta
        day[1] += before[i]["reference_words"]
    totals = [daily[day] for day in sorted(daily)]
    words = sum(n for _, n in totals)
    delta = sum(d for d, _ in totals)
    result = {
        "days": len(totals),
        "fewer_edits": better,
        "same_edits": len(keys) - better - worse,
        "more_edits": worse,
        "word_edit_delta": delta,
        "wer_delta_pp": 100 * delta / words if words else None,
    }
    if len(totals) >= 2 and all(n > 0 for _, n in totals):
        rng = random.Random(seed)
        changes = []
        for _ in range(draws):
            sample = rng.choices(totals, k=len(totals))
            changes.append(100 * sum(d for d, _ in sample) / sum(n for _, n in sample))
        changes.sort()
        result.update(
            day_bootstrap_draws=draws,
            seed=seed,
            wer_delta_pp_95pct=[changes[(draws - 1) // 40], changes[draws - 1 - draws // 40]],
        )
    return result


def compare(before, after):
    a, b = validate(before), validate(after)
    if any(before[k] != after[k] for k in IDENTITY + PROTOCOL) or list(a) != list(b):
        raise ValueError("Different checkpoints, validation cohorts or benchmark settings")
    if any(
        a[i][k] != b[i][k]
        for i in a
        for k in ("bins", "day", "reference", "reference_words", "revision_fallback")
    ):
        raise ValueError("Unpaired trial windows or references")
    result = {key: before[key] for key in IDENTITY + PROTOCOL}
    result["trials"] = {}
    for mode in before["modes"]:
        keys = [key for key in a if key[0] == mode]
        result["trials"][mode] = {
            "count": len(keys),
            "identical_ids": sum(a[k]["ids"] == b[k]["ids"] for k in keys),
            "identical_text": sum(a[k]["text"] == b[k]["text"] for k in keys),
        }
        if not before["is_architecture_stub"]:
            result["trials"][mode].update(paired_edits(a, b, keys))
    result.update(before=summary(before), after=summary(after))
    result["latency_ratio_before_over_after"] = {}
    for key, start in result["before"]["latency_ms"].items():
        end = result["after"]["latency_ms"].get(key)
        if not end:
            continue
        if key.startswith("full_chunk") and end["count"] != start["count"]:
            raise ValueError("Different live chunk sample counts")
        result["latency_ratio_before_over_after"][key] = {
            p: start[p] / end[p] for p in PERCENTILES if end[p] > 0
        }
    return result


def compare_probes(baseline, candidate, before, after, vocab):
    """Check paired, forced decoder contexts separately from streaming WER."""
    import numpy as np

    def index(root, report):
        files = [root / "probe.json"] if (root / "probe.json").is_file() else root.glob("trial_*/probe.json")
        result = {}
        expected = {row["trial"]: row for row in report["trials"]}
        for path in files:
            meta = json.loads(path.read_bytes())
            trial = meta["trial"]
            keys = ("is_architecture_stub", "checkpoint_sha256", "val_index_sha256", "quant", "arch_variant")
            if (
                meta["split"] != "val"
                or any(report[k] != meta[k] for k in keys)
                or trial not in expected
                or trial in result
                or meta["day"] != expected[trial]["day"]
                or meta["bins"] != expected[trial]["bins"] + report["final_flush_bins"]
                or meta["max_tokens"] != report["max_tokens"]
            ):
                raise ValueError("Expected full validation endpoints from the measured model")
            result[trial] = meta, path.parent
        if not result or result.keys() != expected.keys():
            raise ValueError("Missing validation endpoints")
        return result

    a, b = index(baseline, before), index(candidate, after)
    if a.keys() != b.keys():
        raise ValueError("Unpaired validation endpoints")
    counts = {k: 0 for k in ("1", "3")}
    total = matches = 0
    max_error = squares = max_blank = blank_squares = 0.0
    blank_frames = threshold_changes = 0
    min_cosine = 1.0

    def load(folder, name, count):
        path = folder / (name + ".f32")
        if path.stat().st_size != count * 4:
            raise ValueError("Wrong probe length")
        data = np.fromfile(path, "<f4").astype(np.float64)
        if not np.isfinite(data).all():
            raise ValueError("Nonfinite probe")
        return data

    for trial in sorted(a):
        (old, left), (new, right) = a[trial], b[trial]
        if (
            any(old[k] != new[k] for k in ("day", "bins", "prefix", "tokens", "parents"))
            or old["parents"] != [[0, 0, 0], [2, 0, 2]]
            or list(map(len, old["tokens"])) != [3, 3]
        ):
            raise ValueError("Probe decoding contexts differ")
        x, y = (load(p, "logits", 7 * vocab).reshape(7, vocab) for p in (left, right))
        delta = x - y
        matches += int((x.argmax(1) == y.argmax(1)).sum())
        total += x.size
        max_error = max(max_error, float(np.max(np.abs(delta))))
        squares += float(np.sum(delta**2))
        scale = float((np.sum(x**2) * np.sum(y**2)) ** 0.5)
        cosine = float(np.sum(x * y)) / scale if scale else float(np.array_equal(x, y))
        min_cosine = min(min_cosine, max(-1.0, cosine))
        p, q = (load(folder, "blank", old["bins"]) for folder in (left, right))
        if np.any((p < 0) | (p > 1) | (q < 0) | (q > 1)):
            raise ValueError("Invalid CTC blank probabilities")
        max_blank = max(max_blank, float(np.max(np.abs(p - q))))
        blank_frames += p.size
        blank_squares += float(np.sum((p - q) ** 2))
        # A diagnostic cutoff only. An autonomous turn detector generally
        # uses history and duration in addition to a frame threshold.
        threshold_changes += int(np.sum((p >= 0.5) != (q >= 0.5)))
        for beam in counts:
            counts[beam] += old["beam_ids"][beam] == new["beam_ids"][beam]
    return {
        "endpoints": len(a),
        "logits_compared": total,
        "rows": 7 * len(a),
        "identical_argmax": matches,
        "max_logit_abs": max_error,
        "logit_rmse": (squares / total) ** 0.5,
        "min_endpoint_logit_cosine": min_cosine,
        "max_ctc_blank_abs": max_blank,
        "ctc_blank_frames": blank_frames,
        "ctc_blank_rmse": (blank_squares / blank_frames) ** 0.5,
        "ctc_blank_disagreements_at_0_5": threshold_changes,
        "greedy_ids_equal": counts["1"],
        "beam3_ids_equal": counts["3"],
    }


def paired_reports(before, after, before_pack, after_pack, before_probes=None, after_probes=None):
    old, new = [json.loads(path.read_bytes()) for path in (before, after)]
    result = compare(old, new)
    for key, path, pack, report in (("before", before, before_pack, old), ("after", after, after_pack, new)):
        result[key].update(sizes(pack, report), report_sha256=digest(path))
    if before_probes or after_probes:
        vocabs = {json.loads((p / FILES[0]).read_bytes())["vocab_size"] for p in (before_pack, after_pack)}
        if not before_probes or not after_probes or len(vocabs) != 1:
            raise ValueError("Supply two probe directories with the same vocabulary size")
        result["forced_contexts"] = compare_probes(before_probes, after_probes, old, new, vocabs.pop())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-only", action="store_true", required=True)
    for option in ("before", "after", "before-pack", "after-pack", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--before-probes", type=Path)
    parser.add_argument("--after-probes", type=Path)
    args = parser.parse_args()
    result = paired_reports(
        args.before, args.after, args.before_pack, args.after_pack, args.before_probes, args.after_probes
    )
    with args.out.open("x") as file:
        json.dump(result, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
