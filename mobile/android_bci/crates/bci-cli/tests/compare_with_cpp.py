"""Compare C++ and Rust captures from verify_android_parity.py on the same device.

Require exact decoded values and probe bytes. Exclude clock readings, memory
usage, and runtime switches such as the forced Vulkan subgroup size. Counts
refer to primary reports. Repeats and auxiliary runs are checked separately.

With --qwen-reports, supply two standalone JSON reports or two directories
of identically named reports from --incremental-qwen or --live-qwen runs.
The directories can include matching acoustic controls.
"""

import argparse
import filecmp
import json
import math
from collections import Counter
from pathlib import Path

AUXILIARY = {
    "sirloin": ("confla3", "fast_int8"),
    "fettuccine": ("fast_int8",),
    "qwen35": ("repeat",),
    "studio": ("cpu_gate", "paired"),
}
TIMINGS = {"gpu_ms", "encode_ms", "decode_ms", "nbest_ms", "ilme_ms", "lm_ms", "whisper_ms", "total_ms", "live_qwen_ms"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inventory(directory):
    summary = read(directory / "summary.json")
    require(
        summary["split"] == "val" and summary["passed"] and summary["cases"],
        f"Invalid summary at {directory}",
    )
    cases = {}
    for item in summary["cases"]:
        name = item["name"]
        require(name not in ("", ".", "..") and Path(name).name == name, f"Bad case name {name!r}")
        require(item["passed"] and name not in cases and item["pipeline"] in AUXILIARY, f"Bad case {name}")
        provenance = read(directory / name / "provenance.json")
        require(provenance.pop("binary_sha256") == summary["binary_sha256"], f"Binary mismatch in {name}")
        require(provenance["backend"] == summary["backend"], f"Backend mismatch in {name}")
        require(
            provenance["pack_sha256"] == item["pack_sha256"] == summary["pack_sha256"][name],
            f"Pack mismatch in {name}",
        )
        cases[name] = (item["pipeline"], item["val_index_sha256"], provenance)
    return summary["binary_sha256"], summary["backend"], cases


def decoded(value):
    if isinstance(value, list):
        return [decoded(x) for x in value]
    if isinstance(value, dict):
        return {key: decoded(x) for key, x in value.items() if key not in TIMINGS}
    return value


def compare_probes(dirs, pipeline, trials, counts):
    files = [{f.name for f in (d / "probes").glob("*.bin")} for d in dirs]
    require(files[0] and files[0] == files[1], f"Probe inventory differs in {dirs[0].name}")
    for filename in sorted(files[0]):
        a, b = (d / "probes" / filename for d in dirs)
        require(filecmp.cmp(a, b, shallow=False), f"Probe differs at {a.parent.parent.name}/{filename}")
        counts["probes"] += 1
        counts["probe_bytes"] += a.stat().st_size
    if pipeline == "sirloin":
        for i, trial in enumerate(trials):
            winners = (dirs[0] / "probes" / f"trial_{i}_ctc_blank_winner.bin").read_bytes()
            require(len(winners) == trial["num_bins"] and set(winners) <= {0, 1}, "Invalid CTC winner trace")
            counts["ctc_blank_winners"] += len(winners)


def compare(cpp, rust):
    require(cpp.resolve() != rust.resolve(), "Supply different C++ and Rust directories")
    cpp_hash, backend, cases = inventory(cpp)
    rust_hash, other_backend, other_cases = inventory(rust)
    require(cpp_hash != rust_hash, "The two captures used the same executable")
    require(
        backend == other_backend and cases == other_cases,
        "Backend, case inventory, pack, corpus or validation index differs",
    )
    counts = Counter(cases=len(cases))
    for name, (kind, digest, _) in cases.items():
        dirs = [cpp / name, rust / name]
        for run in ("report", *AUXILIARY[kind]):
            a, b = [read(d / f"{run}.json") for d in dirs]
            label = f"{name}/{run}"
            expected_backend = "cpu" if run == "fast_int8" else backend
            for report in (a, b):
                require(
                    report["split"] == "val" and report["val_index_sha256"] == digest,
                    f"Wrong index in {label}",
                )
                require(report["backend"] == expected_backend, f"Wrong backend in {label}")
                require(
                    report.get("vulkan_validation_errors", 0) == 0, f"Vulkan validation errors in {label}"
                )
            keys = ["schema_version", "modes", "policy", "probes_enabled", "fast_int8", "paced", "threads"]
            if kind in ("sirloin", "studio"):
                keys.append("closed_gate_backend")
            if kind == "sirloin":
                keys.append("kv_cache")
            if kind in ("sirloin", "fettuccine"):
                require(a["trials"], f"No trials in {label}")
                keys.append("trials")
                if run == "report":
                    compare_probes(dirs, kind, a["trials"], counts)
                    for trial in a["trials"]:
                        for mode in a["modes"].split(","):
                            row = trial[mode]
                            require(isinstance(row["text"], str), f"Missing text in {label}")
                            counts["transcripts"] += 1
                            counts["token_ids"] += len(row["token_ids"])
            elif kind == "qwen35":
                keys += [
                    "format",
                    "schema",
                    "probability_sha256",
                    "scores",
                    "token_scores",
                    "flat_scores",
                    "flat_token_scores",
                ]
                for prefix in ("", "flat_"):
                    sentences, tokens = a[prefix + "scores"], a[prefix + "token_scores"]
                    require(sentences and len(sentences) == len(tokens), f"Missing Qwen scores in {label}")
                    if run == "report":
                        counts[prefix + "qwen_scores"] += len(sentences)
                        counts[prefix + "qwen_token_scores"] += sum(map(len, tokens))
            elif run == "paired":
                keys += ["sequences", "paired_arrivals", "paired_mismatches", "rescore_enabled"]
                require(
                    a["paired_mismatches"] == 0 and a["paired_arrivals"] > 0,
                    f"Unpaired Studio trace in {label}",
                )
                counts["paired_arrivals"] += a["paired_arrivals"]
            else:
                keys.append("clips")
                if run == "report":
                    counts["studio_clips"] += len(a["clips"])
                    counts["studio_arrivals"] += sum(len(row["arrivals"]) for row in a["clips"])
            for key in keys:
                require(decoded(a[key]) == decoded(b[key]), f"Mismatch in {label}, field {key}")
            if run != "report":
                counts["auxiliary_runs"] += 1
    return {"backend": backend, "split": "val", "passed": True, **counts}


def qwen_values(value, field=""):
    """Preserve timing field names, shapes and counts, ignoring only measurements."""
    if isinstance(value, list):
        return [qwen_values(x, field) for x in value]
    if isinstance(value, dict):
        return {k: qwen_values(v, field if field.endswith("_ms") else k) for k, v in value.items()}
    if field.endswith("_ms"):
        require(type(value) in (int, float) and math.isfinite(value) and value >= 0, f"Invalid {field} measurement")
        return None
    if field in {"vm_hwm_bytes", "vm_rss_bytes", "thermal_headroom", "chunks_over_320ms"}:
        return None
    # Python otherwise treats a JSON false, 0 and 0.0 as equal.
    if isinstance(value, (int, float)):
        require(math.isfinite(value), f"Nonfinite {field}")
        return type(value), value
    return value


def compare_qwen_reports(cpp, rust):
    require(cpp.resolve() != rust.resolve(), "Supply different C++ and Rust captures")
    if cpp.is_dir() and rust.is_dir():
        files = sorted(p.name for p in cpp.glob("*.json"))
        require(files and files == sorted(p.name for p in rust.glob("*.json")), "Report inventory differs")
        pairs = [(cpp / name, rust / name) for name in files]
    else:
        pairs = [(cpp, rust)]
    counts = Counter(reports=len(pairs))
    for left, right in pairs:
        a, b = read(left), read(right)
        require(a["split"] == b["split"] == "val" and a["val_index_sha256"], f"Invalid split in {left}")
        require(a.keys() == b.keys(), f"Different report keys in {left}")
        require(not a.get("vulkan_validation_errors"), f"Validation errors in {left}")
        for key in a:
            require(qwen_values(a[key], key) == qwen_values(b[key], key), f"Mismatch in {left.name}, field {key}")
        if a.get("incremental_qwen") or a.get("live_qwen"):
            counts["enabled_reports"] += 1
        if "incremental_scores" in a:
            require(a["incremental_sentence_max_abs"] <= 1e-5 and a["incremental_token_max_abs"] <= 1e-5,
                    f"Incremental score mismatch in {left}")
            counts["sentences"] += len(a["incremental_scores"])
            counts["tokens"] += sum(map(len, a["incremental_token_scores"]))
            counts["batches"] += len(a["incremental_batches"])
        for clip in a.get("sequences", a.get("clips", [])):
            for row in clip["arrivals"]:
                counts["arrivals"] += 1
                counts["live_scored"] += int("live_qwen_ms" in row)
                counts["incremental_turns"] += int("cache_hit_tokens" in row.get("rescore", {}))
    require(counts["enabled_reports"], "No incremental or live reports")
    return {"split": "val", "passed": True, **counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-only", action="store_true", required=True)
    parser.add_argument("--qwen-reports", action="store_true", help="Compare standalone Qwen, speech or Studio reports")
    parser.add_argument("cpp", type=Path)
    parser.add_argument("rust", type=Path)
    args = parser.parse_args()
    try:
        check = compare_qwen_reports if args.qwen_reports else compare
        print(json.dumps(check(args.cpp, args.rust), indent=2))
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))
