#!/usr/bin/env python3
"""Compare bci_replay_rs outputs with validation-only PyTorch references.

    python verify_android_parity.py --val-only --backend cpu \
        --fixtures /tmp/bci-fixtures --out /tmp/bci-cpu
    python verify_android_parity.py --val-only --backend vulkan --replay /tmp/bci_replay_rs \
        --sirloin PACK --checkpoint-dir RUN --corpus CORPUS.json --out REPORT_DIR

Use --golden instead of --checkpoint-dir for a previously generated reference.
For existing iPhone Qwen BF16 files, use --qwen35 PACK with --corpus
soup3_nbest_b16_val.json and --golden rawLower.json (or either other format).
--check-reports rechecks a local capture without executing the binary. Every
speech case requires all binary probes, even for a single validation trial.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_io import check_hash, read_json, sha256, write_json
from parity_metrics import full_validation, require
from replay_cases import KV_MODES, PIPELINES, load_case, load_cases
from replay_runner import FEATURE_FLAGS, Runner, check_reports


def inputs(args, temporary):
    if args.fixtures:
        require(
            not any((args.corpus, args.golden, args.checkpoint, args.kv_cache, args.adapter, args.studio_pack)),
            "Do not mix a fixture index with direct corpus options",
        )
        return load_cases(args.fixtures, only=args.only, names=args.case, val_only=args.val_only)
    require(not args.only and not args.case, "Select --only or --case with a fixture index")
    if args.studio_pack:
        require(args.sirloin and not args.corpus, "--studio-pack requires --sirloin and supplies its own corpus")
        pipeline, pack, corpus = "studio", args.sirloin, args.studio_pack
    else:
        pipeline = next(p for p in ("sirloin", "fettuccine", "qwen35") if getattr(args, p))
        pack, corpus = getattr(args, pipeline), args.corpus
        require(corpus is not None, "Supply --corpus for direct replay")
    require(not (args.golden and args.checkpoint), "Supply either --golden or --checkpoint-dir")
    require(
        not args.adapter or (args.checkpoint and pipeline == "fettuccine"), "--adapter requires a FETTUCCINE checkpoint"
    )
    pack = pack.resolve()
    corpus = corpus.resolve()
    golden = args.golden
    if pipeline == "qwen35" and corpus.name == "soup3_nbest_b16_val.json":
        from validation_reference import iphone_qwen_reference

        corpus, golden = iphone_qwen_reference(pack, corpus, golden, temporary, val_only=args.val_only)
    elif not args.golden:
        require(
            args.checkpoint is not None or args.allow_pack_self_reference,
            "Supply --golden, --checkpoint-dir or explicitly --allow-pack-self-reference",
        )
        from validation_reference import prepare_reference

        corpus, golden = prepare_reference(
            pipeline,
            pack,
            corpus,
            args.checkpoint,
            temporary,
            val_only=args.val_only,
            adapter=args.adapter,
            kv_cache=args.kv_cache,
            allow_pack_self_reference=args.allow_pack_self_reference,
        )
    return [
        load_case(pipeline, pipeline, pack, corpus, golden.resolve(), kv_cache=args.kv_cache, val_only=args.val_only)
    ]


def run(cases, args):
    require(args.val_only and cases, "Expected nonempty --val-only input")
    runtime = {field: True for field in FEATURE_FLAGS if getattr(args, field, False)}
    require(not runtime or args.backend == "vulkan", "Vulkan switches require --backend vulkan")
    if getattr(args, "threads", None) is not None:
        runtime["threads"] = args.threads
    require(not args.check_reports or not (args.adb_serial or args.self_test), "Offline checks cannot run adb")
    for case in cases:
        require(
            case.reference_source != "pack_self_reference" or args.allow_pack_self_reference,
            "Pack-derived oracle requires --allow-pack-self-reference",
        )
        if args.require_full_validation:
            full_validation(case)
    if args.studio_qwen35:
        require(any(c.pipeline == "studio" for c in cases), "The turn-end LM requires a Studio case")
    output = args.out
    report = output if output.suffix == ".json" else output / "summary.json"
    artifacts = report.with_suffix(".reports") if output.suffix == ".json" else output
    require(not report.exists(), f"Choose a new report location, {report} already exists")
    report.parent.mkdir(parents=True, exist_ok=True)
    sources = sorted({case.reference_source for case in cases})
    summary = {
        "split": "val",
        "backend": args.backend,
        "passed": False,
        "cases": [],
        "require_full_validation": args.require_full_validation,
        "reference_source": sources[0] if len(sources) == 1 else sources,
        "pack_sha256": {case.name: case.pack_sha256 for case in cases},
        "binary_sha256": None,
        "runtime": runtime,
    }
    if not args.check_reports:
        artifacts.mkdir(parents=True, exist_ok=True)
        target = Path(__file__).resolve().parents[1] / "target"
        if args.adb_serial:
            target /= "aarch64-linux-android"
        binary = args.replay or target / "release/bci_replay_rs"
        runner = Runner(binary, args.backend, val_only=args.val_only, adb=args.adb,
                        serial=args.adb_serial, runtime=runtime)
        summary["binary_sha256"] = runner.binary_sha256
        session = runner.session()
    else:
        artifacts = args.check_reports
        session = nullcontext()
    with session:
        if args.self_test:
            runner.self_test(artifacts)
            summary["self_test"] = True
        for case in cases:
            directory = artifacts / case.name
            row = {
                "name": case.name,
                "pipeline": case.pipeline,
                "passed": False,
                "val_index_sha256": case.corpus["val_index_sha256"],
                "is_architecture_stub": case.synthetic,
                "reference_source": case.reference_source,
                "pack_sha256": case.pack_sha256,
                "weight_sha256": (
                    case.manifest.get("metal", case.manifest).get("weight_sha256") or case.manifest.get("weightSHA256")
                ),
            }
            try:
                if not args.check_reports:
                    runner.run(case, directory, timing=args.with_timing, qwen=args.studio_qwen35)
                identity = read_json(directory / "provenance.json")
                digest = check_hash(identity.get("binary_sha256"), "replay binary SHA-256")
                if summary["binary_sha256"] is None:
                    summary["binary_sha256"] = digest
                require(summary["binary_sha256"] == digest, "Mixed replay binary hashes")
                require(
                    identity.get("backend") == args.backend
                    and identity.get("pack_sha256") == row["pack_sha256"]
                    and identity.get("corpus_sha256") == sha256(case.path)
                    and identity.get("reference_source") == case.reference_source,
                    "Capture provenance mismatch",
                )
                row["binary_sha256"] = digest
                if case.pipeline == "studio" and args.studio_qwen35:
                    lm_hash = sha256(args.studio_qwen35 / "qwen35_manifest.json")
                    require(identity.get("studio_qwen35_sha256") == lm_hash, "Wrong Studio LM pack")
                    row["studio_qwen35_sha256"] = lm_hash
                full = args.require_full_validation or (
                    case.pipeline == "studio" and not case.synthetic and len(case.corpus["clips"]) == 771
                )
                row["metrics"] = check_reports(
                    case, directory, args.backend, timing=args.with_timing, full=full,
                    rescore=bool(args.studio_qwen35), runtime=runtime
                )
                row["passed"] = True
                print(f"PASS {case.name}", flush=True)
            except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.CalledProcessError) as exc:
                row["error"] = str(exc)
                print(f"FAIL {case.name} — {exc}", file=sys.stderr, flush=True)
            summary["cases"].append(row)
    passed = sum(row["passed"] for row in summary["cases"])
    summary["passed"] = passed == len(cases)
    write_json(report, summary)
    print(f"{passed}/{len(cases)} {args.backend} cases passed. Report at {report}")
    return summary


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--val-only", action="store_true", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixtures", type=Path, help="Fixture root or fixtures.json")
    for name in ("sirloin", "fettuccine", "qwen35"):
        source.add_argument("--" + name, type=Path, metavar="PACK")
    p.add_argument("--studio-pack", type=Path, help="conversation_pack.json for --sirloin")
    p.add_argument("--studio-qwen35", type=Path, help="Optional validation-bound turn-end LM pack")
    p.add_argument("--only", nargs="+", choices=PIPELINES)
    p.add_argument("--case", action="append", help="Exact case name to select, repeatable")
    p.add_argument("--corpus", type=Path)
    p.add_argument("--golden", type=Path)
    p.add_argument(
        "--checkpoint-dir",
        "--checkpoint",
        dest="checkpoint",
        type=Path,
        help="Local validation checkpoint for an independent PyTorch reference",
    )
    p.add_argument(
        "--allow-pack-self-reference",
        action="store_true",
        help="Explicitly permit a non-independent speech oracle reconstructed from the tested pack",
    )
    p.add_argument("--adapter", type=Path)
    p.add_argument("--kv-cache", choices=KV_MODES)
    p.add_argument("--backend", choices=("cpu", "vulkan"), default="cpu")
    p.add_argument("--threads", type=int, choices=range(1, 5))
    for field, option in FEATURE_FLAGS.items():
        p.add_argument(option, dest=field, action="store_true")
    execution = p.add_mutually_exclusive_group()
    execution.add_argument(
        "--replay",
        "--binary",
        "--bci-replay",
        type=Path,
        help="Override the release bci_replay_rs binary (Android arm64 with --adb-serial)",
    )
    execution.add_argument("--check-reports", type=Path, help="Recheck previously collected reports and probes")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--with-timing", action="store_true", help="Also collect unpaced and 320 ms streaming replays")
    p.add_argument(
        "--require-full-validation",
        action="store_true",
        help="Require full validation (T15 713, T12 440, Qwen 713, Studio 771 clips plus 1,076 paired arrivals)",
    )
    p.add_argument("--out", "--report", type=Path, required=True, help="Output directory or summary JSON path")
    p.add_argument("--adb", default="adb")
    p.add_argument("--adb-serial", help="Run on this adb device and pull reports and binary probes")
    return p


def main():
    p = parser()
    args = p.parse_args()
    try:
        with tempfile.TemporaryDirectory(prefix="bci-val-") as tmp:
            cases = inputs(args, Path(tmp))
            summary = run(cases, args)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        p.error(str(exc))
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
