"""Build both APKs, run validation over wireless adb and record an unplugged soak."""

from __future__ import annotations

import argparse
import math
import os
import signal
import subprocess
import sys
import traceback
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import tablet_benchmarks as bench
import tablet_build as build
import tablet_device as device
import tablet_inputs as inputs
from pack_io import read_json, sha256, verify_file, write_json
from parity_metrics import require
from replay_runner import Runner

HERE = Path(__file__).resolve().parent
ERRORS = (ValueError, KeyError, TypeError, IndexError, OSError, subprocess.SubprocessError)


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--bringup", action="store_true", required=True)
    parser.add_argument("--val-only", action="store_true", required=True)
    parser.add_argument("--out", type=Path, required=True, help="Fresh output directory outside the checkout")
    local = parser.add_mutually_exclusive_group()
    local.add_argument("--build-only", action="store_true", help="Cross-build and inspect, without adb or packs")
    local.add_argument("--preflight-only", action="store_true", help="Validate all inputs locally, without adb")
    parser.add_argument("--connect", metavar="HOST:PORT", help="Paired wireless adb address. Unplug external power.")
    parser.add_argument("--fixtures", type=Path, help="Existing 44-case suite. Omit to generate it.")
    parser.add_argument("--sirloin", type=Path, help="Real dual-mode T15 Small")
    parser.add_argument("--studio-pack", type=Path, help="T15 conversation_pack.json or its directory")
    parser.add_argument("--fettuccine", type=Path, help="Real T15 Small")
    parser.add_argument("--fettuccine-corpus", type=Path, help="Optional separate indexed 1,500+ bin validation input")
    parser.add_argument("--qwen08b", type=Path, help="Real Qwen3.5-0.8B-Base W4E8 or W8")
    parser.add_argument("--qwen2b", type=Path, help="Real Qwen3.5-2B-Base W4E8")
    wave = parser.add_argument_group("Optional Wave 4 measurements")
    wave.add_argument(
        "--wave4", action="store_true", help="Enable 120 s per idle arm, both beams at 8, truecase and two prior turns"
    )
    wave.add_argument(
        "--idle-gate-seconds", type=int, metavar="N", help="Paced seconds per matched silence arm (1..3600)"
    )
    wave.add_argument(
        "--pass2-union-beam", type=int, choices=(8, 16), help="Pool Pass-2 and causal candidates at turn end"
    )
    wave.add_argument(
        "--live-escalation-beam", type=int, choices=(5, 8), help="Escalate uncertain live Greedy proposals"
    )
    wave.add_argument(
        "--live-escalation-margin",
        type=float,
        help="Token surprisal threshold in nats for adaptive live replay (default 0.5)",
    )
    wave.add_argument(
        "--truecase", action="store_true", help="Score truecased candidates with period and question suffixes"
    )
    wave.add_argument("--cross-turn-context", type=int, choices=(1, 2), help="Retain preceding same-day decoded turns")
    wave.add_argument(
        "--qwen-4b", dest="qwen4b", type=Path, metavar="PACK", help="Stage an optional real linear 4B W4E8 pack"
    )
    parser.add_argument(
        "--speech-clips",
        default="3",
        metavar="N|all",
        help="First N whole validation trials plus silence. 'all' replays the entire Studio library.",
    )
    args = parser.parse_args(argv)
    if args.idle_gate_seconds is not None and not 1 <= args.idle_gate_seconds <= 3600:
        parser.error("Expected --idle-gate-seconds in 1..3600")
    if args.wave4:
        args.idle_gate_seconds = args.idle_gate_seconds or 120
        args.pass2_union_beam = args.pass2_union_beam or 8
        args.live_escalation_beam = args.live_escalation_beam or 8
        args.truecase = True
        args.cross_turn_context = args.cross_turn_context or 2
    if args.live_escalation_margin is not None:
        if (
            not args.live_escalation_beam
            or not math.isfinite(args.live_escalation_margin)
            or args.live_escalation_margin < 0
        ):
            parser.error("Use a finite nonnegative --live-escalation-margin with --live-escalation-beam or --wave4")
    elif args.live_escalation_beam:
        args.live_escalation_margin = bench.SMOKE_ESCALATION_MARGIN
    if args.speech_clips != "all" and not (args.speech_clips.isdecimal() and int(args.speech_clips) > 0):
        parser.error("Expected --speech-clips N or all")
    if not args.build_only:
        for key in ("sirloin", "studio_pack", "fettuccine", "qwen08b", "qwen2b"):
            if not getattr(args, key):
                parser.error(f"Missing --{key.replace('_', '-')}")
    if not (args.build_only or args.preflight_only or args.connect):
        parser.error("Use --connect HOST:PORT after disconnecting external power")
    args.out = args.out.expanduser().resolve()
    if args.out.is_relative_to(HERE.parents[2]) or args.out.exists():
        parser.error("Choose a new directory outside the checkout. It will contain private validation data.")
    return args


class Journal:
    def __init__(self, out):
        self.out = out
        self.report = {
            "split": "val",
            "status": "running",
            "steps": {},
            "failures": [],
            "manual_pending": ["microSD SAF persistence", "screen-off service", "device-loss recovery"],
        }

    def save(self):
        temp = self.out / ".summary.tmp"
        write_json(temp, self.report)
        temp.replace(self.out / "summary.json")

    def start(self, name):
        print(f"Running {name}", flush=True)
        self.report["current"] = name
        self.save()

    def finish(self, name, result, issues=()):
        self.report["steps"][name] = {"passed": not issues, **result}
        self.report["failures"].extend(f"{name}: {issue}" for issue in issues)
        print(f"{'FAIL' if issues else 'PASS'} {name} {' '.join(issues)}", flush=True)
        self.save()

    def failed(self, name, exc):
        with (self.out / "errors.log").open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)
        self.finish(name, {}, [str(exc)])


def parity(args, fixtures, runner, journal, gpu):
    modes = (
        [("cpu", "cpu", [])]
        + [("vulkan" if mode == "default" else mode, "vulkan", flags) for mode, flags in bench.variants(gpu)]
        + [("virtual16", "vulkan", ["--force-virtual-subgroup16"])]
    )
    journal.report["unsupported"] = sorted({"fp16", "coopmat"} - {mode for mode, _, _ in modes})
    for mode, backend, flags in modes:
        name = "parity-" + mode
        journal.start(name)
        directory = args.out / name
        try:
            build.run_logged(
                [
                    sys.executable,
                    HERE / "verify_android_parity.py",
                    "--val-only",
                    "--fixtures",
                    fixtures,
                    "--replay",
                    runner.replay,
                    "--out",
                    directory,
                    "--backend",
                    backend,
                    "--threads",
                    "4",
                    "--self-test",
                    "--adb",
                    runner.adb[0],
                    "--adb-serial",
                    args.connect,
                    *flags,
                ],
                args.out / f"{name}.log",
            )
            result = read_json(directory / "summary.json")
            require(
                result["split"] == "val"
                and result["self_test"]
                and result["passed"]
                and result["backend"] == backend
                and result["binary_sha256"] == runner.binary_sha256
                and result["runtime"]["threads"] == 4
                and all(row["passed"] for row in result["cases"])
                and Counter(row["pipeline"] for row in result["cases"]) == inputs.FIXTURE_COUNTS,
                "Incomplete or failing parity suite",
            )
            journal.finish(name, {"cases": len(result["cases"]), "runtime": result["runtime"]})
        except ERRORS as exc:
            journal.failed(name, exc)


def benchmark(args, runner, journal, packs, inventory, gpu):
    folder = args.out / "benchmarks"
    folder.mkdir()
    data = args.out / "inputs"
    target = runner.remote / "inputs"
    journal.start("stage")
    for filename, digest in inventory["files"].items():
        verify_file(data / filename, digest)
    runner._push(data, [data / filename for filename in inventory["files"]], target)
    remote = {key: runner._pack(*pack) for key, pack in packs.items()}
    journal.finish("stage", {"packs": list(remote)})
    journal.start("drafting")
    device.unplugged(runner.adb)
    try:
        result = bench.drafting(
            runner, remote["sirloin"], target / "draft.json", folder / "drafting", inventory["val_index_sha256"]
        )
        device.unplugged(runner.adb)
        journal.finish("drafting", result)
    except ERRORS as exc:
        journal.failed("drafting", exc)
    for name, flags in bench.jobs(remote, target, gpu, **inventory.get("wave4", {})):
        journal.start(name)
        # Do not run the next test on external power, even after a failed arm.
        before = device.unplugged(runner.adb)
        try:
            power_folder = folder
            if name in bench.IDLE_ARMS:
                power_folder = folder / name
                power_folder.mkdir()
            with (
                device.monitor(runner.adb, runner.executable, power_folder)
                if "--soak-seconds" in flags
                else nullcontext()
            ):
                report = runner._run(flags, folder / (name + ".json"))
            after = device.unplugged(runner.adb)
            measures = bench.inspect(name, flags, report, folder, inventory)
            journal.finish(
                name, {**measures, "battery_before": before, "battery_after": after}, bench.failures(measures)
            )
        except ERRORS as exc:
            journal.failed(name, exc)
        if name == bench.IDLE_ARMS[-1]:
            journal.start("idle-comparison")
            try:
                summary = bench.idle_comparison(journal.report["steps"])
                write_json(folder / "idle-comparison.json", summary)
                issues = [] if summary["verified"] else ["One or more idle controls failed or lack charge data"]
                journal.finish("idle-comparison", summary, issues)
            except ERRORS as exc:
                journal.failed("idle-comparison", exc)


def execute(args, journal):
    out = args.out
    if not args.build_only:
        journal.start("inputs")
        packs, inventory = inputs.prepare(args, out / "inputs")
        write_json(out / "validation.json", inventory)
        fixtures = args.fixtures.resolve(strict=True) if args.fixtures else out / "fixtures"
        if not args.fixtures:
            build.run_logged(
                [sys.executable, HERE / "make_android_fixtures.py", "--val-only", "--out", fixtures],
                out / "fixtures.log",
            )
        archive = inputs.fixture_archive(fixtures, out)
        journal.finish(
            "inputs",
            {
                "fixture_index_sha256": sha256(fixtures / "fixtures.json"),
                "models": inventory["models"],
                "speech_count": inventory["speech_count"],
                **({"wave4": inventory["wave4"]} if "wave4" in inventory else {}),
            },
        )
        if args.preflight_only:
            return "preflight-only"
    journal.start("build")
    binary = build.build(out / "build")
    journal.finish("build", read_json(out / "build/artifacts.json"))
    if args.build_only:
        return "build-only"
    journal.start("device")
    adb = os.environ.get("ADB", "adb")
    selected = device.connect(adb, args.connect)
    runner = Runner(
        binary, "vulkan", val_only=True, adb=adb, serial=args.connect, runtime={"threads": 4}, log=out / "adb.log"
    )
    with device.screen_awake(selected, out), runner.session():
        state = device.probe(selected, runner, out)
        gpu = state["gpu"]
        journal.finish("device", state)
        journal.start("instrumentation")
        try:
            counts = build.install_and_test(selected, args.connect, out / "build", archive)
            journal.finish("instrumentation", counts)
        except ERRORS as exc:
            journal.failed("instrumentation", exc)
        parity(args, fixtures, runner, journal, gpu)
        benchmark(args, runner, journal, packs, inventory, gpu)
    return "automated-checks-passed"


def main(argv=None):
    args = parse(argv)
    os.umask(0o077)
    args.out.mkdir(parents=True)
    journal = Journal(args.out)

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    try:
        result = execute(args, journal)
        journal.report["status"] = "failed" if journal.report["failures"] else result
    except KeyboardInterrupt:
        journal.report["status"] = "interrupted"
        return 130
    except Exception as exc:  # noqa: BLE001 - preserve any unexpected failure in the final run journal.
        journal.failed(journal.report.get("current", "startup"), exc)
        journal.report["status"] = "failed"
    finally:
        journal.report.pop("current", None)
        journal.save()
        print(f"{journal.report['status']} — {args.out / 'summary.json'}", flush=True)
    return int(bool(journal.report["failures"]))


if __name__ == "__main__":
    sys.exit(main())
