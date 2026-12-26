"""Launch bci_replay_rs locally or on a selected USB / wireless adb device."""

from __future__ import annotations

import math
import secrets
import shlex
import subprocess
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

import numpy as np
from pack_io import read_json, sha256, validation, write_json
from parity_metrics import evaluate, require, speech_modes, studio
from replay_cases import load_pack

REMOTE = PurePosixPath("/data/local/tmp/bci_verify")


def command(case, pack, corpus, *, paired=False, language=None, variant=None):
    args = []
    if case.pipeline == "studio":
        args += ["--sirloin", pack, "--studio-pack", corpus, "--modes", "greedy", "--policy", "confla3"]
        if variant == "cpu_gate":
            args += ["--closed-gate-backend", "cpu"]
        if paired:
            args += ["--paired-arrivals"]
        if language:
            args += ["--qwen35", language]
    else:
        args += ["--" + case.pipeline, pack, "--corpus", corpus]
        if case.speech:
            modes = ("greedy",) if variant in ("confla3", "fast_int8") else speech_modes(case.pipeline, case.manifest)
            args += ["--modes", ",".join(modes)]
            if variant == "confla3":
                args += ["--policy", "confla3"]
            elif variant == "fast_int8":
                args += ["--fast-int8"]
    if variant:
        # Disable both future and ILME work, including between paced arrivals.
        # The primary --probe-out replay still checks every perturbation.
        args += ["--no-probes"]
    if case.kv_cache:
        args += ["--kv-cache", case.kv_cache]
    return args


FEATURE_FLAGS = {
    "fp16_activations": "--fp16-activations",
    "enable_coopmat": "--coopmat",
    "force_virtual_subgroup16": "--force-virtual-subgroup16",
}


def runtime_flags(backend, requested):
    """Keep Vulkan switches out of the verifier's CPU fast-int8 controls."""
    flags = []
    if "threads" in requested:
        flags += ["--threads", str(requested["threads"])]
    if backend == "vulkan":
        flags += [option for field, option in FEATURE_FLAGS.items() if requested.get(field)]
    return flags


def check_runtime(report, backend, requested):
    for field, expected in requested.items():
        if field in FEATURE_FLAGS and backend == "cpu":
            expected = False
        require(type(report.get(field)) is type(expected) and report[field] == expected, f"Wrong {field} setting")


class Runner:
    def __init__(self, replay, backend, *, val_only, adb="adb", serial=None, runtime=None, log=None):
        require(val_only and backend in ("cpu", "vulkan"), "Expected --val-only and a valid backend")
        self.replay = Path(replay).expanduser().resolve(strict=True)
        self.binary_sha256 = sha256(self.replay)
        self.backend = backend
        self.runtime = runtime or {}
        self.log = log
        self.adb = [adb, "-s", serial] if serial else None
        self.remote = REMOTE / ("run-" + secrets.token_hex(8)) if serial else None
        self.executable = self.remote / "bci_replay_rs" if self.remote else self.replay
        self.packs = {}

    def _adb(self, *args):
        command = [*self.adb, *map(str, args)]
        if self.log is None:
            subprocess.run(command, check=True)
        else:
            with self.log.open("a", encoding="utf-8") as stream:
                print("$", shlex.join(command), file=stream, flush=True)
                subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT)

    def _shell(self, *args):
        self._adb("shell", shlex.join(list(map(str, args))))

    @contextmanager
    def session(self):
        if not self.remote:
            yield
            return
        self._shell("mkdir", "-p", REMOTE)
        self._shell("mkdir", self.remote)
        try:
            self._shell("chmod", "700", self.remote)
            self._adb("push", self.replay, self.executable)
            self._shell("chmod", "700", self.executable)
            yield
        finally:
            # This directory was created exclusively for this run. Never
            # clear the common staging directory or other concurrent runs.
            self._shell("rm", "-rf", self.remote)

    def _push(self, root, files, destination):
        folders = set()
        for path in files:
            target = destination / path.relative_to(root)
            if target.parent not in folders:
                self._shell("mkdir", "-p", target.parent)
                folders.add(target.parent)
            self._adb("push", path, target)

    def _pack(self, pack, files):
        if not self.remote:
            return pack
        if pack not in self.packs:
            target = self.remote / f"pack-{len(self.packs)}"
            self._push(pack, files, target)
            self.packs[pack] = target
        return self.packs[pack]

    def _run(self, args, out, *, probes=None, backend=None):
        backend = backend or self.backend
        require(not out.exists() and (probes is None or not probes.exists()), f"Output already exists at {out}")
        directory = self.remote / out.parent.name if self.remote else out.parent
        report = directory / out.name
        argv = [self.executable, "--val-only", "--backend", backend,
                *runtime_flags(backend, self.runtime), *args, "--out", report]
        if probes is not None:
            argv += ["--probe-out", directory / probes.name]
        if self.remote:
            self._shell("mkdir", "-p", directory)
            self._shell(*argv)
            self._adb("pull", report, out)
            if probes is not None:
                self._adb("pull", directory / probes.name, probes)
        else:
            subprocess.run(list(map(str, argv)), check=True)
        result = read_json(out)
        require(
            isinstance(result, dict)
            and result
            and result.get("ok", True) is True
            and result.get("passed", True) is True,
            f"Native replay failed in {out}",
        )
        require(result.get("backend") == backend, "Native backend differs from requested backend")
        check_runtime(result, backend, self.runtime)
        return result

    def self_test(self, output):
        folder = output / "self-test"
        folder.mkdir()
        result = self._run(["--self-test"], folder / "report.json")
        require(
            result.get("split") == "val" and result.get("self_test") is True and result.get("passed") is True,
            "Missing native self-test confirmation",
        )
        return result

    def run(self, case, directory, *, timing=False, qwen=None):
        directory.mkdir()
        identity = {
            "binary_sha256": self.binary_sha256,
            "pack_sha256": case.pack_sha256,
            "corpus_sha256": sha256(case.path),
            "backend": self.backend,
            "reference_source": case.reference_source,
            "runtime": self.runtime,
        }
        pack = self._pack(case.pack, case.pack_files)
        corpus = case.path
        if self.remote:
            data = self.remote / case.name / "input"
            self._push(case.path.parent, case.inputs, data)
            corpus = data / case.path.name
        language = None
        if qwen and case.pipeline == "studio":
            _, files = load_pack("qwen35", qwen, validation(case.corpus), val_only=True)
            language = self._pack(qwen, files)
            identity["studio_qwen35_sha256"] = sha256(files[0])
        write_json(directory / "provenance.json", identity)
        args = command(case, pack, corpus, language=language)
        self._run(args, directory / "report.json", probes=directory / "probes" if case.speech else None)
        if case.pipeline == "qwen35":
            self._run(args, directory / "repeat.json")
        if case.pipeline == "studio" and "sequences" in case.golden:
            self._run(command(case, pack, corpus, paired=True, language=language), directory / "paired.json")
        for variant in variants(case.pipeline):
            alternate = command(case, pack, corpus, language=language, variant=variant)
            self._run(alternate, directory / (variant + ".json"), backend="cpu" if variant == "fast_int8" else None)
        if timing and case.pipeline in ("sirloin", "studio"):
            timed = command(case, pack, corpus, language=language, variant="timing")
            self._run(timed, directory / "unpaced.json")
            self._run([*timed, "--paced"], directory / "paced.json")
        if self.remote:
            self._shell("rm", "-rf", self.remote / case.name)


def variants(pipeline):
    return {"sirloin": ("confla3", "fast_int8"), "fettuccine": ("fast_int8",), "studio": ("cpu_gate",)}.get(
        pipeline, ()
    )


def _no_probes(data):
    require(
        data.get("probes_enabled") is False
        and not any(
            {"future_boundaries", "max_future_delta", "ilme_logprobs"} & row.keys() for row in data.get("trials", [])
        ),
        "Timing or alternative replay ran parity probes",
    )


def _check_variant(case, name, data, paired, full):
    _no_probes(data)
    if name == "cpu_gate":
        require(data.get("closed_gate_backend") == "cpu", "Expected CPU closed gate")
        return studio(case.corpus, case.golden, data, paired=paired, full=full)
    require(data.get("fast_int8") is (name == "fast_int8"), "Unexpected fast-int8 setting")
    require(data.get("modes") == "greedy", "Alternative replay requires greedy search")
    target = "confla3" if name == "confla3" else "greedy"
    for ref, got in zip(case.golden["trials"], data["trials"], strict=True):
        require(
            ref["id"] == got["id"] and ref[target]["token_ids"] == got["greedy"]["token_ids"],
            f"{name} replay token IDs differ for trial {ref['id']}",
        )
    return {"trials": len(data["trials"]), "backend": data["backend"], "policy": data["policy"]}


def _check_timing(case, name, data, paired, full):
    """Require a complete, correctly paced replay with unchanged predictions."""
    _no_probes(data)
    paced = name == "paced"
    require(data.get("paced") is paced, f"Wrong pacing mode for {name}")
    if case.pipeline == "studio":
        result = studio(case.corpus, case.golden, data, paired=paired, full=full)
        count = result["arrivals"]
    else:
        count = sum((t["num_bins"] + 15) // 16 for t in case.corpus["trials"])
        for a, b in zip(case.golden["trials"], data["trials"], strict=True):
            require(
                a["id"] == b["id"]
                and all(
                    a[mode]["token_ids"] == b[mode]["token_ids"] for mode in speech_modes(case.pipeline, case.manifest)
                ),
                f"Changed {name} replay IDs",
            )
    chunks = data["chunk_ms"]
    over = data["chunks_over_320ms"]
    require(
        len(chunks) == count and all(type(x) in (float, int) and 0 <= x and math.isfinite(x) for x in chunks),
        f"Invalid {name} chunk latency trace",
    )
    require(type(over) is int and over == sum(x > 320 for x in chunks), "Invalid deadline count")
    require(not paced or over == 0, f"{over} paced chunks exceeded 320 ms")
    latency = data["latency_ms"]
    percentiles = np.percentile(chunks, [50, 95, 99, 100])
    require(
        all(
            type(latency[key]) in (int, float) and math.isclose(latency[key], value, rel_tol=1e-6, abs_tol=1e-9)
            for key, value in zip(("p50", "p95", "p99", "max"), percentiles, strict=True)
        ),
        f"Invalid {name} latency percentiles",
    )
    return {"chunks": count, "chunks_over_320ms": over, "latency_ms": latency}


def check_reports(case, directory, backend, *, timing=False, full=False, rescore=False, runtime=None):
    def report(name):
        data = read_json(directory / (name + ".json"))
        validation(data, validation(case.corpus))
        require(data.get("ok", True) is True and data.get("passed", True) is True, f"Native {name} reports failure")
        expected_backend = "cpu" if name == "fast_int8" else backend
        require(data.get("backend") == expected_backend, "Wrong report backend")
        check_runtime(data, expected_backend, runtime or {})
        if case.pipeline in ("sirloin", "studio"):
            policy = "confla3" if name == "confla3" or case.pipeline == "studio" else "unconstrained"
            require(data.get("policy") == policy, "Wrong replay policy")
        if case.pipeline == "sirloin":
            selected = case.kv_cache or case.manifest["metal"].get("kv_cache", "fp16")
            require(data["kv_cache"] == selected, "Unexpected KV cache mode")
        return data

    second = None
    if case.pipeline == "qwen35":
        second = report("repeat")
    elif case.pipeline == "studio" and "sequences" in case.golden:
        second = report("paired")
        if rescore or full:
            require(second.get("rescore_enabled") is True, "Paired Studio replay did not run the turn-end LM")
    metrics = evaluate(case, report("report"), directory / "probes", repeat=second, full=full)
    for name in variants(case.pipeline):
        metrics[name] = _check_variant(case, name, report(name), second, full)
    if timing and case.pipeline in ("studio", "sirloin"):
        for name in ("unpaced", "paced"):
            metrics[name] = _check_timing(case, name, report(name), second, full)
    return metrics
