"""Real-pack Android benchmark matrix and strict comparisons for validation replay."""

from __future__ import annotations

import json
from statistics import median

from pack_io import read_json, sha256, validation, write_json
from parity_metrics import require
from replay_runner import check_runtime

SOAK_SECONDS = 1800
SOAK_ARRIVALS = (SOAK_SECONDS * 1000 + 319) // 320 + 1


def drafting(runner, pack, corpus, folder, index):
    """Compare the whole greedy output and forced probes before timing ABBA twice."""
    folder.mkdir()
    controls = ["--sirloin", pack, "--corpus", corpus, "--policy", "confla3", "--modes", "greedy"]
    expected, hashes = None, None
    samples = {"baseline": [], "draft": []}
    for i, enabled in enumerate([False, True] + [False, True, True, False] * 2):
        arm = "draft" if enabled else "baseline"
        probes = folder / (arm + "-probes") if i < 2 else None
        flags = [*controls, "--beam-draft" if enabled else "--no-beam-draft"]
        if not probes:
            flags.append("--no-probes")
        r = runner._run(flags, folder / f"{i}-{arm}.json", probes=probes)
        validation(r, index)
        check_runtime(r, runner.backend, {"beam_draft": enabled, "probes_enabled": bool(probes), "paced": False})
        rows = r["trials"]
        require(
            0 < len(rows) <= 3 and sum((v["num_bins"] + 15) // 16 for v in rows) == len(r["chunk_ms"]),
            "Incomplete drafting run",
        )
        actual = json.dumps(
            [dict(v, greedy={k: x for k, x in v["greedy"].items() if not k.endswith("_ms")}) for v in rows],
            sort_keys=True,
        )
        if expected is None:
            expected = actual
        require(actual == expected, "Drafting changed the greedy token, confidence or transcript")
        if probes:
            observed = {path.name: sha256(path) for path in probes.glob("*.bin") if path.stat().st_size}
            require(
                observed.keys()
                == {
                    f"trial_{j}_{name}.bin"
                    for j in range(len(rows))
                    for name in ("ctc_blank", "ctc_blank_winner", "ctc_nonblank", "encoder_hidden", "logits")
                },
                "Missing forced probe",
            )
            if hashes is None:
                hashes = observed
            require(observed == hashes, "Drafting changed a binary probe")
        else:
            samples[arm].append(
                {
                    "total_ms": sum(r["chunk_ms"]),
                    "p50_ms": r["latency_ms"]["p50"],
                    "p95_ms": r["latency_ms"]["p95"],
                    "decode_ms": sum(v["greedy"]["decode_ms"] for v in rows),
                }
            )
    medians = {arm: {k: median(v[k] for v in runs) for k in runs[0]} for arm, runs in samples.items()}
    ratios = {k: medians["baseline"][k] / medians["draft"][k] for k in ("total_ms", "decode_ms")}
    result = {
        "split": "val",
        "backend": runner.backend,
        "val_index_sha256": index,
        "binary_sha256": runner.binary_sha256,
        "trials": len(rows),
        "arrivals": len(r["chunk_ms"]),
        "probes": len(hashes),
        "medians": medians,
        "speedups": ratios,
    }
    write_json(folder / "summary.json", dict(result, samples=samples, probe_sha256=hashes))
    return result


def variants(gpu):
    yield "default", []
    if all(gpu[k] for k in ("has_storage16", "has_fp16", "has_rounding_rte")):
        yield "fp16", ["--fp16-activations"]
    if gpu["has_coopmat"]:
        yield "coopmat", ["--coopmat"]


def jobs(packs, folder, gpu):
    """Each entry runs in a fresh process. Pacing applies only to Studio."""
    live = ["--sirloin", packs["sirloin"], "--policy", "confla3", "--no-probes"]
    studio = [*live, "--studio-pack", folder / "conversation_pack.json", "--paced", "--modes"]
    greedy = [*studio, "greedy", "--closed-gate-backend", "vulkan", "--beam-draft"]
    yield "greedy", greedy
    yield "no-draft", [*greedy[:-1], "--no-beam-draft"]
    yield "separate", [*greedy, "--separate-arrivals"]
    yield ("cpu-gate", [*studio, "greedy", "--closed-gate-backend", "cpu", "--beam-draft"])
    yield "beam3", [*studio, "beam3"]
    for mode, flags in variants(gpu):
        yield (f"pass2-{mode}", [*live, "--corpus", folder / "pass2.json", "--modes", "greedy,pass2", *flags])
        yield (
            f"fettuccine-{mode}",
            [
                "--fettuccine",
                packs["fettuccine"],
                "--no-probes",
                "--corpus",
                folder / "fettuccine.json",
                "--modes",
                "greedy",
                *flags,
            ],
        )
    for name in ("qwen08b", "qwen2b"):
        lm = ["--qwen35", packs[name]]
        turn = [*live, "--corpus", folder / "turns.json", *lm, "--modes", "greedy,turn_rescore"]
        yield f"{name}-stateless", turn
        yield f"{name}-incremental", [*turn, "--incremental-qwen"]
        for margin in ("0", "1.5"):
            yield (
                f"{name}-margin-{margin}",
                [*studio, "beam3", *lm, "--live-qwen", "--live-qwen-word-boundary", "--live-qwen-margin", margin],
            )
    yield "soak", [*greedy, "--soak-seconds", str(SOAK_SECONDS)]


def _deadline(result):
    compute, backlog = result["chunk_ms"], result["backlog_completion_ms"]
    require(len(compute) == len(backlog) > 0, "Missing scheduled completion samples")
    for values, key in ((compute, "chunks_over_320ms"), (backlog, "backlog_over_320ms")):
        require(
            all(v >= 0 for v in values) and result[key] == sum(v > 320 for v in values),
            f"Incorrect overrun count for {key}",
        )
    return {k: result[k] for k in ("chunks_over_320ms", "backlog_over_320ms", "backlog_latency_ms")}


def _decisions(clips):
    """Cross-device CTC scores may differ in low bits. Preserve every gate decision."""
    return [
        {
            **clip,
            "arrivals": [
                {k: v for k, v in row.items() if k not in ("score", "score_bits")} for row in clip["arrivals"]
            ],
        }
        for clip in clips
    ]


def _studio(name, result, folder, inventory, metrics):
    clips = result["clips"]
    require([c["id"] for c in clips] == inventory["clips"], "Incomplete or reordered Studio cohort")
    arrivals = [row for clip in clips for row in clip["arrivals"]]
    require(
        len(arrivals) == len(result["chunk_ms"])
        and all(len(clip["arrivals"]) == (clip["effective_bins"] + 15) // 16 for clip in clips),
        "Missing Studio packets",
    )
    require(not any(row.get("live_qwen_error") for row in arrivals), "Live Qwen fell back to Whisper")
    metrics.update(
        chained_arrivals=result["chained_arrivals"],
        display_edits=sum(c.get("live_word_edits", 0) for c in clips),
        reference_words=sum(c.get("reference_words", 0) for c in clips),
    )
    require(metrics["reference_words"] > 0, "No speech reference words")
    if name == "greedy":
        require(result["chained_arrivals"] > 0, "No active chained arrivals were exercised")
    if name in ("separate", "cpu-gate"):
        require(result["chained_arrivals"] == 0, "Unexpected combined calls")
    if name in ("no-draft", "separate", "cpu-gate"):
        baseline = read_json(folder / "greedy.json")["clips"]
        if name == "cpu-gate":
            metrics["ctc_bit_differences"] = sum(
                x["score_bits"] != y["score_bits"]
                for a, b in zip(baseline, clips, strict=True)
                for x, y in zip(a["arrivals"], b["arrivals"], strict=True)
            )
            require(_decisions(baseline) == _decisions(clips), "CPU closed gate changed a Studio decision")
        else:
            require(baseline == clips, f"{name} changed a score, transcript or decision")
    if "-margin-" in name:
        margin = float(name.rsplit("-", 1)[-1])
        require(
            result["live_qwen"] and result["live_qwen_word_boundary"] and result["live_qwen_margin"] == margin,
            "Missing requested live Qwen settings",
        )
        for key in ("live_qwen_calls", "live_qwen_skipped_margin"):
            require(sum(r.get(key, 0) for r in arrivals) == result[key], f"Incorrect {key}")
            metrics[key] = result[key]
        if not margin:
            require(
                metrics["live_qwen_calls"] > 0 and metrics["live_qwen_skipped_margin"] == 0,
                "Missing ungated Qwen control",
            )
        else:
            control = read_json(folder / (name.split("-")[0] + "-margin-0.json"))
            metrics["calls_saved"] = control["live_qwen_calls"] - result["live_qwen_calls"]
            metrics["extra_edits"] = metrics["display_edits"] - sum(
                c.get("live_word_edits", 0) for c in control["clips"]
            )
            metrics["changed_displays"] = sum(
                x["text"] != y["text"]
                for a, b in zip(control["clips"], clips, strict=True)
                for x, y in zip(a["arrivals"], b["arrivals"], strict=True)
            )
            metrics["margin_candidate"] = metrics["calls_saved"] > 0 and metrics["extra_edits"] <= 0


def _speech(name, result, folder, inventory, metrics):
    rows = result["trials"]
    if name.startswith("qwen"):
        cached = name.endswith("-incremental")
        require(
            len(rows) == inventory["speech_count"] and result.get("incremental_qwen", False) == cached,
            "Wrong turn cohort or cache mode",
        )
        turns = [row["turn_rescore"] for row in rows]
        require(any(v.get("candidate_count", 0) > 0 for v in turns), "Qwen never scored a turn")
        if cached:
            control = read_json(folder / (name.split("-")[0] + "-stateless.json"))["trials"]
            require(any("advanced_tokens" in v for v in turns), "No incremental cache telemetry")
            for row, other in zip(rows, control, strict=True):
                require(
                    row["id"] == other["id"]
                    and all(
                        row["turn_rescore"][k] == other["turn_rescore"][k]
                        for k in ("text", "word_edits", "reference_words")
                    ),
                    "Incremental turn result changed",
                )
        metrics.update(
            edits=sum(v["word_edits"] for v in turns),
            reference_words=sum(v["reference_words"] for v in turns),
            lm_ms=sum(v.get("lm_ms", 0) for v in turns),
        )
        mode = "turn_rescore"
    else:
        family, variant = name.split("-")
        mode = "pass2" if family == "pass2" else "greedy"
        require(
            len(rows) == 1 and rows[0]["num_bins"] == (1488 if mode == "pass2" else 1500), "Wrong full-window length"
        )
        output = rows[0][mode]
        if mode == "pass2":
            require(output["revision_bins"] == 1488, "Revision did not cover 1,488 bins")
        if variant != "default":
            ref = read_json(folder / f"{family}-default.json")["trials"][0][mode]
            require(
                all(output[k] == ref[k] for k in ("token_ids", "text", "stop")),
                f"{name} changed token IDs, transcript or stop reason",
            )
    timings = result["mode_timings"][mode]
    require(len(timings["chunk_ms"]) == len(rows), "Missing per-trial timing")
    metrics.update(timed_mode=mode, latency_ms=timings["latency_ms"])


def inspect(name, args, result, folder, inventory):
    validation(result, inventory["offline_index" if name.startswith("fettuccine") else "val_index_sha256"])
    check_runtime(
        result,
        "vulkan",
        {
            "beam_draft": "--no-beam-draft" not in args,
            "fp16_activations": "--fp16-activations" in args,
            "enable_coopmat": "--coopmat" in args,
            "paced": "--paced" in args,
            "probes_enabled": False,
        },
    )
    require(result["modes"] == args[args.index("--modes") + 1], "Wrong search mode")
    metrics = {"latency_ms": result["latency_ms"], "peak_rss_bytes": result["vm_hwm_bytes"]}
    if not result["paced"]:
        _speech(name, result, folder, inventory, metrics)
        return metrics
    require(
        result["closed_gate_backend"] == ("cpu" if name == "cpu-gate" else "vulkan")
        and result["separate_arrivals"] == (name == "separate"),
        "Wrong gate or chain configuration",
    )
    metrics.update(**_deadline(result), arrivals=len(result["chunk_ms"]), service_ms=sum(result["chunk_ms"]))
    if name == "soak":
        power = read_json(folder / "power.json")
        require(
            result["soak_elapsed_ms"] >= 1000 * SOAK_SECONDS
            and result["soak_seconds"] == SOAK_SECONDS
            and len(result["soak"]["arrivals"]) == metrics["arrivals"] == SOAK_ARRIVALS,
            "Incomplete soak timeline",
        )
        require(
            not power["errors"] and power["span_s"] >= SOAK_SECONDS and power["max_interval_s"] <= 60,
            "Soak power samples missing or unplugged status lost",
        )
        metrics.update(soak_elapsed_ms=result["soak_elapsed_ms"], power=power)
    else:
        _studio(name, result, folder, inventory, metrics)
    return metrics


def failures(metrics):
    issues = []
    for key in ("chunks_over_320ms", "backlog_over_320ms"):
        if metrics.get(key):
            issues.append(f"{metrics[key]} {key}")
    if "power" in metrics:
        power = metrics["power"]
        if power["unavailable"]:
            issues.append("Unverified sensors: " + ", ".join(power["unavailable"]))
        if (power["peak_status"] or 0) >= 3 or (power["peak_headroom"] or 0) >= 1:
            issues.append("Severe thermal status or headroom >= 1")
        if (power["drain_mah"] or 0) < 0 or (power["percent_points"] or 0) < 0:
            issues.append("Battery increased during the unplugged test")
    return issues
