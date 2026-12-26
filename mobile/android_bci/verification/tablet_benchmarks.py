"""Real-pack Android benchmark matrix and strict comparisons for validation replay."""

from __future__ import annotations

import json
import math
from statistics import median

from pack_io import read_json, sha256, validation, write_json
from parity_metrics import require
from replay_runner import check_runtime
from tablet_inputs import scheduled_arrivals

SOAK_SECONDS = 1800
SOAK_ARRIVALS = scheduled_arrivals(SOAK_SECONDS)
IDLE_ARMS = ("idle-vulkan-closed", "idle-vulkan-open", "idle-cpu-closed")
# At the runtime threshold (1.5) the three default validation clips never widened.
SMOKE_ESCALATION_MARGIN = 0.5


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


def jobs(
    packs,
    folder,
    gpu,
    *,
    idle_gate_seconds=0,
    pass2_union_beam=0,
    live_escalation_beam=0,
    live_escalation_margin=SMOKE_ESCALATION_MARGIN,
    truecase=False,
    cross_turn_context=0,
):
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
    for name in ("qwen08b", "qwen2b", "qwen4b"):
        if name == "qwen4b" and name not in packs:
            continue
        lm = ["--qwen35", packs[name]]
        turn = [*live, "--corpus", folder / "turns.json", *lm, "--modes", "greedy,turn_rescore"]
        yield f"{name}-stateless", turn
        yield f"{name}-incremental", [*turn, "--incremental-qwen"]
        if name == "qwen4b":
            continue  # Optional turn timing and memory slot only.
        for margin in ("0", "1.5"):
            yield (
                f"{name}-margin-{margin}",
                [*studio, "beam3", *lm, "--live-qwen", "--live-qwen-word-boundary", "--live-qwen-margin", margin],
            )
    lm = ["--qwen35", packs["qwen2b"]]
    turn = [*live, *lm, "--modes", "greedy,turn_rescore"]
    if pass2_union_beam:
        yield (
            "pass2-union",
            [
                *turn,
                "--corpus",
                folder / "turns.json",
                "--pass2-union-beam",
                str(pass2_union_beam),
            ],
        )
    if live_escalation_beam:
        yield (
            "live-escalation",
            [
                *studio,
                "greedy",
                *lm,
                "--live-qwen",
                "--live-escalation-beam",
                str(live_escalation_beam),
                "--live-escalation-margin",
                str(live_escalation_margin),
            ],
        )
    if truecase or cross_turn_context:
        corpus = folder / ("context.json" if cross_turn_context else "turns.json")
        smoke = [*turn, "--corpus", corpus, "--incremental-qwen"]
        if truecase:
            smoke.append("--truecase")
        if cross_turn_context:
            smoke += ["--cross-turn-context", str(cross_turn_context)]
        yield "turn-language", smoke
    if idle_gate_seconds:
        # Studio uses its own CTC controller. Force the two decisions on
        # identical silence instead of comparing unrelated speech and pauses.
        for name in IDLE_ARMS:
            yield (
                name,
                [
                    *live,
                    "--studio-pack",
                    folder / "idle/conversation_pack.json",
                    "--paced",
                    "--modes",
                    "greedy",
                    "--closed-gate-backend",
                    "cpu" if name == "idle-cpu-closed" else "vulkan",
                    "--ctc-threshold",
                    "0" if name == "idle-vulkan-open" else "1",
                    "--soak-seconds",
                    str(idle_gate_seconds),
                ],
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
                {k: v for k, v in row.items() if k not in ("score", "score_bits", "gate_only_calls")}
                for row in clip["arrivals"]
            ],
        }
        for clip in clips
    ]


def _count(result, arrivals, key):
    counts = [row.get(key, 0) for row in arrivals]
    require(all(type(n) is int and n >= 0 for n in counts), f"Incorrect {key}")
    total = sum(counts)
    require(result.get(key, 0) == total, f"Incorrect {key}")
    return total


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
    if name == "live-escalation":
        beam = inventory["wave4"]["live_escalation_beam"]
        margin = inventory["wave4"].get("live_escalation_margin", SMOKE_ESCALATION_MARGIN)
        require(
            result.get("live_qwen")
            and result.get("live_escalation_beam") == beam
            and result.get("live_escalation_margin") == margin,
            "Wrong live escalation settings",
        )
        for key in ("live_escalations", "live_greedy_fast_paths", "live_qwen_calls"):
            metrics[key] = _count(result, arrivals, key)
            require(metrics[key] > 0, f"No {key} observed")
        baseline = read_json(folder / "greedy.json")
        require([c["id"] for c in baseline["clips"]] == inventory["clips"], "Wrong Greedy comparison cohort")
        metrics.update(
            escalation_beam=beam,
            escalation_margin=margin,
            extra_edits=metrics["display_edits"] - sum(c.get("live_word_edits", 0) for c in baseline["clips"]),
            extra_service_ms=metrics["service_ms"] - sum(baseline["chunk_ms"]),
        )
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
            metrics[key] = _count(result, arrivals, key)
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


def _wave_turn(name, result, folder, inventory, metrics, turns):
    options = inventory["wave4"]
    if name == "pass2-union":
        candidates = [v.get("pass2_union_candidates", 0) for v in turns]
        elapsed = [v.get("pass2_ms", 0) for v in turns]
        require(
            result.get("pass2_union_beam") == options["pass2_union_beam"]
            and 0 < result["pass2_weight"] < 1
            and all(n > 0 and n == turn["candidate_count"] for n, turn in zip(candidates, turns, strict=True))
            and all(math.isfinite(ms) and ms > 0 for ms in elapsed)
            and result["pass2_union_candidates"] == sum(candidates)
            and math.isclose(result["pass2_ms"], sum(elapsed)),
            "No measured Pass-2 union for a requested turn",
        )
        baseline = read_json(folder / "qwen2b-stateless.json")["trials"]
        require([row["id"] for row in baseline] == inventory["speech_ids"], "Wrong causal comparison cohort")
        metrics.update(
            pass2_union_beam=options["pass2_union_beam"],
            pass2_weight=result["pass2_weight"],
            pass2_union_candidates=candidates,
            pass2_ms=sum(elapsed),
            extra_edits=metrics["edits"] - sum(row["turn_rescore"]["word_edits"] for row in baseline),
            changed_winners=sum(
                row["turn_rescore"]["text"] != turn["text"] for row, turn in zip(baseline, turns, strict=True)
            ),
        )
    else:
        require(any("advanced_tokens" in v for v in turns), "Missing turn-language cache telemetry")
        if options.get("truecase"):
            require(
                result.get("truecase_and_question") is True and all(v.get("question_scoring") is True for v in turns),
                "Missing period/question scoring",
            )
            metrics["question_scoring"] = True
        if depth := options.get("cross_turn_context"):
            observed = [v.get("cross_turn_context_turns") for v in turns]
            require(
                result.get("cross_turn_context_turns") == depth and observed == [*range(depth + 1), depth, 0],
                "Incorrect same-day history or day reset",
            )
            metrics["cross_turn_context_turns"] = observed


def _speech(name, result, folder, inventory, metrics):
    rows = result["trials"]
    wave = name in ("pass2-union", "turn-language")
    if name.startswith("qwen") or wave:
        cached = name.endswith("-incremental") or name == "turn-language"
        ids = inventory.get("context_ids") if name == "turn-language" else None
        ids = ids or inventory.get("speech_ids")
        require(
            (len(rows) == inventory["speech_count"] if ids is None else [v["id"] for v in rows] == ids)
            and result.get("incremental_qwen", False) == cached,
            "Wrong turn cohort or cache mode",
        )
        turns = [row["turn_rescore"] for row in rows]
        require(any(v.get("candidate_count", 0) > 0 for v in turns), "Qwen never scored a turn")
        if cached and not wave:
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
        if wave:
            _wave_turn(name, result, folder, inventory, metrics, turns)
        if name.startswith("qwen4b"):
            require(
                metrics["peak_rss_bytes"]
                and metrics["peak_rss_bytes"] > 0
                and metrics["lm_ms"] > 0
                and math.isfinite(metrics["lm_ms"]),
                "Missing measured 4B Qwen time or peak RSS",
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
    if name.startswith("qwen4b") or wave:
        require(all(math.isfinite(v) and v > 0 for v in timings["chunk_ms"]), "Invalid turn timing")
    metrics.update(timed_mode=mode, latency_ms=timings["latency_ms"])


def _idle(name, result, inventory, metrics):
    arrivals = result["soak"]["arrivals"]
    idle = inventory["idle"]
    require(
        result["soak"]["effective_bins"] == 16 * len(arrivals) == idle["scheduled_bins"] <= idle["speech_offset_bins"],
        "Idle run exceeded the recorded silence",
    )
    calls = _count(result, arrivals, "gate_only_calls")
    wakes = sum(row["woke"] for row in arrivals)
    if name == "idle-vulkan-open":
        require(wakes > 0 and result["chained_arrivals"] > 0, "Open control never entered active decoding")
    else:
        require(
            not wakes
            and not result["chained_arrivals"]
            and all(not (row["awake"] or row["text"] or row["endpoint"]) for row in arrivals),
            "Closed gate woke or produced output",
        )
        require(
            all(row.get("gate_only_calls") == 1 for row in arrivals),
            "Expected one encode_chunk_gate_only call per closed arrival",
        )
    metrics.update(gate_only_calls=calls, wakes=wakes, pause=idle["pause"])


def idle_comparison(steps):
    """Report process-window charge rates and per-arrival costs, with signed differences."""
    arms = {}
    for name in IDLE_ARMS:
        step = steps[name]
        require("power" in step, f"Incomplete idle measurement for {name}")
        power = step["power"]
        drain = power["drain_mah"]
        arms[name] = {
            "passed": step["passed"],
            "gate_only_calls": step["gate_only_calls"],
            "wakes": step["wakes"],
            "span_s": power["span_s"],
            "p50_ms": step["latency_ms"]["p50"],
            "p95_ms": step["latency_ms"]["p95"],
            "mean_ms": step["service_ms"] / step["arrivals"],
            "drain_mah": drain,
            "mah_per_min": None if drain is None else drain * 60 / power["span_s"],
        }
    baseline = steps[IDLE_ARMS[0]]
    for name in IDLE_ARMS[1:]:
        require(
            all(steps[name][key] == baseline[key] for key in ("pause", "arrivals")),
            "Idle arms used different input or duration",
        )
    closed = arms[IDLE_ARMS[0]]

    def difference(control, key):
        a, b = closed[key], arms[control][key]
        return None if a is None or b is None else a - b

    return {
        "split": "val",
        "pause": baseline["pause"],
        "arrivals": baseline["arrivals"],
        "arms": arms,
        "verified": all(arm["passed"] and arm["mah_per_min"] is not None for arm in arms.values()),
        "vulkan_closed_minus_control": {
            name: {k: difference(name, k) for k in ("p50_ms", "p95_ms", "mean_ms", "mah_per_min")}
            for name in IDLE_ARMS[1:]
        },
    }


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
        result["closed_gate_backend"] == ("cpu" if name in ("cpu-gate", "idle-cpu-closed") else "vulkan")
        and result["separate_arrivals"] == (name == "separate"),
        "Wrong gate or chain configuration",
    )
    metrics.update(**_deadline(result), arrivals=len(result["chunk_ms"]), service_ms=sum(result["chunk_ms"]))
    if name == "soak" or name in IDLE_ARMS:
        seconds = SOAK_SECONDS if name == "soak" else inventory["wave4"]["idle_gate_seconds"]
        power = read_json((folder if name == "soak" else folder / name) / "power.json")
        require(
            result["soak_elapsed_ms"] >= 1000 * seconds
            and result["soak_seconds"] == seconds
            and len(result["soak"]["arrivals"]) == metrics["arrivals"] == scheduled_arrivals(seconds),
            "Incomplete soak timeline",
        )
        require(
            not power["errors"] and power["span_s"] >= seconds and power["max_interval_s"] <= 60,
            "Soak power samples missing or unplugged status lost",
        )
        metrics.update(soak_elapsed_ms=result["soak_elapsed_ms"], power=power)
        if name in IDLE_ARMS:
            _idle(name, result, inventory, metrics)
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
