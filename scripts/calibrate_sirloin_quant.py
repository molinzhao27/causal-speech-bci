#!/usr/bin/env python3
"""Fit training-only SIRLOIN profiles, then evaluate frozen validation packs.

These CPU commands leave evaluation recordings untouched.

  python scripts/calibrate_sirloin_quant.py fit --val-only --checkpoint-dir CKPT \
      --data data/processed/t15_b2t25_cache.h5 --out WORK
  python scripts/calibrate_sirloin_quant.py sizes --val-only --size medium

The profile selects precisions. The generated packs also carry the learned
folds and affine grids. Passing only the JSON to a generic quantizer applies
the bit assignment without the fitted coefficients. Keep WORK outside git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
VERIFY = ROOT / "mobile/iphone_causal_bci/Verification"
sys.path.insert(0, str(VERIFY))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from export_causal_v2d_ane import load_checkpoint  # noqa: E402

from bit_experiments import sirloin_quant_calib as qc  # noqa: E402
from bit_experiments.coreml_ane_metal import export_pack  # noqa: E402
from bit_experiments.textmetrics import word_errors  # noqa: E402


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(qc.stable_json(value))


def read(path):
    return json.loads(path.read_text())


def make_sizes(size, layers=None, profile=None, **context):
    g = qc.Geometry.whisper(size, decoder_layers=layers)
    result = {
        "decoder_layers": g.dec,
        "kv_bytes": g.kv_bytes(),
        **{mode: g.size(mode) for mode in ("fp16", *qc.BITS)},
    }
    if profile is not None:
        if profile.get("split", "train") != "train":
            raise ValueError("Expected a training profile")
        result["profile"] = g.size(profile.get("tensors", profile))
    if context:
        specs = {mode: mode for mode in ("fp16", *qc.BITS)}
        if profile is not None:
            specs["profile"] = profile.get("tensors", profile)
        result["reference_cost"] = {k: qc.reference_cost(g, v, **context) for k, v in specs.items()}
    return result


def score_average(records):
    return {
        key: {mode: float(np.mean([s[key][mode] for s in records])) for mode in qc.BITS} for key in records[0]
    }


def publish(geometry, directory, out, profiles, *, expand=False):
    """Prepare paired packs without opening any validation signal."""
    summary = {}
    for name, spec in profiles.items():
        write(out / "profiles" / f"{name}.json", spec)
        m = qc.materialize(geometry, directory, spec, out / "packs" / name)
        result = geometry.size(spec["tensors"])
        result.update(
            weight_sha256=m["metal"]["weight_sha256"], profile_sha256=m["calibration"]["profile_sha256"]
        )
        if expand and len(set(spec["tensors"].values())) > 1:
            other = qc.materialize(
                geometry, directory, spec, out / "packs" / (name + "_expanded"), expand_fp16=True
            )
            result["expanded_sha256"] = other["metal"]["weight_sha256"]
        summary[name] = result
    return summary


def calibration_record(
    geometry,
    checkpoint,
    signature,
    ids,
    sensitivity_ids,
    frames,
    seed,
    folds,
    layer_scores,
    task_scores,
    profiles,
    summary,
):
    return dict(
        split="train",
        checkpoint_sha256=checkpoint,
        train_index_sha256=signature,
        seed=seed,
        trials=len(ids),
        frames_per_trial=frames,
        activation_ids_sha256=hashlib.sha256(np.array(ids, "<i8").tobytes()).hexdigest(),
        sensitivity_ids_sha256=hashlib.sha256(np.array(sensitivity_ids, "<i8").tobytes()).hexdigest(),
        sensitivity_trials=len(sensitivity_ids),
        clip_ratios=qc.CLIPS,
        alphas=qc.ALPHAS,
        geometry=vars(geometry),
        folds=folds,
        layer_sensitivity=layer_scores,
        task_kl=task_scores,
        profiles=profiles,
        packs=summary,
    )


@torch.inference_mode()
def fit(args):
    """Calibrate only on the training group. No user-selectable split."""
    from bit_experiments.fettuccine_data import load_tokenizer

    out = args.out
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a fresh calibration directory")
    if args.trials < 1 or args.sensitivity_trials < 4 or args.sensitivity_trials % 4 or args.frames < 1:
        raise ValueError("Use positive training counts and a multiple of four sensitivity trials")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    model, meta, prov = load_checkpoint(args.checkpoint_dir, metal=True)
    root = args.checkpoint_dir if args.checkpoint_dir.is_dir() else args.checkpoint_dir.parent
    metadata = read(root / "run.json")
    signature = metadata["manifest"]["train_index_sha256"]
    local = root / "backbone"
    tokenizer = load_tokenizer(local if local.is_dir() else metadata["settings"]["hf_model"])
    geometry = qc.Geometry.from_model(model)
    controls = {}
    if args.controls:
        for mode in ("fp16", "w8", "w6", "w4"):
            export_pack(model, meta, prov, out / "packs" / mode, quant=mode, val_only=True)
            packed = read(out / "packs" / mode / "bundle_manifest.json")["metal"]
            controls[mode] = {k: packed[k] for k in ("weight_sha256", "weight_bytes")}
    qc.ane.fold_lora_modules(model)
    ops = qc.projections(model)
    with h5py.File(args.data, "r") as cache:
        train = qc.train_view(cache, signature)
        ids = qc.training_ids(
            train, metadata["manifest"]["past"], args.trials + args.sensitivity_trials, args.seed
        )
        selected, held = ids[: args.trials], ids[args.trials :]
        print(f"Collecting {len(selected)} training examples", flush=True)
        activations = qc.capture(model, tokenizer, train, selected, args.frames, args.seed)
        ordered = sorted(held, key=lambda i: int(train.offsets[i + 1] - train.offsets[i]))
        batches = [
            qc.train_batch(model, tokenizer, train, ordered[i : i + 4]) for i in range(0, len(ordered), 4)
        ]

    x, folds = qc.awq_fold(ops, activations, dyadic=args.dyadic)
    del activations
    print(f"Fitted {len(folds)} scale pairs. Searching affine grids.", flush=True)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        directory = Path(temp) / "bank"
        scores = qc.build_bank(ops, x, directory, feedback=False if args.clip_only else args.rounding)
        del x
        export_pack(model, meta, prov, directory / "template", quant="fp16", val_only=True)
        results = []
        for i, batch in enumerate(batches):
            print(f"Training KL batch {i + 1}/{len(batches)}", flush=True)
            results.append(qc.task_sensitivity(model, ops, batch, directory))
        task_scores = score_average(results)
        profiles = qc.make_profiles(
            geometry,
            task_scores,
            prov["checkpoint_sha256"],
            signature,
            budgets=args.budgets,
            save_percent=args.save_percent,
        )
        summary = publish(geometry, directory, out, profiles, expand=args.expand_fp16)
        record = calibration_record(
            geometry,
            prov["checkpoint_sha256"],
            signature,
            selected,
            held,
            args.frames,
            args.seed,
            folds,
            scores,
            task_scores,
            profiles,
            summary,
        )
        record.update(
            dyadic=args.dyadic,
            feedback=not args.clip_only,
            rounding=("independent" if args.clip_only else args.rounding),
            neural_entry_mode=model.neural_entry_mode,
            frontend=model.unet_causal_mode,
        )
        record["controls"] = controls
        if args.medium_preview:
            medium = qc.Geometry.whisper("medium")
            estimates = qc.estimate_at_depth(geometry, medium, task_scores)
            preview = qc.make_profiles(
                medium,
                estimates,
                prov["checkpoint_sha256"],
                signature,
                budgets=args.budgets,
                save_percent=args.save_percent,
            )
            write(out / "costs_only.json", {key: v["tensors"] for key, v in preview.items()})
        write(out / "calibration.json", record)
    print(qc.stable_json(summary))


@torch.inference_mode()
def prune(args):
    """Use disjoint training examples for ranking and testing joint layer removal."""
    from bit_experiments.fettuccine_data import load_tokenizer

    model, _, prov = load_checkpoint(args.checkpoint_dir, metal=True)
    qc.ane.fold_lora_modules(model)
    root = args.checkpoint_dir if args.checkpoint_dir.is_dir() else args.checkpoint_dir.parent
    info = read(root / "run.json")
    local = root / "backbone"
    tok = load_tokenizer(local if local.is_dir() else info["settings"]["hf_model"])
    if (
        args.skip < 0
        or min(args.rank_trials, args.check_trials) < 4
        or args.rank_trials % 4
        or args.check_trials % 4
    ):
        raise ValueError("Use multiples of four and a nonnegative training offset")
    signature = info["manifest"]["train_index_sha256"]
    with h5py.File(args.data, "r") as f:
        train = qc.train_view(f, signature)
        ids = qc.training_ids(
            train, info["manifest"]["past"], args.skip + args.rank_trials + args.check_trials, args.seed
        )[args.skip :]

        def batches(indices):
            ordered = sorted(indices, key=lambda i: int(train.offsets[i + 1] - train.offsets[i]))
            return [qc.train_batch(model, tok, train, ordered[i : i + 4]) for i in range(0, len(ordered), 4)]

        fit = batches(ids[: args.rank_trials])
        held = batches(ids[args.rank_trials :])
    record = qc.pruning_preview(model, fit, held)
    record.update(
        train_index_sha256=signature,
        checkpoint_sha256=prov["checkpoint_sha256"],
        seed=args.seed,
        skip=args.skip,
        rank_trials=args.rank_trials,
        check_trials=args.check_trials,
    )
    write(args.out, record)
    print(qc.stable_json(record["joint"]))


def analyze_trial(model, net, meta, tokenizer, trial, raw, *, kv, adaptive, certify=None):
    from eval_causal_streaming import make_policies

    policy = "confla3_075_hyst015"
    enc, dec, seeds, pos = net
    blank, cross = qc.frozen_features(model, enc, seeds, raw, trial["day"], encoder_q8=kv == "all")
    cache = None
    if kv != "fp16":
        stored = tuple(qc.q8_head_frame(t) for t in cross)
        cache = qc.cache_parity(cross, stored)
        cross = stored
        del stored
    else:
        cross = tuple(t.half().float() for t in cross)
    configs = {"beam3": None}
    proof = qc.CertificateCounts()
    if certify is not None:
        if adaptive or kv != "fp16":
            raise ValueError("Use the unmodified W8 beam reference for certification")
        configs["certified"] = None if certify == "beam3" else float(certify)
    if adaptive:
        configs.update({"gated": None, "pruned": None, **{str(t): t for t in qc.TAUS}})
    states = {key: make_policies([policy])[policy] for key in configs}
    work = {key: qc.Work() for key in configs}
    length, capacity = trial["bins"], model.neural_capacity
    stats = dict(examined=0, changed=0, max_lp_delta=0.0)
    awake = False
    for start in range(0, length, 16):
        end = min(length, start + 16)
        final = end == length
        seen = len(raw) if final else min(end, capacity // 16 * 16)
        window = [qc.arrived(t, seen, model.prefix_sink_bins, capacity) for t in cross]
        tree = qc.DecoderTree(dec, pos, window, meta, static=adaptive, self_q8=kv in ("decoder", "all"))
        awake = awake or final or qc.ctc_wake(blank[:seen])
        reference = None
        for name, tau in configs.items():
            state, meter = states[name], work[name]
            if name == "gated" and not awake:
                meter.skipped += 1
                # Idle arrivals are empty hypotheses, as in the cued display policy.
                state.step(tokenizer, (), (), end * 20, False)
                continue
            prune = name == "pruned"
            ids, probs = tree.search(
                state.committed_ids,
                final,
                meter,
                tau=tau,
                prune=prune,
                certificate=proof if name == "certified" else None,
            )
            if name == "beam3":
                reference = ids, probs
            if name == "certified" and (ids, probs) != reference:
                raise ArithmeticError("The certified search differs from the beam-3 result")
            previous = candidate = None
            if state.needs_hysteresis_check(tokenizer, ids, final):
                previous, candidate = (
                    tree.tail(state.committed_ids, tail, meter, prune=prune)
                    for tail in state.hysteresis_tails(ids)
                )
            state.step(tokenizer, ids, probs, end * 20, final, score_prev=previous, score_cand=candidate)
            if name == "certified" and (
                state.committed_ids != states["beam3"].committed_ids
                or state.display_ids != states["beam3"].display_ids
            ):
                raise ArithmeticError("The certified display differs from the reference")
        stats["examined"] += tree.examined
        stats["changed"] += tree.changed
        stats["max_lp_delta"] = max(stats["max_lp_delta"], tree.max_lp_delta)

    arms = {}
    for key, state in states.items():
        ids = list(state.display_ids)
        edits, words = word_errors(trial["ref"], tokenizer.decode(ids, skip_special_tokens=True))
        arms[key] = dict(edits=edits, ids=ids, **vars(work[key]))
    result = dict(
        trial=trial["trial_id"],
        day=trial["day"],
        words=words,
        arrivals=(length + 15) // 16,
        arms=arms,
        static=stats,
        cross_cache=cache,
    )
    if certify is not None:
        result["certificate"] = vars(proof)
    return result


def certificate_source(directory, settings, ids):
    """Carry the original opposite-parity thresholds forward without any refitting."""
    original = read(directory / "settings.json")
    if not settings.get("weight_sha256") or original != dict(settings, taus=list(qc.TAUS)):
        raise ValueError("Require the original paired, packed, W8 adaptive sweep")
    path = directory / "trials.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if [row["trial"] for row in rows] != ids:
        raise ValueError("The adaptive sweep must cover the entire original cohort")
    folds, _ = qc.cross_fit(rows)
    return dict(
        thresholds={str(f["evaluated_parity"]): f["selected"] for f in folds},
        sweep_sha256=qc.sha256(path),
        fallback="full_prompt_beam3",
    )


def validate_corpus(corpus, checkpoint):
    if (
        corpus.get("split") != "val"
        or corpus["val_index_sha256"] != checkpoint["val_index_sha256"]
        or (corpus["bin_ms"], corpus["chunk_bins"], corpus["flush_bins"]) != (20, 16, 24)
        or corpus["dtype"] != "fp32"
        or not corpus["trials"]
        or checkpoint["is_architecture_stub"]
    ):
        raise ValueError("Expected the paired 320 ms validation corpus and real checkpoint")
    ids = set()
    for item in corpus["trials"]:
        i = item["trial_id"]
        if (
            not isinstance(i, int)
            or i < 0
            or i in ids
            or item["bins"] < 1
            or item["spikes_file"] != f"Spikes/trial_{i}.bin"
        ):
            raise ValueError("Invalid validation recording or duplicate trial")
        ids.add(i)


@torch.inference_mode()
def analyze(args):
    """Replay every policy from the first chunk. Read no HDF5 data here."""
    from functools import lru_cache
    from types import SimpleNamespace

    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast

    if args.adaptive and args.kv != "fp16":
        raise ValueError("Use baseline FP16 caches for the policy sweep")
    if args.certificate_from and (args.adaptive or args.kv != "fp16" or args.pack is None):
        raise ValueError("Use a frozen W8 pack with FP16 cache and a completed adaptive sweep")
    model, meta, prov = load_checkpoint(args.checkpoint_dir, metal=True)
    corpus = read(args.corpus)
    validate_corpus(corpus, prov)
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(json.dumps(meta["tokenizer"])),
        clean_up_tokenization_spaces=corpus["config"]["clean_up_tokenization_spaces"],
    )

    @lru_cache(maxsize=4096)
    def text(ids):
        return tok.decode(list(ids), skip_special_tokens=True)

    tokenizer = SimpleNamespace(decode=lambda ids, **_: text(tuple(ids)))
    pack = read(args.pack / "bundle_manifest.json") if args.pack else None
    net = qc.packed_networks(model, args.pack, prov) if pack else qc.w8_networks(model)
    trials = corpus["trials"]
    if args.limit is not None and not 1 <= args.limit <= len(trials):
        raise ValueError("Invalid diagnostic limit")
    settings = dict(
        split="val",
        work_schema=2,
        checkpoint_sha256=prov["checkpoint_sha256"],
        val_index_sha256=prov["val_index_sha256"],
        policy="confla3_075_hyst015",
        corpus_sha256=qc.sha256(args.corpus),
        max_tokens=48,
        flush_bins=24,
        quant=pack["quant"] if pack else "w8",
        kv=args.kv,
        taus=list(qc.TAUS) if args.adaptive else [],
    )
    if pack:
        settings["weight_sha256"] = pack["metal"]["weight_sha256"]
    if args.certificate_from:
        settings["certificate"] = certificate_source(
            args.certificate_from, settings, [item["trial_id"] for item in trials]
        )
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = args.out / "trials.jsonl"
    if path.exists() and not (args.out / "settings.json").is_file():
        raise ValueError("Missing resume settings")
    if (args.out / "settings.json").exists() and read(args.out / "settings.json") != settings:
        raise ValueError("Resume settings mismatch")
    write(args.out / "settings.json", settings)
    done = [json.loads(line)["trial"] for line in path.read_text().splitlines()] if path.exists() else []
    if done != [r["trial_id"] for r in trials[: len(done)]] or (
        args.limit is not None and args.limit < len(done)
    ):
        raise ValueError("Invalid resume prefix")
    with path.open("a") as stream:
        for item in trials[len(done) : args.limit]:
            file = args.corpus.parent / item["spikes_file"]
            if file.is_symlink() or file.parent.is_symlink():
                raise ValueError("Expected a local recording in the validation corpus")
            x = torch.from_numpy(np.fromfile(file, dtype="<f4").reshape(item["bins"], model.in_channels))
            raw = torch.nn.functional.pad(x, (0, 0, 0, corpus["flush_bins"]))[: model.neural_capacity]
            certify = None
            if args.certificate_from:
                certify = settings["certificate"]["thresholds"][str(item["trial_id"] % 2)]
            row = analyze_trial(
                model, net, meta, tokenizer, item, raw, kv=args.kv, adaptive=args.adaptive, certify=certify
            )
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(item["trial_id"], row["arms"]["beam3"]["edits"], flush=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    write(args.out / "summary.json", summarize_search(rows, adaptive=args.adaptive))


def summarize_search(rows, *, adaptive):
    def metrics(pairs):
        work = qc.work_totals([s for _, s in pairs])
        edits = sum(s["edits"] for _, s in pairs)
        words = sum(row["words"] for row, _ in pairs)
        same = sum(row["arms"]["beam3"]["ids"] == s["ids"] for row, s in pairs)
        return dict(
            trials=len(pairs),
            words=words,
            edits=edits,
            wer=edits / words if words else None,
            identical_ids=same,
            work=work,
        )

    summary = {k: metrics([(row, row["arms"][k]) for row in rows]) for k in rows[0]["arms"]}
    stats = dict(arrivals=sum(row["arrivals"] for row in rows), arms=summary)
    if "certified" in summary:
        stats["certificate"] = {
            k: sum(r["certificate"][k] for r in rows) for k in qc.CertificateCounts.__annotations__
        }
    if rows[0].get("cross_cache") is not None:
        cache = {
            k: sum(row["cross_cache"][k] for row in rows)
            for k in ("elements", "changed", "vectors", "changed_vectors", "squared_error")
        }
        cache["max_abs"] = max(row["cross_cache"]["max_abs"] for row in rows)
        cache["rmse"] = (cache["squared_error"] / cache["elements"]) ** 0.5
        stats["cross_cache"] = cache
    if adaptive:
        stats["static"] = dict(
            examined=sum(r["static"]["examined"] for r in rows),
            changed=sum(r["static"]["changed"] for r in rows),
            max_lp_delta=max(r["static"]["max_lp_delta"] for r in rows),
        )
        if len({r["trial"] % 2 for r in rows}) == 2:
            folds, paired = qc.cross_fit(rows)
            stats.update(folds=folds, cross_fitted=metrics(paired))
    return stats


def verify_corpus(args):
    """Post-fit only. Match the frozen validation corpus byte by byte to /val."""
    from bit_experiments.textmetrics import normalize

    record = read(args.calibration)
    bundle = read(args.pack / "bundle_manifest.json")
    if (
        record.get("split") != "train"
        or not record.get("packs")
        or bundle.get("split") != "val"
        or record["checkpoint_sha256"] != bundle["checkpoint_sha256"]
        or not args.val_only
        or bundle["metal"]["lookahead_bins"] != 0
    ):
        raise ValueError("A completed, paired training calibration is required before evaluation")
    known = [*record["packs"].values(), *record.get("controls", {}).values()]
    if not any(bundle["metal"]["weight_sha256"] == v["weight_sha256"] for v in known):
        raise ValueError("Expected a frozen control or calibrated pack")
    qc.verify_payload(args.pack, bundle)
    corpus = read(args.corpus)
    validate_corpus(corpus, bundle)
    days, words, frames, encoder_calls, arrivals = set(), 0, 0, 0, 0
    with h5py.File(args.data, "r") as f:
        validation = qc.local_split(f, "val")
        if (
            validation.signature() != bundle["val_index_sha256"]
            or validation.in_channels != bundle["in_channels"]
        ):
            raise ValueError("Validation index or geometry mismatch")
        ids = [t["trial_id"] for t in corpus["trials"]]
        if sorted(ids) != validation.indices(bundle["day_affines"]["day_ids"]):
            raise ValueError("Expected the entire validation cohort")
        for trial in corpus["trials"]:
            i = trial["trial_id"]
            signals = validation.spikes(i).float().contiguous().numpy()
            path = args.corpus.parent / trial["spikes_file"]
            ref = normalize(validation.reference(i))
            if (
                int(validation.days[i]) != trial["day"]
                or trial["bins"] != len(signals)
                or normalize(trial["ref"]) != ref
                or path.is_symlink()
                or path.parent.is_symlink()
                or signals.astype("<f4", copy=False).tobytes() != path.read_bytes()
            ):
                raise ValueError(f"Unpaired validation recording {i}")
            days.add(trial["day"])
            words += len(ref.split())
            frames += trial["bins"]
            arrivals += (trial["bins"] + 15) // 16
            encoder_calls += (min(trial["bins"] + 24, bundle["neural_capacity"]) + 15) // 16
    result = dict(
        split="val",
        checkpoint_sha256=bundle["checkpoint_sha256"],
        val_index_sha256=bundle["val_index_sha256"],
        corpus_sha256=qc.sha256(args.corpus),
        trials=len(ids),
        days=len(days),
        reference_words=words,
        recording_bins=frames,
        arrivals=arrivals,
        encoder_calls=encoder_calls,
        matched_recordings=len(ids),
    )
    write(args.out, result)
    print(qc.stable_json(result))


def build_trace_replay(source: Path, destination: Path):
    """Compile the benchmark with host counters only, using a disposable Swift file.

    SOURCE is a built Metal verification kit. The app and kernel files are read
    unchanged. GPU execution still goes through the queue in queue_metal().
    """
    import platform
    import shutil
    import subprocess

    verify = source / "Verification"
    app = verify / "build" / "MetalApp"
    if not app.is_dir():
        app = source / "App"
    original = app / "V2dBenchmark.swift"
    text = original.read_text()
    # Read the stock timing-array *lengths*, never device tensors. The prompt
    # and forced-tail sizes are known before the corresponding decoder calls.
    substitutions = (
        (
            "    var timing = V2dChunkTiming()",
            """    var timing = V2dChunkTiming()
    guard let traceOutput = ProcessInfo.processInfo.environment["SIRLOIN_WORK_TRACE"],
      let counts = runtime.kernels?.metrics else { throw BenchError("Missing work trace output or metrics") }
    var workTrace = [[Int]]()""",
        ),
        (
            "            if paced { try await timing.waitForArrival(start / 16, from: origin) }",
            """            if paced { try await timing.waitForArrival(start / 16, from: origin) }
            let oldSearches = counts.prefill.count
            let oldSteps = counts.step3.count
            let promptCount = runtime.meta.prefixTokens.count + display.committed.count
            var tails = [Int]()""",
        ),
        (
            "                try runtime.scoreTail(committed: prefix, tail: $0, beam: beam)",
            """                tails.append($0.count)
                return try runtime.scoreTail(committed: prefix, tail: $0, beam: beam)""",
        ),
        (
            "            timing.record(computeMs: elapsed)",
            """            timing.record(computeMs: elapsed)
            let work = [trial.trialId, end, finish, promptCount, counts.prefill.count - oldSearches,
                        counts.step3.count - oldSteps]
            workTrace.append(work + tails)""",
        ),
        (
            "    return try await snapshot(true)",
            """    try JSONEncoder().encode(workTrace).write(to: URL(fileURLWithPath: traceOutput), options: .atomic)
    return try await snapshot(true)""",
        ),
    )
    for old, new in substitutions:
        if text.count(old) != 1:
            raise ValueError(f"Unrecognized benchmark hook {old.strip()}")
        text = text.replace(old, new)
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        instrumented = Path(tmp) / "V2dBenchmark.swift"
        instrumented.write_text(text)
        sources = [
            *sorted((source / "Kernels").glob("*.swift")),
            *(
                app / (name + ".swift")
                for name in (
                    "BenchmarkMetrics",
                    "RunConditions",
                    "CausalStreamingEngine",
                    "V2dBundle",
                    "V2dRuntime",
                    "V2dSearch",
                )
            ),
            instrumented,
            *(
                verify / (name + ".swift")
                for name in ("Replay", "V2dReplay", "V2dSelfTest", "MetalProbe", "KernelChecks")
            ),
        ]
        subprocess.run(
            [
                "xcrun",
                "--sdk",
                "macosx",
                "swiftc",
                "-O",
                "-D",
                "SIRLOIN_METAL",
                "-parse-as-library",
                "-target",
                platform.machine() + "-apple-macosx15.0",
                *map(str, sources),
                "-o",
                str(destination / "Replay"),
            ],
            check=True,
        )
    shutil.copyfile(verify / "build" / "Sirloin.metallib", destination / "Sirloin.metallib")


def queue_metal(args):
    """Submit the actual live benchmark through the designated Mac GPU queue."""
    import subprocess

    manifest = read(args.pack / "bundle_manifest.json")
    if not args.val_only or manifest["split"] != "val" or manifest["metal"]["lookahead_bins"] != 0:
        raise ValueError("A locked, zero-lookahead validation pack is required")
    qc.verify_payload(args.pack, manifest)
    validate_corpus(read(args.corpus), manifest)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    cmd = [
        "gq",
        "submit",
        "--on",
        "mac",
        "--gpu",
        "--project",
        "bit",
        "--cwd",
        str(ROOT),
        "--name",
        "sirloin-cal-" + args.out.stem,
        "--est",
        "6m",
        "--",
        str(args.replay.resolve(strict=True)),
        "--val-only",
        "--v2d",
        str(args.pack.resolve()),
        "--corpus",
        str(args.corpus.resolve()),
        "--compute",
        "CPU_AND_NE",
        "--skip-plans",
        "--policy",
        "confla3_075_hyst015",
        "--modes",
        "beam3",
        "--max-tokens",
        "48",
        "--out",
        str(args.out.resolve()),
    ]
    if getattr(args, "trace", None):
        if args.trace.exists():
            raise FileExistsError(args.trace)
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        sep = cmd.index("--")
        cmd[sep:sep] = ["--env", f"SIRLOIN_WORK_TRACE={args.trace.resolve()}"]
    if args.kv_cache:
        cmd += ["--kv-cache", args.kv_cache]
    if args.ctc_gated:
        cmd.append("--ctc-gated")
    subprocess.run(cmd, check=True)


def paired_reports(baseline, candidate, *, reference_quant="w8"):
    """Audit denominator, policy and row identities before any paired claim."""
    from compare_metal import paired_edits, validate

    fields = (
        "split",
        "checkpoint_sha256",
        "val_index_sha256",
        "is_architecture_stub",
        "policy",
        "max_tokens",
        "final_flush_bins",
        "n_heads",
        "d_model",
        "n_layers",
    )
    if (
        any(baseline[k] != candidate[k] for k in fields)
        or any(baseline.get(k) != candidate.get(k) for k in ("pacing_mode", "os", "device_model"))
        or baseline["is_architecture_stub"]
        or baseline["policy"] != "confla3_075_hyst015"
        or baseline["max_tokens"] != 48
        or baseline["final_flush_bins"] != 24
        or reference_quant not in ("w8", "fp16")
        or baseline["quant"] != reference_quant
    ):
        raise ValueError("Unpaired model or decoding protocol")
    a, b = validate(baseline), validate(candidate)
    keys = sorted(key for key in a if key[0] == "beam3")
    if not keys or set(keys) != {key for key in b if key[0] == "beam3"}:
        raise ValueError("Unpaired trials")
    for k in keys:
        if any(a[k][key] != b[k][key] for key in ("day", "bins", "reference", "reference_words")):
            raise ValueError("Unpaired input")
        for r in (a[k], b[k]):
            if word_errors(r["reference"], r["text"]) != (r["word_edits"], r["reference_words"]):
                raise ValueError("Incorrect edit count in replay")
    counts = candidate["modes"]["beam3"]
    return dict(
        trials=len(keys),
        words=counts["reference_words"],
        edits=counts["word_edits"],
        wer=counts["word_edits"] / counts["reference_words"],
        identical_ids=sum(a[k]["ids"] == b[k]["ids"] for k in keys),
        identical_text=sum(a[k]["text"] == b[k]["text"] for k in keys),
        **paired_edits(a, b, keys),
    )


def profile_export(args):
    """Extract a calibrated, checkpoint-bound spec without copying weights."""
    record = read(args.source)
    record = record.get("calibration", record)
    profile = record["profiles"][args.name]
    if (
        record["split"] != "train"
        or profile["split"] != "train"
        or profile["train_index_sha256"] != record["train_index_sha256"]
        or profile["checkpoint_sha256"] != record["checkpoint_sha256"]
        or hashlib.sha256(qc.stable_json(profile).encode()).hexdigest()
        != record["packs"][args.name]["profile_sha256"]
    ):
        raise ValueError("Invalid calibration metadata or profile digest")
    qc.Geometry(**record["geometry"]).validate(profile["tensors"])
    if args.out.exists():
        raise FileExistsError(args.out)
    write(args.out, profile)


def replay_table(w8, paths, cohort, verified, calibration):
    """Pair every arm to the exact trials, references and checkpoint, excluding private data."""
    from compare_metal import paired_edits, validate

    from bit_experiments.textmetrics import normalize

    if (
        calibration.get("split") != "train"
        or verified.get("split") != "val"
        or verified["trials"] != len(cohort["trials"])
        or verified["reference_words"] != w8["modes"]["beam3"]["reference_words"]
        or not calibration["checkpoint_sha256"] == verified["checkpoint_sha256"] == w8["checkpoint_sha256"]
        or not verified["val_index_sha256"] == w8["val_index_sha256"] == cohort["val_index_sha256"]
    ):
        raise ValueError("Validation and training provenance differ")
    validate_corpus(cohort, w8)
    controls = calibration.get("controls", {})
    known = {**calibration["packs"], **calibration.get("ablations", {}), **controls}
    # Cache and wake policies must use exactly the corresponding weight payload.
    variants = {
        "gate": ("w8", "fp16", True),
        "q8_0": ("w8", "q8_0", False),
        "q8_decoder": ("w8", "q8_decoder", False),
        "w8_cross_control": ("w8", "fp16", False),
        "q8_cross": ("w8", "q8_cross", False),
        "q8_source": ("w8", "q8_source", False),
        "w4_q8": ("pure_w4_awq", "q8_0", False),
        "mixed_q8": ("budget_4.75bit", "q8_0", False),
        "save_35pct_q8": ("save_35pct", "q8_0", False),
        "mixed_q8_gated": ("budget_4.75bit", "q8_0", True),
    }
    reference = validate(w8)
    keys = {("beam3", t["trial_id"]) for t in cohort["trials"]}
    if set(reference) != keys:
        raise ValueError("Incomplete validation replay")
    for t in cohort["trials"]:
        r = reference[("beam3", t["trial_id"])]
        if r["day"] != t["day"] or r["bins"] != t["bins"] or normalize(r["reference"]) != normalize(t["ref"]):
            raise ValueError("Mismatched validation replay input")
    paths = list(paths)
    fp16 = next((read(p) for p in paths if p.stem == "fp16"), None)
    cross_control = next((read(p) for p in paths if p.stem == "w8_cross_control"), None)
    result = {}
    for path in paths:
        arm = path.stem
        if arm in result:
            raise ValueError("Duplicate report name")
        report = read(path)
        row = paired_reports(w8, report)
        if fp16:
            row["vs_fp16"] = paired_reports(fp16, report, reference_quant="fp16")
        if cross_control and arm == "q8_cross":
            row["vs_cross_control"] = paired_reports(cross_control, report)
        k = report["kernels"]
        source, expected_kv, gated = variants.get(arm, (arm, "fp16", False))
        extra = k.get("v2") or {}
        if extra.get("kv_cache", "fp16") != expected_kv or (extra.get("ctc_threshold") is not None) != gated:
            raise ValueError(f"Unexpected cache or gate for {arm}")
        if source != "w8" and source not in known:
            raise ValueError(f"No frozen pack for {arm}")
        if source in known and (
            k["weight_sha256"] != known[source]["weight_sha256"]
            or k["weight_bytes"] != known[source]["weight_bytes"]
        ):
            raise ValueError(f"Report does not match frozen {arm} pack")
        if source == "w8" and k["weight_sha256"] != w8["kernels"]["weight_sha256"]:
            raise ValueError("Unpaired W8 payload")
        row.update(
            quant=report["quant"],
            weight_bytes=k["weight_bytes"],
            weight_sha256=k["weight_sha256"],
            report_sha256=qc.sha256(path),
            arrivals=report["live_chunks_measured"],
            full_chunks=report["latency_ms"]["full_chunk_b3"]["count"],
            timing_ms={
                key: report["latency_ms"][key]
                for key in ("full_chunk_b3", "prefill", "decode_step_b3", "causal_step")
            },
            elapsed_ms=report["task_work"]["beam3"]["elapsed_ms"],
            machine=report["device_model"],
            os=report["os"],
            pacing=report["pacing_mode"],
            max_thermal_state=report["max_thermal_state"],
        )
        for key in ("steps_per_submission", "autoregressive_steps", "search_submissions", "self_kv_bytes"):
            if key in k:
                row[key] = k[key]
        row.update(kv_cache="fp16", gated_arrivals=0)
        for key in (
            "kv_cache",
            "encoder_kv_bytes",
            "cross_kv_bytes",
            "ctc_threshold",
            "gated_arrivals",
            "self_capacity",
            "source_capacity",
            "indirect_searches",
        ):
            if key in extra:
                row[key] = extra[key]
        if all(key in row for key in ("self_kv_bytes", "encoder_kv_bytes", "cross_kv_bytes")):
            row["allocated_kv_bytes"] = sum(
                row[k] for k in ("self_kv_bytes", "encoder_kv_bytes", "cross_kv_bytes")
            )
            row["allocated_weight_plus_kv_bytes"] = row["allocated_kv_bytes"] + row["weight_bytes"]
        if extra.get("work"):
            row["metal_work"] = extra["work"]
        result[arm] = row
    # Isolate a single switch (calibration, cache precision, or wake gating).
    # The comparisons above already verified each arm against the common W8 inputs.
    filenames = {p.stem: p for p in paths}
    for arm, prior in (
        ("pure_w4_awq", "w4"),
        ("w4_q8", "pure_w4_awq"),
        ("mixed_q8", "budget_4.75bit"),
        ("save_35pct_q8", "save_35pct"),
        ("mixed_q8_gated", "mixed_q8"),
    ):
        if arm in result and prior in result:
            before, after = (validate(read(filenames[k])) for k in (prior, arm))
            result[arm]["paired_control"] = dict(
                arm=prior,
                identical_ids=sum(before[i]["ids"] == after[i]["ids"] for i in keys),
                **paired_edits(before, after, sorted(keys)),
            )
    return result


def policy_table(directory, w8, verified, *, adaptive):
    """Pair CPU counterfactuals with W8 Metal, preserving within-engine comparisons."""
    from compare_metal import paired_edits, validate

    settings = read(directory / "settings.json")
    if (
        settings["split"] != "val"
        or settings.get("work_schema") != 2
        or settings["corpus_sha256"] != verified["corpus_sha256"]
        or settings.get("weight_sha256") != w8["kernels"]["weight_sha256"]
        or settings["checkpoint_sha256"] != w8["checkpoint_sha256"]
        or settings["val_index_sha256"] != w8["val_index_sha256"]
        or settings["policy"] != w8["policy"]
        or settings["max_tokens"] != w8["max_tokens"]
        or settings["flush_bins"] != w8["final_flush_bins"]
        or settings["quant"] != "w8"
        or settings["kv"] not in (("fp16",) if adaptive else ("cross", "decoder", "all"))
        or settings["taus"] != (list(qc.TAUS) if adaptive else [])
    ):
        raise ValueError("CPU and Metal replay protocol differ")
    metal = {i: r for (mode, i), r in validate(w8).items() if mode == "beam3"}
    rows = [json.loads(line) for line in (directory / "trials.jsonl").read_text().splitlines()]
    if len(rows) != len(metal) or set(metal) != {r["trial"] for r in rows}:
        raise ValueError("Expected all validation trials")
    expected = {"beam3"}
    if adaptive:
        expected.update({"gated", "pruned", *map(str, qc.TAUS)})
    for row in rows:
        ref = metal[row["trial"]]
        if (
            row["day"] != ref["day"]
            or row["words"] != ref["reference_words"]
            or row["arrivals"] != (ref["bins"] + 15) // 16
            or set(row["arms"]) != expected
            or any(
                arm["prefill"] + arm["skipped"] != row["arrivals"]
                or (key != "gated" and arm["skipped"])
                or (key in {"beam3", "gated", "pruned"} and arm["b1"])
                or any(type(arm[k]) is not int or arm[k] < 0 for k in (*qc.Work.__annotations__, "edits"))
                for key, arm in row["arms"].items()
            )
        ):
            raise ValueError("CPU and Metal recordings differ")
    summary = summarize_search(rows, adaptive=adaptive)
    summary["settings"] = settings

    def counts(pairs):
        return {
            r["trial"]: dict(word_edits=arm["edits"], reference_words=r["words"], day=r["day"])
            for r, arm in pairs
        }

    baseline = counts((r, r["arms"]["beam3"]) for r in rows)
    summary["vs_w8_metal"] = paired_edits(metal, baseline, sorted(metal))
    summary["vs_w8_metal"]["identical_ids"] = sum(
        metal[r["trial"]]["ids"] == r["arms"]["beam3"]["ids"] for r in rows
    )
    if adaptive:
        for name in ("gated", "pruned", "cross_fitted"):
            pairs = qc.cross_fit(rows)[1] if name == "cross_fitted" else [(r, r["arms"][name]) for r in rows]
            target = summary[name] if name == "cross_fitted" else summary["arms"][name]
            target["vs_beam3"] = paired_edits(baseline, counts(pairs), sorted(metal))
    return summary


def compare_cpu_paths(baseline_path, candidate_path):
    """Match CPU simulations by recording, independently of the Metal implementation."""
    from compare_metal import paired_edits

    def index(path):
        rows = {}
        for line in (path / "trials.jsonl").read_text().splitlines():
            trial = json.loads(line)
            arm = trial["arms"]["beam3"]
            rows[trial["trial"]] = dict(
                ids=arm["ids"], day=trial["day"], reference_words=trial["words"], word_edits=arm["edits"]
            )
        return rows

    base, candidate = index(baseline_path), index(candidate_path)
    if base.keys() != candidate.keys():
        raise ValueError("Unpaired cache replays")
    return {
        **paired_edits(base, candidate, sorted(base)),
        "identical_ids": sum(r["ids"] == candidate[i]["ids"] for i, r in base.items()),
    }


def certified_table(directory, prior):
    """Require the same inputs, fitted thresholds, beam paths and exact restart accounting."""
    rows = [json.loads(line) for line in (directory / "trials.jsonl").read_text().splitlines()]
    previous = [json.loads(line) for line in (prior / "trials.jsonl").read_text().splitlines()]
    settings = dict(read(prior / "settings.json"), taus=[])
    cert = certificate_source(prior, settings, [r["trial"] for r in rows])
    if read(directory / "settings.json") != dict(settings, certificate=cert):
        raise ValueError("Certificate did not use the original opposite-parity cutoffs")
    for r, ref in zip(rows, previous, strict=True):
        counts = r["certificate"]
        base = r["arms"]["beam3"]
        candidate = r["arms"]["certified"]
        if (
            any(ref[k] != r[k] for k in ("trial", "day", "words", "arrivals"))
            or base != ref["arms"]["beam3"]
            or any(base[k] != candidate[k] for k in ("ids", "edits", "forced_calls", "forced_rows"))
            or any(type(v) is not int or v < 0 for v in counts.values())
            or any(type(candidate[k]) is not int or candidate[k] < 0 for k in qc.Work.__annotations__)
            or counts["arrivals"] != r["arrivals"]
            or counts["certified"] + counts["fallbacks"] != counts["narrowed"]
            or counts["narrowed"] > r["arrivals"]
            or counts["fallback_changes"] > counts["fallbacks"]
            or counts["replay_steps"] > candidate["b3"]
            or counts["accepted_singletons"] + counts["discarded_singletons"] != candidate["b1"]
            or candidate["prefill"] != r["arrivals"] + counts["fallbacks"]
            or candidate["skipped"]
        ):
            raise ValueError("Incorrect reference, result or fallback accounting")
    return dict(**summarize_search(rows, adaptive=False), settings=cert)


def bytes_at_workload(geometry, profiles, verified, work):
    specs = {mode: mode for mode in ("fp16", "w8", "w6", "w4")}
    specs.update(profiles)
    costs = {}
    for name, profile in specs.items():
        traffic = qc.workload_bytes(
            geometry,
            profile,
            work,
            encoder_calls=verified["encoder_calls"],
            recording_bins=verified["recording_bins"],
        )
        costs[name] = dict(**geometry.size(profile), workload=traffic)
    baseline = costs["w8"]
    for cost in costs.values():
        delta = baseline["weight_bytes"] - cost["weight_bytes"]
        logical = baseline["workload"]["logical_bytes"] - cost["workload"]["logical_bytes"]
        cost.update(
            weight_bytes_saved=delta,
            saved_fraction=delta / baseline["weight_bytes"],
            traffic_saved_fraction=logical / baseline["workload"]["logical_bytes"],
        )
    return dict(geometry=vars(geometry), kv=geometry.kv_bytes(), weights=costs)


def savings(current, reference):
    """Relative work saved against the matching device and precision baseline."""
    return {
        size: {
            part: {k: 1 - current["operations"][size][part][k] / v for k, v in ops[part].items() if v}
            for part in ("incremental", "decoder", "total")
        }
        for size, ops in reference["operations"].items()
    }


def checked_trace(path, trials, row, *, capacity=2556, sink=4, prefix=2):
    """Reconcile host events, timing array lengths and Metal submission counters."""
    if row["steps_per_submission"] != 1 or row.get("indirect_searches", 0):
        raise ValueError("Per-step tracing requires one direct step per submission")
    enc, work = qc.work_from_trace(read(path), trials, capacity=capacity, sink=sink, prefix=prefix)
    if (
        work["steps"] != row["autoregressive_steps"]
        or work["skipped"] != row["gated_arrivals"]
        or enc.arrivals != row["arrivals"]
        or work["prefill"] + work["skipped"] != enc.arrivals
        or work["steps"] + work["prefill"] != row["search_submissions"]
        or work["steps"] != row["timing_ms"]["decode_step_b3"]["count"]
        or work["prefill"] != row["timing_ms"]["prefill"]["count"]
    ):
        raise ValueError(f"Unreconciled timing or work trace {path.name}")
    return enc, work


def check_native_counters(native, geometry, enc, work, ops):
    """Reconcile the Swift v1 counters on their full nonfinal chunk population.

    The native convention shares visible cache rows. It excludes centering
    and positional sidecars, both included in our end-to-end read model.
    """
    if native["version"] != 1 or native["byte_convention"] != "packed_tensor_and_visible_kv_payload":
        raise ValueError("Unrecognized Metal accounting convention")
    phases = (
        ("encoder", "encoder", enc.calls, 16 * enc.calls),
        ("prefill", "prefill", work["prefill"], work["prompt_rows"]),
        ("expansion", "incremental", work["steps"], work["candidate_rows"]),
        ("forced", "forced", work["forced_calls"], work["forced_rows"]),
        ("full_chunk", "total", enc.arrivals, 16 * enc.calls + work["transformer_rows"]),
    )
    verified = {}
    for key, phase, count, rows in phases:
        reported = native.get(key)
        if not count and not reported:
            continue
        expected = ops[phase]
        centering = 16 * geometry.channels * enc.calls if key in ("encoder", "full_chunk") else 0
        metrics = dict(
            macs=expected["macs"] - centering,
            weight_bytes=expected["weight_bytes"] - 2 * geometry.d * rows,
            kv_read_bytes=expected["shared_kv_bytes"],
            kv_write_bytes=expected["kv_write_bytes"],
        )
        if (
            not reported
            or reported["count"] != count
            or reported["macs"]["total"] != metrics["macs"]
            or reported["flops"]["total"] != 2 * metrics["macs"]
            or reported["read_bytes"]["total"] != metrics["weight_bytes"] + metrics["kv_read_bytes"]
            or any(reported["operands"][k] != v for k, v in metrics.items() if k != "macs")
        ):
            raise ValueError(f"Metal work counters disagree with the independent trace at {key}")
        verified[key] = count
    return verified


def add_operations(result, cohort, geometry, medium_costs, trace_dir, meta):
    """Attach context-sensitive arithmetic and payload counts to each replay."""
    calib = result["calibration"]
    profiles = {k: v["tensors"] for k, v in calib["profiles"].items()}
    verified = result["cohort"]
    trials = cohort["trials"]
    sink = 4
    capacity = geometry.capacity - sink
    enc = qc.recording_work([t["bins"] for t in trials], capacity=capacity, sink=sink)
    if (
        enc.arrivals != verified["arrivals"]
        or enc.valid_frames < 1
        or enc.calls != verified["encoder_calls"]
        or enc.recording_bins != verified["recording_bins"]
    ):
        raise ValueError("Encoder work differs from validation inputs")
    result["encoder_work"] = vars(enc)
    specs = {"calibrated": (geometry, profiles)}
    if medium_costs:
        specs["medium_projection"] = (qc.Geometry.whisper("medium"), medium_costs)
    for name, (g, choices) in specs.items():
        storage = result["storage"][name]
        configurations = {
            k: (v, "fp16") for k, v in {**{b: b for b in ("fp16", *qc.BITS)}, **choices}.items()
        }
        configurations.update(
            q8_0=("w8", "q8_0"),
            q8_decoder=("w8", "q8_decoder"),
            q8_cross=("w8", "q8_cross"),
            q8_source=("w8", "q8_source"),
            w4_q8=("w4", "q8_0"),
        )
        if "budget_4.75bit" in choices:
            configurations["mixed_q8"] = (choices["budget_4.75bit"], "q8_0")
        if "save_35pct" in choices:
            configurations["save_35pct_q8"] = (choices["save_35pct"], "q8_0")
        storage["reference_cost"] = {
            k: qc.reference_cost(g, p, kv=kvm) for k, (p, kvm) in configurations.items()
        }
    if trace_dir:
        by_hash = {
            v["weight_sha256"]: k
            for k, v in {**calib["packs"], **calib.get("controls", {}), **calib.get("ablations", {})}.items()
        }
        for arm, row in result["replay"].items():
            path = trace_dir / f"{arm}.json"
            e, work = checked_trace(
                path,
                trials,
                row,
                capacity=capacity,
                sink=sink,
                prefix=len(meta["prefix_tokens"]) if meta else 2,
            )
            if e != enc:
                raise ValueError("Inconsistent encoder workload")
            row.update(trace_sha256=qc.sha256(path), work=work, operations={})
            live, live_work = qc.work_from_trace(
                read(path),
                trials,
                capacity=capacity,
                sink=sink,
                prefix=len(meta["prefix_tokens"]) if meta else 2,
                full_only=True,
            )
            if live.arrivals != row["full_chunks"]:
                raise ValueError("Full nonfinal recording and timing samples disagree")
            row["full_chunk_work"] = dict(encoder=vars(live), decoder=live_work, operations={})
            key = by_hash.get(row["weight_sha256"], row["quant"])
            if key in calib.get("ablations", {}):
                key = "w4"
            # Multiple equal hashes must choose the same matrices on the source
            # geometry. Prefer an arm's own key on projected, larger geometries.
            if arm in profiles:
                key = arm
            if arm in ("mixed_q8_gated", "mixed_q8"):
                key = "budget_4.75bit"
            if arm == "save_35pct_q8":
                key = "save_35pct"
            for name, (g, choices) in specs.items():
                p = choices.get(key, key)
                if name == "calibrated" and g.size(p)["weight_bytes"] != row["weight_bytes"]:
                    raise ValueError("Cost profile does not match deployed weights")
                row["operations"][name] = qc.operation_counts(
                    g, p, enc, work, kv=row["kv_cache"], frontend=calib["frontend"]
                )
                full = qc.operation_counts(
                    g, p, live, live_work, kv=row["kv_cache"], frontend=calib["frontend"]
                )
                row["full_chunk_work"]["operations"][name] = {
                    k: full[k] for k in ("total", "per_arrival", "per_incremental_step")
                }
                if name == "calibrated" and "metal_work" in row:
                    row["native_counts_verified"] = check_native_counters(
                        row["metal_work"], g, live, live_work, full
                    )
    policies = result["adaptive"]
    baseline = policies["arms"]["beam3"]
    if trace_dir:
        for row in result["replay"].values():
            row["savings_vs_w8"] = savings(row, result["replay"]["w8"])
        result["cpu_vs_metal_work_difference"] = {
            k: baseline["work"][k] - v
            for k, v in result["replay"]["w8"]["work"].items()
            if baseline["work"][k] != v
        }
    if meta:
        allowed = qc.lexical_masks(meta, geometry.vocab)[2]
        policies["static"].update(projected_rows=int(allowed.sum()), total_rows=len(allowed))
    for arm, run in {**policies["arms"], "cross_fitted": policies["cross_fitted"]}.items():
        rows = policies["static"].get("projected_rows") if arm == "pruned" else None
        run["operations"] = {
            name: qc.operation_counts(g, "w8", enc, run["work"], vocab_rows=rows, frontend=calib["frontend"])
            for name, (g, _) in specs.items()
        }
    for run in (*policies["arms"].values(), policies["cross_fitted"]):
        run["savings_vs_w8"] = savings(run, baseline)
    if "certification" in result:
        study = result["certification"]
        proof = study["arms"]
        proof["beam3"]["operations"] = baseline["operations"]
        certified = proof["certified"]
        certified["operations"] = {
            name: qc.operation_counts(g, "w8", enc, certified["work"], frontend=calib["frontend"])
            for name, (g, _) in specs.items()
        }
        certified["savings_vs_w8"] = savings(certified, baseline)
        # Alternative cost only. A retained prompt KV and its top three
        # candidates allow a restart without recomputing the prompt. Still
        # charge every speculative row and every full-width replay step.
        saved = {
            key: value
            for key, value in baseline["work"].items()
            if key.startswith("prefill") or key == "prompt_rows"
        }
        retained = qc.work_totals([certified["work"] | saved])
        study["retained_prompt_estimate"] = dict(
            work=retained,
            operations={
                name: qc.operation_counts(g, "w8", enc, retained, frontend=calib["frontend"])
                for name, (g, _) in specs.items()
            },
        )
        estimate = study["retained_prompt_estimate"]
        estimate["savings_vs_w8"] = savings(estimate, baseline)
    for mode, record in result["cache_diagnostics"].items():
        kv = {"fp16": "fp16", "cross": "cross", "decoder": "q8_decoder", "all": "q8_0"}[mode]
        run = record["arms"]["beam3"]
        run["operations"] = {
            name: qc.operation_counts(g, "w8", enc, run["work"], kv=kv, frontend=calib["frontend"])
            for name, (g, _) in specs.items()
        }
        run["savings_vs_w8"] = savings(run, baseline)
    if medium_costs:
        for depth, storage in result["storage"]["decoder_depth_projection"].items():
            g = qc.Geometry.whisper("medium", decoder_layers=int(depth))
            storage["fixed_search_w8"] = qc.operation_counts(g, "w8", enc, policies["arms"]["beam3"]["work"])
            storage["fixed_search_w4"] = qc.operation_counts(g, "w4", enc, policies["arms"]["beam3"]["work"])
            storage["reference_cost"] = qc.reference_cost(g, "w4")


def summarize(args):
    """Reduce paired runs to shareable metrics. No references or individual IDs in the result."""
    verified = read(args.verified)
    if qc.sha256(args.corpus) != verified["corpus_sha256"]:
        raise ValueError("Different validation corpus")
    calibration = read(args.calibration)
    extra = {}
    for name, path in args.ablation:
        source = read(Path(path))
        options = {"clip_w4": "independent", "feedback_w4": "basic", "dyadic_w4": "refine"}
        if (
            name not in options
            or name in extra
            or source["rounding"] != options[name]
            or source["dyadic"] != (name == "dyadic_w4")
            or any(
                source[k] != calibration[k]
                for k in (
                    "split",
                    "checkpoint_sha256",
                    "train_index_sha256",
                    "activation_ids_sha256",
                    "sensitivity_ids_sha256",
                    "frames_per_trial",
                    "geometry",
                )
            )
        ):
            raise ValueError("Unpaired calibration ablation")
        pack = source["packs"]["pure_w4_awq"]
        extra[name] = {k: pack[k] for k in ("weight_sha256", "weight_bytes")}
        prior = calibration.get("ablations", {}).get(name)
        if prior is not None and prior != extra[name]:
            raise ValueError("Conflicting frozen ablation")
    combined = dict(calibration, ablations={**calibration.get("ablations", {}), **extra})
    cohort = read(args.corpus)
    w8 = read(args.reports / "w8.json")
    arms = replay_table(w8, sorted(args.reports.glob("*.json")), cohort, verified, combined)
    policies = policy_table(args.adaptive, w8, verified, adaptive=True)
    work = policies["arms"]["beam3"]["work"]
    result = dict(
        schema_version=1,
        cohort=verified,
        calibration=calibration,
        calibration_sha256=qc.sha256(args.calibration),
        replay=arms,
        adaptive=policies,
        cache_diagnostics={},
        storage={},
    )
    if args.certified_run:
        result["certification"] = certified_table(args.certified_run, args.adaptive)
    for folder in args.cache_run:
        table = policy_table(folder, w8, verified, adaptive=False)
        mode = table["settings"]["kv"]
        if mode in result["cache_diagnostics"]:
            raise ValueError("Duplicate cache diagnostic")
        table["vs_w8_cpu"] = compare_cpu_paths(args.adaptive, folder)
        native = {"all": "q8_0", "decoder": "q8_decoder", "cross": "q8_cross"}.get(mode)
        if native in arms:
            trials = read(args.reports / (native + ".json"))["trials"]
            ids = {r["trial"]: r["ids"] for r in trials if r["mode"] == "beam3"}
            rows = [json.loads(line) for line in (folder / "trials.jsonl").read_text().splitlines()]
            table["vs_q8_metal"] = dict(
                identical_ids=sum(r["arms"]["beam3"]["ids"] == ids[r["trial"]] for r in rows),
                edit_delta=table["arms"]["beam3"]["edits"] - arms[native]["edits"],
            )
        result["cache_diagnostics"][mode] = table
    if extra:
        result["additional_ablations"] = extra
    geometry = qc.Geometry(**calibration["geometry"])
    profiles = {k: v["tensors"] for k, v in calibration["profiles"].items()}
    result["storage"]["calibrated"] = bytes_at_workload(geometry, profiles, verified, work)
    if args.medium_costs:
        m = qc.Geometry.whisper("medium")
        result["storage"]["medium_projection"] = bytes_at_workload(m, read(args.medium_costs), verified, work)
        result["storage"]["decoder_depth_projection"] = {
            str(n): bytes_at_workload(qc.Geometry.whisper("medium", decoder_layers=n), {}, verified, work)
            for n in (24, 23, 20, 18, 12, 6)
        }
    add_operations(
        result,
        cohort,
        geometry,
        read(args.medium_costs) if args.medium_costs else None,
        args.traces,
        read(args.tokenizer_meta) if args.tokenizer_meta else None,
    )
    if args.pruning:
        removal = read(args.pruning)
        if (
            removal["split"] != "train"
            or removal["train_index_sha256"] != calibration["train_index_sha256"]
            or removal["checkpoint_sha256"] != calibration["checkpoint_sha256"]
        ):
            raise ValueError("Pruning and calibration provenance differ")
        result["layer_removal"] = removal
    lengths = {r["trial_id"]: r["bins"] for r in cohort["trials"]}
    if args.conversation:
        result["conversation"] = {}
    for summary, path in args.conversation:
        info = read(summary)
        settings = info["settings"]
        if settings.get("val_only") is not True or settings.get("calibrate_ctc_on_train") is not True:
            raise ValueError("Expected a validation-only session with a training-calibrated CTC gate")
        if path.stem in result["conversation"]:
            raise ValueError("Duplicate conversational replay")
        records = [json.loads(line) for line in path.read_text().splitlines()]
        gate = qc.conversation_savings(records)
        sessions = qc.controller_sessions(records, lengths, tail_bins=round(50 * settings["tail_sec"]))
        result["conversation"][path.stem] = dict(
            split="val",
            ctc_calibration_split="train",
            checkpoint_sha256=info["checkpoint_sha256"],
            trials_sha256=qc.sha256(path),
            ctc_threshold=settings["ctc_thresh"],
            ctc_min_frames=settings["ctc_min_frames"],
            tail_sec=settings["tail_sec"],
            quiet_tail_quanta=info["quiet_tail_quanta"],
            gaps=gate,
            sessions=sessions,
        )
    write(args.out, result)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--val-only",
        required=True,
        action="store_true",
        help="Validation-only project lock. Fitting always reads training data only.",
    )
    cmd = p.add_subparsers(dest="command", required=True)
    f = cmd.add_parser("fit", parents=[common], help="Fit exclusively on the training split")
    f.add_argument("--checkpoint-dir", type=Path, required=True)
    f.add_argument("--data", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--seed", type=int, default=42)
    f.add_argument("--trials", type=int, default=180)
    f.add_argument("--sensitivity-trials", type=int, default=12)
    f.add_argument("--frames", type=int, default=24)
    f.add_argument("--budgets", nargs="+", type=float, default=[4.2, 4.5, 4.75, 4.8, 5.0])
    f.add_argument(
        "--save-percent",
        nargs="*",
        type=float,
        default=[],
        help="Additional W4/W6/W8 profiles with hard savings relative to page-aligned W8",
    )
    f.add_argument(
        "--dyadic", action="store_true", help="Restrict grid candidates to FP32-exact powers of two"
    )
    f.add_argument("--controls", action="store_true", help="Also export uncalibrated controls")
    f.add_argument(
        "--medium-preview",
        action="store_true",
        help="Project training KL density to Medium solely for byte and compute estimates",
    )
    f.add_argument("--clip-only", action="store_true", help="Disable Hessian feedback rounding")
    f.add_argument(
        "--rounding",
        choices=("basic", "refine"),
        default="refine",
        help="Column error feedback, optionally followed by an affine offset refit",
    )
    f.add_argument(
        "--expand-fp16",
        action="store_true",
        help="Supply identical dequantized mixed coefficients for older Metal runtimes",
    )
    sizes = cmd.add_parser("sizes", parents=[common], help="Exact schema-3 bytes, no data required")
    sizes.add_argument("--size", choices=("small", "medium"), required=True)
    sizes.add_argument("--decoder-layers", type=int)
    sizes.add_argument("--quant-profile", type=Path, help="Optional full canonical name to bit map")
    sizes.add_argument("--source-bins", type=int, default=1024)
    sizes.add_argument("--token-count", type=int, default=16)
    sizes.add_argument("--beam", type=int, choices=(1, 3), default=3)
    kv_modes = ("fp16", "q8_decoder", "q8_cross", "q8_source", "q8_0")
    sizes.add_argument("--kv-cache", choices=(*kv_modes, "cross"), default="fp16")
    pruning = cmd.add_parser("prune", parents=[common], help="Train-only decoder pruning preview")
    pruning.add_argument("--checkpoint-dir", type=Path, required=True)
    pruning.add_argument("--data", type=Path, required=True)
    pruning.add_argument("--out", type=Path, required=True)
    pruning.add_argument("--seed", type=int, default=42)
    pruning.add_argument("--skip", type=int, default=180)
    pruning.add_argument("--rank-trials", type=int, default=12)
    pruning.add_argument("--check-trials", type=int, default=24)
    a = cmd.add_parser("analyze", parents=[common], help="CPU frozen W8 policy and KV ablations")
    a.add_argument("--checkpoint-dir", type=Path, required=True)
    a.add_argument("--pack", type=Path, help="Replay the exact packed coefficients, including mixed modes")
    a.add_argument("--corpus", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--limit", type=int)
    a.add_argument("--kv", choices=("fp16", "cross", "decoder", "all"), default="fp16")
    a.add_argument("--adaptive", action="store_true")
    a.add_argument(
        "--certificate-from",
        type=Path,
        help="Check the opposite-fold thresholds with a conservative full-beam fallback",
    )
    verify = cmd.add_parser(
        "verify", parents=[common], help="Post-fit byte check against the validation cache"
    )
    verify.add_argument("--data", type=Path, required=True)
    verify.add_argument("--calibration", type=Path, required=True)
    metal = cmd.add_parser("replay", parents=[common], help="Submit one frozen Metal pack via gq")
    build = cmd.add_parser(
        "build-trace", parents=[common], help="Build a host-counter Replay from an existing Metal kit"
    )
    build.add_argument("--kit", type=Path, default=VERIFY.parent)
    build.add_argument("--out", type=Path, required=True)
    metal.add_argument("--trace", type=Path, help="Per-arrival work file, requires a build-trace binary")
    metal.add_argument("--replay", type=Path, default=VERIFY / "build/Replay")
    metal.add_argument("--kv-cache", choices=kv_modes)
    metal.add_argument("--ctc-gated", action="store_true")
    for opt in (verify, metal):
        opt.add_argument("--corpus", type=Path, required=True)
        opt.add_argument("--pack", type=Path, required=True)
        opt.add_argument("--out", type=Path, required=True)
    pair = cmd.add_parser("pair", parents=[common], help="Pair one Metal result against W8")
    pair.add_argument("--w8", type=Path, required=True)
    pair.add_argument("--candidate", type=Path, required=True)
    profile = cmd.add_parser(
        "profile", parents=[common], help="Extract one train-derived --quant-profile file"
    )
    profile.add_argument("--source", type=Path, required=True, help="calibration.json or benchmark JSON")
    profile.add_argument("--name", required=True)
    profile.add_argument("--out", type=Path, required=True)
    summary = cmd.add_parser("summarize", parents=[common], help="Audit and aggregate paired results")
    for flag in ("calibration", "verified", "corpus", "reports", "adaptive", "out"):
        summary.add_argument("--" + flag, type=Path, required=True)
    summary.add_argument("--cache-run", type=Path, action="append", default=[])
    summary.add_argument("--certified-run", type=Path)
    summary.add_argument("--ablation", nargs=2, action="append", default=[], metavar=("ARM", "CALIBRATION"))
    summary.add_argument("--pruning", type=Path)
    summary.add_argument("--medium-costs", type=Path)
    summary.add_argument("--traces", type=Path, help="Per-arm host work traces named like the replay reports")
    summary.add_argument("--tokenizer-meta", type=Path, help="Token eligibility metadata from the W8 pack")
    summary.add_argument(
        "--conversation", type=Path, nargs=2, action="append", default=[], metavar=("SUMMARY", "TRIALS")
    )
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.command == "fit":
        fit(args)
    elif args.command == "prune":
        prune(args)
    elif args.command == "analyze":
        analyze(args)
    elif args.command == "profile":
        profile_export(args)
    elif args.command == "summarize":
        summarize(args)
    elif args.command == "verify":
        verify_corpus(args)
    elif args.command == "build-trace":
        build_trace_replay(args.kit, args.out)
    elif args.command == "replay":
        queue_metal(args)
    elif args.command == "pair":
        print(qc.stable_json(paired_reports(read(args.w8), read(args.candidate))))
    elif args.command == "sizes":
        print(
            qc.stable_json(
                make_sizes(
                    args.size,
                    args.decoder_layers,
                    read(args.quant_profile) if args.quant_profile else None,
                    source_bins=args.source_bins,
                    token_count=args.token_count,
                    beam=args.beam,
                    kv=args.kv_cache,
                )
            )
        )


if __name__ == "__main__":
    main()
