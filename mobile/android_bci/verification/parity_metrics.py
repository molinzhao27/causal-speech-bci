"""Strict, non-vacuous Android replay gates. All aggregate errors use FP64."""

from __future__ import annotations

import hashlib
import math

import numpy as np
from pack_io import check_hash, validation


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


# Official all-days validation cohorts. Never use the input length as the target.
EXPECTED_TRIALS = {
    ("sirloin", 512): 713,
    ("sirloin", 256): 440,
    ("fettuccine", 512): 713,
    ("fettuccine", 256): 440,
    ("studio", 512): 771,
    ("qwen35", None): 713,
}


def full_validation(case):
    require(
        not case.synthetic and not any(d.get("is_architecture_stub") for d in (case.corpus, case.golden)),
        "Synthetic fixtures cannot certify real validation parity",
    )
    pipeline = case.pipeline
    channels = None if pipeline == "qwen35" else case.manifest.get("in_channels")
    count = EXPECTED_TRIALS.get((pipeline, channels))
    require(count is not None, f"No expected full-validation count for {pipeline} with {channels} channels")
    rows = case.corpus.get("clips" if pipeline == "studio" else "trials")
    require(isinstance(rows, list) and len(rows) == count, f"Expected all {count} {pipeline} validation trials")
    if pipeline == "qwen35":
        # Scores are deduplicated by string, not by validation trial. Check the
        # original three N-best lists and their complete candidate mapping.
        import sys
        from pathlib import Path

        root = Path(__file__).resolve().parents[3]
        for path in (root / "scripts", root / "mobile/iphone_causal_bci/Verification"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        from export_qwen35_metal import T15_VAL_INDEX_SHA256
        from qwen35_reference import NBEST

        validation(case.corpus, T15_VAL_INDEX_SHA256)
        require(case.corpus.get("source") == NBEST, "Expected the pinned T15 validation N-best")
        require(
            all(type(r.get("trial")) is int and r["trial"] == i for i, r in enumerate(rows)),
            "Invalid Qwen validation trial sequence",
        )
        candidates = case.corpus["candidates"]
        require(candidates and candidates == sorted(set(candidates)), "Invalid Qwen candidate index")
        seen = set()
        for row in rows:
            require(row.get("split", "val") == "val", "Non-validation Qwen trial")
            for beam in ("b3", "b8", "b16"):
                ids = row.get(beam)
                require(
                    isinstance(ids, list)
                    and ids
                    and all(type(i) is int and 0 <= i < len(candidates) for i in ids)
                    and len(ids) == len(set(ids)),
                    "Invalid Qwen candidate mapping",
                )
                seen.update(ids)
        require(len(seen) == len(candidates), "Incomplete Qwen candidate coverage")
    else:
        require(len({row["id"] for row in rows}) == count, f"Duplicate {pipeline} validation ID")
        if pipeline == "fettuccine":
            require(any(row["num_bins"] > 1500 for row in rows), "Missing overlength FETTUCCINE trial (T > 1500)")
    return count


def speech_modes(pipeline, manifest):
    if pipeline != "sirloin":
        return ("greedy",)
    return ("greedy", "beam3", "beam8") + (("pass2",) if manifest["pass2_max_bins"] else ())


def _vector(value, name, *, length=None):
    require(
        isinstance(value, list) and all(type(x) in (int, float) and math.isfinite(x) for x in value),
        f"Invalid or nonfinite {name}",
    )
    require(len(value) == length if length is not None else bool(value), f"Wrong {name} count")
    return np.asarray(value, dtype=np.float64)


def _diff(expected, actual):
    diff = actual - expected
    return float(np.abs(diff).max()), float(np.sqrt(np.mean(diff**2)))


def compare_tensor(expected, actual, name):
    require(expected.shape == actual.shape and expected.size > 0, f"Invalid {name} shape")
    require(np.isfinite(expected).all() and np.isfinite(actual).all(), f"Nonfinite {name}")
    x, y = (v.ravel().astype(np.float64) for v in (expected, actual))
    error, rmse = _diff(x, y)
    norm = math.sqrt(np.sum(x * x) * np.sum(y * y))
    cosine = float(np.sum(x * y) / norm) if norm else float(np.array_equal(x, y))
    require(
        error <= 0.05 and rmse <= 0.005 and cosine >= 0.99999,
        f"{name} max_abs={error:.9g}, rmse={rmse:.9g}, cosine={cosine:.9g}",
    )
    return {"max_abs": error, "rmse": rmse, "cosine": cosine}


def _probe(probes, key, golden, shape):
    path = probes / (key + ".bin")
    dtype = np.dtype("u1" if key.endswith("_winner") else "<f4")
    require(path.stat().st_size == math.prod(shape) * dtype.itemsize, f"Wrong {key} byte count")
    expected = golden[key]
    require(expected.shape == shape and expected.dtype == dtype, f"Invalid reference for {key}")
    return expected, np.fromfile(path, dtype).reshape(shape)


def speech(pipeline, manifest, corpus, expected, report, golden, probes):
    """Check all trial IDs, emission paths and probe buffers including Pass 2."""
    live = pipeline == "sirloin"
    trials = corpus["trials"]
    require(
        trials and len(trials) == len(report["trials"]) == len(expected["trials"]),
        "Missing or additional speech trials",
    )
    counts = {"trials": len(trials), "tokens": 0, "overlength": 0}
    worst = {}
    if live:
        counts.update(
            future_boundaries=0,
            max_future_delta=0.0,
            blank_winner_flips=0,
            ctc_blank_max_abs=0.0,
            ctc_nonblank_max_abs=0.0,
            ilme_max_abs=0.0,
        )
    vocab, width = manifest["vocab_size"], manifest["d_model"]
    for i, (trial, ref, got) in enumerate(zip(trials, expected["trials"], report["trials"], strict=True)):
        require(got["id"] == ref["id"] == trial["id"], f"Trial order mismatch at row {i}")
        n = trial["num_bins"]
        if n > 1500:
            counts["overlength"] += 1
        for mode in speech_modes(pipeline, manifest):
            ids = got[mode]["token_ids"]
            require(
                isinstance(ids, list)
                and ids == ref[mode]["token_ids"]
                and all(type(v) is int and 0 <= v < vocab for v in ids),
                f"Trial {i} {mode} token IDs differ",
            )
            counts["tokens"] += len(ids)
        forced = (len(trial["decoder_input_ids"]), vocab)
        shapes = {"logits": forced, "encoder_hidden": (n if live else 1500, width)}
        if live and manifest["pass2_max_bins"]:
            shapes.update(
                pass2_logits=forced, pass2_encoder_hidden=(manifest["prefix_sink_bins"] + trial["revision_bins"], width)
            )
        for name, shape in shapes.items():
            key = f"trial_{i}_{name}"
            metrics = compare_tensor(*_probe(probes, key, golden, shape), key)
            previous = worst.setdefault(name, metrics)
            for k, value in metrics.items():
                previous[k] = (min if k == "cosine" else max)(previous[k], value)
        if not live:
            continue
        cuts = trial["future_cuts"]
        require(
            type(got["future_boundaries"]) is int
            and got["future_boundaries"] == ref["future_boundaries"] == len(cuts) > 0,
            f"Trial {i} incomplete future perturbation coverage",
        )
        require(
            type(got["max_future_delta"]) in (float, int) and got["max_future_delta"] == ref["max_future_delta"] == 0.0,
            f"Trial {i} nonzero future perturbation",
        )
        counts["future_boundaries"] += len(cuts)
        for name in ("ctc_blank", "ctc_nonblank", "ctc_blank_winner"):
            a, b = _probe(probes, f"trial_{i}_{name}", golden, (n,))
            require(all(np.all((v >= 0) & (v <= 1)) for v in (a, b)), f"Invalid {name} probabilities")
            if name.endswith("_winner"):
                flips = int(np.count_nonzero(a != b))
                require(not flips, f"Trial {i} has {flips} CTC blank-winner changes")
            else:
                delta = float(np.abs(a.astype("f8") - b).max())
                require(delta <= 0.002, f"Trial {i} {name} max_abs={delta:.9g}")
                counts[name + "_max_abs"] = max(counts[name + "_max_abs"], delta)
        paths = len(corpus["ilme_paths"])
        require(paths, "Missing ILME paths")
        a, b = (_vector(r["ilme_logprobs"], "ILME", length=paths) for r in (ref, got))
        delta = float(np.abs(a - b).max())
        require(delta <= 0.001, f"Trial {i} silence-conditioned ILME max_abs={delta:.9g}")
        counts["ilme_max_abs"] = max(counts["ilme_max_abs"], delta)
    return dict(counts, **worst)


def _qwen_values(scores, token_scores, counts):
    summed = _vector(scores, "sentence log probabilities", length=len(counts))
    require(isinstance(token_scores, list) and len(token_scores) == len(counts), "Missing token scores")
    rows = [
        _vector(row, f"candidate {i} tokens", length=n)
        for i, (row, n) in enumerate(zip(token_scores, counts, strict=True))
    ]
    for i, (sentence, row) in enumerate(zip(summed, rows, strict=True)):
        if not len(row):
            require(sentence == -50.0, "Empty candidate sentinel must be -50.0")
        else:
            require((row <= 0).all() and abs(row.sum() - sentence) <= 0.001, f"Inconsistent candidate {i} score")
    return summed, np.concatenate(rows)


def qwen35(corpus, expected, report, repeat):
    candidates = corpus["candidates"]
    require(
        candidates and expected["format"] == corpus["format"] and expected["candidates"] == candidates,
        "Wrong candidate format or order",
    )
    require(
        repeat is not None and report["format"] == repeat["format"] == corpus["format"],
        "Wrong native Qwen prompt format",
    )
    counts = [len(row) for row in expected["bf16_token_scores"]]
    require(len(counts) == len(candidates) and sum(counts) > 0, "Incomplete Qwen token reference")
    for text, n in zip(candidates, counts, strict=True):
        require((n == 0) == (text == "" and corpus["format"] == "rawLower"), "Wrong empty candidate length")
    digest = check_hash(report["probability_sha256"], "probability_sha256")
    require(digest == repeat["probability_sha256"], "Nondeterministic probability SHA-256")
    for key in ("scores", "token_scores", "flat_scores", "flat_token_scores"):
        require(report[key] == repeat[key], f"Nondeterministic Qwen {key}")
    trie = _qwen_values(report["scores"], report["token_scores"], counts)
    require(
        hashlib.sha256(trie[1].astype("<f4").tobytes()).hexdigest() == digest,
        "Probability SHA-256 does not match the reported token scores",
    )
    flat = _qwen_values(report["flat_scores"], report["flat_token_scores"], counts)
    bf16 = _qwen_values(expected["bf16_scores"], expected["bf16_token_scores"], counts)
    result = {"candidates": len(candidates), "tokens": sum(counts), "probability_sha256": digest}
    for i, key, bound in ((0, "sentence", 0.18), (1, "token", 0.07)):
        max_abs, _ = _diff(trie[i], flat[i])
        require(max_abs <= 1e-5, f"Qwen {key} trie vs flat max_abs={max_abs:.9g}")
        _, rmse = _diff(trie[i], bf16[i])
        require(rmse <= bound, f"Qwen {key} BF16 RMSE={rmse:.9g}")
        result[key + "_trie_flat_max_abs"] = max_abs
        result[key + "_bf16_rmse"] = rmse
    require("scores" in expected and "token_scores" in expected, "Missing packed Qwen scores or token_scores")
    packed = _qwen_values(expected["scores"], expected["token_scores"], counts)
    for key, left, right in zip(("sentence", "token"), packed, trie, strict=True):
        max_abs, _ = _diff(left, right)
        require(max_abs <= 0.05, f"Qwen {key} vs packed PyTorch max_abs={max_abs:.9g}")
        result[key + "_packed_max_abs"] = max_abs
    return result


def _arrival(ref, got, name):
    fields = {
        "awake": bool,
        "hold_goal": int,
        "endpoint": str,
        "text": str,
        "hold": int,
        "stable": int,
        "woke": bool,
        "rolled": bool,
        "refreshed": bool,
        "score_bits": int,
    }
    for key, kind in fields.items():
        require(
            type(ref.get(key)) is kind and type(got.get(key)) is kind and ref[key] == got[key],
            f"{name} {key} differs or is missing",
        )
    for row in (ref, got):
        bits = row["score_bits"]
        require(0 <= bits <= 0x3F800000, "Invalid Studio CTC score bits")
        if "score" in row:
            require(
                type(row["score"]) in (int, float)
                and 0 <= row["score"] <= 1
                and int(np.float32(row["score"]).view("<u4")) == bits,
                f"{name} inconsistent Studio CTC score",
            )


def _studio_scores(path, clips):
    """Check the second-highest nonblank probability in each trailing 32-bin window."""
    worst = 0.0
    with np.load(path, allow_pickle=False) as arrays:
        for i, clip in enumerate(clips):
            trace = arrays[f"clip_{i}_ctc_nonblank"]
            n = clip["effective_bins"]
            require(trace.shape == (n,) and np.all((trace >= 0) & (trace <= 1)), "Invalid Studio CTC trace")
            for j, arrival in enumerate(clip["arrivals"]):
                end = min(n, (j + 1) * 16)
                window = trace[max(0, end - 32) : end]
                expected = float(np.partition(window, -2)[-2])
                actual = arrival["score"]
                require(type(actual) in (int, float) and 0 <= actual <= 1, "Invalid Studio CTC score")
                worst = max(worst, abs(actual - expected))
    require(worst <= 0.002, f"Studio CTC score max_abs={worst:.9g}")
    return worst


def studio(corpus, expected, report, *, paired=None, full=False):
    clips = corpus["clips"]
    require(clips and len(clips) == len(report["clips"]) == len(expected["clips"]), "Incomplete Studio clips")
    controls = arrivals = rolls = 0
    for clip, ref, got in zip(clips, expected["clips"], report["clips"], strict=True):
        name = clip["id"]
        require(got["id"] == ref["id"] == name, "Unexpected Studio clip order")
        for key in ("effective_bins", "wakes", "live_text", "rescored_text", "rollovers"):
            require(type(got[key]) is type(ref[key]) and got[key] == ref[key], f"{name} Studio {key} differs")
        expected_bins = clip["bins"]
        if clip["kind"] == "silence" and clip["day"] >= 0 and len(clip["segments"]) > 1:
            # ConversationBlock loops the edited donor ranges for the full
            # clip duration. Short donors never contribute playback samples.
            playable = sum(s["bins"] - 40 for s in clip["segments"] if s["bins"] >= 56)
            require(0 < playable < expected_bins, f"{name} invalid joined donor ranges")
        require(
            got["effective_bins"] == expected_bins > 0
            and len(got["arrivals"]) == len(ref["arrivals"]) == (expected_bins + 15) // 16,
            f"{name} incomplete playback or incorrect right trim",
        )
        if clip["kind"] in ("silence", "listening"):
            controls += 1
            require(
                got["wakes"] == 0 and not any(row["awake"] for row in got["arrivals"]), f"{name} false control wake"
            )
        for i, (a, b) in enumerate(zip(ref["arrivals"], got["arrivals"], strict=True)):
            _arrival(a, b, f"{name} arrival {i}")
        arrivals += len(got["arrivals"])
        rolls += got["rollovers"]
    if full:
        # StudioAudit covers every clip. TurnRescore's 1,076 arrivals are
        # a separate paired trace over four presets and trial 231 with rest.
        require((len(clips), controls, arrivals) == (771, 51, 42286), "Incomplete 771-clip Studio audit")
    total = 0
    if "sequences" in expected or full:
        require(paired is not None and expected.get("sequences"), "Missing paired Studio replay")
        validation(paired, validation(corpus))
        require(paired["paired_mismatches"] == 0, "Paired Studio live trace changed")
        beam_counts = {1: 0, 3: 0}
        for ref, got in zip(expected["sequences"], paired["sequences"], strict=True):
            for key in ("id", "live_text", "rescored_text", "wakes", "rollovers", "effective_bins"):
                require(got[key] == ref[key], f"Paired Studio {key} differs")
            require(ref["arrivals"], "Empty paired Studio take")
            if "beam" in ref:
                require(got["beam"] == ref["beam"], "Paired Studio beam width differs")
            if full:
                require(got["beam"] in beam_counts, "Unexpected paired Studio search width")
                beam_counts[got["beam"]] += len(got["arrivals"])
            for i, (a, b) in enumerate(zip(ref["arrivals"], got["arrivals"], strict=True)):
                _arrival(a, b, f"Paired Studio {ref['id']} arrival {i}")
            total += len(ref["arrivals"])
        require(
            total == paired["paired_arrivals"] and (not full or beam_counts == {1: 538, 3: 538}),
            "Incomplete paired Studio trace",
        )
    return {
        "clips": len(clips),
        "controls": controls,
        "false_wakes": 0,
        "arrivals": arrivals,
        "rollovers": rolls,
        "paired_arrivals": total,
    }


def evaluate(case, report, probes, *, repeat=None, full=False):
    """Never accept an empty native report or infer success from its exit code."""
    index = validation(case.corpus)
    validation(case.golden, index)
    validation(report, index)
    if full:
        full_validation(case)
    if case.pipeline == "qwen35":
        validation(repeat, index)
        result = qwen35(case.corpus, case.golden, report, repeat)
        result["trials"] = len(case.corpus.get("trials", []))
        return result
    if case.pipeline == "studio":
        result = studio(case.corpus, case.golden, report, paired=repeat, full=full)
        if case.synthetic and case.npz:
            result["ctc_score_max_abs"] = _studio_scores(case.npz, report["clips"])
        return result
    with np.load(case.npz, allow_pickle=False) as arrays:
        return speech(case.pipeline, case.manifest, case.corpus, case.golden, report, arrays, probes)
