#!/usr/bin/env python3
"""Replay the original, ordered parity grid against pinned T15 validation scores."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import editdistance
import numpy as np
from scipy.special import logsumexp

from qwen35_reference import BACKGROUND, FORMATS, MODELS, NBEST, pinned, validation

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from bit_experiments.textmetrics import word_errors

GAMMAS = [0., .15, .30, .45, .60, .75, .90]
LAMBDAS = [.2, .4, .6, .8, 1., 1.25, 1.5]
BETAS = [-1., 0., .5, 1., 1.5, 2., 3.]
TEMPS = [.6, 1., 1.5]
REFERENCE_WORDS = 4675


def group(beam, bg):
    """Combine alternative Whisper token paths. ILME uses the strongest path."""
    grouped = {}
    for c in beam:
        grouped.setdefault(c["text"], []).append(c)
    acoustic, background = [], []
    for paths in grouped.values():
        acoustic.append(logsumexp([c["raw_logp"] for c in paths]))
        strongest = max(paths, key=lambda c: c["raw_logp"])
        background.append(bg[json.dumps(strongest["tokens"])])
    return list(grouped), np.asarray(acoustic), np.asarray(background)


def risks(texts):
    words = [t.split() for t in texts]
    d = np.zeros((len(words), len(words)))
    for i, a in enumerate(words):
        for j in range(i):
            d[i, j] = d[j, i] = editdistance.eval(a, words[j])
    return d


def grid(mbr):
    return np.array(list(product(GAMMAS, LAMBDAS, BETAS, TEMPS if mbr else [1.])))


def picks(texts, ac, bg, lm, settings, dist=None):
    gamma, lam, beta, temperature = settings.T[:, :, None]
    words = np.asarray([len(t.split()) for t in texts])
    scores = ac - gamma * bg + lam * lm + beta * words
    if dist is None:
        return scores.argmax(axis=1)
    s = scores / temperature
    post = np.exp(s - logsumexp(s, axis=1, keepdims=True))
    return (post @ dist.T).argmin(axis=1)


def cross_validate(cost, folds, settings, *, selection=None):
    """Select on one fold, evaluate on the other, with the original tie order.

    By default, tune the system being evaluated. An optional BF16 cost table
    freezes the reference settings when transferring them to a Metal model.
    """
    if selection is None:
        selection = cost
    if selection.shape != cost.shape or cost.shape != (len(folds), len(settings)) or set(folds) != {"A", "B"}:
        raise ValueError("Missing fold or inconsistent tuning and evaluation tables")
    held = np.empty(len(cost), dtype=np.int32)
    chosen = {}
    for tune, test in [("A", "B"), ("B", "A")]:
        train = selection[folds == tune].sum(axis=0)
        best = int(train.argmin())
        selected = dict(zip(("gamma", "lambda", "beta", "temp"), settings[best].tolist()))
        held[folds == test] = cost[folds == test, best]
        chosen[f"tune_{tune}_eval_{test}"] = dict(**selected, tune_edits=int(train[best]),
                                                 eval_edits=int(held[folds == test].sum()))
    return dict(edits=int(held.sum()), wer_pct=100 * int(held.sum()) / REFERENCE_WORDS, folds=chosen)


def error_stats(diff):
    a = np.asarray(diff, dtype=np.float64)
    if not a.size:
        return dict(n=0, rmse=None, bias=None, p99_abs=None, max_abs=None)
    return dict(n=a.size, rmse=float(np.sqrt(np.mean(a * a))), bias=float(a.mean()),
                p99_abs=float(np.percentile(np.abs(a), 99)), max_abs=float(np.abs(a).max()))


def percentiles(values):
    return dict(zip(("p50", "p95", "p99"), np.percentile(values, [50, 95, 99]).tolist()))


def probability_hash(trials):
    """Fingerprint the ordered, validated results without retaining any text."""
    digest = hashlib.sha256()
    for r in trials:
        digest.update(np.asarray([r["trial"], len(r["indices"]), *r["indices"]], dtype="<u4"))
        digest.update(np.asarray(r["scores"], dtype="<f8"))
        for lp in r["tokens"]:
            digest.update(np.asarray([len(lp)], dtype="<u4"))
            digest.update(np.asarray(lp, dtype="<f4"))
    return digest.hexdigest()


def validate_scores(run, ref, index, rows, beam):
    if run["beam"] != beam or run["format"] != ref["format"] or run["model"] != ref["model"]:
        raise ValueError("Run and reference do not match")
    ids = [r["trial"] for r in run["rows"]]
    if ids != sorted(set(ids)) or not ids or not 0 <= ids[0] <= ids[-1] < 713:
        raise ValueError("Invalid trial list")
    seq_err, token_err, relative_err = [], [], []
    for r in run["rows"]:
        expected = list(dict.fromkeys(index[c["text"]] for c in rows[r["trial"]][f"b{beam}"]))
        if r["indices"] != expected:
            raise ValueError("Candidate order or membership changed")
        delta = []
        for i, score, lp in zip(expected, r["scores"], r["tokens"], strict=True):
            empty_raw = (not lp and not ref["tokens"][i] and run["format"] == "rawLower"
                         and ref["scores"][i] == score == -50.)
            if not empty_raw and (not lp or not np.isfinite(score) or not np.isfinite(lp).all()
                                  or abs(sum(lp) - score) > 2e-5):
                raise ValueError("Missing or invalid token probabilities")
            delta.append(score - ref["scores"][i])
            token_err.extend(a - b for a, b in zip(lp, ref["tokens"][i], strict=True))
        seq_err.extend(delta)
        relative_err.extend(s - delta[0] for s in delta[1:])
    return dict(sentence=error_stats(seq_err), token=error_stats(token_err),
                relative_to_first=error_stats(relative_err))


def evaluate(data, reference, run=None, beam=8, compare=None):
    rows = validation(data)
    bg = pinned(data / "soup3_bg_logp.json", BACKGROUND)
    for doc in (reference, run, compare):
        if doc is not None and (doc["split"] != "val" or doc["source"] != NBEST or
                                doc["model"] not in MODELS or doc["format"] not in FORMATS):
            raise ValueError("Unexpected data or model")
    index = {s: i for i, s in enumerate(sorted({c["text"] for r in rows
                                               for k in ("b3", "b8", "b16") for c in r[k]}))}
    if len(index) != 9537 or len(reference["scores"]) != len(index) or len(reference["tokens"]) != len(index):
        raise ValueError("Incomplete BF16 reference")
    out = dict(split="val", source=NBEST, model=reference["model"], format=reference["format"], beam=beam)
    if run is not None:
        trials = run["rows"]
        out.update(device=run["device"], weightBytes=run["weightBytes"], sharing=run["sharing"],
                   weightSHA256=run["weightSHA256"], revision=run["revision"],
                   fused=run["fused"], trials=len(trials), error=validate_scores(run, reference, index, rows, beam),
                   probabilitySHA256=probability_hash(trials), init_ms=run["initMs"],
                   ms=percentiles([r["ms"] for r in trials]), gpu_ms=percentiles([r["gpuMs"] for r in trials]),
                   nodes=percentiles([r["nodes"] for r in trials]), head_rows=percentiles([r["rows"] for r in trials]))
        if compare is not None:
            validate_scores(compare, reference, index, rows, beam)
            diffs = []
            for a, b in zip(trials, compare["rows"], strict=True):
                if a["trial"] != b["trial"]:
                    raise ValueError("Unpaired trials")
                diffs.extend(np.subtract(a["scores"], b["scores"]))
            out["paired_error"] = error_stats(diffs)
            out["speedup_ratio_of_medians"] = (float(np.median([r["ms"] for r in compare["rows"]])) /
                                               out["ms"]["p50"])
        if len(trials) != 713:
            return out  # Partial latency runs are never reported as cohort WER.
    settings = {"map": grid(False), "mbr": grid(True)}
    costs = {name: [] for name in settings}
    reference_costs = {name: [] for name in settings}
    words = baseline = 0
    folds = np.array([r["fold"] for r in rows])
    for i, r in enumerate(rows):
        candidates = r[f"b{beam}"]
        edits, count = word_errors(r["ref"], candidates[0]["text"])
        baseline += edits
        words += count
        texts, ac, back = group(candidates, bg)
        bf16 = np.asarray([reference["scores"][index[t]] for t in texts])
        lm = np.asarray(run["rows"][i]["scores"]) if run is not None else bf16
        ed = np.array([word_errors(r["ref"], t)[0] for t in texts])
        for name, configs in settings.items():
            dist = risks(texts) if name == "mbr" else None
            pred = picks(texts, ac, back, lm, configs, dist)
            costs[name].append(ed[pred])
            if run is not None:
                reference_costs[name].append(ed[picks(texts, ac, back, bf16, configs, dist)])
    if words != REFERENCE_WORDS:
        raise ValueError("Unexpected validation word count")
    out.update(trials=len(rows), words=words, unrescored_edits=baseline)
    for name, configs in settings.items():
        matrix = np.stack(costs[name])
        out[name] = cross_validate(matrix, folds, configs)
        if run is not None:
            out[name]["frozen_bf16"] = cross_validate(matrix, folds, configs,
                                                       selection=np.stack(reference_costs[name]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--val-only", action="store_true", required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--run", type=Path, help="Compiled Metal run. Omit for BF16 CV.")
    ap.add_argument("--compare", type=Path, help="Optional paired unoptimized control")
    ap.add_argument("--beam", type=int, choices=[8, 16], required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    load = lambda path: json.loads(path.read_bytes()) if path else None
    out = evaluate(args.data, load(args.reference), load(args.run), args.beam, load(args.compare))
    doc = json.dumps(out, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(doc + "\n")
    print(doc)


if __name__ == "__main__":
    main()
