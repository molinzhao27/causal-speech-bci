#!/usr/bin/env python
"""Compare causal Stage-2 block diffusion and greedy AR on incrementally arriving T15 bins.

Reported latency is acquisition time relative to utterance onset. Each final word's timestamp
is its surviving display time; the cache has no ground-truth word times. A terminal chunk
flushes the common output budget. An append-only control is decoded for each model/chunk size.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from stage2_eval_common import Checkpoint, add_common, read_cache, validate_common, write_json
from bit_experiments.streaming_bdiff import Policy, Stage2Stream, aggregate, stream_trial, trial_metrics


def grid(raw, minimum, multiple=1):
    values = [int(v) for v in raw.split(",")]
    if min(values) < minimum or any(v % multiple for v in values) or len(values) != len(set(values)):
        raise ValueError(f"invalid grid: {raw}")
    return values


def evaluate(args, run, diffusion, rows, chunks, settings):
    ck = Checkpoint(args, run, args.diffusion_checkpoint if diffusion else args.ar_checkpoint)
    if ck.diffusion != diffusion:
        raise ValueError(f"{run}: checkpoint type disagrees with its requested role")
    arm = "diffusion" if diffusion else "ar"
    result = {}
    for ms in chunks:
        totals = {}
        path = args.out / arm / f"chunk_{ms}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            for i, row in enumerate(rows):
                if diffusion:
                    policies = {f"window_{v}": Policy(window=v) for v in settings}
                else:
                    policies = {f"lag_{v}": Policy(lag=v) for v in settings}
                states = stream_trial(Stage2Stream(ck, trial_id=i), row["spikes"], row["day_idx"], ms, policies,
                                      tokens_per_chunk=args.tokens_per_chunk, max_tokens=args.max_tokens,
                                      remask_thresh=args.remask_thresh)
                first = states.pop("first_draft_without_revision")
                record = dict(trial_id=i, first_draft_events=first.events, policies={})
                for label, state in states.items():
                    metrics = trial_metrics(i, row["sentence"], first, state)
                    totals.setdefault(label, []).append(metrics)
                    record["policies"][label] = dict(metrics=metrics | aggregate([metrics]), events=state.events)
                f.write(json.dumps(record, allow_nan=False) + "\n")
        result[ms] = {name: aggregate(values) for name, values in totals.items()}
    return result, ck.provenance


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_common(p)
    p.add_argument("--diffusion-run", required=True)
    p.add_argument("--ar-run", required=True)
    p.add_argument("--diffusion-checkpoint", type=Path, help="diffusion weights directory (default BEST)")
    p.add_argument("--ar-checkpoint", type=Path, help="AR weights directory (default BEST)")
    p.add_argument("--chunk-ms", default="320,640,1280")
    p.add_argument("--commit-lag-chunks", default="0,1,2")
    p.add_argument("--revise-window", default="4,8,16")
    p.add_argument("--remask-thresh", type=float, help="remask trailing tokens below probability (default entire window)")
    p.add_argument("--tokens-per-chunk", type=int, default=2, help="new available token slots per nonterminal chunk")
    args = p.parse_args(argv)
    validate_common(p, args)
    if args.tokens_per_chunk < 1 or (args.remask_thresh is not None and not 0 <= args.remask_thresh <= 1):
        p.error("invalid token budget or remask threshold")
    chunks, lags, windows = grid(args.chunk_ms, 20, 20), grid(args.commit_lag_chunks, 0), grid(args.revise_window, 1)
    _, rows, _ = read_cache(args, spikes=True, training=False)
    report = dict(split=args.split, diffusion_run=args.diffusion_run, ar_run=args.ar_run, bin_ms=20,
                  max_tokens=args.max_tokens, tokens_per_chunk=args.tokens_per_chunk, remask_thresh=args.remask_thresh,
                  latency_origin="utterance onset, neural acquisition clock", dtype=args.dtype)
    report["diffusion"], report["diffusion_provenance"] = evaluate(args, args.diffusion_run, True, rows, chunks, windows)
    gc.collect()
    report["ar"], report["ar_provenance"] = evaluate(args, args.ar_run, False, rows, chunks, lags)
    write_json(args.out / "summary.json", report)


if __name__ == "__main__":
    main()
