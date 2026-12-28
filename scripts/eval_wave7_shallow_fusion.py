#!/usr/bin/env python3
"""Matched-width causal C-beam reranking and incremental OLMo-2 fusion.

Each worker writes one JSONL shard and a word-weighted summary. The plain
C beam in cal_select shards can also drive spoken-LoRA checkpoint selection.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import build_wave7_block_split as blocks
import eval_surprisal_multilm as reference
import eval_wer2_phase0 as phase
from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import fettuccine_data as fd
from bit_experiments import whisper_ensemble as we
from bit_experiments.textmetrics import normalize, word_errors

MODEL = "allenai/OLMo-2-0425-1B"


def load_expert(path, device, manifest, split):
    state, digest = fd.load_checkpoint(path)
    info = fd.read_run_info(path.parent)
    trained = state["manifest"]
    fd.verify_training_days(trained, info["manifest"])
    if trained.get("train_index_sha256") != manifest["train_index_sha256"]:
        raise ValueError("Checkpoint trained on a different cache")
    if split != "val" or trained.get("block_split_sha256") is not None:
        if (trained.get("block_split_sha256") != manifest["split_sha256"]
                or trained.get("train_ids_sha256") != manifest["train_ids_sha256"]
                or trained.get("selection_split") != "cal_select"):
            raise ValueError("Calibration requires a matching Wave 7 inner-only checkpoint")
    model, tokenizer = cw.load_causal_model(path.parent)
    if (not model.adapter.causal or model.lookahead_bins != 0
            or model.unet_causal_mode not in cw.FRAME_CAUSAL_MODES
            or model.in_channels != 512 or model.whisper.config.vocab_size != 51864):
        raise ValueError("Expected a zero-lookahead causal T15 Whisper .en checkpoint")
    cw.restore(model, state["model"])
    model.configure("zero_shot", adapt_augment="off")
    model.to(device).eval().requires_grad_(False)
    key = we.tokenizer_key(tokenizer)
    return phase.Expert(model, tokenizer, key, digest, we.ProjectedDecoder.silence(model, vocab_key=key))


def decisions(texts, scores):
    # Marginalize distinct BPE spellings after applying the same objective
    # to each path, so the two searches differ only in candidate generation.
    grouped = {}
    for text, value in zip(texts, scores, strict=True):
        if not math.isfinite(value):
            raise ValueError("Invalid path score")
        grouped[text] = float(np.logaddexp(grouped.get(text, -math.inf), value))
    unique = list(grouped)
    values = np.array(list(grouped.values()))
    edits, = reference.precompute_edit_matrices([{"texts": unique}])
    return dict(texts=unique, scores=values.tolist(), map=reference.select_map(values),
                mbr=reference.select_mbr(values, edits))


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def run_arm(expert, raw, day, width, scorer, args, *, incremental):
    sync(raw.device)
    start = time.perf_counter()
    encoded = phase.causal_encode(expert.model, raw, day)
    view = we.ProjectedDecoder.from_encoder(expert.model, encoded, vocab_key=expert.key)
    options = {}
    if incremental:
        scorer.lm.eos_checks = 0
        scorer.lm.max_eos_delta = 0.0
        options.update(background=expert.background, gamma_bg=args.gamma_bg, lm_scorer=scorer,
                       lambda_lm=args.lambda_lm, beta_word=args.beta_word, shortlist_mult=args.shortlist_mult)
    paths = we.ensemble_beam([view], [1.0], expert.prompt, width=width, **options)
    ids = [p.tokens for p in paths]
    texts = [normalize(s) for s in expert.tokenizer.batch_decode([list(p) for p in ids], skip_special_tokens=True)]
    scores = [p.logprob for p in paths]
    pool = None
    if not incremental:
        bg = expert.background.sequence_scores(ids, expert.prompt)
        lm = scorer.lm
        unique = list(dict.fromkeys(texts))
        sequences = [reference.encode_candidate_sequence(lm.tokenizer, t, lm.prefix) for t in unique]
        exact = reference.score_sequences_exact_batches(lm.model, sequences, lm.device, batch_size=lm.batch_size)
        lookup = dict(zip(unique, exact, strict=True))
        pool = dict(beam={f"C{width}": list(range(len(ids)))}, texts=texts, lp=dict(C=scores, bg=bg))
        scores = [a - args.gamma_bg * b + args.lambda_lm * lookup[t] - args.beta_word * len(t.split())
                  for a, b, t in zip(scores, bg, texts, strict=True)]
    result = decisions(texts, scores)
    if incremental:
        result.update(eos_checks=scorer.lm.eos_checks, max_raw_kv_delta=scorer.lm.max_eos_delta)
    sync(raw.device)
    result["wall_ms"] = 1000 * (time.perf_counter() - start)
    return result, pool


def measure(result, ref):
    errors = [word_errors(ref, text)[0] for text in result["texts"]]
    return dict(map_edits=errors[result["map"]], mbr_edits=errors[result["mbr"]],
                oracle_edits=min(errors), wall_ms=result["wall_ms"])


def summarize(rows):
    summary = {}
    for width in sorted({row["width"] for row in rows}):
        subset = [r for r in rows if r["width"] == width]
        words = sum(r["words"] for r in subset)
        if not words:
            raise ValueError("No reference words")
        for arm in ("posthoc", "incremental"):
            stats = dict(trials=len(subset), words=words,
                         wall_ms_per_trial=sum(r[arm]["wall_ms"] for r in subset) / len(subset))
            for rule in ("map", "mbr", "oracle"):
                n = sum(r[arm][rule + "_edits"] for r in subset)
                stats[rule + "_edits"] = n
                stats[rule + "_wer_pct"] = 100 * n / words
            if "eos_checks" in subset[0][arm]:
                stats.update(eos_checks=sum(r[arm]["eos_checks"] for r in subset),
                             max_raw_kv_delta=max(r[arm]["max_raw_kv_delta"] for r in subset))
            summary[f"{arm}_B{width}"] = stats
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--val-only", required=True, action="store_true")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--block-split-manifest", type=Path, required=True)
    parser.add_argument("--split", choices=("cal_select", "cal_confirm", "val"), default="cal_select")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--widths", nargs="+", type=int, default=[8, 16, 32])
    parser.add_argument("--shortlist-mult", type=int, default=4)
    parser.add_argument("--gamma-bg", type=float, default=0.22)
    parser.add_argument("--lambda-lm", type=float, default=0.60)
    parser.add_argument("--beta-word", type=float, default=1.0)
    parser.add_argument("--lm-model", default=MODEL)
    parser.add_argument("--lm-batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    args = parser.parse_args(argv)
    if not 0 <= args.worker_id < args.workers or min(args.widths) < 2 or len(set(args.widths)) != len(args.widths):
        parser.error("Expected 0 <= worker-id < workers and distinct widths >= 2")
    device = torch.device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    with h5py.File(args.cache, "r") as cache:
        train = fd.CacheSplit(cache, "train")
        manifest = blocks.load_manifest(args.block_split_manifest, train)
        data = fd.CacheSplit(cache, "val") if args.split == "val" else train
        ids = list(range(len(data.days))) if args.split == "val" else manifest[args.split + "_ids"]
        assigned = ids[args.worker_id::args.workers]
        if not assigned:
            parser.error("Empty worker assignment")
        expert = load_expert(args.checkpoint, device, manifest, args.split)
        try:
            model = AutoModelForCausalLM.from_pretrained(args.lm_model, dtype=dtype, use_kernels=False).to(device)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(args.lm_model, torch_dtype=dtype).to(device)
        lm = we.OLMo2IncrementalScorer(model, AutoTokenizer.from_pretrained(args.lm_model),
                                      batch_size=args.lm_batch_size)
        scorer = we.WordBoundaryLMScorer(expert.tokenizer, lm)
        meta = dict(val_only=True, split=args.split, split_sha256=manifest["split_sha256"],
                    checkpoint_sha256=expert.digest, workers=args.workers, worker_id=args.worker_id)
        out = args.out_dir / args.split
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        with (out / f"shard-{args.worker_id}.jsonl").open("x") as stream:
            for trial in assigned:
                raw, day = data.spikes(trial).float().to(device), int(data.days[trial])
                for width in args.widths:
                    row = dict(**meta, trial=trial, day=day, width=width)
                    for incremental in (False, True):
                        arm = "incremental" if incremental else "posthoc"
                        row[arm], pool = run_arm(expert, raw, day, width, scorer, args, incremental=incremental)
                        if pool is not None:
                            row.update(pool)
                    ref = data.reference(trial)
                    row["words"] = len(normalize(ref).split())
                    for arm in ("posthoc", "incremental"):
                        row[arm].update(measure(row[arm], ref))
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                    rows.append(row)
    summary = dict(**meta, options=vars(args), metrics=summarize(rows))
    payload = json.dumps(summary, indent=2, default=str, allow_nan=False)
    (out / f"summary-{args.worker_id}.json").write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
