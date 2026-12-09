#!/usr/bin/env python
"""Daily causal Whisper recalibration on earlier blocks, then offline and t=0 streaming replay.

Each arm/budget/seed is a resumable unit. Within that unit --carry-state carries
learned weights chronologically, while each day's optimizer and schedule start fresh.
"""
from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import hashlib
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import build_historical_t15_alignments as align
import eval_causal_streaming as stream
import eval_conversational_streaming as conv
import train_causal_fettuccine as train_cli
from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import ctc_recal as ctc
from bit_experiments import fettuccine_data as fd
from bit_experiments.fettuccine_streaming import token_word_boundaries
from bit_experiments.fettuccine_whisper import cosine_lr
from bit_experiments.textmetrics import char_errors, word_errors

ZERO, FULL, PREFIX = "zero_shot", "fettuccine_finetune", "fettuccine_finetune_prefix"
ORTHO, SHIFT_ORTHO, UNSUP = ROTATIONS = ("ortho", "shift_scale_ortho", "unsup_ortho")
ARMS = (ZERO, FULL, PREFIX, *ROTATIONS)
OFFLINE = (0, "offline")


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("cache", "checkpoint-dir", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    fd.split_arguments(p)
    p.add_argument("--checkpoint-file", default="BEST.pt", help="Historical checkpoint within --checkpoint-dir.")
    p.add_argument("--eval-cohort", choices=("checkpoint", "fettuccine5", "tail2025", "all_future"),
                   default="all_future")
    p.add_argument("--selection-mode", choices=("prefix", "random"), default="prefix")
    p.add_argument("--budgets", nargs="+", default=["0", "5", "10", "20", "50", "all"])
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--carry-state", action="store_true")
    p.add_argument("--frozen-aligner-ckpt", type=Path)
    p.add_argument("--allow-no-aligner", action="store_true",
                   help="Use synthetic 320 ms silence and full trials for the prefix arm; omit aligned metrics.")
    p.add_argument("--aligner-recal-epochs", type=int, default=30,
                   help="CTC epochs on this day's earlier blocks, reset from historical weights per fit (0 freezes).")
    p.add_argument("--mic-lead-ms", type=float, help="Optional T15 non-final neural-to-microphone offset.")
    p.add_argument("--adapt-epochs", type=int, default=100)
    p.add_argument("--lr", type=float, help="Override the learning rate for all selected arms.")
    p.add_argument("--rotation-lr", type=float, default=1e-3)
    p.add_argument("--finetune-lr", type=float, default=1e-4)
    p.add_argument("--pseudo-min-confidence", type=float, default=.85,
                   help="Minimum geometric mean lexical-token probability for a completed pseudo-label.")
    p.add_argument("--causal-overflow-trim", action="store_true")
    p.add_argument("--overflow-nsp-thresh", type=float, default=.50)
    p.add_argument("--overflow-lead-quanta", type=int, default=6)
    p.add_argument("--beam-size", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--beam-len-pen", type=float, default=.2)
    p.add_argument("--exclude-calibration-repeats", action=argparse.BooleanOptionalAction, default=True,
                   help="Also report WER on texts absent from historical train and the day's earlier calibration pool.")
    p.add_argument("--eval-later-blocks", action="store_true",
                   help="Also score train trials in strictly later blocks than every calibration input.")
    p.add_argument("--save-day-adapters", action="store_true")
    p.add_argument("--eval-conversational", action="store_true")
    p.add_argument("--quiet-tail-quanta", type=int, default=8)
    p.add_argument("--pure-silence-sec", type=float, default=60.)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--chunk-ms", default="640,320")
    p.add_argument("--policies", default="unconstrained,append_only,la3,ar_tail_w2_hyst,conf_085")
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--rclone-dest")
    p.add_argument("--rclone-bin", default="rclone")
    return p


def validate(args):
    if Path(args.checkpoint_file).name != args.checkpoint_file:
        raise ValueError("--checkpoint-file must be a filename within --checkpoint-dir")
    if args.split != "val" or args.allow_test:
        raise ValueError("Future recalibration requires validation-only replay; --allow-test is unavailable")
    if not (0 <= args.pseudo_min_confidence <= 1 and 0 <= args.overflow_nsp_thresh <= 1
            and args.overflow_lead_quanta >= 0 and 0 <= args.beam_len_pen < math.inf):
        raise ValueError("Invalid confidence, overflow or beam settings")
    if not .32 <= args.pure_silence_sec < math.inf:
        raise ValueError("Pure silence must contain at least one 320 ms quantum")
    conv.validate_quiet_tail(args.quiet_tail_quanta, 5)
    if args.eval_later_blocks and args.selection_mode != "prefix":
        raise ValueError("Later-block scoring requires chronological prefix selection")
    if PREFIX in args.arms and not args.frozen_aligner_ckpt and not args.allow_no_aligner:
        raise ValueError("Prefix recalibration needs --frozen-aligner-ckpt or explicit --allow-no-aligner")
    if any(k != "all" and (not k.isdecimal() or str(int(k)) != k) for k in args.budgets):
        raise ValueError("Expected nonnegative integer budgets or all")
    if args.arms == [UNSUP] and "0" not in args.budgets:
        raise ValueError("unsup_ortho requires budget 0")
    if min(args.seeds) < 0 or min(args.batch_size, args.micro_batch_size, args.adapt_epochs,
                                   args.n_boot, args.max_tokens) < 1 or any(not 0 < lr < math.inf for lr in
                (args.lr, args.rotation_lr, args.finetune_lr) if lr is not None):
        raise ValueError("Invalid seed, batch size, epoch count, bootstrap count, token limit or LR")
    if args.aligner_recal_epochs < 0:
        raise ValueError("--aligner-recal-epochs must be nonnegative")
    if args.mic_lead_ms is not None and not math.isfinite(args.mic_lead_ms):
        raise ValueError("--mic-lead-ms must be finite")
    chunks = [int(s) for s in args.chunk_ms.split(",")]
    policies = [s.strip() for s in args.policies.split(",")]
    stream.make_policies(policies)
    if args.beam_size > 1 and any(name.startswith("alignatt") for name in policies):
        raise ValueError("Attention alignment policies require greedy decoding")
    if any(ms <= 0 or ms % stream.QUANTUM_MS for ms in chunks):
        raise ValueError(f"Chunk size must be a positive multiple of {stream.QUANTUM_MS} ms")
    if any(len(set(v)) != len(v) for v in (chunks, policies, args.budgets, args.arms, args.seeds)):
        raise ValueError("Duplicate chunks, policies, budgets, arms or seeds")
    return chunks, policies


def cohort_days(manifest, dataset, name):
    if dataset == "willett_2023_text" and name == "all_future":
        dates = {int(d) for d in manifest["dates"]}
        if max(manifest["past"]) == 15:
            days = list(range(16, 24))
            if not set(days) <= dates:
                raise ValueError("T12 all_future requires days 16 through 23")
        else:
            days = sorted(d for d in dates if d > max(manifest["past"]))
    else:
        days = sorted(fd.cohort_days(manifest, name))
    cohorts = {name: days}
    if dataset == "brandman_2024_text" and name in ("checkpoint", "all_future"):
        for sub, required in (("fettuccine5", range(34, 39)), ("tail2025", range(39, 45))):
            if set(required) <= set(days):
                cohorts[sub] = fd.cohort_days(manifest, sub)
    return cohorts


def check_historical_cutoff(manifest, dataset):
    limit = {"brandman_2024_text": 33, "willett_2023_text": 15}[dataset]
    if not manifest.get("past") or max(manifest["past"]) > limit:
        raise ValueError(f"Refusing {dataset} checkpoint with past days outside historical cutoff {limit}")


class FrozenAligner:
    """Keep historical weights on CPU. Reset the working GRU and optimizer for every fit."""

    def __init__(self, path, manifest, train, device):
        path = path / "BEST.pt" if path.is_dir() else path
        if any(tag in str(path.resolve()) for tag in ("BEST_core", "stage1_ctc", *align.LEAKED_ALIGNMENT_PREFIXES)):
            raise ValueError(f"Refusing non-historical aligner path: {path.resolve()}")
        ckpt, sha = fd.load_checkpoint(path)
        check_historical_cutoff(manifest, train.dataset)
        backbone, run = align.verify_ctc_checkpoint(path, ckpt, manifest, dataset=train.dataset,
                                                    in_channels=train.in_channels)
        if backbone != "gru_phoneme_ctc":
            raise ValueError("Expected a historical scratch GRU CTC checkpoint")
        if "manifest" in run and "manifest" in ckpt and run["manifest"] != ckpt["manifest"]:
            raise ValueError("Conflicting aligner training manifests")
        if any(meta.get("encoder_sha256") for meta in (ckpt, run, run["provenance"])):
            raise ValueError("Refusing encoder_sha256 on a scratch aligner")
        model = ctc.CTCRecal(backbone, train.dataset, init=None)
        model.decoder.load_state_dict(ckpt["model"])
        model.configure("zero_shot", adapt_augment="off")
        self.model = model.requires_grad_(False).to(device).eval()
        self.historical = ckpt["model"]
        self.train_split = train
        self.targets = ctc.PhonemeTargets()
        self.frame_bins = align.FRAME_BINS_BY_BACKBONE[backbone]
        self.meta = dict(sha256=sha, backbone=backbone, past=manifest["past"], provenance=run["provenance"],
                         frame_bins=self.frame_bins, margin=2)

    def recalibrate(self, ids, day, epochs, batch_size):
        self.model.decoder.load_state_dict(self.historical)
        if not epochs or not ids:
            return 0
        self.model.configure("full_finetune", adapt_augment="off")
        optimizer = torch.optim.AdamW(self.model.decoder.parameters(), lr=1e-3, weight_decay=1e-5)
        trials = {i: self.train_split.spikes(i) for i in ids}
        steps = 0
        for epoch in range(epochs):
            torch.manual_seed(42 + day + epoch)
            order = np.random.default_rng([42, day, epoch]).permutation(ids).tolist()
            optimizer.param_groups[0]["lr"] = cosine_lr(epoch, epochs, 1e-3, 1e-4)
            for lo in range(0, len(order), batch_size):
                batch = order[lo:lo + batch_size]
                _, tokens = ctc.train_batch(self.model, optimizer, [trials[i] for i in batch],
                                            self.targets.get(self.train_split, batch))
                steps += int(tokens > 0)
        return steps

    def intervals(self, fit_ids, day, epochs, split, ids, batch_size, prefix):
        steps = self.recalibrate(fit_ids, day, epochs, batch_size)
        self.model.configure("zero_shot", adapt_augment="off")
        self.model.requires_grad_(False).eval()
        with torch.inference_mode():
            data = align.extract_split_alignments(self.model, split, ids, self.targets,
                                                  frame_bins=self.frame_bins, margin=2, batch_size=batch_size)
            stats = data["stats"]
            frozen_per = stats["ctc_per"]
            if steps:
                self.model.decoder.load_state_dict(self.historical)
                rows = ctc.hypotheses(self.model, split, ids, batch_size, self.targets.tokenizer)
                frozen_per = ctc.metrics(self.targets.score(split, rows))["per"]
        intervals = {int(i): iv.tolist() if valid else None for i, iv, valid in
                     zip(data["trial_ids"], data["intervals"], data["intervals_valid"], strict=True)}
        quality = {f"{prefix}_aligner_frozen_per": frozen_per, f"{prefix}_aligner_recal_per": stats["ctc_per"],
                   f"{prefix}_aligner_steps": steps}
        for key in ("exact_word_interval_frac", "median_first_onset_ms", "median_word_dur_ms"):
            quality[(f"cal_{key}" if prefix == "cal" else key)] = stats[key]
        return intervals, quality


def training_settings(info):
    raw = info.get("settings", {})
    if info.get("model_kind") != "causal_fettuccine_whisper" or info.get("alignments_scope") != "past_only_from_scratch":
        raise ValueError("Expected causal_fettuccine_whisper with past_only_from_scratch alignments")
    sha = info.get("alignments_sha256")
    if not isinstance(sha, str) or not sha or any(tag in sha.lower() for tag in align.LEAKED_ALIGNMENT_PREFIXES):
        raise ValueError("Missing or leaked alignments_sha256 in run.json")
    for key in ("stop_mode", "lookahead_bins"):
        if key not in info:
            raise ValueError(f"Missing {key} in run.json")
    if info["lookahead_bins"] != 0 or not info.get("causal_unet", True):
        raise ValueError("Strict causal benchmark requires zero lookahead and a causal U-Net")
    settings = {}
    for key in ("final_flush_pad_ms", "word_end_margin_ms", "lambda_ctc", "silence_ctc_weight"):
        if key not in info and key not in raw:
            raise ValueError(f"Missing {key} in run.json")
        settings[key] = float(info.get(key, raw.get(key)))
    settings["prespeech_crop_prob"] = float(raw.get("prespeech_crop_prob", 0.30))
    if any(v < 0 or not math.isfinite(v) for v in settings.values()) or settings["prespeech_crop_prob"] > 1:
        raise ValueError("Invalid causal training settings in run.json")
    settings["final_pad_bins"] = round(settings["final_flush_pad_ms"] / 20)
    return settings


def arm_lr(args, arm):
    return args.lr if args.lr is not None else (args.rotation_lr if arm in ROTATIONS else args.finetune_lr)


def configure_arm(model, arm):
    condition = arm
    if arm in ROTATIONS:
        blocks = {256: 2, 512: 4}[model.in_channels]
        condition = f"{'shift_scale_' if arm == SHIFT_ORTHO else ''}ortho{blocks}x128"
    elif arm == PREFIX:
        condition = FULL
    model.configure(condition, adapt_augment="on" if arm in (FULL, PREFIX) else "off")
    if any(p.requires_grad for p in model.whisper.model.decoder.parameters()):
        raise RuntimeError("Whisper decoder must remain frozen")
    # All future fits share the same text CE + character CTC objective. Optional v2d
    # phone targets and historical day maps belong to pretraining.
    if getattr(model, "phoneme_ctc_head", None) is not None:
        model.aux_phoneme_ctc_weight = 0.
        model.phoneme_ctc_head.requires_grad_(False)
    if getattr(model, "day_input", None) is not None:
        model.day_input.requires_grad_(False)


def calibration_view(spikes, intervals, capacity, flush):
    if capacity is None or len(spikes) + flush <= capacity:
        return spikes, intervals
    # Keep the full utterance for a full-transcript target, including on long trials.
    view, timing, _ = train_cli.prepare_full_view(spikes, intervals, capacity=capacity, preonset_cap=0,
                                                  flush_bins=0)
    return view, timing


@torch.inference_mode()
def pseudo_labels(model, tokenizer, spikes, ids, args, settings, device):
    """Decode the current frozen teacher before any update. This interface has no references."""
    model.eval()
    labels = {}
    for lo in range(0, len(ids), args.micro_batch_size):
        batch = ids[lo:lo + args.micro_batch_size]
        xs = []
        for i in batch:
            x, _ = calibration_view(spikes(i), None, model.neural_capacity, settings["final_pad_bins"])
            pad = settings["final_pad_bins"]
            if model.neural_capacity is not None:
                pad = min(pad, model.neural_capacity - len(x))
            xs.append(torch.nn.functional.pad(x.to(device), (0, 0, 0, pad)))
        with fd.autocast(device):
            decoded = model.greedy(xs, tokenizer.prefix_tokens, args.max_tokens,
                                   allow_empty_start=True, allow_wait=False)
        for i, pred in zip(batch, decoded, strict=True):
            text = tokenizer.decode(pred.tokens, skip_special_tokens=True)
            if (pred.complete and not pred.waited and stream.normalize(text) and math.isfinite(pred.mean_logprob)
                    and math.exp(pred.mean_logprob) >= args.pseudo_min_confidence):
                labels[i] = text
    return labels


def fit_day(model, tokenizer, split, ids, intervals, arm, seed, day, args, settings, device, *, labels=None):
    """Receives only selected train IDs and their timings. None denotes the explicit fallback."""
    trials = []
    for i in ids:
        ref = labels[i] if arm == UNSUP else split.reference(i)
        tokens = tokenizer(ref, add_special_tokens=False).input_ids
        spans = token_word_boundaries(tokenizer, tokens)
        x, iv = calibration_view(split.spikes(i), intervals.get(i) if intervals else None,
                                 model.neural_capacity, settings["final_pad_bins"])
        trials.append((x, ref, tokens, spans, iv))
    crop_prob = 0.5 if arm == PREFIX else 0.0
    options = dict(eos_id=tokenizer.eos_token_id, wait_token_id=model.wait_token_id,
                   stop_mode=model.stop_mode, word_end_margin_ms=settings["word_end_margin_ms"],
                   crop_prob=crop_prob, prespeech_crop_prob=settings["prespeech_crop_prob"],
                   final_flush_pad_bins=settings["final_pad_bins"], encode_ctc_fn=cw.encode_ctc_text)
    if settings["final_pad_bins"] > 0:
        model.augment.jitter_steps = min(model.augment.jitter_steps, settings["final_pad_bins"])
    lr = arm_lr(args, arm)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=0.1)
    steps = crops = silent = 0
    for epoch in range(args.adapt_epochs):
        rng = np.random.default_rng([seed, day, epoch])
        order = rng.permutation(len(ids))
        optimizer.param_groups[0]["lr"] = cosine_lr(epoch, args.adapt_epochs, lr, min(lr, 1e-5))
        for start in range(0, len(order), args.batch_size):
            batch = []
            for idx in order[start:start + args.batch_size]:
                trial = trials[idx]
                example = train_cli.make_training_example(*trial, rng=rng, **options)
                if arm == PREFIX and intervals is None and rng.random() < crop_prob:
                    # Without timestamps no part of the recorded trial is known to be silent.
                    stop = model.wait_token_id if model.stop_mode == "nocaptions" else tokenizer.eos_token_id
                    example.update(spikes=trial[0].new_zeros((train_cli.QUANTUM_BINS, trial[0].shape[1])),
                                   target=[stop], ctc_target=[], jitter=False, is_crop=True, is_silent=True,
                                   k_words=0, crop_m=1)
                if model.neural_capacity is not None:
                    example["spikes"] = example["spikes"][:model.neural_capacity]
                batch.append(example)
            train_cli.train_causal_batch(model, optimizer, batch, tokenizer.prefix_tokens, args.micro_batch_size,
                                         device, lambda_ctc=settings["lambda_ctc"],
                                         silence_ctc_weight=settings["silence_ctc_weight"])
            steps += 1
            crops += sum(e["is_crop"] for e in batch)
            silent += sum(e["is_silent"] for e in batch)
    return dict(steps=steps, lr=lr, examples=len(ids) * args.adapt_epochs, crop_prob=crop_prob, crops=crops,
                silent_crops=silent, jitter_steps=model.augment.jitter_steps)


def write_jsonl(path, rows):
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def sync_files(args, paths):
    if not args.rclone_dest:
        return True
    for attempt in range(3):
        try:
            subprocess.run([args.rclone_bin, "copy", str(args.out), args.rclone_dest, "--files-from", "-"],
                           input="".join(f"{p.name}\n" for p in paths), text=True, check=True, timeout=300)
            return True
        except (OSError, subprocess.SubprocessError) as exc:
            if attempt == 2:
                warnings.warn(f"Drive sync failed after 3 attempts. Local outputs retained: {exc}")
                return False
            time.sleep(2 ** attempt)


def scoring_alignments(args, aligner, scoring, pools):
    by_day = {}
    if aligner:
        for day, (pool, ids) in sorted(pools.items()):
            if not ids:
                continue
            path = args.out / f"scoring_intervals_day{day}.json"
            if args.resume and path.exists():
                record = json.loads(path.read_text())
                if (record["day"], record["fit_ids"], record["scoring_ids"]) != (day, pool, ids):
                    raise ValueError(f"Scoring interval trial IDs disagree on day {day}")
            else:
                intervals, quality = aligner.intervals(pool, day, args.aligner_recal_epochs, scoring, ids,
                                                       args.micro_batch_size, "eval")
                record = dict(day=day, fit_ids=pool, fit_blocks=[int(aligner.train_split.blocks[i]) for i in pool],
                              scoring_ids=ids, scoring_split=args.split, first_scoring_block=int(min(scoring.blocks[ids])),
                              intervals=intervals, quality=quality)
                fd.write_json(path, record)
            by_day[day] = ({int(i): iv for i, iv in record["intervals"].items()}, record["quality"])
    return by_day


def word_latencies(row):
    """Attach the reference indices behind score_trial's ordered, position-stratified UPL lists."""
    if not row["matched_words"]:
        return []
    ref, hyp = (stream.normalize(row[k]).split() for k in ("ref", "hyp"))
    lags = {pos: [iter(row[f"{kind}_upl_{pos}_ms"]) for kind in ("stab", "comm")]
            for pos in ("final", "nonfinal")}
    words = []
    for i, j in stream.aligned_indices(ref, hyp):
        if i is not None and j is not None and ref[i] == hyp[j]:
            stab, comm = lags["final" if i == len(ref) - 1 else "nonfinal"]
            words.append(dict(ref_word_idx=i, stab_upl_ms=next(stab, None), comm_upl_ms=next(comm, None)))
    return words


class RepeatIndex:
    """Scoring-only text index. A scored train trial cannot exclude itself."""
    def __init__(self, train, past):
        self.train = train
        self.historical = {stream.normalize(train.reference(i)) for i in train.indices(past)}
        self.first_blocks = {}

    def annotate(self, rows, split, pool, day):
        if day not in self.first_blocks:
            first = {}
            for i in pool:  # pool is ordered by block
                first.setdefault(stream.normalize(self.train.reference(i)), int(self.train.blocks[i]))
            self.first_blocks[day] = first
        for row in rows:
            text = stream.normalize(row["ref"])
            earlier = self.first_blocks[day].get(text, math.inf) < split.blocks[row["trial_id"]]
            row["repeat_in_historical_train"] = text in self.historical
            row["repeat_in_calibration_pool"] = bool(earlier)
            row["novel_text"] = not (row["repeat_in_historical_train"] or row["repeat_in_calibration_pool"])


@torch.inference_mode()
def score_trials(args, model, tokenizer, split, ids, pool, day, intervals, chunks, policies,
                 settings, device, mic_lead, repeats, rows, onset):
    source = split.group.name.strip("/")
    def save(key, batch):
        for r in batch:
            r["scoring_split"] = source
        if repeats is not None:
            repeats.annotate(batch, split, pool, day)
        rows[key].extend(batch)

    neural_capacity = getattr(model, "neural_capacity", None)
    save(OFFLINE, train_cli.predict_full_val(model, tokenizer, split, ids, args.micro_batch_size,
                                            device, args.max_tokens, final_flush_pad_bins=settings["final_pad_bins"],
                                            capacity=neural_capacity))
    scored_policies = list(dict.fromkeys([*policies, "unconstrained", "append_only"]))
    for ms in chunks:
        trace = []
        _, _, by_policy, _ = stream.evaluate_chunk_size(
            model, "causal", tokenizer, split, ids, intervals, ms, batch_size=args.micro_batch_size,
            max_tokens=args.max_tokens, device=device, policy_names=scored_policies, allow_empty_start=True,
            start_at_speech_onset=False, onset_no_speech_thresh=None, mic_lead_ms=mic_lead,
            final_flush_pad_ms=settings["final_flush_pad_ms"], word_end_margin_ms=settings["word_end_margin_ms"],
            causal_overflow_trim=args.causal_overflow_trim, overflow_nsp_thresh=args.overflow_nsp_thresh,
            overflow_lead_quanta=args.overflow_lead_quanta, overflow_max_enc_bins=neural_capacity or 1488,
            beam_size=args.beam_size, beam_len_pen=args.beam_len_pen, onset_trace_out=trace)
        onset[ms].extend(dict(r, scoring_split=source) for r in trace)
        for policy in policies:
            for row in by_policy[policy]:
                row["word_latencies"] = word_latencies(row)
            save((ms, policy), by_policy[policy])


@torch.inference_mode()
def conversational_day(args, model, tokenizer, val, ids, intervals, day):
    # Use the standalone evaluator's controller defaults and a matched silence sample across arms/seeds.
    options = copy.copy(args)
    defaults = conv.parser()
    for key in ("w_preroll", "ctc_thresh", "ctc_min_frames", "nsp_wake_thresh", "eos_hold_quanta",
                "false_wake_abort_quanta", "policy", "tail_sec", "all_turn_wake_modes", "max_silence_sessions",
                "seed"):
        setattr(options, key, defaults.get_default(key))
    options.wake_modes = "ctc_gated_decoder"
    options.w_active = min(1488, model.neural_capacity or 1488) // 16 * 16
    if options.w_active < 48:
        raise ValueError("Conversational replay requires at least 48 neural bins")
    decoder = conv.Decoder(model, tokenizer, options)
    return list(conv.evaluate_day(val, ids, ids, intervals, decoder, options, {"uncued_single", "pure_silence"},
                                  np.random.default_rng([42, day]), synthetic_if_no_donors=True, include_cued=False))


def score_group(args, arm, budget, seed, model, base, tokenizer, train, scoring, pools, aligner,
                daily_intervals, chunks, policies, settings, device, mic_lead, repeats, cached_zero=None):
    """Persist a complete independent trajectory before committing its completion marker."""
    stem = f"{arm}_k{budget}_s{seed}"
    streams = [OFFLINE, *itertools.product(chunks, policies)]
    paths = {key: args.out / f"rows_{stem}_chunk{key[0]}_{key[1]}.jsonl" for key in streams}
    traces = {ms: args.out / f"onset_trace_{stem}_chunk{ms}.jsonl" for ms in chunks}
    marker = args.out / f"progress_{stem}.json"
    files = [*paths.values(), *traces.values(),
             *(args.out / f"scoring_intervals_day{d}.json" for d in daily_intervals)]
    conversation_path = args.out / f"conversational_{stem}.jsonl"
    if args.eval_conversational:
        files.append(conversation_path)

    def adapter_path(day):
        return args.out / f"pre_adapter_{stem}_day{day}.pt"

    def include_adapters(sessions):
        files.extend(adapter_path(s["day"]) for s in sessions if "adapter_file" in s)

    def sync_group():
        if sync_files(args, [args.out / "run.json", *files]):
            sync_files(args, [marker])

    def finish(sessions):
        include_adapters(sessions)
        fd.write_json(marker, dict(sessions=sessions, sha256={p.name: align.file_sha256(p) for p in files}))
        sync_group()

    if args.resume and marker.exists():
        saved = json.loads(marker.read_text())
        include_adapters(saved["sessions"])
        for p in files:
            if not p.is_file() or align.file_sha256(p) != saved["sha256"][p.name]:
                raise ValueError(f"Corrupt completed output: {p}")
        sync_group()
        return saved["sessions"], {k: read_jsonl(p) for k, p in paths.items()}

    if cached_zero is not None:
        # Preserve seed-specific filenames and completion markers for downstream readers.
        source_stem = f"{ZERO}_k0_s{args.seeds[0]}"
        for path in (*paths.values(), *traces.values(), *((conversation_path,) if args.eval_conversational else ())):
            tmp = path.with_suffix(".jsonl.tmp")
            shutil.copyfile(path.with_name(path.name.replace(stem, source_stem)), tmp)
            tmp.replace(path)
        finish(cached_zero[0])
        return cached_zero

    rows = {key: [] for key in streams}
    onset = {ms: [] for ms in chunks}
    sessions = []
    conversations = []
    cw.restore(model, base)
    configure_arm(model, arm)
    for day, (pool, val_ids) in sorted(pools.items()):
        chosen = pool if arm == UNSUP else fd.select_budget(pool, budget, seed, day, args.selection_mode)
        audit = dict(day=day, available=len(pool), scoring_ids=val_ids, calibration_ids=[], status="scored")
        sessions.append(audit)
        if chosen is None or (not chosen and budget != "0"):
            audit["status"] = "insufficient_budget"
            continue
        cutoff = max((int(train.blocks[i]) for i in chosen), default=-math.inf)
        later_ids = ([i for i in train.indices([day]) if train.blocks[i] > cutoff]
                     if args.eval_later_blocks else [])
        if not val_ids and not later_ids:
            audit["status"] = "no_scoring_trials"
            # An unscored day can still supply the prior for the next session.
            if not (args.carry_state and chosen):
                continue
        if args.eval_later_blocks:
            audit["later_train_ids"] = later_ids
        if val_ids:
            audit["first_scoring_block"] = int(min(scoring.blocks[val_ids]))
        audit["calibration_ids"] = [] if arm == UNSUP else chosen
        audit["calibration_blocks"] = [int(train.blocks[i]) for i in chosen]
        if not args.carry_state:
            cw.restore(model, base)
            configure_arm(model, arm)  # The checkpoint snapshot excludes the input recalibration map.
        audit["condition"] = model.condition
        audit["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if arm in ROTATIONS and any(p.requires_grad for n, p in model.named_parameters()
                                    if not n.startswith("pre_adapter.")):
            raise RuntimeError("Rotation fitting must freeze every parameter outside the input map")
        if arm != ZERO and (budget != "0" or arm == UNSUP):
            intervals = None
            targets = {}
            if arm == PREFIX and aligner is not None:
                intervals, quality = aligner.intervals(chosen, day, args.aligner_recal_epochs, train, chosen,
                                                       args.micro_batch_size, "cal")
                audit.update(quality)
                audit["aligned_calibration_trials"] = sum(bool(v) for v in intervals.values())
            if arm == UNSUP:
                audit["unlabeled_ids"] = chosen
                labels = pseudo_labels(model, tokenizer, train.spikes, chosen, args, settings, device)
                chosen = list(labels)
                audit["pseudo_labeled_ids"] = chosen
                targets["labels"] = labels
            torch.manual_seed(seed + day)
            audit["fit"] = (fit_day(model, tokenizer, train, chosen, intervals, arm, seed, day,
                                    args, settings, device, **targets) if chosen else
                            dict(steps=0, examples=0, lr=arm_lr(args, arm)))
        if args.save_day_adapters and arm in ROTATIONS:
            path = adapter_path(day)
            state = {k: v.detach().cpu() for k, v in model.pre_adapter.state_dict().items()}
            fd.save_checkpoint(path, dict(condition=model.condition, in_channels=model.in_channels, day=day,
                                          arm=arm, budget=budget, seed=seed, pre_adapter=state))
            audit["adapter_file"] = path.name
        model.eval()
        eval_iv, quality = daily_intervals.get(day, ({}, {}))
        audit.update(quality)
        audit["aligned_scoring_trials"] = sum(bool(v) for v in eval_iv.values())
        for split, ids, timings in ((scoring, val_ids, eval_iv), (train, later_ids, {})):
            if ids:
                score_trials(args, model, tokenizer, split, ids, pool, day, timings, chunks, policies, settings,
                             device, mic_lead, repeats, rows, onset)
        if args.eval_conversational and val_ids:
            conversations.extend(conversational_day(args, model, tokenizer, scoring, val_ids, eval_iv, day))
    if args.eval_conversational:
        write_jsonl(conversation_path, conversations)
    for key, path in paths.items():
        write_jsonl(path, rows[key])
    for ms, path in traces.items():
        write_jsonl(path, onset[ms])
    finish(sessions)
    return sessions, rows


# Numerators and denominators permit corpus-weighted estimates without retaining all seeds' rows.
STREAM_RATES = {
    "normalized_erasure_ref": ("total_erased_words", "ref_words"),
    "word_revision_rate": ("total_erased_words", "total_emitted_words"),
    "pre_onset_hallucination_rate": ("pre_onset_nonempty_chunks", "pre_onset_chunks"),
    "overgen_chunk_rate": ("overgen_chunks", "nonterminal_chunks"),
    "aligned_complete_word_recall": ("aligned_complete_hits", "aligned_complete_total"),
}


def session_counts(rows, streaming):
    pairs = sorted(((r.get("scoring_split", "val"), r["trial_id"]), r["ref"]) for r in rows)
    if len({i for i, _ in pairs}) != len(rows):
        raise ValueError("Duplicate trial in a scored session")
    counts = {k: np.sum([fn(r["ref"], r["hyp"]) for r in rows], axis=0)
              for k, fn in (("wer", word_errors), ("cer", char_errors))}
    if rows and "novel_text" in rows[0]:
        counts["novel_text_only_wer"] = np.sum(
            [word_errors(r["ref"], r["hyp"]) for r in rows if r["novel_text"]] or [(0, 0)], axis=0)
    if streaming:
        for name, (numerator, denominator) in STREAM_RATES.items():
            counts[name] = [sum(r[numerator] for r in rows), sum(r[denominator] for r in rows)]
        for name, prefix in (("mean_stabilized_upl_neural_ms", "stab"), ("mean_commit_upl_neural_ms", "comm")):
            samples = [v for r in rows for pos in ("nonfinal", "final") for v in r[f"{prefix}_upl_{pos}_ms"]]
            counts[name] = [sum(samples), len(samples)]
            nonfinal = [v for r in rows for v in r[f"{prefix}_upl_nonfinal_ms"]]
            counts[name.replace("_ms", "_nonfinal_ms")] = [sum(nonfinal), len(nonfinal)]
    return pairs, counts


def paired_sessions(left, right, cohort, n_boot):
    """Average counts across seeds, resample physical sessions jointly, swap whole-day arm assignments."""
    if left.keys() != right.keys():
        raise ValueError("Paired arms have different seeds")
    days = sorted(set(cohort).intersection(*(set(sessions) for arm in (left, right) for sessions in arm.values())))
    if not days:
        return None
    seeds = sorted(left)
    first = left[seeds[0]]
    for day in days:
        if any(arm[s][day][0] != first[day][0] for arm in (left, right) for s in seeds):
            raise ValueError("Trial IDs or references differ across paired conditions or seeds")
    result = dict(day_ids=days, seeds=seeds, trials=sum(len(first[d][0]) for d in days), bootstrap_draws=n_boot,
                  exact_signflip_min_p=2.0 / 2 ** len(days))
    metrics = first[days[0]][1].keys() & right[seeds[0]][days[0]][1].keys()
    for metric in sorted(metrics):
        # [arm, day, (numerator, denominator)], after averaging counts for the same trials over seeds.
        counts = np.array([[[arm[s][d][1][metric] for d in days] for s in seeds]
                           for arm in (left, right)], dtype=float).mean(axis=1)
        keep = np.all(counts[:, :, 1] > 0, axis=0)
        usable = [d for d, ok in zip(days, keep, strict=True) if ok]
        if not usable:
            result[metric] = None
            continue
        nums, denoms = counts[:, keep, 0], counts[:, keep, 1]
        n = len(usable)
        rng = np.random.default_rng(42)
        draws = rng.integers(n, size=(n_boot, n))
        boots = nums[:, draws].sum(axis=2) / denoms[:, draws].sum(axis=2)
        day_delta = nums[0] / denoms[0] - nums[1] / denoms[1]
        exact = n <= 16
        signs = (np.array(list(itertools.product((-1, 1), repeat=n))) if exact
                 else rng.choice([-1, 1], size=(n_boot, n)))
        pooled = nums.sum(axis=1) / denoms.sum(axis=1)
        # The permutation and bootstrap target the same ratio-of-sums contrast.
        if np.array_equal(denoms[0], denoms[1]):
            permuted = (signs @ (nums[0] - nums[1])) / denoms[0].sum()
        else:
            # Word matches and emitted words can differ by arm. Swap denominators with numerators.
            swap = signs < 0
            perm_num = np.where(swap, nums[1], nums[0]).sum(axis=1)
            perm_den = np.where(swap, denoms[1], denoms[0]).sum(axis=1)
            permuted = perm_num / perm_den - (nums.sum() - perm_num) / (denoms.sum() - perm_den)
        extreme = np.count_nonzero(np.abs(permuted) >= abs(pooled[0] - pooled[1]) - 1e-12)
        result[metric] = dict(day_ids=usable, pooled_delta=float(pooled[0] - pooled[1]),
                              ci95=np.quantile(boots[0] - boots[1], [.025, .975]).tolist(),
                              mean_day_delta=float(day_delta.mean()), exact_sign_flip=exact, exact_signflip_min_p=2.0 / 2 ** n,
                              sign_flip_patterns=len(signs), sign_flip_p=float((extreme + (not exact)) /
                                                                              (len(signs) + (not exact))))
    return result


def matched_text_counts(left, right):
    """Recompute paired corpus counts on identical (split, trial) support across arms and seeds."""
    if left.keys() != right.keys():
        raise ValueError("Paired arms have different seeds")
    common = set.intersection(*(set(rows) for condition in (left, right) for rows in condition.values()))
    def counts(condition):
        output = {}
        for seed, rows in condition.items():
            groups = defaultdict(list)
            for trial in sorted(common):
                groups[rows[trial]["day"]].append(rows[trial])
            output[seed] = {day: session_counts(group, False) for day, group in groups.items()}
        return output
    return counts(left), counts(right)


def comparisons(runs, cohorts, common_days, n_boot, *, match_trials=False):
    paired = []
    for key, left in runs.items():
        arm, budget, ms, policy = key
        baselines = [] if arm == ZERO else [(ZERO, "0", ms, policy)]
        if arm in (PREFIX, ORTHO, SHIFT_ORTHO):
            baselines.append((FULL, budget, ms, policy))
        if (ms and arm == ZERO) or policy in ("la3", "ar_tail_w2_hyst"):
            baselines.append((arm, budget, *OFFLINE))
        for baseline in baselines:
            if baseline not in runs:
                continue
            a, b = matched_text_counts(left, runs[baseline]) if match_trials else (left, runs[baseline])
            for cohort, days in cohorts.items():
                for scope, subset in (("available", days), ("common_budgets", common_days.intersection(days))):
                    stats = paired_sessions(a, b, subset, n_boot)
                    if stats is not None:
                        paired.append(dict(arm=arm, budget=budget, chunk_ms=ms, policy=policy, cohort=cohort,
                                           day_scope=scope, scoring_scope="val_plus_later_train" if match_trials else "val",
                                           baseline_arm=baseline[0], baseline_budget=baseline[1],
                                           baseline_chunk_ms=baseline[2], baseline_policy=baseline[3], **stats))
    return paired


def summarize(rows, key, seed, cohorts, common_days, mic_lead, per_day, pooled, quality_by_day,
              scoring_scope="val"):
    arm, budget, ms, policy = key
    label = dict(arm=arm, budget=budget, seed=seed, chunk_ms=ms, policy=policy, scoring_scope=scoring_scope)
    def metrics(group):
        result = stream.aggregate_scores_extended(group, mic_lead_ms=mic_lead) if ms else fd.metrics(group)
        result["all_eval_wer"] = result["wer"]
        if "novel_text" in group[0]:
            novel = [r for r in group if r["novel_text"]]
            counts = [word_errors(r["ref"], r["hyp"]) for r in novel]
            words = sum(n for _, n in counts)
            edits = sum(e for e, _ in counts)
            result.update(novel_text_trials=len(novel), novel_text_words=words, novel_text_edits=edits,
                          novel_text_only_wer=edits / words if words else None)
        return result

    by_day = defaultdict(list)
    for row in rows:
        by_day[row["day"]].append(row)
    counts = {}
    for d, group in by_day.items():
        per_day.append(dict(**label, day=d, **metrics(group), **quality_by_day.get(d, {})))
        counts[d] = session_counts(group, bool(ms))
    for cohort, days in cohorts.items():
        for scope, subset in (("available", days), ("common_budgets", common_days.intersection(days))):
            day_ids = sorted(counts.keys() & set(subset))
            if day_ids:
                group = [r for d in day_ids for r in by_day[d]]
                pooled.append(dict(**label, cohort=cohort, day_scope=scope, day_ids=day_ids, **metrics(group)))
    return counts


def write_day_csv(path, records):
    rows = []
    for rec in records:
        flat = {}
        for key, val in rec.items():
            if isinstance(val, dict):
                flat.update({f"{key}_{stat}": v for stat, v in val.items()})
            else:
                flat[key] = val
        rows.append(flat)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def replay_cache_sha256(train, val, *, train_text_ids):
    """Fingerprint neural data and the train references this protocol can actually use."""
    digest = hashlib.sha256()
    for split in (train, val):
        for key in ("day_idx", "day", "block", "trial", "trial_num", "offsets", "sentence", "spikes"):
            if key not in split.group:
                continue
            if split is train and key == "sentence":
                # A label-free fit never needs to fingerprint the hidden calibration texts.
                for i in sorted(train_text_ids):
                    value = train.reference(i).encode()
                    digest.update(i.to_bytes(8, "little") + len(value).to_bytes(8, "little") + value)
                continue
            data = split.group[key]
            digest.update(json.dumps([data.name, data.shape, str(data.dtype)]).encode())
            for start in range(0, len(data), 4096):
                chunk = data[start:start + 4096]
                if chunk.dtype.kind == "O":
                    for item in chunk:
                        digest.update(len(item).to_bytes(8, "little"))
                        digest.update(item)
                else:
                    digest.update(chunk.tobytes())
    return digest.hexdigest()


def benchmark(args, chunks, policies):
    info = json.loads((args.checkpoint_dir / "run.json").read_text())
    checkpoint, base_sha = fd.load_checkpoint(args.checkpoint_dir / args.checkpoint_file)
    manifest = checkpoint["manifest"]
    if info.get("manifest", manifest) != manifest:
        raise ValueError("BEST.pt and run.json have different manifests")
    check_historical_cutoff(manifest, info["dataset"])
    cutoff = info.get("settings", {}).get("pretrain_max_day", info.get("pretrain_max_day"))
    if cutoff is not None and cutoff != max(manifest["past"]):
        raise ValueError("Checkpoint pretrain_max_day and historical manifest disagree")
    if checkpoint.get("config") is not None and checkpoint["config"] != info.get("config"):
        raise ValueError("Checkpoint and run.json configs disagree")
    settings = training_settings(info)
    if args.mic_lead_ms is not None and info["dataset"] == "willett_2023_text":
        raise ValueError("--mic-lead-ms is unsupported for T12 (willett_2023_text)")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    model, tokenizer = cw.load_causal_model(args.checkpoint_dir)
    model.to(device)
    modules = dict(adapter=model.adapter, encoder_lora=model.whisper.model.encoder, ctc_head=model.ctc_head,
                   decoder=model.whisper.model.decoder)
    trainable = {name: sum(p.numel() for p in module.parameters() if p.requires_grad)
                 for name, module in modules.items()}
    runs = defaultdict(dict)
    per_day, pooled, audit, conversations, conversation_days = [], [], [], [], []
    expanded = defaultdict(dict)
    with h5py.File(args.cache, "r") as cache:
        train, val = fd.CacheSplit(cache, "train"), fd.CacheSplit(cache, "val")
        fd.verify_manifest(train, val, manifest)  # The checkpoint fingerprint always identifies val.
        if (model.dataset, model.in_channels) not in align.HISTORICAL_MAX_DAY:
            raise ValueError("Expected T15 with 512 channels or T12 with 256 channels")
        if (model.dataset, model.in_channels) != (train.dataset, train.in_channels):
            raise ValueError("Cache differs from checkpoint dataset or channels")
        scoring = val
        cohorts = cohort_days(manifest, train.dataset, args.eval_cohort)
        pools = {d: fd.calibration_pool(train, val, d) for d in cohorts[args.eval_cohort]}
        if args.eval_later_blocks:
            for day, (_, ids) in pools.items():
                if not ids:
                    pool = sorted(train.indices([day]), key=lambda i: (train.blocks[i], train.trials[i], i))
                    pools[day] = (pool, [])
        repeats = RepeatIndex(train, manifest["past"]) if args.exclude_calibration_repeats else None
        aligner = (FrozenAligner(args.frozen_aligner_ckpt, manifest, train, device)
                   if args.frozen_aligner_ckpt else None)
        mic_lead = args.mic_lead_ms
        budgets = [k for k in args.budgets if k != "0"] if set(args.arms) - {ZERO, UNSUP} else []
        minimum = max((1 if k == "all" else int(k) for k in budgets), default=0)
        common_days = {d for d, (pool, ids) in pools.items() if ids and len(pool) >= minimum}
        train_text_ids = set(train.indices(manifest["past"])) if repeats is not None else set()
        for day, (pool, _) in pools.items():
            if repeats is not None or aligner is not None or set(args.arms) - {UNSUP, ZERO}:
                train_text_ids.update(pool)
            if args.eval_later_blocks:
                # An unsupervised arm consumes the whole early pool before scoring.
                if set(args.arms) == {UNSUP}:
                    train_text_ids.update(set(train.indices([day])) - set(pool))
                else:
                    train_text_ids.update(train.indices([day]))
        backbone = args.checkpoint_dir / "backbone"
        provenance = dict(format_version=3, neural_capacity=model.neural_capacity, dataset=train.dataset, manifest=manifest, cohorts=cohorts,
                          train_val_sha256=replay_cache_sha256(train, val, train_text_ids=train_text_ids), best_sha256=base_sha, checkpoint_sha256=base_sha,
                          checkpoint_epoch=checkpoint.get("epoch"), checkpoint_run=info,
                          backbone_sha256={str(p.relative_to(backbone)): align.file_sha256(p)
                                           for p in sorted(backbone.rglob("*")) if p.is_file()},
                          aligner=aligner.meta if aligner else None,
                          prefix_source="historical_gru" if aligner else
                                        ("synthetic_silence_and_full_trial" if PREFIX in args.arms else None),
                          training=settings, adaptation_objective="text_ce_plus_character_ctc",
                          repeat_filter_scope="historical_train_and_same_day_eligible_pool_in_strictly_earlier_blocks",
                          trainable_parameters=trainable, zero_shot_source_seed=args.seeds[0],
                          aligner_fit_seed=42 if aligner else None, mic_lead_ms=mic_lead, start_at_speech_onset=False,
                          settings={k: v for k, v in vars(args).items()
                                    if k not in ("out", "cache", "checkpoint_dir", "resume", "rclone_dest",
                                                 "rclone_bin", "frozen_aligner_ckpt")})
        run_file = args.out / "run.json"
        if run_file.exists():
            if not args.resume or json.loads(run_file.read_text()) != provenance:
                raise ValueError("Output already exists; resume requires identical checkpoint, cache and settings")
        elif any(args.out.iterdir()):
            raise ValueError("Expected a fresh output directory or a matching run.json for --resume")
        else:
            fd.write_json(run_file, provenance)
        daily_intervals = scoring_alignments(args, aligner, scoring, pools)
        for arm in args.arms:
            zero_run = None
            if arm == ZERO:
                arm_budgets = ["0"]
            elif arm == UNSUP:
                arm_budgets = [b for b in args.budgets if b == "0"]
            else:
                # The zero-shot control supplies the common identity baseline when it is requested.
                arm_budgets = [b for b in args.budgets if b != "0" or ZERO not in args.arms]
            for k in arm_budgets:
                for seed in args.seeds:
                    print(f"[recal] {arm} k={k} seed={seed}", flush=True)
                    sessions, outputs = score_group(
                        args, arm, k, seed, model, checkpoint["model"], tokenizer, train, scoring, pools,
                        aligner, daily_intervals, chunks, policies, settings, device, mic_lead, repeats,
                        cached_zero=zero_run if arm == ZERO else None)
                    if arm == ZERO and seed == args.seeds[0]:
                        zero_run = sessions, outputs
                    audit.extend(dict(arm=arm, budget=k, seed=seed, **s) for s in sessions)
                    quality_by_day = {s["day"]: {key: v for key, v in s.items() if key.startswith(("eval_", "cal_"))
                                                 or key in ("exact_word_interval_frac", "median_first_onset_ms",
                                                            "median_word_dur_ms")} for s in sessions}
                    for (ms, policy), rows in outputs.items():
                        key = arm, k, ms, policy
                        val_rows = [r for r in rows if r["scoring_split"] == "val"]
                        runs[key][seed] = summarize(val_rows, key, seed, cohorts, common_days, mic_lead,
                                                    per_day, pooled, quality_by_day)
                        if args.eval_later_blocks:
                            later = [r for r in rows if r["scoring_split"] == "train"]
                            for scope, selected in (("later_train", later), ("val_plus_later_train", rows)):
                                summarize(selected, key, seed, cohorts, common_days, mic_lead,
                                          per_day, pooled, {}, scoring_scope=scope)
                            # Keep just what matched WER/CER comparisons need across budgets.
                            expanded[key][seed] = {(r["scoring_split"], r["trial_id"]):
                                {f: r[f] for f in ("scoring_split", "day", "trial_id", "ref", "hyp", "novel_text")
                                 if f in r} for r in rows}
                    if args.eval_conversational:
                        replay = read_jsonl(args.out / f"conversational_{arm}_k{k}_s{seed}.jsonl")
                        for source in sorted({r["silence_source"] for r in replay}):
                            selected = [r for r in replay if r["silence_source"] == source]
                            label = dict(recal_arm=arm, budget=k, seed=seed, silence_source=source)
                            conversations.extend(dict(**label, **m) for m in conv.summarize(selected))
                            for day in sorted({r["day"] for r in selected}):
                                batch = [r for r in selected if r["day"] == day]
                                conversation_days.extend(dict(**label, day=day, **m) for m in conv.summarize(batch))
    if not per_day:
        raise ValueError("No scorable sessions for the requested arms and budgets")
    summary = dict(provenance=provenance, sessions=audit, pooled=pooled, per_day=per_day,
                   primary_cohort="all_future" if "all_future" in cohorts else args.eval_cohort,
                   common_budget_days=sorted(common_days),
                   aligner_free_metrics=["wer", "cer", "normalized_erasure_ref", "word_revision_rate"],
                   latency_word_selection="Each arm contributes its own correct matches. See word_latencies in "
                                          "trial rows to identify shared reference words.",
                   scoring_alignment_quality={str(d): q for d, (_, q) in daily_intervals.items()},
                   paired=comparisons(runs, cohorts, common_days, args.n_boot))
    if args.eval_later_blocks:
        summary["paired_expanded"] = comparisons(expanded, cohorts, common_days, args.n_boot, match_trials=True)
    if args.eval_conversational:
        summary["conversational"] = conversations
        summary["conversational_per_day"] = conversation_days
    write_day_csv(args.out / "per_day_metrics.csv", per_day)
    fd.write_json(args.out / "summary.json", summary)
    sync_files(args, [args.out / "per_day_metrics.csv", args.out / "summary.json"])
    print("CAUSAL_FUTURE_RECAL_DONE", flush=True)
    return summary


def run(args):
    chunks, policies = validate(args)
    args.out.mkdir(parents=True, exist_ok=True)
    # One writer per directory, including Drive sync. A killed process releases the lock automatically.
    directory_fd = os.open(args.out, os.O_RDONLY)
    try:
        fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return benchmark(args, chunks, policies)
    finally:
        os.close(directory_fd)


if __name__ == "__main__":
    run(parser().parse_args())
