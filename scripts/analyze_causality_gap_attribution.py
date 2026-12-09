"""Historical validation word turnover, future-input interventions and attribution."""

import argparse
import hashlib
import inspect
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from transformers import GenerationConfig, GenerationMixin

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import build_historical_t15_alignments as alignment
import eval_causal_streaming as streaming

from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import fettuccine_data as fd
from bit_experiments.fettuccine_streaming import DEFAULT_WHISPER_BASE_EN_ALIGN_HEADS, token_word_boundaries
from bit_experiments.fettuccine_whisper import array_channel_groups
from bit_experiments.textmetrics import aligned_indices, normalize


CATEGORIES = ("offline_only_correct", "both_correct", "causal_only_correct", "both_wrong")
IG_DONORS = 4
SHOWCASE_DONORS = 5
AUTO_MARGIN_NATS = 1.5
RECOVERY_BUCKETS = {
    "no_positive_edge": "Full offline log odds do not exceed the live causal log odds.",
    "delta_star_0ms": "Half the positive edge is recovered at 0 ms.",
    "local_le_640ms": "The first recovery is at a finite horizon above 0 and at most 640 ms.",
    "mid_1280_to_2560ms": "The first recovery is at a finite horizon from 1280 through 2560 ms.",
    "full_trial_only_inf": "Only the unmodified full trial recovers half the positive edge.",
}
CAUSAL_ONLY_BUCKETS = {
    "no_positive_causal_edge": "Full offline log odds already meet or exceed the live causal score.",
    "delta_star_0ms": "Removing bins after word end closes at least half the causal advantage.",
    "local_le_640ms": "The earliest half-gap closure occurs above 0 and at most 640 ms.",
    "mid_1280_to_2560ms": "The earliest half-gap closure occurs from 1280 through 2560 ms.",
    "never_recovers_half": "No tested nonnegative finite cut closes half the causal advantage.",
}



def parser():
    p = argparse.ArgumentParser(description=__doc__)
    fd.split_arguments(p)
    for name in ("cache", "alignments", "offline-ckpt-dir", "causal-ckpt-dir", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    for kind in ("offline", "causal"):
        p.add_argument("--" + kind + "-best", type=Path, default=Path("BEST.pt"))
    p.add_argument("--causal-streaming-jsonl", type=Path)
    p.add_argument("--horizons-ms", default="-320,0,160,320,640,1280,1920,2560,inf")
    p.add_argument("--word-scope", choices=("all", "disagreements_plus_matched"), default="all")
    p.add_argument("--matched-per-session", type=int, default=20)
    p.add_argument("--ig-baseline", choices=("donor_mean", "pool_mean"), default="donor_mean")
    p.add_argument("--ig-steps", type=int, default=128)
    p.add_argument("--ig-max-steps", type=int, default=512)
    p.add_argument("--offline-beam-size", type=int, default=1)
    p.add_argument("--offline-beam-len-pen", type=float, default=0.6)
    p.add_argument("--showcase-trial-ids", default="")
    p.add_argument("--bootstrap-resamples", type=int, default=50000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    return p


def check_lock(args):
    if args.split != "val" or args.allow_test:
        raise ValueError("Analysis requires historical validation only")


def verified(path, manifest, train, val):
    if any(s in str(path).lower() for s in ("best_core", "f4c4b15b8510")):
        raise ValueError("Refusing transfer alignment")
    maps, meta = alignment.load_and_verify_alignments(path, manifest, split_objs={"train": train, "val": val})
    if (meta["dataset"], meta["in_channels"]) != (train.dataset, train.in_channels):
        raise ValueError("Alignment dataset/channels mismatch")
    if any(s in json.dumps(meta).lower() for s in ("best_core", "f4c4b15b8510")):
        raise ValueError("Transfer alignment provenance")
    for name, split in (("train", train), ("val", val)):
        if set(maps[name]) != set(split.indices(manifest["past"])):
            raise ValueError(f"Alignment {name} cohort mismatch")
    return maps, meta


def score_rows(rows):
    edits = words = 0
    paths = {}
    for row in rows:
        tid = row["trial_id"]
        r, h = (normalize(row[key]).split() for key in ("ref", "hyp"))
        path = aligned_indices(r, h)
        n = sum(i is None or j is None or r[i] != h[j] for i, j in path)
        if tid in paths or row.get("word_edits", n) != n or row.get("ref_words", len(r)) != len(r):
            raise ValueError("Inconsistent trial scoring")
        paths[tid] = {i: j for i, j in path if i is not None}
        edits += n
        words += len(r)
    metrics = fd.metrics(rows)
    if metrics["wer"] != edits / max(1, words):
        raise ValueError("Exact WER reproduction failed")
    return metrics | {"edits": edits, "words": words}, paths


def word_scores(logits, targets):
    ids = targets.unsqueeze(-1)
    true = logits.gather(-1, ids).squeeze(-1)
    others = logits.scatter(-1, ids, -torch.inf)
    odds = true - others.logsumexp(-1)
    return odds, F.logsigmoid(odds)


@torch.no_grad()
def margin_change(score, x, baseline):
    return (score(x[None]) - score(baseline.expand_as(x)[None])).item()


def midpoint_ig(score, x, baseline, steps, batch_size, *, change=None):
    if min(steps, batch_size) < 1:
        raise ValueError("Positive integration steps and batch size required")
    delta = x - baseline
    total = torch.zeros_like(x)
    for i in range(0, steps, batch_size):
        alpha = (torch.arange(i, min(i + batch_size, steps), device=x.device, dtype=x.dtype) + 0.5) / steps
        points = (baseline + alpha[:, None, None] * delta).detach().requires_grad_()
        total += torch.autograd.grad(score(points).sum(), points)[0].sum(0)
    ig = delta * total / steps
    diff = margin_change(score, x, baseline) if change is None else change
    return ig.detach(), abs(ig.sum().item() - diff) / max(abs(diff), 1e-6)


def checked_ig(score, x, bases, args, row, arm):
    """Expected IG is complete against the mean endpoint score across its donor paths."""
    changes = [margin_change(score, x, base) for base in bases]
    change = float(np.mean(changes))
    steps = args.ig_steps
    while True:
        ig = torch.zeros_like(x)
        for base, draw_change in zip(bases, changes, strict=True):
            draw_ig, _ = midpoint_ig(score, x, base, steps, args.batch_size, change=draw_change)
            ig += draw_ig
        ig /= len(bases)
        error = abs(ig.sum().item() - change) / max(abs(change), 1e-6)
        if not math.isfinite(change) or not math.isfinite(error):
            raise ValueError("Nonfinite IG margin or completeness error")
        valid = abs(change) < 0.25 or error <= 0.05
        if valid or steps >= args.ig_max_steps:
            break
        steps = min(2 * steps, args.ig_max_steps)
    row.update({
        f"{arm}_ig_margin_change": change, f"{arm}_ig_steps": steps,
        f"{arm}_ig_completeness_error": error, f"{arm}_ig_valid": valid,
    })
    row["ig_valid"] = all(row.get(f"{name}_ig_valid", True) for name in ("offline", "causal"))
    return ig


def ig_completeness_summary(rows):
    errors, nontrivial = [], []
    n_valid = 0
    for r in rows:
        for arm in ("offline", "causal"):
            error = r.get(f"{arm}_ig_completeness_error")
            if error is not None:
                errors.append(error)
                n_valid += int(r[f"{arm}_ig_valid"])
                if abs(r[f"{arm}_ig_margin_change"]) >= 0.25:
                    nontrivial.append(error)

    def distribution(values):
        return {
            "median_rel_err": float(np.median(values)) if values else None,
            "p95_rel_err": float(np.percentile(values, 95)) if values else None,
            "max_rel_err": max(values, default=None),
            "frac_le_005": float(np.mean(np.array(values) <= 0.05)) if values else None,
        }

    return {
        "n_evaluated": len(errors),
        "n_valid": n_valid,
        "frac_valid": n_valid / len(errors) if errors else None,
        "count_unit": "evaluated word-arm maps",
        "n_words_evaluated": sum("ig_valid" in r for r in rows),
        "n_words_valid": sum(r.get("ig_valid", False) for r in rows),
        "n_nontrivial_margin": len(nontrivial),
        "distribution_scope": "final errors for absolute margin change >= 0.25",
        **distribution(nontrivial),
        "all_evaluated": distribution(errors),
    }


def future_jacobian(model, x, t=15):
    """Inspect each encoder feature separately to avoid cancellation."""
    x = x.detach().requires_grad_()
    hidden = model.encode([x]).last_hidden_state[0, getattr(model, "prefix_sink_bins", 0) + t]
    cutoff = (t // 16 + 1) * 16
    peak = past_peak = 0.0
    for scalar in hidden.unbind():
        (grad,) = torch.autograd.grad(scalar, x, retain_graph=True)
        past_peak = max(past_peak, grad[:cutoff].abs().max().item())
        future = grad[cutoff:].abs().max().item()
        if not math.isfinite(future):
            raise ValueError("Nonfinite future derivative")
        peak = max(peak, future)
    if past_peak == 0.0:
        raise ValueError("Encoder probe is insensitive to its observed input")
    return peak


@dataclass
class SessionSilence:
    segments: list[torch.Tensor]
    mean: torch.Tensor

    def background(self, trial_id, length, draw_idx=0):
        """Join contiguous real silence segments until the intervention spans the trial."""
        rng = np.random.default_rng([trial_id, draw_idx])
        chunks = []
        remaining = length
        while remaining:
            segment = self.segments[int(rng.integers(len(self.segments)))]
            count = min(remaining, len(segment))
            start = int(rng.integers(len(segment) - count + 1))
            chunks.append(segment[start : start + count])
            remaining -= count
        return torch.cat(chunks)


def silence_pool(train, intervals, day):
    if train.group.name.rsplit("/", 1)[-1] != "train":
        raise ValueError("Silence donors must come from train")
    before, after = [], []
    for tid in train.indices([day]):
        iv = intervals.get(tid)
        if iv:
            x = train.spikes(tid)
            before.append(x[: iv[0][0] // 20].clone())
            after.append(x[math.ceil(iv[-1][1] / 20) :].clone())
    pool = [s for s in before if len(s)]
    if not pool and train.in_channels == 256:
        pool = [s for s in after if len(s)]
    if not pool:
        raise ValueError(f"No training silence for day {day}")
    mean = sum(segment.sum(0, dtype=torch.float64) for segment in pool) / sum(map(len, pool))
    return SessionSilence(pool, mean.float())


def ig_baselines(pool, x, tid, mode, donors=None):
    if mode == "pool_mean":
        return [pool.mean.to(x)]
    if donors is None:
        return [pool.background(tid, len(x), draw).to(x) for draw in range(IG_DONORS)]
    return donors[:IG_DONORS]


def replace_future(x, donor, cut_ms, zero=False):
    if cut_ms == math.inf:
        return x
    start = min(len(x), max(0, math.floor(cut_ms / 20) + 1))
    out = x.clone()
    if zero:
        out[start:] = 0
    else:
        alpha = (torch.arange(len(x) - start, device=x.device) + 1).clamp(max=3) / 3
        weight = (1 - torch.cos(torch.pi * alpha)) / 2
        out[start:] = torch.lerp(x[start:], donor[start:], weight[:, None].to(x.dtype))
    return out


def patch_sum(values):
    return F.pad(values, (0, -values.numel() % 16)).reshape(-1, 16).sum(-1)


def attention_maps(model, x, ids):
    captures = {}
    handles = []

    def save(key):
        def hook(module, inputs, output):
            captures[key] = output.detach()

        return hook

    layers = model.whisper.model.decoder.layers
    try:
        for i, layer in enumerate(layers):
            for proj in ("q_proj", "k_proj"):
                handles.append(getattr(layer.encoder_attn, proj).register_forward_hook(save((i, proj))))
        with torch.no_grad():
            model([x], ids)
            canon, pad = [], []
            for i, layer in enumerate(layers):
                attn = layer.encoder_attn
                q, k = [
                    captures[i, p][0].reshape(-1, attn.num_heads, attn.head_dim).transpose(0, 1)
                    for p in ("q_proj", "k_proj")
                ]
                weights = (q @ k.transpose(-1, -2) * attn.scaling).softmax(-1)
                canon.extend(weights[h] for l, h in DEFAULT_WHISPER_BASE_EN_ALIGN_HEADS if l == i)
                pad.append(weights[:, :, len(x) :].sum(-1))
            return torch.stack(canon).mean(0), torch.cat(pad)
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def offline_predictions(model, tok, val, indices, batch_size, device, max_tokens, beam_size, length_penalty):
    if beam_size == 1:
        return fd.predictions(model, tok, val, indices, batch_size, device, max_tokens)
    cfg = model.whisper.config
    gen = model.whisper.generation_config
    prompt = list(tok.prefix_tokens)
    # Use the same prompt and English lexical-token restrictions as offline greedy.
    # The acoustic Whisper generation wrapper would insert its own prompt and timestamps.
    options = GenerationConfig(
        num_beams=beam_size, length_penalty=length_penalty, do_sample=False,
        max_new_tokens=min(max_tokens, cfg.max_target_positions - len(prompt) + 1),
        decoder_start_token_id=prompt[0], eos_token_id=cfg.eos_token_id, pad_token_id=cfg.pad_token_id,
        suppress_tokens=sorted(set(gen.suppress_tokens or []) | set(range(cfg.eos_token_id + 1, cfg.vocab_size))),
        begin_suppress_tokens=gen.begin_suppress_tokens or None,
    )
    rows = []
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        with fd.autocast(device):
            encoded = model.encode([val.spikes(i).to(device) for i in batch])
            sequences = GenerationMixin.generate(
                model.whisper, generation_config=options, encoder_outputs=encoded,
                attention_mask=torch.ones(encoded.last_hidden_state.shape[:2], dtype=torch.long, device=device),
                decoder_input_ids=torch.tensor(prompt, device=device).expand(len(batch), -1),
            )
        for i, seq in zip(batch, sequences[:, len(prompt):].tolist(), strict=True):
            tokens = seq[:seq.index(cfg.eos_token_id)] if cfg.eos_token_id in seq else seq
            rows.append(dict(trial_id=i, day=int(val.days[i]), ref=val.reference(i), hyp=tok.decode(tokens)))
    return rows


def stream_rows(model, tok, val, ids, intervals, args, device, flush, ckpt_sha, *, decode_info=None):
    path = args.causal_streaming_jsonl
    policy = "unconstrained"
    archive_sha = None
    opts = {"final_flush_pad_ms": flush, "max_tokens": 48}
    if not path:
        opts.update(beam_size=args.offline_beam_size, beam_len_pen=args.offline_beam_len_pen)
        if decode_info is not None:
            decode_info.update(beam_size=args.offline_beam_size, beam_len_pen=args.offline_beam_len_pen,
                               beam_on_final_only=False, max_tokens=opts["max_tokens"])
    saved = {}
    if path:
        content = path.read_bytes()
        archive_sha = hashlib.sha256(content).hexdigest()
        saved_rows = [json.loads(line) for line in content.splitlines()]
        saved = {r["trial_id"]: r for r in saved_rows}
        if set(saved) != set(ids) or len(saved) != len(saved_rows):
            raise ValueError("Streaming cohort mismatch")
        for tid, row in saved.items():
            if normalize(row["ref"]) != normalize(val.reference(tid)) or row["day"] != int(val.days[tid]):
                raise ValueError("Streaming trial mismatch")
        policy = path.stem.removeprefix("chunk_320_")
        summary_path = path.with_name("summary.json")
        if not summary_path.exists() and all("emission_ms" in r for r in saved_rows):
            for row in saved_rows:
                if "emission_windows" not in row:
                    n = int(val.offsets[row["trial_id"] + 1] - val.offsets[row["trial_id"]])
                    if (
                        row.get("dropped_quanta")
                        or row.get("overflow_unencoded_bins")
                        or (
                            model.neural_capacity is not None
                            and n + round(flush / 20) > model.neural_capacity
                        )
                    ):
                        raise ValueError("Possible trim requires exact emission windows or replay metadata")
                    row["emission_windows"] = [
                        (0, ms // 20, round(flush / 20) if ms == n * 20 else 0) for ms in row["emission_ms"]
                    ]
            return [saved[i] for i in ids], policy, archive_sha
        meta = json.loads(summary_path.read_text())
        if "final_flush_pad_ms" in meta and not abs(flush - meta["final_flush_pad_ms"]) < 1e-6:
            raise ValueError("Streaming final_flush_pad_ms mismatch")
        if meta["checkpoint_best_sha256"] != ckpt_sha or meta["split"] != "val":
            raise ValueError("Streaming checkpoint/split mismatch")
        expected_wer = meta["chunks"]["320"]["policies"][policy]["wer"]
        if score_rows(saved_rows)[0]["wer"] != expected_wer:
            raise ValueError("Streaming archive WER mismatch")
        settings = meta | meta.get("config", {})
        if decode_info is not None:
            decode_info.update({k: settings.get(k) for k in ("beam_size", "beam_len_pen", "beam_on_final_only", "max_tokens")})
        if all("emission_ms" in r and "emission_windows" in r for r in saved_rows):
            return [saved[i] for i in ids], policy, archive_sha
        opts.update(
            {
                k: settings[k]
                for k in inspect.signature(streaming.evaluate_chunk_size).parameters
                if k in settings and k not in ("model_kind", "device", "batch_size", "final_flush_pad_ms")
            }
        )
        if opts.get("start_at_speech_onset"):
            raise ValueError("Expected continuous streaming from the first bin")
    _, _, policies, _ = streaming.evaluate_chunk_size(
        model,
        "causal",
        tok,
        val,
        ids,
        intervals,
        320,
        batch_size=args.batch_size,
        device=device,
        policy_names=(policy,),
        record_emission_windows=True,
        **opts,
    )
    rows = policies[policy]
    for r in rows:
        if saved and r["hyp"] != saved[r["trial_id"]]["hyp"]:
            raise ValueError("Policy replay differs from archived hypothesis")
        if (
            saved
            and "emission_ms" in saved[r["trial_id"]]
            and r["emission_ms"] != saved[r["trial_id"]]["emission_ms"]
        ):
            raise ValueError("Policy replay differs from archived emission times")
    return rows, policy, archive_sha


def session_means(rows, key):
    sessions = {}
    for r in rows:
        value = r.get(key)
        if value is not None and np.isfinite(value):
            sessions.setdefault(r["day"], []).append(value)
    return {day: float(np.mean(v)) for day, v in sorted(sessions.items())}


def summarize_sessions(by_day, n, *, paired):
    if not by_day:
        return None
    means = np.array(list(by_day.values()))
    rng = np.random.default_rng(42)
    boot = rng.choice(means, (n, len(means))).mean(1)
    p = method = None
    if paired:
        observed = abs(means.sum())
        if len(means) <= 16:
            method = "exact"
            bits = np.arange(2 ** len(means))[:, None] >> np.arange(len(means)) & 1
            p = float(np.mean(np.abs(((2 * bits - 1) * means).sum(1)) >= observed))
        else:
            method = "monte_carlo"
            signs = rng.choice([-1, 1], (n, len(means)))
            p = float((1 + np.sum(abs((signs * means).sum(1)) >= observed)) / (n + 1))
    return {
        "sessions": len(means),
        "mean": means.mean(),
        "session_means": {str(day): value for day, value in by_day.items()},
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "sign_flip_p": p,
        "paired_sign_flip_p": p,
        "sign_flip_method": method,
    }


def session_stats(rows, key, n, *, paired=None):
    if paired is None:
        paired = key.startswith(("delta_log_", "paired_", "horizon_inf_minus_"))
    return summarize_sessions(session_means(rows, key), n, paired=paired)


def stratum_statistics(rows, metric_keys, n):
    groups = {kind: [r for r in rows if r["category"] == kind] for kind in CATEGORIES}

    def metrics(group):
        return {key: session_stats(group, key, n) for key in metric_keys}

    overall = metrics(rows)
    contrasts = {}
    for lag in (320, 1280):
        key = f"fam_gt_{lag}ms"
        left, right = (session_means(groups[kind], key) for kind in ("offline_only_correct", "both_correct"))
        paired = {day: left[day] - right[day] for day in sorted(left.keys() & right.keys())}
        contrasts[f"offline_only_correct_minus_both_correct_{key}"] = summarize_sessions(
            paired, n, paired=True
        )
    for metric in ("log_odds", "log_p"):
        key = f"horizon_inf_minus_640ms_{metric}"
        contrasts[key] = overall.get(key)

    word_acc = [
        {
            "day": r["day"],
            "difference": int(r["category"] == "offline_only_correct")
            - int(r["category"] == "causal_only_correct"),
        }
        for r in rows
    ]
    buckets = Counter(r["recovery_bucket"] for r in rows if "recovery_bucket" in r)
    mirror = groups["causal_only_correct"]
    mirror_counts = Counter(r["causal_only_recovery_bucket"] for r in mirror if "causal_only_recovery_bucket" in r)
    return {
        "causal_only_recovery_buckets": dict.fromkeys(CAUSAL_ONLY_BUCKETS, 0) | mirror_counts,
        "causal_only_without_bucket": len(mirror) - sum(mirror_counts.values()),
        "causal_only_zero_ms": {key: sum(r.get(key, False) for r in mirror)
                                for key in ("offline_improved_at_0ms", "offline_below_causal_at_0ms")},
        "words": len(rows),
        "trials": len({r["trial_id"] for r in rows}),
        "turnover": {kind: len(group) for kind, group in groups.items()},
        "paired_word_accuracy": summarize_sessions(session_means(word_acc, "difference"), n, paired=True),
        "recovery_buckets": dict.fromkeys(RECOVERY_BUCKETS, 0) | buckets,
        "offline_only_without_bucket": len(groups["offline_only_correct"]) - sum(buckets.values()),
        "session_statistics": overall,
        "by_category": {kind: metrics(group) for kind, group in groups.items()},
        "paired_session_contrasts": contrasts,
    }


def load_model(directory, best, train, manifest, causal):
    info = fd.read_run_info(directory)
    path = best if best.parent != Path(".") and best.is_file() else directory / best
    checkpoint, sha = fd.load_checkpoint(path)
    if (info["dataset"], info["in_channels"]) != (train.dataset, train.in_channels):
        raise ValueError("Checkpoint dataset/channels mismatch")
    for saved in (info.get("manifest"), checkpoint.get("manifest")):
        if saved is None:
            continue
        # The original T15 run lists only its five paper days; later runs list the full tail.
        if (
            not saved.get("future")
            or not set(saved["future"]) <= set(manifest["future"])
            or any(saved.get(k) != v for k, v in manifest.items() if k != "future")
        ):
            raise ValueError("Checkpoint manifest mismatch")
    if not (info.get("manifest") or checkpoint.get("manifest")):
        raise ValueError("Missing checkpoint manifest")
    if causal and (info.get("lookahead_bins") != 0 or checkpoint.get("config") != info.get("config")):
        raise ValueError("Expected a matching zero-lookahead checkpoint")
    mod = cw if causal else fd
    model, tokenizer = (cw.load_causal_model if causal else fd.load_model)(directory)
    mod.restore(model, checkpoint["model"])
    model.configure("zero_shot", adapt_augment="off")
    return model.eval().requires_grad_(False), tokenizer, sha, info


def plans_for_trial(tid, day, ref, offline, live, paths, tok, iv, n_bins, neural_capacity, flush_bins=0):
    words = normalize(ref).split()
    tokens = tok(ref, add_special_tokens=False).input_ids
    spans = token_word_boundaries(tok, tokens)
    if [w for _, _, w in spans] != words:
        raise ValueError(f"Lexical token alignment mismatch on trial {tid}")
    out = []
    for i, (a, b, word) in enumerate(spans):
        paired = [
            normalize(r["hyp"]).split()[p[tid][i]] if p[tid][i] is not None else None
            for r, p in zip((offline, live), paths, strict=True)
        ]
        kind = {
            (True, True): "both_correct",
            (True, False): "offline_only_correct",
            (False, True): "causal_only_correct",
            (False, False): "both_wrong",
        }[paired[0] == word, paired[1] == word]
        pos = paths[1][tid][i]
        emission = live["emission_ms"][pos] if pos is not None else None
        window = live["emission_windows"][pos] if pos is not None else (None, None, None)
        interval = iv[i] if iv and len(iv) == len(words) else (None, None)
        lexical = [k for k in range(a, b) if normalize(tok.decode([tokens[k]], skip_special_tokens=True))]
        if not lexical:
            raise ValueError(f"Word has no lexical tokens on trial {tid}")
        out.append(
            {
                "lexical_tokens": lexical,
                "trial_id": tid,
                "day": day,
                "n_bins": n_bins,
                "word_index": i,
                "word": word,
                "category": kind,
                "start_ms": interval[0],
                "end_ms": interval[1],
                "emission_ms": emission,
                "offline_word": paired[0],
                "causal_word": paired[1],
                "hypotheses_disagree": paired[0] != paired[1],
                "live_start_bin": window[0],
                "live_window_start_bin": window[0],
                "capacity_overflow": bool(
                    (neural_capacity is not None and n_bins + flush_bins > neural_capacity) or (window[0] or 0) > 0
                ),
                "live_stop_bin": window[1],
                "live_pad_bins": window[2],
                "token_start": a,
                "token_end": b,
            }
        )
    return tokens, out


def word_mask(rows, tokens, prompt, device):
    mask = torch.zeros(len(rows), len(tokens), device=device, dtype=torch.bool)
    for i, r in enumerate(rows):
        mask[i, r["lexical_tokens"]] = True
    ids = torch.tensor(prompt + tokens[:-1], device=device)[None]
    targets = torch.tensor(tokens, device=device)[None]
    return ids, targets, mask


def score_batch(model, xs, ids, targets, mask):
    logits = model(list(xs), ids.expand(len(xs), -1))[:, -targets.shape[1] :]
    odds, lp = word_scores(logits, targets.expand(len(xs), -1))
    return (odds * mask).sum(-1), (lp * mask).sum(-1)


def live_input_window(row, x):
    start, stop, pad = (row[k] for k in ("live_window_start_bin", "live_stop_bin", "live_pad_bins"))
    if not 0 <= start < stop <= row["emission_ms"] / 20 <= len(x) or pad < 0:
        raise ValueError("Invalid archived live input window")
    return x[start:stop], pad


def recovery_bucket(h):
    if h is None:
        return "no_positive_edge"
    if h == 0:
        return "delta_star_0ms"
    if h <= 640:
        return "local_le_640ms"
    if h == math.inf:
        return "full_trial_only_inf"
    if 1280 <= h <= 2560:
        return "mid_1280_to_2560ms"
    return "other_finite_custom_horizon"


def analyze_trial(rows, tokens, x, pool, models, tok, horizons, batch, showcase):
    offline, causal = models
    if not rows:
        return
    donor = pool.background(rows[0]["trial_id"], len(x)).to(x)
    baseline = pool.mean.to(x)
    prompt = list(tok.prefix_tokens)
    positions = torch.arange(len(x), device=x.device) * 20
    ids, _, _ = word_mask(rows[:1], tokens, prompt, x.device)
    canon, pad = attention_maps(offline, x, ids)
    capacity = canon.shape[-1]
    attn_time = torch.arange(capacity, device=x.device) * 20 * max(1.0, len(x) / capacity)
    for start in range(0, len(rows), batch):
        group = rows[start : start + batch]
        ids, targets, mask = word_mask(group, tokens, prompt, x.device)
        xs = x.expand(len(group), -1, -1).clone().requires_grad_()
        odds, lp = score_batch(offline, xs, ids, targets, mask)
        (grad,) = torch.autograd.grad(odds.sum(), xs)
        mass = (grad * (xs.detach() - baseline)).clamp_min(0)
        for j, r in enumerate(group):
            energy = mass[j].sum(1)
            total = energy.sum().item()
            end = r["end_ms"]
            for lag in (0, 320, 640, 1280):
                r[f"fam_gt_{lag}ms"] = energy[positions > end + lag].sum().item() / total if total else None
            channels = mass[j].sum(0)
            for idx, g in enumerate(array_channel_groups(len(channels))):
                r[f"array_{idx}_share"] = channels[g.to(x.device)].sum().item() / total if total else None
            for label, c in zip(("tx", "sbp"), channels.chunk(2), strict=True):
                r[label + "_share"] = c.sum().item() / total if total else None
            r["grad_positive_mass_320ms"] = json.dumps(patch_sum(energy).tolist())
            span = [len(prompt) - 1 + k for k in r["lexical_tokens"]]
            aw = canon[span].mean(0)
            r["attention_future_mass"] = aw[(attn_time > end) & (attn_time < len(x) * 20)].sum().item()
            per_head_pad = pad[:, span].mean(1)
            r["attention_pad_sink_mass"] = per_head_pad.mean().item()
            r["attention_pad_sink_by_head"] = json.dumps(per_head_pad.tolist())
            r["offline_log_odds"] = odds[j].item()
            r["offline_log_p"] = lp[j].item()
            r["causal_end_log_odds"] = None
            if r["emission_ms"] is not None:
                window, pad_bins = live_input_window(r, x)
                with torch.no_grad():
                    prefix = F.pad(window, (0, 0, 0, pad_bins))
                    r["causal_end_log_odds"] = score_batch(causal, [prefix], ids, targets, mask[j : j + 1])[
                        0
                    ].item()
            edge = (
                None if r["causal_end_log_odds"] is None else r["offline_log_odds"] - r["causal_end_log_odds"]
            )
            for control in ("day_matched_silence", "zero_fill"):
                if control == "zero_fill" and not showcase and not r["hypotheses_disagree"]:
                    continue
                recovered = []
                for k in range(0, len(horizons), batch):
                    hs = horizons[k : k + batch]
                    variants = [replace_future(x, donor, end + h, control == "zero_fill") for h in hs]
                    with torch.no_grad():
                        vals, probs = score_batch(offline, variants, ids, targets, mask[j : j + 1])
                    for h, value, prob in zip(hs, vals.tolist(), probs.tolist(), strict=True):
                        if h == math.inf:
                            value = r["offline_log_odds"]
                            prob = r["offline_log_p"]
                        suffix = f"{control}_{h:g}"
                        r["delta_log_odds_" + suffix] = value - r["offline_log_odds"]
                        r["delta_log_p_" + suffix] = prob - r["offline_log_p"]
                        if control == "zero_fill":
                            r[f"paired_fill_log_odds_{h:g}"] = (
                                r["delta_log_odds_" + suffix] - r[f"delta_log_odds_day_matched_silence_{h:g}"]
                            )
                        if (
                            h >= 0
                            and edge is not None
                            and edge > 0
                            and value - r["causal_end_log_odds"] >= 0.5 * edge
                        ):
                            recovered.append(h)
                if control == "day_matched_silence" and r["category"] == "causal_only_correct" and edge is not None:
                    # A cut helps offline when its score rises relative to the unmodified trial.
                    gain_at_zero = r["delta_log_odds_day_matched_silence_0"]
                    r["offline_improved_at_0ms"] = gain_at_zero > 0
                    r["offline_below_causal_at_0ms"] = edge + gain_at_zero < 0
                    helps = [h for h in horizons if 0 <= h < math.inf
                             and r[f"delta_log_odds_day_matched_silence_{h:g}"] >= -0.5 * edge]
                    first = min(helps, default=None) if edge < 0 else None
                    r["causal_only_delta_star_ms"] = first
                    if edge >= 0:
                        r["causal_only_recovery_bucket"] = "no_positive_causal_edge"
                    elif first is None:
                        r["causal_only_recovery_bucket"] = "never_recovers_half"
                    else:
                        r["causal_only_recovery_bucket"] = recovery_bucket(first)
                if control == "day_matched_silence" and 640 in horizons:
                    for metric in ("log_odds", "log_p"):
                        prefix = f"delta_{metric}_{control}_"
                        r[f"horizon_inf_minus_640ms_{metric}"] = r[prefix + "inf"] - r[prefix + "640"]
                if (
                    control == "day_matched_silence"
                    and r["category"] == "offline_only_correct"
                    and edge is not None
                ):
                    h = min(recovered, default=None)
                    r["delta_star_ms"] = h
                    r["recovery_bucket"] = recovery_bucket(h)


def contrast_spec(r, ref, tok, offline, x, tokens):
    """Use the common BPE prefix of the reference and a single-word substitution."""
    i = r["word_index"]
    words = normalize(ref).split()
    a = r["lexical_tokens"][0]
    if r["causal_word"] and r["causal_word"] != r["word"]:
        matches = list(re.finditer(r"\S+", ref))
        lexical = [m for m in matches if normalize(m.group())]
        if len(lexical) == len(words):
            m = lexical[i]
            alternative = ref[: m.start()] + r["causal_word"] + ref[m.end() :]
            err = tok(alternative, add_special_tokens=False).input_ids
            # A complete token can prefix another word's BPE sequence. Include the
            # following token (or EOS) to locate the true first divergence.
            eos = tok.eos_token_id
            for k, (right, wrong) in enumerate(zip(tokens + [eos], err + [eos])):
                if right != wrong:
                    return k, right, wrong, "substitution"
            raise ValueError("Substitution produced identical BPE sequences")
    # Other showcase words use the strongest competing token at their first position.
    ids = torch.tensor(list(tok.prefix_tokens) + tokens[:a], device=x.device)[None]
    with torch.no_grad():
        scores = offline([x], ids)[0, -1].clone()
        scores[tokens[a]] = -torch.inf
    return a, tokens[a], int(scores.argmax()), "runner_up"


def contrast_margin(points, *, model, prefix_ids, target, competitor, tail=0):
    inputs = [F.pad(p, (0, 0, 0, tail)) if tail else p for p in points]
    logits = model(inputs, prefix_ids.expand(len(inputs), -1))[:, -1]
    return logits[:, target] - logits[:, competitor]


def word_contrast(r, ref, tok, offline, x, tokens):
    k, target, competitor, kind = contrast_spec(r, ref, tok, offline, x, tokens)
    r.update(contrast_kind=kind, contrast_target=target, contrast_competitor=competitor, contrast_token_index=k)
    prefix = torch.tensor(list(tok.prefix_tokens) + tokens[:k], device=x.device)[None]
    return partial(contrast_margin, prefix_ids=prefix, target=target, competitor=competitor)


def select_showcase(candidates):
    if not candidates:
        return None
    strong = [r for r in candidates if abs(r["offline_margin_change"]) >= AUTO_MARGIN_NATS]
    if not strong:
        return max(candidates, key=lambda r: abs(r["offline_margin_change"]))
    return max(strong, key=lambda r: (
        r["delta_star_ms"] if r.get("delta_star_ms") is not None else -1, abs(r["offline_margin_change"])
    ))


def showcase_trial(payload, tid, rows, tokens, x, pool, models, tok, ref, hs, args):
    offline, causal = models
    donors = [pool.background(tid, len(x), draw).to(x) for draw in range(SHOWCASE_DONORS)]
    bases = ig_baselines(pool, x, tid, args.ig_baseline, donors)
    ids, _, _ = word_mask(rows[:1], tokens, list(tok.prefix_tokens), x.device)
    canon, _ = attention_maps(offline, x, ids)
    matrices = {name: [] for name in ("offline_ig", "causal_ig", "attention", "margin_horizons",
                                           "margin_horizons_draws", "margin_horizons_min", "margin_horizons_max")}
    for r in rows:
        margin = word_contrast(r, ref, tok, offline, x, tokens)
        offline_margin = partial(margin, model=offline)
        offline_ig = checked_ig(offline_margin, x, bases, args, r, "offline")
        r["offline_margin_change"] = r["offline_ig_margin_change"]
        offline_map = patch_sum(offline_ig.sum(1)).cpu().numpy()
        if not r["offline_ig_valid"]:
            offline_map.fill(np.nan)
        matrices["offline_ig"].append(offline_map)
        emission = r["emission_ms"]
        if emission is None:
            ci = torch.full_like(x[:, 0], torch.nan)
        else:
            window, pad = live_input_window(r, x)
            live_bases = [b[r["live_window_start_bin"]:r["live_stop_bin"]] if b.ndim == 2 else b for b in bases]
            cg = checked_ig(partial(margin, model=causal, tail=pad), window, live_bases, args, r, "causal")
            ci = F.pad(cg.sum(1), (r["live_window_start_bin"], len(x) - r["live_stop_bin"]))
            if not r["causal_ig_valid"]:
                ci.fill_(torch.nan)
        matrices["causal_ig"].append(patch_sum(ci).cpu().numpy())
        a = canon[[len(tok.prefix_tokens) - 1 + k for k in r["lexical_tokens"]]].mean(0)
        if len(x) > len(a):
            a = F.interpolate(a[None, None], size=len(x), mode="nearest")[0, 0] * len(a) / len(x)
        matrices["attention"].append(patch_sum(a[: len(x)]).cpu().numpy())
        with torch.no_grad():
            draws = []
            for donor in donors:
                margins = []
                for offset in range(0, len(hs), args.batch_size):
                    variants = [replace_future(x, donor, r["end_ms"] + h) for h in hs[offset:offset + args.batch_size]]
                    margins.extend(offline_margin(variants).tolist())
                draws.append(margins)
        matrices["margin_horizons_draws"].append(draws)
        matrices["margin_horizons"].append(np.mean(draws, axis=0))
        matrices["margin_horizons_min"].append(np.min(draws, axis=0))
        matrices["margin_horizons_max"].append(np.max(draws, axis=0))
    for name in ("ig_valid", "offline_ig_valid", "causal_ig_valid"):
        payload[f"trial_{tid}/{name}"] = np.array([r.get(name, False) for r in rows], dtype=bool)
    for name, matrix in matrices.items():
        payload[f"trial_{tid}/{name}"] = np.asarray(matrix)
    for name in ("emission_ms", "live_start_bin", "live_stop_bin", "live_pad_bins"):
        payload[f"trial_{tid}/{name}"] = np.array([r[name] if r[name] is not None else -1 for r in rows])
    for name in ("word", "word_index", "start_ms", "end_ms", "offline_margin_change"):
        payload[f"trial_{tid}/{name}"] = np.array([r[name] for r in rows])


def run(args):
    check_lock(args)
    hs = sorted(set(map(float, args.horizons_ms.split(","))))
    if not hs or any(math.isnan(h) or h == -math.inf for h in hs) or not {0, math.inf} <= set(hs):
        raise ValueError("Horizons must include zero and positive infinity")
    if min(args.ig_steps, args.batch_size, args.bootstrap_resamples) < 1 or args.matched_per_session < 0:
        raise ValueError("Invalid sampling configuration")
    if args.ig_max_steps < args.ig_steps:
        raise ValueError("Maximum IG steps must cover the starting resolution")
    if args.offline_beam_size < 1 or not math.isfinite(args.offline_beam_len_pen) or args.offline_beam_len_pen < 0:
        raise ValueError("Invalid offline beam settings")
    device = torch.device(
        args.device
        if args.device != "auto"
        else "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    explicit = {int(s) for s in args.showcase_trial_ids.split(",") if s}
    with h5py.File(args.cache, "r") as cache:
        train, val = (fd.CacheSplit(cache, name) for name in ("train", "val"))
        manifest = fd.manifest(
            train, val, pretrain_max_day=alignment.HISTORICAL_MAX_DAY[train.dataset, train.in_channels]
        )
        ids = val.indices(manifest["past"])
        if explicit - set(ids):
            raise ValueError("Showcase outside historical validation cohort")
        maps, meta = verified(args.alignments, manifest, train, val)
        offline, tok, off_sha, off_info = load_model(
            args.offline_ckpt_dir, args.offline_best, train, manifest, False
        )
        causal, ctok, causal_sha, info = load_model(
            args.causal_ckpt_dir, args.causal_best, train, manifest, True
        )
        if tok.get_vocab() != ctok.get_vocab() or tok.prefix_tokens != ctok.prefix_tokens:
            raise ValueError("Incompatible reference tokenizers")
        # Limit the fixed-size fp64 probe to its two observed blocks.
        capacity = causal.neural_capacity
        causal.neural_capacity = 32
        causal.double()
        probe = torch.randn(
            32, train.in_channels, generator=torch.Generator().manual_seed(42), dtype=torch.double
        )
        probe_times = (0, 15)
        jac = max(future_jacobian(causal, probe, t) for t in probe_times)
        if jac != 0.0:
            raise ValueError(f"Future encoder Jacobian {jac}")
        causal.neural_capacity = capacity
        causal.float().to(device)
        offline.to(device)
        flush_ms = info.get("settings", {}).get("final_flush_pad_ms", 0)
        flush = round(flush_ms / 20)
        offline_max_tokens = off_info.get("settings", {}).get("max_tokens", 96)
        with torch.no_grad():
            off_rows = offline_predictions(
                offline,
                tok,
                val,
                ids,
                args.batch_size,
                device,
                offline_max_tokens,
                args.offline_beam_size, args.offline_beam_len_pen,
            )
            causal_decode = {}
            live_rows, policy, archive_sha = stream_rows(
                causal, ctok, val, ids, maps["val"], args, device, flush_ms, causal_sha, decode_info=causal_decode
            )
            whole = []
            if not args.causal_streaming_jsonl:
                for start in range(0, len(ids), args.batch_size):
                    batch = ids[start : start + args.batch_size]
                    xs = [F.pad(val.spikes(i).to(device), (0, 0, 0, flush)) for i in batch]
                    with fd.autocast(device):
                        if args.offline_beam_size == 1:
                            decoded = [d.tokens for d in causal.greedy(
                                xs, ctok.prefix_tokens, 48, allow_empty_start=True, allow_wait=False
                            )]
                        else:
                            decoded = causal.streaming_beam(
                                causal.encode(xs), ctok.prefix_tokens, [[] for _ in batch], 48,
                                beam_size=args.offline_beam_size, length_penalty=args.offline_beam_len_pen,
                                allow_empty_start=True, allow_wait=False,
                            ).tokens
                    whole.extend(
                        {
                            "trial_id": i,
                            "ref": val.reference(i),
                            "hyp": ctok.decode(d, skip_special_tokens=True),
                        }
                        for i, d in zip(batch, decoded, strict=True)
                    )
        om, op = score_rows(off_rows)
        historical_summary = args.offline_ckpt_dir / "summary.json"
        if args.offline_beam_size == 1 and args.offline_best == Path("BEST.pt") and historical_summary.is_file():
            expected = json.loads(historical_summary.read_text()).get("val", {})
            if "wer" in expected and om["wer"] != expected["wer"]:
                raise ValueError(f"Historical offline WER mismatch: {om['wer']} vs {expected['wer']}")
        cm, cp = score_rows(live_rows)
        tokens, trials = {}, {}
        for off, live in zip(off_rows, live_rows, strict=True):
            tid = off["trial_id"]
            times = live["emission_ms"]
            n = int(val.offsets[tid + 1] - val.offsets[tid])
            if (
                tid != live["trial_id"]
                or len(times) != len(normalize(live["hyp"]).split())
                or len(times) != len(live["emission_windows"])
                or any(ms <= 0 or ms > n * 20 or (ms != n * 20 and ms % 320) for ms in times)
            ):
                raise ValueError("Streaming emission alignment mismatch")
            tokens[tid], trials[tid] = plans_for_trial(
                tid, off["day"], off["ref"], off, live, (op, cp), tok, maps["val"].get(tid), n, capacity, flush
            )
        all_rows = [r for trial in trials.values() for r in trial]
        rng = np.random.default_rng(42)
        selected = set()
        for day in manifest["past"]:
            matched = [
                r
                for r in all_rows
                if r["day"] == day and r["category"] == "both_correct" and r["end_ms"] is not None
            ]
            for idx in rng.choice(len(matched), min(len(matched), args.matched_per_session), replace=False):
                selected.add((matched[idx]["trial_id"], matched[idx]["word_index"]))

        silence_pool_bins = {}

        @lru_cache(maxsize=1)
        def session_pool(day):
            pool = silence_pool(train, maps["train"], day)
            silence_pool_bins[str(day)] = sum(map(len, pool.segments))
            return pool

        clean = set()
        for off, live in zip(off_rows, live_rows, strict=True):
            tid = off["trial_id"]
            wrong = [r for r in trials[tid] if r["category"] != "both_correct"]
            if (
                len(wrong) == 1
                and wrong[0]["category"] == "offline_only_correct"
                and wrong[0]["causal_word"]
                and normalize(off["hyp"]) == normalize(off["ref"])
                and len(normalize(live["hyp"]).split()) == len(trials[tid])
            ):
                clean.add(tid)
        for tid in sorted(trials, key=lambda tid: val.days[tid]):
            trial = trials[tid]
            day = int(val.days[tid])
            rows = [
                r
                for r in trial
                if r["end_ms"] is not None
                and (
                    args.word_scope == "all"
                    or tid in explicit
                    or r["hypotheses_disagree"]
                    or (tid, r["word_index"]) in selected
                )
            ]
            if rows:
                analyze_trial(
                    rows,
                    tokens[tid],
                    val.spikes(tid).to(device),
                    session_pool(day),
                    (offline, causal),
                    tok,
                    hs,
                    args.batch_size,
                    tid in explicit,
                )
        showcase_ids = explicit.copy()
        auto_word = None
        if not explicit:
            candidates = [r for r in all_rows if r["trial_id"] in clean and r["end_ms"] is not None
                          and r["category"] == "offline_only_correct"]
            if not candidates:
                candidates = [r for r in all_rows if r["category"] == "offline_only_correct"
                              and r["end_ms"] is not None]
            for r in candidates:
                tid = r["trial_id"]
                x = val.spikes(tid).to(device)
                pool = session_pool(r["day"])
                score = partial(word_contrast(r, val.reference(tid), tok, offline, x, tokens[tid]), model=offline)
                bases = ig_baselines(pool, x, tid, args.ig_baseline)
                r["offline_margin_change"] = float(np.mean([margin_change(score, x, b) for b in bases]))
            auto_word = select_showcase(candidates)
            if auto_word is not None:
                showcase_ids.add(auto_word["trial_id"])
        payload = {"horizons_ms": np.asarray(hs)}
        for tid in sorted(showcase_ids | clean, key=lambda tid: (val.days[tid], tid)):
            rows = [
                r
                for r in trials[tid]
                if r["end_ms"] is not None
                and (tid in showcase_ids or r["category"] == "offline_only_correct")
            ]
            if rows:
                day = rows[0]["day"]
                if tid in showcase_ids and tid not in explicit:
                    analyze_trial(
                        rows,
                        tokens[tid],
                        val.spikes(tid).to(device),
                        session_pool(day),
                        (offline, causal),
                        tok,
                        hs,
                        args.batch_size,
                        True,
                    )
                showcase_trial(
                    payload,
                    tid,
                    rows,
                    tokens[tid],
                    val.spikes(tid).to(device),
                    session_pool(day),
                    (offline, causal),
                    tok,
                    val.reference(tid),
                    hs,
                    args,
                )
        keys = sorted(set().union(*(r.keys() for r in all_rows)))
        for day in sorted({r["day"] for r in all_rows if str(r["day"]) not in silence_pool_bins}):
            session_pool(day)
        metric_keys = [
            key
            for key in keys
            if key.startswith(("fam_gt_", "delta_log_", "paired_fill_", "horizon_inf_minus_"))
        ]
        strata = {
            name: stratum_statistics(group, metric_keys, args.bootstrap_resamples)
            for name, group in (
                ("all_words", all_rows),
                ("within_capacity", [r for r in all_rows if not r["capacity_overflow"]]),
                ("capacity_overflow", [r for r in all_rows if r["capacity_overflow"]]),
            )
        }
        bucket_definitions = dict(RECOVERY_BUCKETS)
        if "other_finite_custom_horizon" in strata["all_words"]["recovery_buckets"]:
            bucket_definitions["other_finite_custom_horizon"] = (
                "The custom grid first recovered the edge between 640 and 1280 ms or above 2560 ms."
            )
        matched_beam = None
        if causal_decode.get("beam_size") is not None:
            if args.offline_beam_size != causal_decode["beam_size"]:
                matched_beam = False
            elif args.offline_beam_size == 1:
                matched_beam = True
            elif all(causal_decode.get(k) is not None for k in ("beam_len_pen", "beam_on_final_only")):
                matched_beam = (not causal_decode["beam_on_final_only"]
                                and args.offline_beam_len_pen == causal_decode["beam_len_pen"])
        summary = {
            "paired_word_accuracy": strata["all_words"]["paired_word_accuracy"],
            "strata": strata,
            "capacity_overflow_rule": "Trial bins plus rounded flush bins exceed neural capacity, or the live window starts after bin zero.",
            "session_weighting": "equal mean per session",
            "horizons_ms": [h if math.isfinite(h) else "inf" for h in hs],
            "script_sha256": alignment.file_sha256(Path(__file__)),
            "ig_steps": args.ig_steps,
            "ig_max_steps": args.ig_max_steps,
            "ig_baseline": args.ig_baseline,
            "ig_draws": IG_DONORS if args.ig_baseline == "donor_mean" else 1,
            "showcase_horizon_draws": SHOWCASE_DONORS,
            "causal_decode": causal_decode,
            "beam_settings_matched": matched_beam,
            "offline_beam_size": args.offline_beam_size,
            "offline_beam_len_pen": args.offline_beam_len_pen,
            "offline_max_tokens": offline_max_tokens,
            "ig_completeness_summary": ig_completeness_summary(all_rows),
            "bootstrap_resamples": args.bootstrap_resamples,
            "word_scope": args.word_scope,
            "final_flush_pad_ms": flush_ms,
            "policy_name": policy,
            "archive_sha256": archive_sha,
            "silence_pool_bins": silence_pool_bins,
            "neural_capacity_bins": capacity,
            "alignment_heads": list(DEFAULT_WHISPER_BASE_EN_ALIGN_HEADS),
            "total_decoder_heads": sum(
                l.encoder_attn.num_heads for l in offline.whisper.model.decoder.layers
            ),
            "recovery_edge": "Full offline minus causal log odds on the exact live emission window, including its flush padding. Words without a live emission have no edge or recovery bucket.",
            "recovery_bucket_definitions": bucket_definitions,
            "horizon_contrast": "Day-matched silence, full trial minus 640 ms, paired within word before averaging by session.",
            "causality_scope": "prepared_cache_inputs",
            "causal_max_future_jacobian": jac,
            "jacobian_probe_encoder_bins": list(probe_times),
            "offline": om,
            "causal_streaming": cm,
            "causal_whole": score_rows(whole)[0] if whole else None,
            "turnover": strata["all_words"]["turnover"],
            "historical_sessions": len({r["day"] for r in all_rows}),
            "recovery_buckets": strata["all_words"]["recovery_buckets"],
            "causal_only_recovery_bucket_definitions": CAUSAL_ONLY_BUCKETS,
            "causal_only_recovery_buckets": strata["all_words"]["causal_only_recovery_buckets"],
            "causal_only_zero_ms": strata["all_words"]["causal_only_zero_ms"],
            "showcase_trial_ids": sorted(showcase_ids),
            "auto_showcase_word": ({key: auto_word[key] for key in ("trial_id", "word_index", "word", "offline_margin_change")}
                                   if auto_word is not None else None),
            "auto_showcase_min_abs_margin": AUTO_MARGIN_NATS,
            "offline_checkpoint_sha256": off_sha,
            "causal_checkpoint_sha256": causal_sha,
            "alignment_sha256": meta["npz_sha256"],
            "words_without_intervals": sum(r["end_ms"] is None for r in all_rows),
            "attributed_words": sum("offline_log_odds" in r for r in all_rows),
            "session_statistics": strata["all_words"]["session_statistics"],
        }
        args.out.mkdir(parents=True, exist_ok=True)
        fd.write_rows(args.out / "per_word_attribution.csv", [{k: r.get(k) for k in keys} for r in all_rows])
        np.savez_compressed(args.out / "showcase_trials.npz", **payload)
        fd.write_json(args.out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    run(parser().parse_args())
