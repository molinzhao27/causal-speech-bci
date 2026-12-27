#!/usr/bin/env python
"""Evaluate Standalone 41-Phoneme CTC Ensemble on T15 BIT-val (--val-only):
  1. Per-model & frame-level ensemble greedy PER (overall, Era 1/2/3, Day 13/21, bins>1500, seen/unseen).
  2. Exact blank-subtracted CTC scoring on all 22,258 Wave-4 candidates -> `phoneme_scores_wave4.json`.
  3. Immediate cross-fitted MAP & MBR WER impact on `C32 + F8` (parity & leave-one-day-out).
  4. Reference-free 41-phoneme prefix/lexicon decoding + phoneme-anchored span repair
     -> `span_repair_proposals.json` (oracle coverage gain & missing-word recovery) + `summary.md`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import editdistance
import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments import fettuccine_data as fd  # noqa: E402
from bit_experiments.phoneme_ctc_decoder import (  # noqa: E402
    PhonemeEncoder,
    PronunciationTrie,
    adapt_days39_44_trials,
    all_blank_log_sum,
    compute_frame_moments,
    ensemble_frame_log_probs,
    ensemble_sequence_phoneme_decode,
    greedy_decode_phonemes,
    load_phoneme_ctc_checkpoint,
    propose_span_repairs,
    score_candidates_ctc,
)
from bit_experiments.phoneme_frames import edit_distance as seq_edit_distance  # noqa: E402
from bit_experiments.textmetrics import normalize, word_errors  # noqa: E402

PHASE0_SEED = 42713


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / "data/processed/t15_b2t25_cache.h5")
    p.add_argument("--wave4", type=Path, default=ROOT / "results/paper1/wave4_accuracy_ablations.json")
    p.add_argument("--models", type=str, nargs="+", required=True,
                   help="One or more `name=path` specs (path can be BEST.pt or val_logprobs.npz)")
    p.add_argument("--weights", type=str, default=None,
                   help="Optional comma-separated ensemble weights matching --models (default: equal)")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results/paper1/wer2_phoneme_ctc")
    p.add_argument("--val-only", action="store_true", default=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-spans", type=int, default=4)
    p.add_argument("--max-proposals", type=int, default=24)
    p.add_argument("--agreement-thresh", type=float, default=0.85)
    p.add_argument("--phone-edit-thresh", type=float, default=0.25)
    p.add_argument("--lexicon-beam-width", type=int, default=16)
    p.add_argument("--lexicon-top-k", type=int, default=6)
    p.add_argument("--num-workers", type=int, default=0,
                   help="Parallel worker processes for span repair (0 = auto min(8, cpus) on Linux)")
    p.add_argument("--skip-span-repair", action="store_true", default=False)
    p.add_argument("--phase0-work", type=Path, default=None,
                   help="Optional `_phase0_work` dir to score 100%% of unique texts across matched /train cal + /val union")
    p.add_argument("--phase0-only", action="store_true", default=False,
                   help="When --phase0-work is set, skip Wave-4 / span repair and write only phase0_ctc_scores.json")
    p.add_argument("--phase0-no-noise", action="store_true", default=False,
                   help="Disable matched noise_sd perturbation on /train calibration trials when scoring --phase0-work")
    p.add_argument("--adapt-days39-44", choices=("none", "causal", "offline"), default="none",
                   help="Optional Track 4.4 shrinkage moment matching (before model.day_input) on val days 39-44")
    p.add_argument("--adapt-alpha", type=float, default=0.75,
                   help="Shrinkage alpha for --adapt-days39-44 (default: 0.75)")
    return p.parse_args(argv)


def _phase0_noisy_train(x: torch.Tensor, trial: int, *, noise_sd: float | None = None) -> torch.Tensor:
    """Exact deterministic Table-11 noise match from `eval_wer2_phase0.noisy_train` (SEED=42713)."""
    rng = torch.Generator(device="cpu").manual_seed(PHASE0_SEED * 10000 + int(trial))
    level = float(torch.empty(1).uniform_(0.75, 1.25, generator=rng))
    z = x.float().clone()
    z = z * (1.0 + 0.4 * level * torch.randn(z.size(1), generator=rng))
    z += 0.2 * level * torch.randn(z.size(1), generator=rng)
    z += (0.5 if noise_sd is None else float(noise_sd)) * level * torch.randn(z.shape, generator=rng)
    for axis, max_n in ((0, 30), (1, 16)):
        for _ in range(10 if noise_sd is None else 8):
            if float(torch.rand((), generator=rng)) < (0.1 if noise_sd is None else 0.5):
                n = int(torch.randint(1, min(max_n, z.size(axis)) + 1, (), generator=rng))
                start = int(torch.randint(z.size(axis) - n + 1, (), generator=rng))
                z.narrow(axis, start, n).zero_()
    return z


def _read_phase0_shards(work: Path) -> tuple[dict, list[dict], float | None]:
    """Read all train calibration rows (`_phase0_work/matched` or inherited) and val rows (`_phase0_work`)."""
    meta = json.loads((work / "cohort.json").read_text(encoding="utf-8"))
    if meta.get("val_only") is not True:
        raise ValueError(f"Expected a validation-only _phase0_work directory: {work}")
    origin = json.loads((work / "model-0.json").read_text(encoding="utf-8"))["signature"]
    sources: dict[str, tuple[Path, str]] = {"val": (work, origin)}
    noise_sd: float | None = None
    if meta.get("inherited"):
        sources["train"] = (work, origin)
        prof = meta["inherited"].get("profile") or {}
        if "noise_sd" in prof:
            noise_sd = float(prof["noise_sd"])
    else:
        matched = work / "matched"
        if matched.is_dir() and (matched / "model-0.json").exists():
            train_sig = json.loads((matched / "model-0.json").read_text(encoding="utf-8"))["signature"]
            sources["train"] = (matched, train_sig)
            prof_p = matched / "profile.json"
            if prof_p.exists():
                prof = json.loads(prof_p.read_text(encoding="utf-8"))
                if "noise_sd" in prof:
                    noise_sd = float(prof["noise_sd"])
        else:
            sources["train"] = (work, origin)

    rows_by_key: dict[tuple[str, int], dict] = {}
    for split, (directory, sig) in sources.items():
        for shard_path in sorted(directory.glob("shard-*.jsonl")):
            with shard_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row["split"] != split or row.get("signature") != sig:
                        continue
                    key = (split, int(row["trial"]))
                    if key in rows_by_key:
                        raise ValueError(f"Duplicate shard row for {key} in {directory}")
                    rows_by_key[key] = row

    cal_ids = [int(i) for i in meta["calibration"]]
    ordered_rows: list[dict] = []
    for tid in cal_ids:
        if ("train", tid) not in rows_by_key:
            raise ValueError(f"Missing matched train calibration trial {tid} in {work}")
        ordered_rows.append(rows_by_key[("train", tid)])
    val_keys = sorted(k[1] for k in rows_by_key if k[0] == "val")
    if not val_keys:
        raise ValueError(f"Missing val shard rows in {work}")
    for vid in val_keys:
        ordered_rows.append(rows_by_key[("val", vid)])
    return meta, ordered_rows, noise_sd


def _precompute_train_moments(train_split: fd.CacheSplit, min_day: int = 39) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Compute per-day /train reference moments strictly from /train (ZERO val/test access)."""
    moments: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    all_days = sorted({int(d) for d in train_split.days.tolist() if int(d) >= min_day})
    for d in all_days:
        t_idx = train_split.indices([d])
        if t_idx:
            moments[d] = compute_frame_moments([train_split.spikes(i) for i in t_idx])
    return moments


def _prepare_val_trials(
    val_split: fd.CacheSplit,
    val_ids: list[int],
    train_split: fd.CacheSplit,
    *,
    adapt_mode: str = "none",
    adapt_alpha: float = 0.75,
    wave4=ROOT / "results/paper1/wave4_accuracy_ablations.json",
) -> list[torch.Tensor]:
    if len(set(val_ids)) != len(val_ids) or any(i < 0 or i >= len(val_split.days) for i in val_ids):
        raise ValueError("Invalid or duplicate validation trial ID")
    physical = fd.verified_t15_val_trials(val_split, wave4) if adapt_mode == "causal" else None
    raw_trials = [val_split.spikes(i) for i in val_ids]
    if adapt_mode == "none":
        return raw_trials
    train_moments = _precompute_train_moments(train_split, min_day=39)
    days = [int(val_split.days[i]) for i in val_ids]
    blocks = [int(val_split.blocks[i]) for i in val_ids]
    phys = [int(physical[i]) for i in val_ids] if physical is not None else val_ids
    return adapt_days39_44_trials(
        raw_trials,
        days,
        blocks,
        phys,
        train_moments,
        mode=adapt_mode,
        alpha=adapt_alpha,
        min_day=39,
    )


def _score_phase0_work(
    phase0_work: Path,
    specs: list[tuple[str, Path]],
    weights: list[float],
    train_split: fd.CacheSplit,
    val_split: fd.CacheSplit,
    out_dir: Path,
    *,
    batch_size: int,
    device: torch.device,
    adapt_mode: str = "none",
    adapt_alpha: float = 0.75,
    wave4=ROOT / "results/paper1/wave4_accuracy_ablations.json",
    apply_matched_noise: bool = True,
) -> dict:
    """Score 100% of unique non-empty normalized texts across matched /train cal + /val union in `_phase0_work`."""
    meta, phase0_rows, noise_sd = _read_phase0_shards(phase0_work)
    train_rows = [r for r in phase0_rows if r["split"] == "train"]
    val_rows = [r for r in phase0_rows if r["split"] == "val"]

    # Prepare neural trials once (with optional Track 4.4 shrinkage moment matching on val days 39-44)
    val_trial_ids = [int(r["trial"]) for r in val_rows]
    val_spikes_list = _prepare_val_trials(
        val_split, val_trial_ids, train_split, adapt_mode=adapt_mode, adapt_alpha=adapt_alpha, wave4=wave4
    )
    val_spikes_map = {tid: sp for tid, sp in zip(val_trial_ids, val_spikes_list, strict=True)}

    all_spikes: list[torch.Tensor] = []
    all_days: list[int] = []
    all_unique_texts: list[list[str]] = []
    for r in phase0_rows:
        split = r["split"]
        tid = int(r["trial"])
        if split == "train":
            sp = train_split.spikes(tid)
            if apply_matched_noise:
                sp = _phase0_noisy_train(sp, tid, noise_sd=noise_sd)
            day = int(train_split.days[tid])
        else:
            sp = val_spikes_map[tid]
            day = int(val_split.days[tid])
        if int(r["day"]) != day or int(r["bins"]) != int(sp.shape[0]):
            raise ValueError(f"Phase 0 cache mismatch on ({split}, {tid}): shard=({r['day']},{r['bins']}) vs cache=({day},{sp.shape[0]})")
        all_spikes.append(sp)
        all_days.append(day)
        uniq = list(dict.fromkeys(t for t in (normalize(x) for x in r["texts"]) if t))
        all_unique_texts.append(uniq)

    model_names = [n for n, _ in specs]
    per_model_raw: dict[str, list[list[float]]] = {n: [] for n in model_names}
    per_model_norm: dict[str, list[list[float]]] = {n: [] for n in model_names}
    model_meta_list: list[dict] = []

    for (name, path), weight in zip(specs, weights, strict=True):
        if path.suffix == ".npz":
            raise ValueError(f"--phase0-work requires .pt checkpoints (needs /train cal + /val), got {path}")
        model, _ = load_phoneme_ctc_checkpoint(path, device=device)
        enc = model.build_encoder()
        model_meta_list.append(
            {
                "name": name,
                "path": str(path),
                "weight": float(weight),
                "vocab_type": model.vocab_type,
                "vocab_size": model.vocab_size,
                "causal": bool(model.causal),
            }
        )
        print(
            f"[phase0] Scoring {len(phase0_rows)} trials ({len(train_rows)} train + {len(val_rows)} val) "
            f"with {name} ({model.vocab_type}, causal={model.causal}, adapt={adapt_mode})...",
            flush=True,
        )
        lps: list[np.ndarray] = []
        for lo in range(0, len(all_spikes), batch_size):
            lps.extend(model.predict_log_probs(all_spikes[lo : lo + batch_size], day_ids=all_days[lo : lo + batch_size]))
        for lp, texts in zip(lps, all_unique_texts, strict=True):
            sc = score_candidates_ctc(lp, texts, enc, device=device)
            per_model_raw[name].append([round(float(x["raw_sub"]), 5) for x in sc])
            per_model_norm[name].append([round(float(x["norm_sub"]), 5) for x in sc])
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    trials_out: list[dict] = []
    total_texts = 0
    for idx, (r, texts) in enumerate(zip(phase0_rows, all_unique_texts, strict=True)):
        total_texts += len(texts)
        ens_raw = [
            round(float(np.average([per_model_raw[m][idx][k] for m in model_names], weights=weights)), 5)
            for k in range(len(texts))
        ]
        ens_norm = [
            round(float(np.average([per_model_norm[m][idx][k] for m in model_names], weights=weights)), 5)
            for k in range(len(texts))
        ]
        trials_out.append(
            {
                "split": r["split"],
                "trial": int(r["trial"]),
                "id": int(r["trial"]),
                "day": int(r["day"]),
                "bins": int(r["bins"]),
                "texts": texts,
                "norm_sub": ens_norm,
                "raw_sub": ens_raw,
                "models_norm_sub": {m: per_model_norm[m][idx] for m in model_names},
                "models_raw_sub": {m: per_model_raw[m][idx] for m in model_names},
            }
        )

    payload = {
        "schema_version": 2,
        "val_only": True,
        "cohort": {
            "dataset": "t15",
            "split": "val",
            "n_train_cal": len(train_rows),
            "n_val": len(val_rows),
            "total_trials": len(phase0_rows),
            "total_unique_texts": total_texts,
        },
        "adapt_days39_44": {"mode": adapt_mode, "alpha": float(adapt_alpha)},
        "matched_noise_sd": noise_sd if apply_matched_noise else None,
        "models": model_meta_list,
        "trials": trials_out,
    }
    out_path = out_dir / "phase0_ctc_scores.json"
    out_path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(
        f"[phase0] Wrote {out_path} ({len(train_rows)} train + {len(val_rows)} val trials, "
        f"{total_texts} unique trial-text scores)",
        flush=True,
    )
    return payload


def _load_or_compute_logprobs(
    path: Path,
    val_split: fd.CacheSplit,
    val_ids: list[int],
    batch_size: int,
    device: torch.device,
    *,
    prepared_trials: list[torch.Tensor] | None = None,
    adapt_mode: str = "none",
) -> list[np.ndarray]:
    if path.suffix == ".npz":
        if adapt_mode != "none":
            raise ValueError(f"--adapt-days39-44={adapt_mode} requires .pt checkpoints (operates before model.day_input), got {path}")
        z = np.load(path)
        flat = z["logprobs"].astype(np.float32)
        offsets = z["offsets"]
        saved_ids = z["val_ids"].tolist()
        if saved_ids != val_ids:
            raise ValueError(f"{path}: val_ids mismatch ({len(saved_ids)} vs {len(val_ids)})")
        return [flat[offsets[i] : offsets[i + 1]] for i in range(len(val_ids))]

    model, _ = load_phoneme_ctc_checkpoint(path, device=device)
    out: list[np.ndarray] = []
    for lo in range(0, len(val_ids), batch_size):
        batch = val_ids[lo : lo + batch_size]
        trials = prepared_trials[lo : lo + batch_size] if prepared_trials is not None else [val_split.spikes(i) for i in batch]
        day_ids = [int(val_split.days[i]) for i in batch]
        out.extend(model.predict_log_probs(trials, day_ids=day_ids))
    return out


def _per_by_strata_hyps(
    hyps: list[list[int]],
    val_refs: list[list[int]],
    days: np.ndarray,
    bins: np.ndarray,
    seen_mask: np.ndarray,
) -> dict:
    edits = np.array([seq_edit_distance(h, r) for h, r in zip(hyps, val_refs, strict=True)], dtype=np.int64)
    lens = np.array([len(r) for r in val_refs], dtype=np.int64)

    def summarize(mask: np.ndarray) -> dict:
        if not bool(mask.any()):
            return {"trials": 0, "edits": 0, "phonemes": 0, "per": float("nan")}
        e, n = int(edits[mask].sum()), int(lens[mask].sum())
        return {"trials": int(mask.sum()), "edits": e, "phonemes": n, "per": round(e / max(n, 1), 5)}

    return {
        "all": summarize(np.ones(len(val_refs), dtype=bool)),
        "days_0_33": summarize(days <= 33),
        "days_34_38": summarize((days >= 34) & (days <= 38)),
        "days_39_44": summarize(days >= 39),
        "day_13": summarize(days == 13),
        "day_21": summarize(days == 21),
        "bins_gt_1500": summarize(bins > 1500),
        "seen_in_train": summarize(seen_mask),
        "unseen_sentences": summarize(~seen_mask),
    }


def _per_by_strata(
    lp_list: list[np.ndarray],
    val_refs: list[list[int]],
    days: np.ndarray,
    bins: np.ndarray,
    seen_mask: np.ndarray,
) -> dict:
    hyps = [greedy_decode_phonemes(lp)[0] for lp in lp_list]
    return _per_by_strata_hyps(hyps, val_refs, days, bins, seen_mask)


def _wave4_c32_f8_base_scores(rows: list[dict], beams: list[dict], w_pass2: float = 0.25) -> list[dict[int, float]]:
    """Exact Wave-4 C32 + F8 candidate base score dictionary per trial: text_idx -> score."""
    per_trial: list[dict[int, float]] = []
    for i, (r, n) in enumerate(zip(rows, beams, strict=True)):
        assert r["id"] == i
        f = n["forced"]
        lm = dict(zip(n["lm_text"], n["w8"]["period"], strict=True))
        groups: dict[int, list[tuple[float, float]]] = {}
        for p in dict.fromkeys(p for pool in ("C32", "F8") for p in n["beam"][pool]):
            j = n["text"][p]
            if r["text"][j]:
                a = (1.0 - w_pass2) * f["C"][p] + w_pass2 * f["F"][p]
                groups.setdefault(j, []).append((a, f["bg"][p]))
        scores: dict[int, float] = {}
        for j, pairs in groups.items():
            peak, bg = max(pairs, key=lambda pair: pair[0])
            a = peak + math.log(sum(math.exp(x - peak) for x, _ in pairs))
            scores[j] = a - 0.22 * bg + 0.60 * lm[j] - len(r["text"][j].split())
        per_trial.append(scores)
    return per_trial


def _mbr_select(r: dict, ranked: list[tuple[int, float]], temp: float = 1.0) -> int:
    tokens = [r["text"][j].split() for j, _ in ranked]
    top_s = ranked[0][1]
    mass = [math.exp(max(-60.0, (s - top_s) / max(temp, 1e-6))) for _, s in ranked]
    risks = [sum(p * editdistance.eval(a, b) for p, b in zip(mass, tokens, strict=True)) for a in tokens]
    best = min(range(len(ranked)), key=lambda idx: (risks[idx], -ranked[idx][1], idx))
    return ranked[best][0]


def _eval_rescore_grid(
    rows: list[dict],
    base_scores: list[dict[int, float]],
    ctc_raw: list[dict[int, float]],
    ctc_norm: list[dict[int, float]],
    high_surp_mask: np.ndarray,
    seen_mask: np.ndarray,
    unseen_word_set: set[str],
) -> dict:
    """Cross-fitted (parity & leave-one-day-out) grid over Phoneme-CTC weights on C32 + F8."""
    days = np.array([r["day"] for r in rows], dtype=np.int64)
    folds = np.arange(len(rows)) % 2
    words = np.array([r["words"] for r in rows], dtype=np.int64)

    grid = [
        (wr, wn)
        for wr in (0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.45)
        for wn in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
    ]

    map_choices_grid = []
    mbr_choices_grid = []
    map_errs_grid = []
    mbr_errs_grid = []

    for wr, wn in grid:
        mc, mbc, me, mbe = [], [], [], []
        for i, r in enumerate(rows):
            bs = base_scores[i]
            rs = ctc_raw[i]
            ns = ctc_norm[i]
            scored = [(j, bs[j] + wr * rs.get(j, 0.0) + wn * ns.get(j, 0.0)) for j in bs]
            scored.sort(key=lambda x: (-x[1], x[0]))
            j_map = scored[0][0]
            j_mbr = _mbr_select(r, scored)
            mc.append(j_map)
            mbc.append(j_mbr)
            me.append(r["edits"][j_map])
            mbe.append(r["edits"][j_mbr])
        map_choices_grid.append(mc)
        mbr_choices_grid.append(mbc)
        map_errs_grid.append(np.array(me, dtype=np.int64))
        mbr_errs_grid.append(np.array(mbe, dtype=np.int64))

    map_err_mat = np.stack(map_errs_grid, axis=0)
    mbr_err_mat = np.stack(mbr_errs_grid, axis=0)

    def crossfit(err_mat: np.ndarray, choices_grid: list[list[int]], labels: np.ndarray):
        chosen_idx = {}
        for k in sorted(set(labels.tolist())):
            train_m = labels != k
            chosen_idx[k] = int(err_mat[:, train_m].sum(axis=1).argmin())
        picks = [choices_grid[chosen_idx[int(labels[i])]][i] for i in range(len(rows))]
        errs = np.array([rows[i]["edits"][picks[i]] for i in range(len(rows))], dtype=np.int64)
        return picks, errs, {str(k): grid[v] for k, v in chosen_idx.items()}

    base_map_errs = map_err_mat[0]
    base_mbr_errs = mbr_err_mat[0]

    map_par_picks, map_par_errs, map_par_w = crossfit(map_err_mat, map_choices_grid, folds)
    mbr_par_picks, mbr_par_errs, mbr_par_w = crossfit(mbr_err_mat, mbr_choices_grid, folds)
    map_day_picks, map_day_errs, _ = crossfit(map_err_mat, map_choices_grid, days)
    mbr_day_picks, mbr_day_errs, _ = crossfit(mbr_err_mat, mbr_choices_grid, days)

    def breakdown(picks: list[int], errs: np.ndarray, base_errs: np.ndarray) -> dict:
        delta = errs - base_errs
        strata_masks = {
            "all": np.ones(len(rows), dtype=bool),
            "days_0_33": days <= 33,
            "days_34_38": (days >= 34) & (days <= 38),
            "days_39_44": days >= 39,
            "day_13": days == 13,
            "day_21": days == 21,
            "high_surprisal": high_surp_mask,
            "seen_in_train": seen_mask,
            "unseen_sentences": ~seen_mask,
        }
        out = {}
        for name, m in strata_masks.items():
            e = int(errs[m].sum())
            be = int(base_errs[m].sum())
            w = int(words[m].sum())
            out[name] = {
                "trials": int(m.sum()),
                "words": w,
                "edits": e,
                "base_edits": be,
                "delta_edits": e - be,
                "wer_pct": round(100.0 * e / max(w, 1), 3),
            }
        # Unseen-word recall (fraction of reference words not in /train recovered in selected hyp)
        u_ref = u_hit = u_base_hit = 0
        for i, r in enumerate(rows):
            ref_w = normalize(r["text"][0]).split()
            hyp_w = Counter(normalize(r["text"][picks[i]]).split())
            base_w = Counter(normalize(r["text"][mbr_choices_grid[0][i]]).split())
            for w in ref_w:
                if w in unseen_word_set:
                    u_ref += 1
                    if hyp_w[w] > 0:
                        u_hit += 1
                        hyp_w[w] -= 1
                    if base_w[w] > 0:
                        u_base_hit += 1
                        base_w[w] -= 1
        out["unseen_0_words"] = {
            "total": u_ref,
            "recovered": u_hit,
            "base_recovered": u_base_hit,
            "delta_recovered": u_hit - u_base_hit,
        }
        # Paired day bootstrap 95% CI
        totals = np.array([[v[days == d].sum() for v in (delta, words)] for d in np.unique(days)])
        draws = np.random.default_rng(42713).integers(len(totals), size=(10000, len(totals)))
        diff, cnt = totals[draws].sum(axis=1).T
        ci_pp = np.percentile(100.0 * diff / cnt, [2.5, 97.5]).tolist()
        out["paired"] = {
            "net_delta_edits": int(delta.sum()),
            "saved_edits": int(-delta[delta < 0].sum()),
            "added_edits": int(delta[delta > 0].sum()),
            "improved_trials": int((delta < 0).sum()),
            "worsened_trials": int((delta > 0).sum()),
            "day_boot_95ci_pp": [round(ci_pp[0], 3), round(ci_pp[1], 3)],
        }
        return out

    return {
        "baseline_c32_f8_map_edits": int(base_map_errs.sum()),
        "baseline_c32_f8_mbr_edits": int(base_mbr_errs.sum()),
        "map_parity_weights": map_par_w,
        "mbr_parity_weights": mbr_par_w,
        "map_parity": breakdown(map_par_picks, map_par_errs, base_map_errs),
        "mbr_parity": breakdown(mbr_par_picks, mbr_par_errs, base_mbr_errs),
        "map_lodo_edits": int(map_day_errs.sum()),
        "mbr_lodo_edits": int(mbr_day_errs.sum()),
    }


def _build_train_word_prior(train_split: fd.CacheSplit) -> tuple[dict[str, float], set[str], set[str]]:
    """Build log-unigram prior & vocabulary strictly from /train (ZERO val/test access)."""
    counts: Counter[str] = Counter()
    train_sentences: set[str] = set()
    for i in range(len(train_split.days)):
        s = normalize(train_split.reference(i))
        train_sentences.add(s)
        counts.update(s.split())
    total = sum(counts.values()) + 0.5 * (len(counts) + 50000)
    prior = {w: math.log((c + 0.5) / total) for w, c in counts.items()}
    return prior, set(counts.keys()), train_sentences


def _write_summary_md(
    path: Path,
    per_summary: dict,
    rescore_summary: dict,
    span_summary: dict | None,
    model_specs: list[tuple[str, str]],
) -> None:
    lines = [
        "# Track 2B + 4.2: Standalone 41-Phoneme CTC Ensemble & Phoneme-Anchored Span Repair",
        "",
        "Strictly `--val-only` on T15 BIT-val (`713` trials, `4,675` words; `BIT-test` locked).",
        "",
        "## 1. Standalone 41-Phoneme CTC Greedy PER",
        "",
        "| Model | All PER | Days 0-33 | Days 34-38 | Days 39-44 | Day 13 | Day 21 | Bins > 1500 | Unseen Sent |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, stats in per_summary.items():
        def fmt(k: str) -> str:
            v = stats[k]["per"]
            return f"{100.0 * v:.2f}%" if math.isfinite(v) else "n/a"

        lines.append(
            f"| `{name}` | {fmt('all')} | {fmt('days_0_33')} | {fmt('days_34_38')} | "
            f"{fmt('days_39_44')} | {fmt('day_13')} | {fmt('day_21')} | {fmt('bins_gt_1500')} | {fmt('unseen_sentences')} |"
        )

    lines.extend([
        "",
        "## 2. Exact Blank-Subtracted Phoneme-CTC Scoring on Wave-4 `C32 + F8`",
        "",
        f"- Baseline `C32 + F8`: **{rescore_summary['baseline_c32_f8_map_edits']}** MAP edits / **{rescore_summary['baseline_c32_f8_mbr_edits']}** MBR edits (`3.53%` WER).",
        f"- + Standalone Phoneme-CTC (parity cross-fit): **{rescore_summary['map_parity']['all']['edits']}** MAP edits / **{rescore_summary['mbr_parity']['all']['edits']}** MBR edits (`{rescore_summary['mbr_parity']['all']['wer_pct']:.2f}%` WER; LODO MBR **{rescore_summary['mbr_lodo_edits']}**).",
        f"- Paired MBR delta vs baseline: **{rescore_summary['mbr_parity']['paired']['net_delta_edits']:+d}** edits "
        f"(saved {rescore_summary['mbr_parity']['paired']['saved_edits']}, added {rescore_summary['mbr_parity']['paired']['added_edits']}, "
        f"improved {rescore_summary['mbr_parity']['paired']['improved_trials']} / worsened {rescore_summary['mbr_parity']['paired']['worsened_trials']} trials, "
        f"95% day-boot CI `{rescore_summary['mbr_parity']['paired']['day_boot_95ci_pp']}` pp).",
        "",
        "| Stratum (MBR parity) | Trials | Words | Base Edits | +Phoneme-CTC Edits | Delta | WER |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for key in ("all", "days_0_33", "days_34_38", "days_39_44", "day_13", "day_21", "high_surprisal", "seen_in_train", "unseen_sentences"):
        s = rescore_summary["mbr_parity"][key]
        lines.append(
            f"| `{key}` | {s['trials']} | {s['words']} | {s['base_edits']} | {s['edits']} | {s['delta_edits']:+d} | {s['wer_pct']:.2f}% |"
        )
    u0 = rescore_summary["mbr_parity"]["unseen_0_words"]
    lines.append(
        f"\n- `unseen_0` reference word recall: `{u0['base_recovered']}/{u0['total']}` -> **`{u0['recovered']}/{u0['total']}`** (`{u0['delta_recovered']:+d}` words)."
    )

    if span_summary is not None:
        lines.extend([
            "",
            "## 3. Reference-Free 41-Phoneme Prefix/Lexicon Decoder & Phoneme-Anchored Span Repair",
            "",
            f"- Flagged trials (zero reference access): **{span_summary['flagged_trials']} / 713** "
            f"(avg `{span_summary['avg_proposals_per_trial']:.1f}` proposals/trial, `{span_summary['total_novel_proposals']}` total novel sentences).",
            f"- **`C32 + F8` Pool Oracle Edits:** `{span_summary['base_oracle_edits']}` -> **`{span_summary['combined_oracle_edits']}`** "
            f"(**`{span_summary['oracle_edit_gain']:+d}`** oracle edits; span-repair only: `{span_summary['span_only_oracle_edits']}`, lexicon-beam only: `{span_summary['lexicon_only_oracle_edits']}`).",
            f"- **Missing Reference Words:** `{span_summary['base_missing_words']}` across `{span_summary['base_missing_trials']}` trials -> "
            f"**`{span_summary['combined_missing_words']}`** across `{span_summary['combined_missing_trials']}` trials "
            f"(**`{span_summary['recovered_missing_words']}`** missing words recovered!).",
        ])
        if span_summary.get("recovered_examples"):
            lines.extend(["", "### Example Missing-Word / Oracle Recoveries (Reference-Free Proposals)", ""])
            for ex in span_summary["recovered_examples"][:15]:
                lines.append(
                    f"- Trial `{ex['trial_id']}` (Day `{ex['day']}`): oracle `{ex['base_oracle']} -> {ex['new_oracle']}` | "
                    f"base=`{ex['base_text']}` -> prop=`{ex['best_proposal']}` (source=`{ex['source']}`, recovered=`{ex['recovered_words']}`)"
                )

    lines.extend(["", "## Models Evaluated", ""])
    for name, p in model_specs:
        lines.append(f"- `{name}`: `{p}`")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


_FORK_SPAN_FN = None


def _fork_span_worker(idx: int) -> dict:
    assert _FORK_SPAN_FN is not None
    torch.set_num_threads(1)
    return _FORK_SPAN_FN(idx)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.val_only:
        raise ValueError("BIT-test is strictly locked; --val-only required")
    t0 = time.time()
    device = torch.device(args.device)
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    specs: list[tuple[str, Path]] = []
    for item in args.models:
        if "=" not in item:
            raise ValueError(f"Expected name=path in --models, got {item!r}")
        name, raw_p = item.split("=", 1)
        p = Path(raw_p)
        specs.append((name, p if p.is_absolute() else ROOT / p))

    weights = [float(x) for x in args.weights.split(",")] if args.weights else [1.0] * len(specs)
    if len(weights) != len(specs):
        raise ValueError("Length of --weights must match --models")

    if args.phase0_work is not None:
        p0_work = args.phase0_work if args.phase0_work.is_absolute() else ROOT / args.phase0_work
        with h5py.File(args.cache, "r") as cache:
            train_split = fd.CacheSplit(cache, "train")
            val_split = fd.CacheSplit(cache, "val")
            _score_phase0_work(
                p0_work,
                specs,
                weights,
                train_split,
                val_split,
                out_dir,
                batch_size=args.batch_size,
                device=device,
                adapt_mode=args.adapt_days39_44,
                adapt_alpha=args.adapt_alpha,
                wave4=args.wave4, apply_matched_noise=not args.phase0_no_noise,
            )
        if args.phase0_only:
            print(f"[done] Phase-0 CTC scoring complete in {(time.time() - t0)/60:.2f}m", flush=True)
            return 0

    # Load Wave-4 ledger (val-only asserted)
    wave4 = json.loads(args.wave4.read_text(encoding="utf-8"))
    assert wave4["val_only"] and wave4["cohort"]["split"] == "val"
    rows, beams = wave4["ledger"]["trials"], wave4["nbest"]["trials"]
    assert len(rows) == len(beams) == 713

    with h5py.File(args.cache, "r") as cache:
        train_split = fd.CacheSplit(cache, "train")
        val_split = fd.CacheSplit(cache, "val")
        split_manifest = fd.manifest(train_split, val_split, all_days=True)
        val_ids = val_split.indices(split_manifest["past"])
        assert len(val_ids) == len(rows) == 713

        # Verify exact alignment between cache val split and Wave-4 ledger
        for i, vid in enumerate(val_ids):
            assert int(val_split.days[vid]) == int(rows[i]["day"]), f"Day mismatch at trial {i}"
            assert int(val_split.offsets[vid + 1] - val_split.offsets[vid]) == int(rows[i]["bins"]), f"Bins mismatch at trial {i}"

        prepared_val_trials = (
            _prepare_val_trials(
                val_split, val_ids, train_split, adapt_mode=args.adapt_days39_44, adapt_alpha=args.adapt_alpha, wave4=wave4
            )
            if args.adapt_days39_44 != "none"
            else None
        )

        word_prior, train_vocab, train_norm_sents = _build_train_word_prior(train_split)
        encoder = PhonemeEncoder()
        val_refs = [encoder.encode_text(val_split.reference(vid)) for vid in val_ids]
        days = np.array([int(rows[i]["day"]) for i in range(len(rows))], dtype=np.int64)
        bins = np.array([int(rows[i]["bins"]) for i in range(len(rows))], dtype=np.int64)
        seen_mask = np.array([normalize(rows[i]["text"][0]) in train_norm_sents for i in range(len(rows))], dtype=bool)
        unseen_word_set = {
            w for r in rows for w in normalize(r["text"][0]).split() if w not in train_vocab
        }

        # Load/compute per-model frame log-posteriors
        model_lps: dict[str, list[np.ndarray]] = {}
        per_summary: dict[str, dict] = {}
        for name, path in specs:
            print(f"[load] {name} <- {path} (adapt={args.adapt_days39_44})", flush=True)
            lps = _load_or_compute_logprobs(
                path,
                val_split,
                val_ids,
                args.batch_size,
                device,
                prepared_trials=prepared_val_trials,
                adapt_mode=args.adapt_days39_44,
            )
            model_lps[name] = lps
            per_summary[name] = _per_by_strata(lps, val_refs, days, bins, seen_mask)
            print(f"  {name} val PER = {per_summary[name]['all']['per']*100:.2f}% "
                  f"(d13={per_summary[name]['day_13']['per']*100:.2f}%, "
                  f"d21={per_summary[name]['day_21']['per']*100:.2f}%, "
                  f"39-44={per_summary[name]['days_39_44']['per']*100:.2f}%)", flush=True)

    # True spike-timing-invariant 4-model sequence-level CTC ensemble PER!
    model_names = [name for name, _ in specs]
    best_single = min(model_names, key=lambda n: per_summary[n]["all"]["per"])
    seq_ens_hyps = [
        ensemble_sequence_phoneme_decode(
            [model_lps[name][i] for name in model_names], weights=weights, beam_width=8, top_k_per_model=6, device=device
        )[0]
        for i in range(len(rows))
    ]
    per_summary["ensemble_sequence"] = _per_by_strata_hyps(seq_ens_hyps, val_refs, days, bins, seen_mask)
    print(
        f"[ensemble_sequence] (4-model spike-timing-invariant) val PER = "
        f"{per_summary['ensemble_sequence']['all']['per']*100:.2f}% "
        f"(d13={per_summary['ensemble_sequence']['day_13']['per']*100:.2f}%, "
        f"d21={per_summary['ensemble_sequence']['day_21']['per']*100:.2f}%, "
        f"39-44={per_summary['ensemble_sequence']['days_39_44']['per']*100:.2f}%)",
        flush=True,
    )

    # Also keep best single model's sharp posteriors for greedy_per & fast single-model baseline
    ordered_names = [best_single] + [n for n in model_names if n != best_single]
    weight_map = {n: w for (n, _), w in zip(specs, weights, strict=True)}
    ordered_weights = [weight_map[n] for n in ordered_names]
    ens_lps = [
        ensemble_frame_log_probs(
            [model_lps[name][i] for name in ordered_names], weights=ordered_weights, align_lags=True, max_lag=3, mode="mixture"
        )
        for i in range(len(rows))
    ]

    # ------------------------------------------------------------------
    # Deliverable 2: Exact blank-subtracted CTC scoring on all 22,258 Wave-4 candidates
    # ------------------------------------------------------------------
    print("[score] Computing exact blank-subtracted 41-phoneme CTC scores on all Wave-4 candidates...", flush=True)
    wave4_trials_out: list[dict] = []
    ens_raw_by_trial: list[dict[int, float]] = []
    ens_norm_by_trial: list[dict[int, float]] = []
    seq_raw_by_trial: list[dict[int, float]] = []
    seq_norm_by_trial: list[dict[int, float]] = []
    total_scored = 0

    for i, (r, n) in enumerate(zip(rows, beams, strict=True)):
        cand_js = sorted({n["text"][p] for pool in n["beam"].values() for p in pool if r["text"][n["text"][p]]})
        cand_texts = [r["text"][j] for j in cand_js]
        total_scored += len(cand_js)

        ens_sc = score_candidates_ctc(ens_lps[i], cand_texts, encoder, device=device)
        seq_ens_phones = seq_ens_hyps[i]
        greedy_per = [
            round(seq_edit_distance(encoder.encode_text(txt), seq_ens_phones) / max(sc["n_units"], 1), 4)
            for txt, sc in zip(cand_texts, ens_sc, strict=True)
        ]
        max_raw = max((sc["raw_sub"] for sc in ens_sc if sc["valid"]), default=0.0)
        max_norm = max((sc["norm_sub"] for sc in ens_sc if sc["valid"]), default=0.0)
        per_model_raw: dict[str, list[float]] = {}
        per_model_norm: dict[str, list[float]] = {}
        for name in model_names:
            msc = score_candidates_ctc(model_lps[name][i], cand_texts, encoder, device=device)
            per_model_raw[name] = [round(x["raw_sub"], 4) for x in msc]
            per_model_norm[name] = [round(x["norm_sub"], 4) for x in msc]

        # Sequence-level ensemble across individual models (100% invariant to CTC spike phase shift!)
        score_ens_raw = [
            round(float(np.average([per_model_raw[m][k] for m in model_names], weights=weights)), 4)
            for k in range(len(cand_js))
        ]
        score_ens_norm = [
            round(float(np.average([per_model_norm[m][k] for m in model_names], weights=weights)), 4)
            for k in range(len(cand_js))
        ]
        max_seq_raw = max(score_ens_raw, default=0.0)
        max_seq_norm = max(score_ens_norm, default=0.0)

        ens_raw_by_trial.append({j: float(sc["raw_sub"]) for j, sc in zip(cand_js, ens_sc, strict=True)})
        ens_norm_by_trial.append({j: float(sc["norm_sub"]) for j, sc in zip(cand_js, ens_sc, strict=True)})
        seq_raw_by_trial.append({j: float(v) for j, v in zip(cand_js, score_ens_raw, strict=True)})
        seq_norm_by_trial.append({j: float(v) for j, v in zip(cand_js, score_ens_norm, strict=True)})

        wave4_trials_out.append(
            {
                "id": i,
                "day": int(r["day"]),
                "bins": int(r["bins"]),
                "frames": int(ens_lps[i].shape[0]),
                "blank_sum": round(all_blank_log_sum(ens_lps[i]), 4),
                "text_indices": cand_js,
                "n_units": [int(x["n_units"]) for x in ens_sc],
                "n_phonemes": [int(x["n_phonemes"]) for x in ens_sc],
                "raw_sub": [round(x["raw_sub"], 4) for x in ens_sc],
                "norm_sub": [round(x["norm_sub"], 4) for x in ens_sc],
                "raw_sub_margin": [round(x["raw_sub"] - max_raw, 4) for x in ens_sc],
                "norm_sub_margin": [round(x["norm_sub"] - max_norm, 4) for x in ens_sc],
                "ctc_greedy_per": greedy_per,
                "norm_non_sil": [round(x["norm_non_sil"], 4) for x in ens_sc],
                "log_lik": [round(x["log_lik"], 4) for x in ens_sc],
                "score_ens_raw_sub": score_ens_raw,
                "score_ens_norm_sub": score_ens_norm,
                "score_ens_raw_margin": [round(v - max_seq_raw, 4) for v in score_ens_raw],
                "score_ens_norm_margin": [round(v - max_seq_norm, 4) for v in score_ens_norm],
                "models_raw_sub": per_model_raw,
                "models_norm_sub": per_model_norm,
            }
        )

    # High-surprisal mask (observable from Wave-4 C32 top-1 Qwen2B W8 score, zero reference access)
    high_surp = []
    for i, (r, n) in enumerate(zip(rows, beams, strict=True)):
        c32_top_p = n["beam"]["C32"][0]
        j_top = n["text"][c32_top_p]
        lm = dict(zip(n["lm_text"], n["w8"]["period"], strict=True))
        nw = max(len(r["text"][j_top].split()), 1)
        high_surp.append((-lm.get(j_top, 0.0) / nw) > 8.5)
    high_surp_mask = np.array(high_surp, dtype=bool)

    base_scores = _wave4_c32_f8_base_scores(rows, beams, w_pass2=0.25)
    rescore_summary = _eval_rescore_grid(
        rows, base_scores, seq_raw_by_trial, seq_norm_by_trial, high_surp_mask, seen_mask, unseen_word_set
    )
    frame_rescore_summary = _eval_rescore_grid(
        rows, base_scores, ens_raw_by_trial, ens_norm_by_trial, high_surp_mask, seen_mask, unseen_word_set
    )
    rescore_summary["frame_ensemble_mbr_parity_edits"] = frame_rescore_summary["mbr_parity"]["all"]["edits"]
    rescore_summary["frame_ensemble_mbr_lodo_edits"] = frame_rescore_summary["mbr_lodo_edits"]
    print(
        f"[rescore] Scored {total_scored} Wave-4 candidates | C32+F8 MBR (seq-ens): "
        f"{rescore_summary['baseline_c32_f8_mbr_edits']} -> {rescore_summary['mbr_parity']['all']['edits']} "
        f"(LODO: {rescore_summary['mbr_lodo_edits']}) | frame-ens MBR: "
        f"{frame_rescore_summary['mbr_parity']['all']['edits']} (LODO: {frame_rescore_summary['mbr_lodo_edits']})",
        flush=True,
    )

    scores_payload = {
        "schema_version": 1,
        "val_only": True,
        "cohort": {"dataset": "t15", "split": "val", "n_trials": len(rows), "total_candidates": total_scored},
        "models": [{"name": n, "path": str(p), "weight": w} for (n, p), w in zip(specs, weights, strict=True)],
        "per_summary": per_summary,
        "c32_f8_rescore": rescore_summary,
        "trials": wave4_trials_out,
    }
    (out_dir / "phoneme_scores_wave4.json").write_text(json.dumps(scores_payload, indent=1) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Deliverable 3: Reference-Free 41-Phoneme Prefix/Lexicon Decoder & Span Repair
    # Driven by sharp individual models (best Conformer + best GRU), scored by ALL 4 models!
    # ------------------------------------------------------------------
    span_summary = None
    if not args.skip_span_repair:
        t_span = time.time()
        print("[span] Building CMUdict + /train public PronunciationTrie (ZERO BIT-val/test access)...", flush=True)
        trie = PronunciationTrie.from_cmudict(encoder=encoder, extra_public_words=sorted(train_vocab))
        print(f"  PronunciationTrie loaded: {len(trie.word_to_prons)} words, {len(trie.pron_to_words)} prons, {len(trie.nodes)} nodes", flush=True)

        # Pick up to 2 sharpest distinct-family proposal drivers (e.g., best Conformer + best GRU)
        sorted_models = sorted(model_names, key=lambda n: per_summary[n]["all"]["per"])
        drivers = [sorted_models[0]]
        for n in sorted_models[1:]:
            if n.split("_")[0] != drivers[0].split("_")[0]:
                drivers.append(n)
                break
        print(f"  Sharp proposal drivers: {drivers} (re-scored by full {len(model_names)}-model sequence ensemble)", flush=True)

        # Worker helper using fork-shared read-only state on Linux for ~8x speedup
        def _run_span_trial(i: int) -> dict:
            r = rows[i]
            cands = [(r["text"][j], sc) for j, sc in base_scores[i].items()]
            existing_norm = {normalize(t) for t, _ in cands}

            # Driver 0: span repair + lexicon beam search on sharpest model
            res0 = propose_span_repairs(
                model_lps[drivers[0]][i],
                cands,
                encoder,
                trie,
                word_prior=word_prior,
                agreement_thresh=args.agreement_thresh,
                phone_edit_thresh=args.phone_edit_thresh,
                max_spans_per_trial=args.max_spans,
                max_proposals_per_trial=args.max_proposals,
                include_lexicon_beam=True,
                lexicon_beam_width=args.lexicon_beam_width,
                lexicon_top_k=args.lexicon_top_k,
            )
            prop_map: dict[str, dict] = {p["text"]: p for p in res0["proposals"]}
            flagged_spans = list(res0["flagged_spans"])

            # Driver 1 (orthogonal architecture, e.g. GRU alongside Conformer): union sharp span proposals!
            if len(drivers) > 1:
                res1 = propose_span_repairs(
                    model_lps[drivers[1]][i],
                    cands,
                    encoder,
                    trie,
                    word_prior=word_prior,
                    agreement_thresh=args.agreement_thresh,
                    phone_edit_thresh=args.phone_edit_thresh,
                    max_spans_per_trial=max(2, args.max_spans - 1),
                    max_proposals_per_trial=args.max_proposals,
                    include_lexicon_beam=True,
                    lexicon_beam_width=max(12, args.lexicon_beam_width - 4),
                    lexicon_top_k=4,
                )
                for p in res1["proposals"]:
                    if p["text"] not in prop_map:
                        p["source"] = f"{drivers[1]}:{p['source']}"
                        prop_map[p["text"]] = p

            proposals = list(prop_map.values())
            base_text = res0["base_text"]
            base_seq_raw = 0.0
            if proposals:
                prop_texts = [base_text] + [p["text"] for p in proposals]
                per_m_raw = []
                per_m_norm = []
                for name in model_names:
                    msc = score_candidates_ctc(model_lps[name][i], prop_texts, encoder, device="cpu")
                    per_m_raw.append([float(x["raw_sub"]) for x in msc])
                    per_m_norm.append([float(x["norm_sub"]) for x in msc])
                seq_raw_all = np.average(np.asarray(per_m_raw, dtype=np.float64), axis=0, weights=weights)
                seq_norm_all = np.average(np.asarray(per_m_norm, dtype=np.float64), axis=0, weights=weights)
                base_seq_raw = float(seq_raw_all[0])
                for idx_p, p_dict in enumerate(proposals, start=1):
                    p_dict["seq_raw_sub"] = round(float(seq_raw_all[idx_p]), 4)
                    p_dict["seq_norm_sub"] = round(float(seq_norm_all[idx_p]), 4)
                    p_dict["seq_delta_raw_sub"] = round(float(seq_raw_all[idx_p] - base_seq_raw), 4)
                    p_dict["is_novel"] = p_dict["text"] not in existing_norm
                proposals.sort(key=lambda r_p: (-r_p["seq_raw_sub"], r_p["text"]))
                proposals = proposals[: args.max_proposals]

            return {
                "id": i,
                "day": int(r["day"]),
                "base_text": base_text,
                "base_seq_raw_sub": round(base_seq_raw, 4),
                "flagged_spans": flagged_spans,
                "proposals": proposals,
            }

        n_workers = args.num_workers if args.num_workers > 0 else (min(8, os.cpu_count() or 1) if sys.platform.startswith("linux") else 1)
        print(f"  Running reference-free span repair over {len(rows)} trials with {n_workers} worker(s)...", flush=True)
        span_results: list[dict] = []
        if n_workers > 1 and sys.platform.startswith("linux"):
            # Bind module-global reference for fork workers (zero pickling overhead on Linux COW)
            global _FORK_SPAN_FN
            _FORK_SPAN_FN = _run_span_trial
            ctx = get_context("fork")
            with ctx.Pool(processes=n_workers) as pool:
                for done_idx, res in enumerate(pool.imap(_fork_span_worker, range(len(rows)), chunksize=8), start=1):
                    span_results.append(res)
                    if done_idx % 100 == 0 or done_idx == len(rows):
                        print(f"    [span] {done_idx}/{len(rows)} trials ({time.time() - t_span:.1f}s)", flush=True)
        else:
            for done_idx in range(len(rows)):
                span_results.append(_run_span_trial(done_idx))
                if (done_idx + 1) % 100 == 0 or (done_idx + 1) == len(rows):
                    print(f"    [span] {done_idx + 1}/{len(rows)} trials ({time.time() - t_span:.1f}s)", flush=True)

        span_trials_out: list[dict] = []
        base_oracle_tot = 0
        span_only_oracle_tot = 0
        lex_only_oracle_tot = 0
        comb_oracle_tot = 0
        base_miss_words = base_miss_trials = 0
        comb_miss_words = comb_miss_trials = 0
        flagged_trials = 0
        total_novel = 0
        recovered_examples: list[dict] = []

        for i, (r, res) in enumerate(zip(rows, span_results, strict=True)):
            cands = [(r["text"][j], sc) for j, sc in base_scores[i].items()]
            if res["flagged_spans"]:
                flagged_trials += 1
            novel_props = [p for p in res["proposals"] if p["is_novel"]]
            total_novel += len(novel_props)

            # Analysis-only oracle & missing-word accounting (NEVER fed back into proposal generation!)
            ref_text = normalize(r["text"][0])
            ref_words = ref_text.split()
            base_pool_texts = [normalize(t) for t, _ in cands]
            base_or = min(word_errors(ref_text, t)[0] for t in base_pool_texts)

            span_texts = [p["text"] for p in res["proposals"] if not p["source"].endswith("lexicon_beam")]
            lex_texts = [p["text"] for p in res["proposals"] if p["source"].endswith("lexicon_beam")]
            all_prop_texts = [p["text"] for p in res["proposals"]]

            span_or = min([base_or, *(word_errors(ref_text, t)[0] for t in span_texts)])
            lex_or = min([base_or, *(word_errors(ref_text, t)[0] for t in lex_texts)])
            comb_or = min([base_or, *(word_errors(ref_text, t)[0] for t in all_prop_texts)])

            base_oracle_tot += base_or
            span_only_oracle_tot += span_or
            lex_only_oracle_tot += lex_or
            comb_oracle_tot += comb_or

            base_pool_vocab = {w for t in base_pool_texts for w in t.split()}
            comb_pool_vocab = base_pool_vocab | {w for t in all_prop_texts for w in t.split()}
            bm = sum(w not in base_pool_vocab for w in ref_words)
            cm = sum(w not in comb_pool_vocab for w in ref_words)
            base_miss_words += bm
            comb_miss_words += cm
            base_miss_trials += int(bm > 0)
            comb_miss_trials += int(cm > 0)

            if comb_or < base_or:
                best_p = min(res["proposals"], key=lambda p: (word_errors(ref_text, p["text"])[0], -p.get("seq_raw_sub", p["raw_sub"])))
                rec_words = [w for w in ref_words if w not in base_pool_vocab and w in set(best_p["text"].split())]
                recovered_examples.append(
                    {
                        "trial_id": i,
                        "day": int(r["day"]),
                        "base_oracle": int(base_or),
                        "new_oracle": int(comb_or),
                        "base_text": res["base_text"],
                        "best_proposal": best_p["text"],
                        "source": best_p["source"],
                        "recovered_words": rec_words,
                    }
                )

            span_trials_out.append(res)

        recovered_examples.sort(key=lambda x: (x["new_oracle"] - x["base_oracle"], x["trial_id"]))
        span_summary = {
            "flagged_trials": flagged_trials,
            "total_novel_proposals": total_novel,
            "avg_proposals_per_trial": round(sum(len(t["proposals"]) for t in span_trials_out) / len(rows), 2),
            "base_oracle_edits": base_oracle_tot,
            "span_only_oracle_edits": span_only_oracle_tot,
            "lexicon_only_oracle_edits": lex_only_oracle_tot,
            "combined_oracle_edits": comb_oracle_tot,
            "oracle_edit_gain": comb_oracle_tot - base_oracle_tot,
            "base_missing_words": base_miss_words,
            "base_missing_trials": base_miss_trials,
            "combined_missing_words": comb_miss_words,
            "combined_missing_trials": comb_miss_trials,
            "recovered_missing_words": base_miss_words - comb_miss_words,
            "recovered_examples": recovered_examples[:30],
        }
        print(
            f"[span] Oracle edits: {base_oracle_tot} -> {comb_oracle_tot} ({comb_oracle_tot - base_oracle_tot:+d}) | "
            f"Missing words: {base_miss_words} -> {comb_miss_words} (recovered {base_miss_words - comb_miss_words})",
            flush=True,
        )
        proposals_payload = {
            "schema_version": 1,
            "val_only": True,
            "lexicon": "CMUdict + /train vocabulary (zero BIT-val/test access)",
            "summary": span_summary,
            "trials": span_trials_out,
        }
        (out_dir / "span_repair_proposals.json").write_text(json.dumps(proposals_payload, indent=1) + "\n", encoding="utf-8")

    _write_summary_md(
        out_dir / "summary.md",
        per_summary,
        rescore_summary,
        span_summary,
        [(n, str(p)) for n, p in specs],
    )
    print(f"[done] Saved reports to {out_dir} in {(time.time() - t0)/60:.2f}m", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
