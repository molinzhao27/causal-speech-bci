#!/usr/bin/env python3
"""Validation-only cued T15 Phase 0/1 replay, generation, calibration and reporting.

    python scripts/eval_wer2_phase0.py --val-only --stage replay
    sbatch ops/franklin/run_phase0_ensemble.sbatch
    sbatch --dependency=afterok:<job> ops/franklin/run_phase0_ensemble.sbatch --stage calibrate
    sbatch --dependency=afterok:<calibration-job> ops/franklin/run_phase0_ensemble.sbatch --stage crosslm
    # Copy the generated _phase0_work/ directory to the Mac holding the pinned pack.
    python scripts/eval_wer2_phase0.py --val-only --stage w8
    python scripts/eval_wer2_phase0.py --val-only --stage combine --cross-family
    python scripts/eval_wer2_phase0.py --val-only --stage verify

To add a new teacher or phoneme proposals, submit --stage generate with
--reuse <completed Phase 0 directory> --out <new directory> and the desired
--extra-teacher-ckpt / --extra-phoneme-json flags. This reuses matched training
rollouts, scores only added paths or views and leaves the original run intact.
Use --stage w8 --reuse <original directory> --out <new directory> on the Mac
to seed the W8 cache. Combine the new directory with --out <new directory>.

The generation shards have no reference or edit columns. Optional sidecars use
{"val_only":true, "rows":[{"split":"val", "trial":0, "text":"...", "score":-10.5}]}
with split "train" for the calibration rows. LM scores may also be keyed solely
by normalized text. See load_sidecar for the alternative per-trial representation.
Complete training and validation scores enter an additional training-only fit.
Sparse validation-only tables are restricted to fixed controls on complete pools.

For Gate B combine, add --gate-b --expanded-fit --word-support and repeat
--extra-ctc-json name=path for independent vocabularies. Expanded fits use
C32 + F8 + T32 and each X*32 training beam. C and F coefficients are offsets
from 0.75 and 0.25, respectively, with no sum constraint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import editdistance
import h5py
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, softmax
from scipy.stats import binomtest
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import fettuccine_data as fd
from bit_experiments import whisper_ensemble as we
from bit_experiments.rescoring import ScoreCache
from bit_experiments.textmetrics import align_ref_words_full, aligned_indices, normalize, word_errors

PAPER = ROOT / "results/paper1"
WAVE = PAPER / "wave4_accuracy_ablations.json"
OUT = PAPER / "wer2_phase0"
BASE = ("C32", "F8")
VIEWS = {"C": 0.75, "F": 0.25}
NUM_VAL = 713
T15_CAL_SPLIT_SHA256 = "6d8b197180b9d1d7b022d34a5be83824288c7382fb32bdfaf80ccbfe2ebba972"
SEED = 42713
CHECKPOINTS = {
    "C": "sirloin_v3_stationary_s2conv_t15aug_14ep_small_soup3",
    "T": "t15_all45_small_frontier_s42",
    "R": "sirloin_v3_stat_single_gelu_coral_s2conv_14ep_small_s42",
    "M": "sirloin_v31_medium_w025_s1_s42",
}
W8_SHA = "e8df449092935aca886f909ef4ec6dc0862d37c9d686ff21ea82599081d36b52"
W8_PACK = ROOT / "mobile/iphone_causal_bci/.inputs/Qwen35-2B-Base-W8"
CACHE_VERSION = 1
MAX_RANKER_DOF = 18
CROSS_FAMILY = {"llama31_8b": "NousResearch/Meta-Llama-3.1-8B", "opt_6_7b": "facebook/opt-6.7b"}
CROSS_FAMILY_CATALOG = {
    **CROSS_FAMILY,
    "olmo2_7b": "allenai/OLMo-2-1124-7B",
    "olmo2_1b": "allenai/OLMo-2-0425-1B",
    "opt_1_3b": "facebook/opt-1.3b",
    "mistral_small_24b": "mistralai/Mistral-Small-24B-Base-2501",
    "gemma3_12b": "google/gemma-3-12b-pt",
    "gemma3_27b": "google/gemma-3-27b-pt",
    "qwen3_14b": "Qwen/Qwen3-14B-Base",
    "qwen35_4b": "Qwen/Qwen3.5-4B-Base",
    "qwen35_9b": "Qwen/Qwen3.5-9B-Base",
    "qwen35_2b": "Qwen/Qwen3.5-2B-Base",
    "qwen35_2b_spoken": "Qwen/Qwen3.5-2B-Base",
}
DEFAULT_ADAPT_ARMS = ("mm_causal_a0.75", "mm_offline_a0.75")
RESERVED_FEATURES = frozenset(
    {
        "C",
        "F",
        "T",
        "R",
        "M",
        "bg",
        "bgT",
        "bgR",
        "bgM",
        "L12",
        "L6",
        "aux",
        "gate",
        "xgate",
        "family",
        "span",
        "agreement",
        "tokens",
        "words",
        "qwen",
        "extra_lm",
        "extra_phone",
    }
)
STEP_WEIGHTS = {
    "E": {"C": 0.30, "F": 0.10, "T": 0.25, "R": 0.15, "M": 0.20},
    "ETM": {"C": 0.30, "F": 0.10, "T": 0.30, "M": 0.30},
    "single_teacher": {"C": 0.45, "F": 0.15, "teacher": 0.4},
    "gamma_step": 0.0,
}


def resolve_cross_family(spec=None):
    """Resolve --cross-family-models into {key: hf_model_id}, defaulting to Phase 0."""
    if spec is None or not str(spec).strip():
        return dict(CROSS_FAMILY)
    out = {}
    for raw in str(spec).split(","):
        item = raw.strip()
        if not item:
            continue
        if "=" in item:
            name, model_id = (part.strip() for part in item.split("=", 1))
            if not name or not model_id:
                raise ValueError(f"Invalid --cross-family-models entry: {item!r}")
        else:
            name = item
            if name not in CROSS_FAMILY_CATALOG:
                raise ValueError(
                    f"Unknown cross-family model key {name!r}. Pass '{name}=<hf_model_id>' or choose from "
                    f"{sorted(CROSS_FAMILY_CATALOG)}."
                )
            model_id = CROSS_FAMILY_CATALOG[name]
        if name in out:
            raise ValueError(f"Duplicate cross-family model key: {name!r}")
        out[name] = model_id
    if not out:
        raise ValueError("Empty --cross-family-models specification")
    return out


def _extra_sort_key(name):
    suffix = name[1:] if name.startswith("X") else name
    digits = "".join(ch for ch in suffix if ch.isdigit())
    return (int(digits) if digits else 999999, name)


def ctc_feature_name(raw_name):
    cleaned = str(raw_name).strip()
    if not cleaned:
        raise ValueError("Empty extra CTC feature name")
    name = cleaned if cleaned.startswith("ctc_") else f"ctc_{cleaned}"
    if name in RESERVED_FEATURES or name.startswith(("X", "bg")):
        raise ValueError(f"Reserved extra CTC feature name: {name!r}")
    return name


def ctc_spec(value):
    """Keep plain paths compatible and bind optional aliases to the score file."""
    name, sep, path = str(value).partition("=")
    if not sep or "/" in name:
        return Path(value)
    if not name.strip() or not path.strip():
        raise ValueError("Expected --extra-ctc-json [name=]path")
    return ctc_feature_name(name), Path(path)


def ctc_sources(specs):
    for spec in specs:
        alias, path = spec if isinstance(spec, tuple) else (None, Path(spec))
        yield alias, path, f"{alias}={path.name}" if alias else path.name


def load_ctc_columns(specs, wave, sidecars):
    columns = {}
    for alias, path, key in ctc_sources(specs):
        if key in sidecars:
            raise ValueError(f"Duplicate sidecar {key!r}. Use distinct name=path aliases")
        raw = load_sidecar(path, wave, kind="ctc")
        if alias and len(raw) != 1:
            raise ValueError("A named CTC sidecar must supply exactly one score column")
        sizes = {}
        for name, table in raw.items():
            feature = alias or ctc_feature_name(name)
            if feature in columns:
                raise ValueError(f"Duplicate extra CTC feature column {feature!r} from {path}")
            columns[feature] = table
            sizes[feature] = len(table)
        sidecars[key] = {"columns": sizes, "sha256": file_sha256(path)}
    return columns


def extra_ctc_names(rows):
    if not rows or not rows[0].get("extra_ctc"):
        return ()
    names = tuple(sorted(rows[0]["extra_ctc"]))
    if all(
        "extra_ctc" in row
        and set(row["extra_ctc"]) == set(names)
        and all(not t or t in row["extra_ctc"][name] for name in names for t in row["texts"])
        for row in rows
    ):
        return names
    return ()


def _cap_features(required, optional=(), *, max_dof=MAX_RANKER_DOF, calibrate_mbr=True):
    """Deduplicate and enforce the regularized DOF cap without silently dropping required terms."""
    out = []
    for name in required:
        if name not in out:
            out.append(name)
    gated = int(bool(set(out) & {"gate", "xgate"}))
    mbr_dof = 2 if calibrate_mbr else 0
    if len(out) + gated + mbr_dof > max_dof:
        raise ValueError(f"Required features exceed {max_dof} DOF cap: {out}")
    for name in optional:
        if name in out:
            continue
        extra_gate = int(name in {"gate", "xgate"} and not gated)
        if len(out) + 1 + gated + extra_gate + mbr_dof <= max_dof:
            out.append(name)
            gated |= extra_gate
    return tuple(out)


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, obj, *, pretty=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(
        json.dumps(obj, allow_nan=False, indent=2 if pretty else None, separators=None if pretty else (",", ":")) + "\n"
    )
    temp.replace(path)


def wave4(path=WAVE):
    d = json.loads(path.read_text())
    if d.get("val_only") is not True or d["cohort"]["split"] != "val" or d["cohort"]["participant"] != "T15":
        raise ValueError("Expected the validation-only T15 Wave 4 ledger")
    trials, nbest = d["ledger"]["trials"], d["nbest"]["trials"]
    if len(trials) != NUM_VAL or len(nbest) != NUM_VAL or sum(r["words"] for r in trials) != 4675:
        raise ValueError("Missing validation trials or words")
    if any(r["id"] != i or n["w8"].get("pool_changes") for i, (r, n) in enumerate(zip(trials, nbest))):
        raise ValueError("Invalid ledger trial order or unexpected per-pool Qwen changes")
    return d


def archived_case(d, i):
    """Join using proposed paths ONLY. Text index zero has no special status here."""
    r = d["ledger"]["trials"][i]
    n = d["nbest"]["trials"][i]
    texts = [r["text"][j] for j in n["text"]]
    lm = {r["text"][j]: v for j, v in zip(n["lm_text"], n["w8"]["period"], strict=True)}
    original = texts[n["beam"]["C32"][0]]
    return {
        "split": "val",
        "trial": i,
        "day": r["day"],
        "bins": r["bins"],
        "paths": n["tokens"],
        "texts": texts,
        "beam": n["beam"],
        "lp": n["forced"],
        "lm": lm,
        "surprisal": -lm[original] / max(1, len(original.split())),
    }


def pooled(row, sources, weights=VIEWS):
    order = (j for source in sources for j in row["beam"][source])
    return we.pool_paths(row["paths"], row["texts"], order, row["lp"], weights)


def wave_scores(row, groups):
    return np.array(
        [g.acoustic - 0.22 * row["lp"]["bg"][g.best] + 0.60 * row["lm"][g.text] - len(g.text.split()) for g in groups]
    )


def edit_matrix(texts):
    words = [text.split() for text in texts]
    d = np.zeros((len(words), len(words)), dtype=np.int16)
    for i, a in enumerate(words):
        d[i, :i] = [editdistance.eval(a, b) for b in words[:i]]
    return d + d.T


def select_mbr(texts, scores, temperature=1.0, top_k=None, *, distances=None):
    """Posterior expected absolute word edits, then posterior and stable list order."""
    if not 0 < temperature < math.inf or (top_k is not None and top_k < 1):
        raise ValueError("Expected positive temperature and top-k")
    scores = np.asarray(scores, dtype=float)
    if not len(texts) or scores.shape != (len(texts),) or not np.isfinite(scores).all():
        raise ValueError("A finite score is required for every candidate")
    order = np.argsort(-scores, kind="stable")[:top_k]
    mass = softmax(scores[order] / temperature)
    d = edit_matrix([texts[i] for i in order]) if distances is None else distances[np.ix_(order, order)]
    risks = np.einsum("ij,j->i", d, mass)
    return int(order[risks.argmin()])


def replay(d):
    """Reproduce the two archived opposite-parity fits. No new features use these labels."""
    trials = d["ledger"]["trials"]
    rows = [archived_case(d, i) for i in range(NUM_VAL)]
    refs = [r["text"][0] for r in trials]
    checks, predictions = {}, {}
    for beam, expected, oracle in (("C16", 175, 79), ("C32", 167, 67)):
        arms = []
        for w in (0.0, 0.25, 0.5, 0.75, 1.0):
            rankings = []
            for row in rows:
                groups = pooled(row, (beam, "F8"), {"C": 1.0 - w, "F": w})
                vals = wave_scores(row, groups)
                rankings.append(([g.text for g in groups], vals))
            arms.append(rankings)
        errors = np.array(
            [
                [word_errors(ref, texts[vals.argmax()])[0] for ref, (texts, vals) in zip(refs, ranks, strict=True)]
                for ranks in arms
            ]
        )
        parity = np.arange(NUM_VAL) % 2
        fit = [int(errors[:, parity != fold].sum(1).argmin()) for fold in (0, 1)]
        lists = [arms[fit[i % 2]][i] for i in range(NUM_VAL)]
        top = [texts[vals.argmax()] for texts, vals in lists]
        pool = [texts for texts, _ in lists]
        got = sum(word_errors(r, t)[0] for r, t in zip(refs, top, strict=True))
        best = sum(min(word_errors(r, t)[0] for t in ts) for r, ts in zip(refs, pool, strict=True))
        if (got, best) != (expected, oracle):
            raise ValueError(f"{beam} parity failure: {got} MAP edits, {best} oracle")
        checks[beam] = {
            "map_edits": got,
            "oracle": best,
            "fold_F": [i / 4 for i in fit],
            "trial_text_pairs": sum(map(len, pool)),
        }
        predictions[beam + "_MAP"] = top, pool
        if beam == "C16":
            stored = d["ledger"]["outputs"]["w8.UF8.cv"]["text_index"]
            if top != [r["text"][j] for r, j in zip(trials, stored, strict=True)]:
                raise ValueError("C16 + F8 disagrees with saved Wave 4 selections")
            checks[beam]["matched_saved"] = len(top)
        else:
            if fit != [1, 1] or sum(map(len, pool)) != 20022:
                raise ValueError("Unexpected C32 cross-fit or path-pooling count")
            decisions = [ts[select_mbr(ts, values)] for ts, values in lists]
            err = sum(word_errors(r, t)[0] for r, t in zip(refs, decisions, strict=True))
            if err != 165:
                raise ValueError(f"C32 + F8 MBR replay produced {err} edits")
            predictions["C32_MBR"] = decisions, pool
            checks[beam]["mbr_edits"] = err
    return checks, predictions


def prompt_split(texts, days, *, fraction=0.15, seed=SEED, blocked=()):
    """Constrained hash split over *whole normalized prompts* across all days.

    Choose repeated prompts first, then fill each day's residual budget with
    singleton prompts. Remove any duplicated validation prompts before sampling
    the calibration side. The holdout never empties a training day.
    """
    if not 0 < fraction < 1 or len(texts) != len(days):
        raise ValueError("Invalid prompt split inputs")
    days = [int(d) for d in days]
    hashes = [fingerprint((seed, normalize(text))) for text in texts]
    forbidden = {fingerprint((seed, normalize(text))) for text in blocked}
    groups = defaultdict(list)
    for i, key in enumerate(hashes):
        if key not in forbidden:
            groups[key].append(i)
    totals = Counter(days)
    targets = {d: min(n - 1, max(1, round(fraction * n))) for d, n in totals.items()}
    held = Counter()
    calibration = []
    for key, ids in sorted(groups.items(), key=lambda item: (len(item[1]) == 1, item[0])):
        delta = Counter(days[i] for i in ids)
        if len(ids) > 1 and int(key[:12], 16) / 16**12 >= fraction:
            continue
        if all(held[d] + n <= targets[d] for d, n in delta.items()):
            held.update(delta)
            calibration.extend(ids)
    calibration = sorted(calibration)
    train = sorted(set(range(len(texts))) - set(calibration))
    if not calibration or {days[i] for i in train} != set(totals):
        raise ValueError("Prompt split leaves an empty partition or training day")
    if {hashes[i] for i in train}.intersection(hashes[i] for i in calibration):
        raise ValueError("Cross-partition prompt leakage")
    return train, calibration


def cohort(train, val, d):
    manifest = fd.manifest(train, val, all_days=True)
    if (
        len(train.days) != 8072
        or len(val.days) != NUM_VAL
        or train.in_channels != 512
        or manifest["past"] != list(range(45))
        or val.dataset != "brandman_2024_text"
    ):
        raise ValueError("Expected T15 All-45")
    refs = [normalize(t) for t in train.group["sentence"].asstr()[:]]
    rows = d["ledger"]["trials"]
    if any(
        int(val.days[i]) != r["day"] or int(val.offsets[i + 1] - val.offsets[i]) != r["bins"]
        for i, r in enumerate(rows)
    ):
        raise ValueError("Wave 4 and cache must have identical trial order")
    # Validation references are used only for a one-way prompt exclusion and reporting.
    prompts = [r["text"][0] for r in rows]
    seen = set(refs)
    seen_ids = [i for i, text in enumerate(prompts) if text in seen]
    if len(seen_ids) != 81:
        raise ValueError(f"Unexpected training/validation prompt overlap: {len(seen_ids)}")
    fit, cal = prompt_split(refs, train.days, blocked=prompts)
    counts = Counter(w for text in refs for w in text.split())
    return {
        "manifest": manifest,
        "calibration": cal,
        "cal_labels": {str(i): refs[i] for i in cal},
        "fit_n": len(fit),
        "cal_n": len(cal),
        "seen_ids": seen_ids,
        "train_counts": dict(counts),
        "prior_counts": dict(Counter(w for i in fit for w in refs[i].split())),
        "split_sha256": fingerprint((fit, cal)),
        "calibration_days": dict(Counter(int(train.days[i]) for i in cal)),
    }


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--val-only", action="store_true", required=True)
    p.add_argument(
        "--stage", required=True, choices=("replay", "generate", "calibrate", "w8", "crosslm", "combine", "verify")
    )
    p.add_argument("--calibration", choices=("matched", "initial"), default="matched")
    p.add_argument("--cache", type=Path, default=ROOT / "data/processed/t15_b2t25_cache.h5")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--reuse", type=Path, help="Reuse a completed matched run for generation or W8 scoring")
    p.add_argument("--wave4", type=Path, default=WAVE)
    p.add_argument("--checkpoint-root", type=Path, default=ROOT / "checkpoints")
    p.add_argument("--extra-lm-json", action="append", type=Path, default=[])
    p.add_argument("--extra-phoneme-json", action="append", type=Path, default=[])
    p.add_argument(
        "--extra-ctc-json",
        action="append",
        type=ctc_spec,
        metavar="[NAME=]PATH",
        default=[],
        help="Repeat for distinct CTC columns. Use NAME=PATH for shared basenames. Requires complete coverage.",
    )
    p.add_argument("--gate-b", action="store_true", help="Fit regularized free C/F weights in additional scorers")
    p.add_argument("--word-support", action="store_true", help="Also test aligned word support in Gate B")
    p.add_argument("--expanded-fit", action="store_true", help="Fit Gate B on matched C32+F8+T32+X*32 lists")
    p.add_argument("--extra-teacher-ckpt", action="append", type=Path, default=[])
    p.add_argument("--cross-family", action="store_true", help="Use complete train + validation crosslm scores")
    p.add_argument(
        "--cross-family-models",
        default=None,
        help="Comma-separated cross-family LM keys or key=model_id pairs (default: llama31_8b,opt_6_7b)",
    )
    p.add_argument(
        "--days39-44-adapt-json",
        type=Path,
        default=None,
        help="Days 39-44 adapted candidate pools JSON (separate causal/offline reporting rows, zero cross-day leakage)",
    )
    p.add_argument(
        "--days39-44-adapt-arms",
        default=",".join(DEFAULT_ADAPT_ARMS),
        help="Comma-separated adapted arm names from --days39-44-adapt-json",
    )
    p.add_argument("--lm-python", type=Path, default=Path(os.environ.get("PHASE0_LM_PYTHON", sys.executable)))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--pack", type=Path, default=W8_PACK)
    return p


def main():
    args = parser().parse_args()
    if args.reuse and (args.stage not in ("generate", "w8") or args.out.resolve() == args.reuse.resolve()):
        raise ValueError("--reuse requires --stage generate or w8 and a distinct --out")
    args.work = args.out / "_phase0_work"
    args.work.mkdir(parents=True, exist_ok=True)
    if args.stage == "replay":
        checked, _ = replay(wave4(args.wave4))
        print(json.dumps(checked, indent=2))
    elif args.stage in ("generate", "calibrate"):
        generate(args)
    elif args.stage == "w8":
        score_w8(args)
    elif args.stage == "crosslm":
        cross_lm(args)
    elif args.stage == "verify":
        verify_results(args)
    else:
        combine(args)


def shard_records(work, *, allow_partial=False, worker_index=None):
    """Read complete per-trial JSON lines only. A live writer may have a partial tail."""
    pattern = "shard-*.jsonl" if worker_index is None else f"shard-{worker_index}.jsonl"
    for path in sorted(work.glob(pattern)):
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n") and allow_partial:
                    continue
                row = json.loads(line)
                if row["split"] not in ("train", "val"):
                    raise ValueError("Invalid candidate split")
                yield row


def cross_inputs(work):
    """Give text-only models only proposed text, without split labels, identifiers or references."""
    meta = json.loads((work / "cohort.json").read_text())
    if meta.get("val_only") is not True:
        raise ValueError("Expected a validation-only run")
    origin = json.loads((work / "model-0.json").read_text())["signature"]
    sources = {"val": (work, origin)}
    if meta.get("inherited"):
        sources["train"] = (work, origin)
    else:
        matched = work / "matched"
        profile = json.loads((matched / "profile.json").read_text())
        sources["train"] = (matched, fingerprint([origin, profile]))
    texts = set()
    for split, (directory, signature) in sources.items():
        required = set(range(NUM_VAL) if split == "val" else meta["calibration"])
        for row in shard_records(directory):
            if row["split"] != split:
                continue
            if row["signature"] != signature or row["trial"] not in required:
                raise ValueError("Unexpected proposal record for cross-family scoring")
            required.remove(row["trial"])
            texts.update(t for t in row["texts"] if t)
        if required:
            raise ValueError("Missing trials for cross-family scoring")
    return sorted(texts), sorted({w for t in texts for w in t.split()})


def cross_lm(args):
    """Use the independent LM environment and the same sentPeriod helper as the Wave 4 sidecar."""
    expected_models = resolve_cross_family(getattr(args, "cross_family_models", None))
    texts, words = cross_inputs(args.work)
    directory = args.work / "crosslm"
    manifest = {"val_only": True, "texts": texts, "words": words}
    identity = fingerprint(manifest)
    input_path = directory / f"proposals-{identity}.json"
    write_json(input_path, manifest)
    # This isolated interpreter has the Transformers 5 LM dependencies. The
    # model loader is imported read-only, with every output in our directory.
    runner = """
import json, sys
from pathlib import Path
from eval_surprisal_multilm import score_hf_model_on_wave4
guard, filename, key, model_id, device, destination = sys.argv[1:]
source = json.loads(Path(filename).read_text())
if guard != '--val-only' or source.get('val_only') is not True:
    raise ValueError('Expected a validation-only candidate file')
score_hf_model_on_wave4(key, model_id, source['texts'], source['words'],
                        Path(destination), device_str=device, batch_size=128)
"""

    def run_model(item):
        idx, (name, model_id) = item
        target = directory / f"{name}-{identity}.json"
        env = os.environ.copy()
        device = "cpu"
        if args.device == "cuda":
            devices = env.get("CUDA_VISIBLE_DEVICES", "").split(",")
            slot = idx % args.workers
            env["CUDA_VISIBLE_DEVICES"] = devices[slot] if devices[0] else str(slot)
            device = "cuda:0"
        subprocess.run(
            [
                args.lm_python,
                "-u",
                "-c",
                runner,
                "--val-only",
                input_path.resolve(),
                name,
                model_id,
                device,
                target.resolve(),
            ],
            cwd=ROOT / "scripts",
            env=env,
            check=True,
        )
        return name, {"filename": target.name, "sha256": file_sha256(target), "model_id": model_id}

    print("Cross-family inputs", len(texts), "texts", len(words), "words", "models", list(expected_models), flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        models = dict(pool.map(run_model, enumerate(expected_models.items())))
    write_json(directory / "manifest.json", {"val_only": True, "candidate_sha256": identity, "models": models})


def attach_cross_lm(rows, directory, *, anchors=None, models=None):
    """Complete cross-family scores. A mismatch cannot silently reduce the scored pool."""
    expected_models = dict(CROSS_FAMILY if models is None else models)
    manifest = json.loads((directory / "manifest.json").read_text())
    texts = sorted({t for row in rows for t in row["texts"] if t})
    words = sorted({w for t in texts for w in t.split()})
    if (
        manifest.get("val_only") is not True
        or set(manifest["models"]) != set(expected_models)
        or manifest["candidate_sha256"] != fingerprint({"val_only": True, "texts": texts, "words": words})
    ):
        raise ValueError(
            f"Cross-family scores have different candidates or models "
            f"(expected models={sorted(expected_models)}, found={sorted(manifest.get('models', ()))})"
        )
    sentence = np.zeros(len(texts))
    unigram = np.zeros(len(words))
    for name, entry in manifest["models"].items():
        path = directory / entry["filename"]
        if file_sha256(path) != entry["sha256"]:
            raise ValueError("Cross-family score file changed")
        obj = json.loads(path.read_text())
        missing_texts = len(set(texts) - set(obj.get("text_scores", ())))
        missing_words = len(set(words) - set(obj.get("word_scores", ())))
        if (
            obj["model_id"] != expected_models[name]
            or obj["model_key"] != name
            or obj["batch_parity_diff"] > 0.5
            or sorted(obj["text_scores"]) != texts
            or sorted(obj["word_scores"]) != words
        ):
            raise ValueError(
                f"Invalid cross-family score cache for {name}: missing {missing_texts}/{len(texts)} texts, "
                f"missing {missing_words}/{len(words)} words"
            )
        if anchors and name in anchors:
            diffs = [
                abs(obj["text_scores"][t] - score)
                for (_, _, t), score in anchors[name].items()
                if t in obj["text_scores"]
            ]
            if len(diffs) < 20022:
                raise ValueError("Too few shared Wave 4 scores")
            entry["shared_trial_texts"] = len(diffs)
            entry["abs_nats_p50_p95_max"] = np.percentile(diffs, [50, 95, 100]).tolist()
        sentence += np.asarray([obj["text_scores"][t] for t in texts]) / len(expected_models)
        unigram += np.asarray([obj["word_scores"][w] for w in words]) / len(expected_models)
    if not np.isfinite(sentence).all() or not np.isfinite(unigram).all():
        raise ValueError("Nonfinite LM feature")
    by_word = dict(zip(words, unigram, strict=True))
    paired_scores = {
        t: (float(s), float(sum(by_word[w] for w in t.split()))) for t, s in zip(texts, sentence, strict=True)
    }
    for row in rows:
        row["cross"] = {t: paired_scores[t] for t in row["texts"] if t}
    return manifest


def metal_runner(tmp):
    """Build the pinned scorer into job-local scratch without changing the mobile tree."""
    kernels = ROOT / "mobile/iphone_causal_bci/Kernels"
    swift = r"""
import Foundation
import Metal

// Standalone foreground command. Metal errors terminate the scoring pass.
struct MetalBackgroundError: Error {
  static func matches(_ err: Error?) -> Bool {
    guard let e = err as NSError? else { return false }
    return e.domain == MTLCommandBufferErrorDomain && e.code == MTLCommandBufferError.notPermitted.rawValue
  }
}

@main struct Score {
  static func main() throws {
    guard CommandLine.arguments[1] == "--val-only" else { throw Qwen35Error("Validation only") }
    let engine = try Qwen35MetalEngine(directory: URL(fileURLWithPath: CommandLine.arguments[2]))
    while let line = readLine() {
      let texts = try JSONDecoder().decode([String].self, from: Data(line.utf8))
      let scores = try engine.score(candidates: texts, format: .sentPeriod)
      print(String(decoding: try JSONEncoder().encode(scores), as: UTF8.self))
      fflush(stdout)
    }
  }
}
"""
    binary = tmp / "score"
    run = ["xcrun", "--sdk", "macosx"]
    subprocess.run(
        [
            *run,
            "metal",
            "-std=metal3.0",
            "-mmacosx-version-min=15.0",
            "-fno-fast-math",
            "-c",
            kernels / "Qwen35.metal",
            "-o",
            tmp / "Qwen35.air",
        ],
        check=True,
    )
    subprocess.run([*run, "metallib", tmp / "Qwen35.air", "-o", tmp / "Qwen35.metallib"], check=True)
    subprocess.run(
        [
            *run,
            "swiftc",
            "-O",
            "-whole-module-optimization",
            "-parse-as-library",
            "-target",
            "arm64-apple-macosx15.0",
            *sorted(kernels.glob("Qwen35*.swift")),
            "-",
            "-o",
            binary,
        ],
        input=swift,
        text=True,
        check=True,
    )
    return binary


def score_w8(args):
    """Extend the exact period scores. Require cross-hardware overlap parity first."""
    pack = json.loads((args.pack / "qwen35_manifest.json").read_text())
    if pack["weightSHA256"] != W8_SHA:
        raise ValueError("Expected Wave 4 Qwen3.5-2B W8 weights")
    led = wave4(args.wave4)
    if any(pack[key] != led["capacity"]["packs"]["w8"][key] for key in ("weightSHA256", "tokenizerSHA256")):
        raise ValueError("The W8 pack does not match the Wave 4 weight/tokenizer pair")
    cache = ScoreCache(args.work / "w8.jsonl")
    if args.reuse:
        source = args.reuse / "_phase0_work"
        provenance = json.loads((source / "w8_check.json").read_text())
        previous = ScoreCache(source / "w8.jsonl").data
        if (
            provenance["weight_sha256"] != W8_SHA
            or provenance["tokenizer_sha256"] != pack["tokenizerSHA256"]
            or provenance["format"] != "sentPeriod"
            or provenance["count"] != len(previous)
            or max(provenance["checks"].values()) > 1.0e-3
        ):
            raise ValueError("Cannot seed from an incompatible W8 cache")
        cache.add({s: entry for s, entry in previous.items() if s not in cache.data})
    seen = set(cache.data)
    pending = []
    for directory in (args.work, args.work / "matched"):
        for row in shard_records(directory, allow_partial=True):
            for text in row["texts"]:
                if text and text not in seen:
                    seen.add(text)
                    pending.append(text)
    print(f"Qwen W8: {len(cache.data)} cached and {len(pending)} new texts", flush=True)
    with tempfile.TemporaryDirectory(prefix="phase0-metal-") as tmp:
        binary = metal_runner(Path(tmp))
        with subprocess.Popen(
            [binary, "--val-only", args.pack], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as proc:

            def score(batch):
                proc.stdin.write(json.dumps(batch) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"W8 scorer failed (status {proc.wait()})")
                result = json.loads(line)
                if len(result) != len(batch) or not all(map(math.isfinite, result)):
                    raise ValueError("Invalid W8 batch")
                return result

            try:
                checks = {}
                for i in (0, 87, 182, 344, 652, 712):
                    check = archived_case(led, i)["lm"]
                    values = score(list(check))
                    worst = max(abs(p - q) for p, q in zip(values, check.values(), strict=True))
                    checks[str(i)] = worst
                print("Wave 4 vs Metal maximum absolute score differences", checks, flush=True)
                if max(checks.values()) > 1.0e-3:
                    raise ValueError("W8 scorer diverges from Wave 4")
                for start in range(0, len(pending), 64):
                    batch = pending[start : start + 64]
                    vals = score(batch)
                    cache.add({s: {"lp": v} for s, v in zip(batch, vals, strict=True)})
                    if start % 4096 == 0:
                        print(f"W8 {start + len(batch)}/{len(pending)}", flush=True)
                write_json(
                    args.work / "w8_check.json",
                    {
                        "weight_sha256": W8_SHA,
                        "checks": checks,
                        "tokenizer_sha256": pack["tokenizerSHA256"],
                        "count": len(cache.data),
                        "format": "sentPeriod",
                    },
                )
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError("W8 scorer exited unsuccessfully")


def prepare_assets(args):
    """Check restore dependencies once, before starting any inference workers."""
    import nltk

    scratch = Path(os.environ.get("TMPDIR", tempfile.gettempdir())) / "phase0-assets"
    scratch.mkdir(parents=True, exist_ok=True)
    for name, directory in (
        ("cmudict", "corpora"),
        ("averaged_perceptron_tagger", "taggers"),
        ("averaged_perceptron_tagger_eng", "taggers"),
    ):
        try:
            nltk.data.find(f"{directory}/{name}")
        except LookupError:
            dest = scratch / "nltk_data"
            nltk.download(name, download_dir=str(dest), raise_on_error=True)
            os.environ["NLTK_DATA"] = str(dest) + os.pathsep + os.environ.get("NLTK_DATA", "")
            nltk.data.path.insert(0, str(dest))
    medium = args.checkpoint_root / CHECKPOINTS["M"] / "backbone"
    for source in (medium, args.checkpoint_root / "whisper_medium_en_backbone"):
        if any((source / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")):
            return source
    # Some Drive archives contain only medium.en tokenizer and config files.
    from huggingface_hub import hf_hub_download

    medium_weight = Path(hf_hub_download("openai/whisper-medium.en", "model.safetensors"))
    destination = scratch / "medium.en"
    destination.mkdir(exist_ok=True)
    for path in [*medium.glob("*.json"), *medium.glob("*.txt"), medium_weight]:
        local = destination / path.name
        target = path.resolve(strict=True)
        try:
            local.symlink_to(target)
        except FileExistsError:
            if not local.is_symlink() or local.resolve() != target:
                raise ValueError(f"Conflicting Phase 0 asset at {local}") from None
    return destination


@dataclass
class Expert:
    model: torch.nn.Module
    tokenizer: object
    key: tuple
    digest: str
    background: we.ProjectedDecoder

    @property
    def prompt(self):
        return self.tokenizer.prefix_tokens

    @property
    def causal(self):
        return isinstance(self.model, cw.CausalFettuccineWhisper)


def load_experts(args, manifest, device):
    paths = {}
    for name, folder in CHECKPOINTS.items():
        directory = args.checkpoint_root / folder
        filename = "BEST.pt" if name in ("T", "M") else "FINAL_EMA.pt"
        paths[name] = directory / filename
    paths.update({f"X{i}": p for i, p in enumerate(args.extra_teacher_ckpt)})
    out = {}
    for name, path in paths.items():
        info = fd.read_run_info(path.parent)
        source = path.parent / "backbone"
        if name in ("C", "R") and not (source / "model.safetensors").exists():
            source = paths["T"].parent / "backbone"
        if name == "M":
            source = args.medium_source
        if info.get("model_kind") == "causal_fettuccine_whisper":
            # Do not modify the archived run or follow its obsolete absolute Colab paths.
            with tempfile.TemporaryDirectory(prefix="phase0-load-") as tmp:
                (Path(tmp) / "backbone").symlink_to(source.resolve(), target_is_directory=True)
                (Path(tmp) / "run.json").symlink_to((path.parent / "run.json").resolve())
                model, tokenizer = cw.load_causal_model(Path(tmp))
            state, digest = fd.load_checkpoint(path)
            fd.verify_training_days(state["manifest"], manifest)
            fd.verify_training_days(info["manifest"], manifest)
            cw.restore(model, state["model"])
            del state
            model.configure("zero_shot", adapt_augment="off")
            model.to(device).eval().requires_grad_(False)
        else:
            model, digest = fd.load_teacher(path, source, manifest, device)
            tokenizer = fd.load_tokenizer(source)
            if model.whisper.config.eos_token_id == 50257:
                tokenizer.set_prefix_tokens(language="en", task="transcribe", predict_timestamps=False)
        key = we.tokenizer_key(tokenizer)
        if name in CHECKPOINTS and (
            tuple(tokenizer.prefix_tokens) != (50257, 50362)
            or model.whisper.config.vocab_size != 51864
            or (out and key != out["C"].key)
        ):
            raise ValueError(f"{name}: incompatible .en tokenizer or decoder")
        background = we.ProjectedDecoder.silence(model, vocab_key=key)
        out[name] = Expert(model, tokenizer, key, digest, background)
        print(device, name, path, digest, "background bins", background.hidden.size(1), flush=True)
    return out


def noisy_train(x, trial, *, noise_sd=None):
    """One shared, reproducible Table 11-style perturbation for archived full-train models.

    White noise, channel gains, offsets, channel/time masks. No transcript,
    word intervals or validation labels are required to synthesize the rollout.
    Smoothing and the terminal flush are applied once in the respective view.
    """
    rng = torch.Generator(device="cpu").manual_seed(SEED * 10000 + trial)
    level = float(torch.empty(1).uniform_(0.75, 1.25, generator=rng))
    z = x * (1 + 0.4 * level * torch.randn(x.size(1), generator=rng))
    z += 0.2 * level * torch.randn(x.size(1), generator=rng)
    z += (0.5 if noise_sd is None else noise_sd) * level * torch.randn(x.shape, generator=rng)
    for axis, max_n in ((0, 30), (1, 16)):
        for _ in range(10 if noise_sd is None else 8):
            if float(torch.rand((), generator=rng)) < (0.1 if noise_sd is None else 0.5):
                n = int(torch.randint(1, min(max_n, x.size(axis)) + 1, (), generator=rng))
                start = int(torch.randint(x.size(axis) - n + 1, (), generator=rng))
                z.narrow(axis, start, n).zero_()
    return z


def causal_encode(model, raw, day, *, bidirectional=False):
    """The second, one-bin row selects the fast, masked vector path for singleton input."""
    cap = model.neural_capacity or model.max_source_positions
    if len(raw) > cap:
        raise ValueError("Causal input exceeds capacity, refusing to truncate a recording")
    x = F.pad(raw, (0, 0, 0, min(we.FLUSH_BINS, cap - len(raw))))
    return model.encode([x, x[:1]], day_ids=[day, day], apply_jitter=False, bidirectional=bidirectional)


def encoder_views(experts, raw, day):
    views, heads, compressed = {}, {}, []
    for name, expert in experts.items():
        model = expert.model
        if expert.causal:
            enc = causal_encode(model, raw, day)
            if name == "C":
                heads.update(we.sirloin_ctc(model, enc))
                bidir = causal_encode(model, raw, day, bidirectional=True)
                views["F"] = we.ProjectedDecoder.from_encoder(model, bidir, vocab_key=expert.key)
        else:
            features = model.adapter_features([raw], **fd.day_options(model, [day]))
            if len(raw) > features.shape[1]:
                compressed.append(name)
            enc = model.encode_features(features)
            if name == "T":
                heads["aux"] = we.offline_ctc(model, features, len(raw))
        views[name] = we.ProjectedDecoder.from_encoder(model, enc, vocab_key=expert.key)
    return views, heads, compressed


def span_probe(raw, day, expert, row, char_lp):
    """Measure preference change for the closest competing acoustic pair, without a label."""
    groups = pooled(row, BASE)
    ranked = sorted(groups, key=lambda g: -g.acoustic)
    if len(ranked) < 2 or ranked[0].acoustic - ranked[1].acoustic > 3.0:
        return None
    a, b = ranked[:2]
    masks = we.differing_word_masks(char_lp, a.text, b.text, raw_bins=len(raw), seed=SEED + row["trial"])
    if not masks[0].any():
        return None
    x = raw[None].masked_fill(masks.to(raw.device)[:, :, None], 0.0)
    cap = expert.model.neural_capacity or expert.model.max_source_positions
    x = F.pad(x, (0, 0, 0, min(we.FLUSH_BINS, cap - len(raw))))
    enc = expert.model.encode(list(x), day_ids=[day, day], apply_jitter=False, bidirectional=True)
    idx = [a.best, b.best]
    paths = [row["paths"][i] for i in idx]
    margins = []
    for i in range(2):
        view = we.ProjectedDecoder.from_encoder(expert.model, enc, i, vocab_key=expert.key)
        p, q = view.sequence_scores(paths, expert.prompt)
        margins.append(p - q)
    original = row["lp"]["F"][idx[0]] - row["lp"]["F"][idx[1]]
    return {
        "indices": idx,
        "masked_bins": int(masks[0].sum()),
        "original": original,
        "masked": margins[0],
        "control": margins[1],
        "evidence": margins[1] - margins[0],
    }


def proposals(experts, views, archived, *, repair=(), expand_train=False, reuse=None):
    """Return exact .en paths in first-proposal order. Never add an unproposed ledger text."""
    primary = experts["C"]
    beams, index, timings = {}, {}, {}
    if reuse is not None:
        index = {tuple(path): i for i, path in enumerate(reuse["paths"])}
        if len(index) != len(reuse["paths"]):
            raise ValueError("Inherited paths must be globally deduplicated")
        beams = {name: list(ids) for name, ids in reuse["beam"].items()}
        timings.update(reuse["timing"])
    ref_tokenizer = primary.tokenizer

    def add(pool, tokens):
        path = tuple(tokens)
        idx = index.setdefault(path, len(index))
        beams.setdefault(pool, []).append(idx)

    def search(pool, weights, width=32):
        if pool in beams:
            return
        beams[pool] = []
        start = time.perf_counter()
        keys = list(weights)
        if len(keys) == 1 and keys[0] != "F":
            native = experts[keys[0]]
        else:
            native = primary
        gamma = STEP_WEIGHTS["gamma_step"] if pool.startswith("E") else 0.0
        found = we.ensemble_beam(
            [views[k] for k in keys],
            list(weights.values()),
            native.prompt,
            width=width,
            background=primary.background if gamma else None,
            gamma_step=gamma,
        )
        for candidate in found:
            path = candidate.tokens
            if native.key != primary.key:
                text = normalize(native.tokenizer.decode(list(path), skip_special_tokens=True))
                if not text:
                    continue
                path = we.retokenize(ref_tokenizer, text)
            add(pool, path)
        timings[pool] = time.perf_counter() - start

    if archived is not None:
        if reuse is None:
            for pool in BASE:
                for i in archived["beam"][pool]:
                    add(pool, archived["paths"][i])
        search("nativeC32", {"C": 1.0})
        search("nativeF8", {"F": 1.0}, 8)
        search("C64", {"C": 1.0}, 64)
        search("C128", {"C": 1.0}, 128)
        beams.setdefault("repair", [])
        for text in repair:
            add("repair", we.retokenize(ref_tokenizer, text))
    else:
        search("C32", {"C": 1.0})
        search("F8", {"F": 1.0}, 8)
    if archived is not None or expand_train:
        search("F32", {"F": 1.0})
        for name in experts:
            if name != "C":
                search(name + "32", {name: 1.0})
                if archived is not None and experts[name].key == primary.key:
                    search(
                        "E" + name,
                        {name if k == "teacher" else k: v for k, v in STEP_WEIGHTS["single_teacher"].items()},
                    )
        if archived is not None:
            search("ETM", STEP_WEIGHTS["ETM"])
        search("E", STEP_WEIGHTS["E"])
    paths = list(index)
    texts = [normalize(text) for text in ref_tokenizer.batch_decode([list(p) for p in paths], skip_special_tokens=True)]
    if reuse is not None and texts[: len(reuse["texts"])] != reuse["texts"]:
        raise ValueError("Inherited paths changed text under the current tokenizer")
    if archived is not None:
        for pool in BASE:
            for j, i in zip(beams[pool], archived["beam"][pool], strict=True):
                if texts[j] != archived["texts"][i]:
                    raise ValueError("Archive and checkpoint tokenizer disagree")
    return paths, texts, beams, timings


def score_paths(experts, views, heads, paths, texts, *, reuse=None):
    """Re-score every path under all compatible models, every text under other models."""
    scores = {}
    inherited = reuse["lp"] if reuse is not None else {}
    old_n = len(reuse["paths"]) if reuse is not None else 0
    for name, view in views.items():
        expert = experts["C" if name == "F" else name]
        start = old_n if name in inherited else 0
        if expert.key == experts["C"].key:
            native = paths[start:]
        else:
            # Only one text-level factor per distinct normalized text. Its log
            # score is constant over all primary-vocabulary paths for that text.
            native = [we.retokenize(expert.tokenizer, t) for t in texts[start:]]
        for key, decoder in ((name, view), ("bg" if name == "C" else "bg" + name, expert.background)):
            if key == "bgF":
                continue
            unique = list(dict.fromkeys(native))
            values = decoder.sequence_scores(unique, expert.prompt)
            lookup = dict(zip(unique, values, strict=True))
            scores[key] = inherited.get(key, []) + [
                round(lookup[p], 7) if text else 0.0 for p, text in zip(native, texts[start:], strict=True)
            ]
            if len(scores[key]) != len(paths):
                raise ValueError(f"Incomplete inherited {key} scores")
            if not all(map(math.isfinite, scores[key])):
                raise ValueError(f"Impossible lexical path in {key}")
    ctc = {}
    distinct = list(dict.fromkeys(t for t in texts[old_n:] if t))
    targets = {v: we.ctc_targets(distinct, v) for v in (28, 41)}
    for name, lp in heads.items():
        vals = we.ctc_log_scores(lp, targets[lp.size(1)])
        lookup = dict(zip(distinct, vals, strict=True))
        previous = reuse["ctc"][name] if reuse is not None else []
        ctc[name] = previous + [round(lookup[t], 7) if t else 0.0 for t in texts[old_n:]]
    return scores, ctc


def generate_case(experts, raw, day, split, trial, archived=None, *, repair=(), expand_train=False, reuse=None):
    if (split == "val") != (archived is not None) or split not in ("train", "val"):
        raise ValueError("Invalid proposal split")
    bins = len(raw)
    if reuse is not None:
        if (split, trial, day, bins) != tuple(reuse[k] for k in ("split", "trial", "day", "bins")):
            raise ValueError("Inherited trial metadata changed")
        if not repair and all(name in reuse["lp"] for name in experts):
            return reuse.copy()
    cap = min(e.model.neural_capacity or e.model.max_source_positions for e in experts.values() if e.causal)
    if split == "train" and bins > cap:
        # Preserve the full duration for over-capacity calibration samples.
        raw = F.adaptive_avg_pool1d(raw.T, cap - we.FLUSH_BINS).T.contiguous()
    views, heads, compressed = encoder_views(experts, raw, day)
    if len(raw) != bins:
        compressed.append("calibration")
    paths, texts, beams, timings = proposals(
        experts, views, archived, repair=repair, expand_train=expand_train, reuse=reuse
    )
    lp, ctc = score_paths(experts, views, heads, paths, texts, reuse=reuse)
    row = {
        "split": split,
        "trial": trial,
        "day": day,
        "bins": bins,
        "paths": paths,
        "texts": texts,
        "beam": beams,
        "lp": lp,
        "ctc": ctc,
        "compressed": compressed,
        "timing": timings,
    }
    row["span"] = reuse["span"] if reuse is not None else span_probe(raw, day, experts["C"], row, heads["L12"])
    return row


@torch.inference_mode()
def verify_greedy(experts, raw, day):
    """Check lexical IDs, stop decisions and EOS-inclusive scores on a training fixture."""
    checks = {}
    for name, expert in {**experts, "F": experts["C"]}.items():
        model = expert.model
        x = raw
        if expert.causal:
            cap = model.neural_capacity or model.max_source_positions
            x = F.pad(raw, (0, 0, 0, min(we.FLUSH_BINS, max(0, cap - len(raw)))))
        options = fd.day_options(model, [day])
        if name == "F":
            options["bidirectional"] = True
        expected = model.greedy([x], expert.prompt, we.MAX_TOKENS, **options)[0]
        enc = model.encode([x], **options)
        dec = we.ProjectedDecoder.from_encoder(model, enc, vocab_key=expert.key)
        got = dec.beam(expert.prompt, 1)[0]
        if got.tokens != tuple(expected.tokens) or got.complete != expected.complete:
            raise ValueError(f"{name} beam-1 does not match greedy()")
        check = {"tokens": len(got.tokens), "complete": got.complete, "matched": True}
        if got.complete:
            forced = dec.sequence_scores([got.tokens], expert.prompt)[0]
            check["forced_abs_nats"] = abs(got.logprob - forced)
            if not math.isclose(got.logprob, forced, abs_tol=0.05 if x.is_cuda else 0.0001):
                raise ValueError(f"{name} forced score differs from EOS-inclusive path score")
        checks[name] = check
    return checks


def resume_shard(path, signature):
    """A preempted writer may leave one torn last line. Never skip a damaged complete line."""
    done = set()
    if not path.exists():
        return done
    with path.open("r+b") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.truncate(start)
                break
            row = json.loads(line)
            key = row["split"], row["trial"]
            if row["signature"] != signature or key in done:
                raise ValueError(f"Inconsistent shard {path}. Use a separate --out for a different run.")
            done.add(key)
    return done


def acoustic_gap(row):
    """An observable margin. No edit, reference, word count or oracle input."""
    scores = sorted((g.acoustic for g in pooled(row, BASE)), reverse=True)
    return min(20.0, scores[0] - scores[1]) if len(scores) >= 2 else 20.0


def match_gap_profile(pilots, target):
    """Pick a global corruption dose by matching the unlabeled acoustic gap distribution."""
    q = np.linspace(0.05, 0.95, 19)
    goal = np.quantile(target, q)
    summary = {}
    for sd, gaps in pilots.items():
        observed = np.quantile(gaps, q)
        summary[str(sd)] = {
            "distance": float(np.mean(np.abs(goal - observed))),
            "n": len(gaps),
            "median": float(np.median(gaps)),
            "close_fraction": float(np.mean(np.asarray(gaps) < 3.0)),
        }
    chosen = min(summary, key=lambda k: (summary[k]["distance"], float(k)))
    return {
        "noise_sd": float(chosen),
        "pilots": summary,
        "target_median": float(np.median(target)),
        "target_close_fraction": float(np.mean(np.asarray(target) < 3.0)),
        "mask_draws": 8,
        "mask_prob": 0.5,
    }


@torch.inference_mode()
def calibration_pilot(index, args, models, d, meta, device):
    """Only /train signals and unlabelled, archived gap quantiles determine noise strength."""
    candidate = models["C"]
    trial_ids = sorted(meta["calibration"], key=lambda i: fingerprint(("noise", i)))[:160]
    trial_ids = trial_ids[index :: args.workers]
    cache_path = args.work / "matched" / "profile.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    pilots = {}
    with h5py.File(args.cache, "r") as f:
        training = fd.CacheSplit(f, "train")
        inputs = [(i, training.spikes(i).float(), int(training.days[i])) for i in trial_ids]
    for sd in (0.65, 0.90, 1.15, 1.40, 1.65, 1.90):
        gaps = []
        for i, raw, day in inputs:
            x = noisy_train(raw, i, noise_sd=sd).to(device)
            cap = candidate.model.neural_capacity or candidate.model.max_source_positions
            if len(x) > cap:
                x = F.adaptive_avg_pool1d(x.T, cap - we.FLUSH_BINS).T.contiguous()
            views, _, _ = encoder_views({"C": candidate}, x, day)
            paths, texts, beams, _ = proposals({"C": candidate}, views, None)
            scores = {name: view.sequence_scores(paths, candidate.prompt) for name, view in views.items()}
            gaps.append(acoustic_gap({"beam": beams, "paths": paths, "texts": texts, "lp": scores}))
        pilots[str(sd)] = gaps
        print(device, "pilot sd", sd, "median", float(np.median(gaps)), flush=True)
    write_json(args.pilot_dir / f"worker-{index}.json", pilots)
    if args.workers > 1:
        args.pilot_barrier.wait()
    if index == 0:
        collected = defaultdict(list)
        for j in range(args.workers):
            for sd, values in json.loads((args.pilot_dir / f"worker-{j}.json").read_text()).items():
                collected[sd].extend(values)
        profile = match_gap_profile(collected, [acoustic_gap(archived_case(d, i)) for i in range(NUM_VAL)])
        print("Matched training perturbations", profile, flush=True)
        write_json(cache_path, profile)
    if args.workers > 1:
        args.pilot_barrier.wait()
    return json.loads(cache_path.read_text())


def inherited_manifest(source, meta):
    """Use only the matched training lists and the validation proposals from an earlier run."""
    original = json.loads((source / "cohort.json").read_text())
    if (
        original.get("val_only") is not True
        or original.get("inherited")
        or original["extra_proposals"] != fingerprint({})
        or any(meta[k] != original[k] for k in ("split_sha256", "workers", "manifest"))
    ):
        raise ValueError("Expected the original matched Phase 0 cohort and worker count")
    profile = json.loads((source / "matched/profile.json").read_text())
    model = json.loads((source / "model-0.json").read_text())
    if set(model["models"]) != set(CHECKPOINTS):
        raise ValueError("Expected only the original four neural checkpoints")
    sig = fingerprint([CACHE_VERSION, meta["workers"], model["models"], meta["split_sha256"], fingerprint({})])
    train_sig = fingerprint([sig, profile])
    for i in range(meta["workers"]):
        for root, expected in ((source, sig), (source / "matched", train_sig)):
            if json.loads((root / f"model-{i}.json").read_text())["signature"] != expected:
                raise ValueError("Expected matching original and calibration models")
    return {"models": model["models"], "signature": sig, "calibration_signature": train_sig, "profile": profile}


def inherited_rows(source, origin, jobs, index):
    """Never read the old validation decisions, references or validation metrics."""
    rows = {}
    for split, directory, key in (("val", source, "signature"), ("train", source / "matched", "calibration_signature")):
        for row in shard_records(directory, worker_index=index):
            if row["signature"] != origin[key]:
                raise ValueError("Mismatched signature in inherited proposal cache")
            if row["split"] != split:
                if split == "val" and row["split"] == "train":
                    continue
                raise ValueError("Unexpected split in matched training data")
            identity = (split, row["trial"])
            if identity in rows:
                raise ValueError("Duplicate inherited trial")
            rows[identity] = row
    if set(rows) != set(jobs):
        raise ValueError("Incomplete parent run. Expected one record per validation and calibration trial.")
    return rows


def worker(index, args):
    device = torch.device(f"cuda:{index}" if args.device == "cuda" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "2")) // args.workers))
    torch.manual_seed(SEED)
    meta = json.loads((args.work / "cohort.json").read_text())
    d = wave4(args.wave4)
    models = load_experts(args, meta["manifest"], device)
    digests = {k: e.digest for k, e in models.items()}
    signature = fingerprint([CACHE_VERSION, args.workers, digests, meta["split_sha256"], meta["extra_proposals"]])
    directory = args.work
    jobs = [("train", i) for i in meta["calibration"]]
    profile = {}
    inherited = {}
    if args.stage == "calibrate":
        original = json.loads((args.work / f"model-{index}.json").read_text())
        if original["signature"] != signature:
            raise ValueError("Matched calibration requires the original generation settings")
        directory = args.work / "matched"
        directory.mkdir(exist_ok=True)
        profile = calibration_pilot(index, args, models, d, meta, device)
        signature = fingerprint([signature, profile])
    else:
        jobs.extend(("val", i) for i in range(NUM_VAL))
    jobs = jobs[index :: args.workers]
    if args.reuse:
        origin = meta["inherited"]
        if any(digests[k] != v for k, v in origin["models"].items()):
            raise ValueError("A checkpoint changed since the original generation run")
        signature = fingerprint([signature, origin])
        profile = origin["profile"]
        inherited = inherited_rows(args.reuse / "_phase0_work", origin, jobs, index)
    path = directory / f"shard-{index}.jsonl"
    done = resume_shard(path, signature)
    if done - set(jobs):
        raise ValueError("Shard contains a trial assigned to a different worker")
    info = {
        "signature": signature,
        "models": digests,
        "tokenizer": {k: e.key for k, e in models.items()},
        "torch": str(torch.__version__),
        "accelerator": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }
    repairs = read_repairs(args.extra_phoneme_json)
    start = time.monotonic()
    with h5py.File(args.cache, "r") as cache, path.open("a") as stream, torch.inference_mode():
        splits = {s: fd.CacheSplit(cache, s) for s in {split for split, _ in jobs}}
        sample = meta["calibration"][index]
        info["greedy"] = verify_greedy(
            models, splits["train"].spikes(sample).float().to(device), int(splits["train"].days[sample])
        )
        print(device, "greedy parity", info["greedy"], flush=True)
        write_json(directory / f"model-{index}.json", info)
        count = 0
        for split, trial in jobs:
            if (split, trial) in done:
                continue
            data = splits[split]
            raw = data.spikes(trial).float()
            if split == "train":
                raw = noisy_train(raw, trial, noise_sd=profile.get("noise_sd"))
            archived = archived_case(d, trial) if split == "val" else None
            row = generate_case(
                models,
                raw.to(device),
                int(data.days[trial]),
                split,
                trial,
                archived,
                repair=repairs.get(trial, ()) if split == "val" else (),
                expand_train=args.stage == "calibrate" or bool(args.reuse),
                reuse=inherited.get((split, trial)),
            )
            row["signature"] = signature
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            stream.flush()
            count += 1
            if count <= 3 or count % 10 == 0 or count + len(done) == len(jobs):
                elapsed = time.monotonic() - start
                print(
                    f"{device} {count + len(done)}/{len(jobs)} {split} {trial} paths={len(row['paths'])} "
                    f"{elapsed / count:.3f}s/trial",
                    flush=True,
                )
    print(f"{device} complete", flush=True)


def generate(args):
    d = wave4(args.wave4)
    previous = args.work / "cohort.json"
    if args.stage == "calibrate":
        meta = json.loads(previous.read_text())
        if meta.get("inherited"):
            raise ValueError("An extension already has matched training lists")
        with h5py.File(args.cache, "r") as cache:
            if fd.CacheSplit(cache, "train").signature() != meta["manifest"]["train_index_sha256"]:
                raise ValueError("Training manifest changed during calibration")
    else:
        checked, _ = replay(d)
        print("Wave 4 verified", checked, flush=True)
        with h5py.File(args.cache, "r") as cache:
            meta = cohort(fd.CacheSplit(cache, "train"), fd.CacheSplit(cache, "val"), d)
    print("85/15 train split", meta["fit_n"], meta["cal_n"], "days", len(meta["calibration_days"]), flush=True)
    meta.update(val_only=True, workers=args.workers, extra_proposals=fingerprint(read_repairs(args.extra_phoneme_json)))
    if args.reuse:
        if not args.extra_teacher_ckpt and meta["extra_proposals"] == fingerprint({}):
            raise ValueError("Generation with --reuse needs additional teachers or proposals")
        meta["inherited"] = inherited_manifest(args.reuse / "_phase0_work", json.loads(json.dumps(meta)))
    if args.workers < 1 or (args.device == "cuda" and torch.cuda.device_count() < args.workers):
        raise ValueError(f"Requested {args.workers} workers with {torch.cuda.device_count()} available GPUs")
    args.medium_source = prepare_assets(args)
    if previous.exists() and fingerprint(json.loads(previous.read_text())) != fingerprint(json.loads(json.dumps(meta))):
        raise ValueError("Cohort changed. Use another output directory.")
    if not previous.exists():
        write_json(previous, meta)
    with tempfile.TemporaryDirectory(prefix="phase0-pilot-") as tmp:
        args.pilot_dir = Path(tmp)
        if args.workers == 1:
            worker(0, args)
        else:
            args.pilot_barrier = torch.multiprocessing.get_context("spawn").Barrier(args.workers, timeout=900)
            torch.multiprocessing.spawn(worker, args=(args,), nprocs=args.workers, join=True)


def read_repairs(paths):
    """Only explicit generated proposals are eligible, never a sidecar's reference row."""
    result = defaultdict(list)
    for path in paths:
        data = json.loads(path.read_text())
        if data.get("val_only") is not True or data.get("cohort", {}).get("split", "val") != "val":
            raise ValueError("Expected validation-only phoneme sidecar")
        for r in data.get("trials", data.get("rows", [])):
            split = r.get("split", "val")
            if split not in ("train", "val"):
                raise ValueError("Unknown phoneme proposal split")
            if split == "train":
                continue
            for item in r.get("proposals", []):
                text = normalize(item if isinstance(item, str) else item["text"])
                if text:
                    index = int(r.get("id", r.get("trial")))
                    if not 0 <= index < NUM_VAL:
                        raise ValueError("Proposal trial ID is outside BIT-val")
                    if text not in result[index]:
                        result[index].append(text)
    return dict(result)


def load_sidecar(path, d, *, kind):
    """Read a score ledger by text, never by list position as a ranker feature.

    Supports both Wave 4 sparse index layouts (lm_text/scores, text_indices/norm_sub)
    and generic per-trial text/score rows. Ignore tuning, oracle and label fields.
    """
    if kind not in ("lm", "phone", "ctc"):
        raise ValueError(f"Unknown sidecar kind: {kind!r}")
    obj = json.loads(path.read_text())
    if obj.get("val_only") is not True or obj.get("cohort", {}).get("split", "val") != "val":
        raise ValueError(f"Expected a validation-only sidecar: {path}")
    out = defaultdict(dict)
    default_col = str(obj.get("feature_name") or obj.get("ctc_type") or obj.get("name") or path.stem)

    def insert(name, key, score):
        score = float(score)
        if not math.isfinite(score):
            raise ValueError(f"Nonfinite {kind} score")
        if key in out[name] and out[name][key] != score:
            raise ValueError(f"Conflicting {name} scores for one text")
        out[name][key] = score

    if kind == "lm" and obj.get("text_scores"):
        for text, score in obj["text_scores"].items():
            insert(path.stem, ("*", -1, normalize(text)), score)
    elif kind == "ctc" and obj.get("text_scores"):
        raise ValueError(f"CTC sidecar requires per-trial (split, trial, text) scores, not global text_scores: {path}")
    for r in obj.get("rows", obj.get("trials", [])):
        split = r.get("split", "val")
        i = int(r.get("trial", r.get("id", -1)))
        if split not in ("train", "val") or i < 0 or i >= (NUM_VAL if split == "val" else 8072):
            raise ValueError("Sidecar contains an unexpected split or trial ID")
        if "text" in r and "score" in r:
            col = str(r.get("feature") or r.get("column") or (default_col if kind == "ctc" else path.stem))
            insert(col, (split, i, normalize(r["text"])), r["score"])
            continue
        indices = r.get("lm_text", r.get("text_indices"))
        if indices is not None:
            if split != "val":
                raise ValueError("Wave 4 indices cannot be used on the train partition")
            original = d["ledger"]["trials"][i]
            if r.get("day", original["day"]) != original["day"]:
                raise ValueError("Sidecar recording day mismatch")
            texts = [original["text"][j] for j in indices]
        elif "texts" in r:
            texts = [normalize(t) for t in r["texts"]]
        else:
            continue
        if kind == "lm":
            columns = r.get("scores", {})
        elif kind == "phone":
            columns = {"norm_sub": r.get("norm_sub")}
        else:
            if r.get("scores") is not None:
                columns = r["scores"]
            elif r.get("norm_sub") is not None:
                columns = {default_col: r["norm_sub"]}
            elif isinstance(r.get("score"), list):
                columns = {default_col: r["score"]}
            else:
                columns = {}
        if isinstance(columns, list):
            columns = {default_col if kind == "ctc" else path.stem: columns}
        for name, values in columns.items():
            if name in ("w8", "unigram_lm", "decontam_spoken_3gram") or values is None:
                continue
            for text, score in zip(texts, values, strict=True):
                insert(name, (split, i, text), score)
    if not out and not (kind == "phone" and read_repairs([path])):
        raise ValueError(f"No recognized scores or generated proposals in {path}")
    return dict(out)


def attach_sidecars(rows, ledgers, kind):
    """Use a score source only on a complete pool. Zero is never an LM imputation."""
    for row in rows:
        vals = {}
        for text in dict.fromkeys(row["texts"]):
            key = row["split"], row["trial"], text
            scores = [table.get(key, table.get(("*", -1, text))) for table in ledgers]
            if scores and None not in scores:
                vals[text] = float(np.mean(scores))
        row[kind] = vals


def sidecar_missing_counts(rows, field):
    """Count missing candidate texts separately for train (_phase0_work/matched) and val (_phase0_work)."""
    counts = {"train_missing": 0, "train_total": 0, "val_missing": 0, "val_total": 0}
    for row in rows:
        prefix = "train" if row["split"] == "train" else "val"
        table = row.get(field, {})
        for text in dict.fromkeys(row["texts"]):
            if not text:
                continue
            counts[prefix + "_total"] += 1
            if text not in table:
                counts[prefix + "_missing"] += 1
    counts["missing"] = counts["train_missing"] + counts["val_missing"]
    counts["total"] = counts["train_total"] + counts["val_total"]
    return counts


def attach_extra_ctc(rows, columns_by_name, *, strict=True):
    """Attach each external CTC sidecar as a distinct feature column with strict 100% coverage."""
    coverage = {}
    for feat_name, table in columns_by_name.items():
        missing_train = missing_val = total_train = total_val = 0
        sample_missing = []
        impossible = 0
        for row in rows:
            is_train = row["split"] == "train"
            vals = {}
            for text in dict.fromkeys(row["texts"]):
                if not text:
                    continue
                if is_train:
                    total_train += 1
                else:
                    total_val += 1
                key = (row["split"], row["trial"], text)
                if key not in table:
                    if is_train:
                        missing_train += 1
                    else:
                        missing_val += 1
                    if len(sample_missing) < 3:
                        sample_missing.append(key)
                else:
                    vals[text] = float(table[key])
            # The decoder emits -1e9 for impossible paths. Legacy ensemble
            # averages can dilute that sentinel. Bound its within-trial contrast
            # before computing the training-fold variance or the posterior.
            invalid = [t for t, v in vals.items() if v <= -1e6]
            if invalid:
                impossible += len(invalid)
                valid = [v for v in vals.values() if v > -1e6]
                floor = min(valid) - 5.0 if valid else 0.0
                vals.update(dict.fromkeys(invalid, floor))
            row.setdefault("extra_ctc", {})[feat_name] = vals
        missing = missing_train + missing_val
        total = total_train + total_val
        coverage[feat_name] = {
            "scored": total - missing,
            "required": total,
            "train_missing": missing_train,
            "train_total": total_train,
            "val_missing": missing_val,
            "val_total": total_val,
        }
        if impossible:
            coverage[feat_name]["impossible"] = impossible
        if strict and missing:
            raise ValueError(
                f"Incomplete extra CTC sidecar '{feat_name}': missing {missing}/{total} candidate texts "
                f"(train={missing_train}/{total_train} in _phase0_work/matched, "
                f"val={missing_val}/{total_val} in _phase0_work; sample={sample_missing})"
            )
    return coverage


def load_days39_44_adapt(path, val_rows, *, arm_names=DEFAULT_ADAPT_ARMS, cross_models=None, w8_cache=None):
    """Load days 39-44 adapted candidate pools with strict day isolation and 100% LM coverage.

    Never reads reference or summary fields. Never touches days 0-38 trials.
    """
    obj = json.loads(path.read_text())
    if obj.get("val_only") is not True:
        raise ValueError(f"Expected validation-only days 39-44 adapt JSON: {path}")
    target_days = sorted({int(day) for day in obj.get("target_days", [])})
    if not target_days or any(day < 39 for day in target_days):
        raise ValueError(f"days39-44 adapt target_days must be non-empty and >= 39, got {target_days}")
    expected_days = {row["trial"]: int(row["day"]) for row in val_rows if int(row["day"]) in set(target_days)}
    if not expected_days:
        raise ValueError(f"No validation trials found for target_days={target_days}")
    raw_days = {int(k): int(v) for k, v in obj.get("days", {}).items()}
    leaked = [t for t, day in raw_days.items() if t not in expected_days or day != expected_days[t] or day < 39]
    if leaked:
        raise ValueError(f"Cross-day leakage or day mismatch in days39-44 adapt JSON for trials {sorted(leaked)[:5]}")
    missing_trials = sorted(set(expected_days) - set(raw_days))
    if missing_trials:
        raise ValueError(
            f"Incomplete days39-44 adapt JSON: missing {len(missing_trials)}/{len(expected_days)} target-day trials "
            f"(sample={missing_trials[:5]})"
        )
    if isinstance(arm_names, str):
        requested = tuple(a.strip() for a in arm_names.split(",") if a.strip())
    else:
        requested = tuple(arm_names)
    if not requested or len(requested) != len(set(requested)):
        raise ValueError(f"Expected non-empty unique adapted arm names, got {requested}")
    raw_arms = obj.get("arms", {})
    missing_arms = [name for name in requested if name not in raw_arms]
    if missing_arms:
        raise ValueError(f"Missing adapted arm(s) {missing_arms} in {path} (available={sorted(raw_arms)})")
    lm_scores = obj.get("lm_scores", {})
    primary_lm = lm_scores.get("qwen35_2b") or lm_scores.get("w8") or {}
    cross_source = None
    cross_keys = None
    if cross_models:
        if all(k in lm_scores for k in cross_models):
            cross_keys = list(cross_models)
            cross_source = list(cross_models)
        elif "crossfamily_mean" in lm_scores:
            cross_keys = ["crossfamily_mean"]
            cross_source = ["crossfamily_mean"]
    by_trial_val = {row["trial"]: row for row in val_rows}
    ordered_trials = sorted(expected_days)
    built_arms = {}
    for arm_name in requested:
        entries = {int(k): v for k, v in raw_arms[arm_name].items()}
        if set(entries) != set(expected_days):
            extra_t = sorted(set(entries) - set(expected_days))
            miss_t = sorted(set(expected_days) - set(entries))
            raise ValueError(
                f"Adapted arm '{arm_name}' trial mismatch: missing {len(miss_t)} target trials, "
                f"unexpected {len(extra_t)} non-target trials"
            )
        arm_rows = []
        missing_lm = total_lm = missing_cross = 0
        sample_missing_lm = []
        for trial in ordered_trials:
            entry = entries[trial]
            paths = [tuple(p) for p in entry["tokens"]]
            texts = [normalize(t) for t in entry["texts"]]
            n = len(paths)
            if not n or len(texts) != n:
                raise ValueError(f"Empty or mismatched texts in adapted arm '{arm_name}' trial {trial}")
            beam = {"C32": list(entry["beam_C32"]), "F8": list(entry["beam_F8"])}
            if any(not 0 <= j < n for ids in beam.values() for j in ids):
                raise ValueError(f"Beam index out of range in adapted arm '{arm_name}' trial {trial}")
            lp = {
                "C": list(entry["forced_C"]),
                "F": list(entry["forced_F"]),
                "bg": list(entry["forced_bg"]),
            }
            for col, vec in lp.items():
                if len(vec) != n or not np.isfinite(vec).all():
                    raise ValueError(f"Invalid {col} scores in adapted arm '{arm_name}' trial {trial}")
            lm = {}
            cross = {}
            for text in dict.fromkeys(texts):
                if not text:
                    continue
                total_lm += 1
                if w8_cache and text in w8_cache:
                    lm[text] = float(w8_cache[text]["lp"])
                elif text in primary_lm:
                    lm[text] = float(primary_lm[text])
                else:
                    missing_lm += 1
                    if len(sample_missing_lm) < 3:
                        sample_missing_lm.append((trial, text))
                    continue
                if not math.isfinite(lm[text]):
                    raise ValueError(f"Nonfinite LM score in adapted arm '{arm_name}' trial {trial}")
                if cross_keys is not None:
                    vals = [lm_scores[k].get(text) for k in cross_keys]
                    if None in vals:
                        missing_cross += 1
                    else:
                        mean_val = float(np.mean(vals))
                        if not math.isfinite(mean_val):
                            raise ValueError(f"Nonfinite cross-family LM score in adapted arm '{arm_name}'")
                        cross[text] = (mean_val, mean_val)
            top_text = next((texts[j] for j in beam["C32"] if texts[j]), "")
            surprisal = -lm[top_text] / max(1, len(top_text.split())) if top_text and top_text in lm else 0.0
            row = {
                "split": "val",
                "trial": trial,
                "day": expected_days[trial],
                "bins": by_trial_val[trial]["bins"],
                "paths": paths,
                "texts": texts,
                "beam": beam,
                "lp": lp,
                "ctc": {},
                "lm": lm,
                "surprisal": surprisal,
            }
            if cross_keys is not None:
                row["cross"] = cross
            arm_rows.append(row)
        if missing_lm:
            raise ValueError(
                f"Incomplete LM coverage in days39-44 adapt arm '{arm_name}': missing {missing_lm}/{total_lm} "
                f"candidate texts (sample={sample_missing_lm})"
            )
        if cross_keys is not None and missing_cross:
            raise ValueError(
                f"Incomplete cross-family LM coverage in days39-44 adapt arm '{arm_name}': "
                f"missing {missing_cross}/{total_lm} candidate texts for {cross_keys}"
            )
        built_arms[arm_name] = arm_rows
    return {
        "target_days": target_days,
        "target_trials": ordered_trials,
        "arms": built_arms,
        "cross_lm_source": cross_source,
        "sha256": file_sha256(path),
        "filename": path.name,
    }


def complete_external(rows):
    """Check coverage before fitting. Do not let a missing score act as a rank feature."""
    return tuple(
        key
        for key in ("extra_lm", "extra_phone")
        if rows and all(key in row and all(not t or t in row[key] for t in row["texts"]) for row in rows)
    )


def validate_generation_row(row, *, expanded):
    """Catch truncated score vectors, duplicate paths and impossible beam references early."""
    paths = row["paths"]
    n = len(paths)
    if not n or len(row["texts"]) != n or len(set(map(tuple, paths))) != n:
        raise ValueError("Empty, incomplete or duplicated token path ledger")
    if set(row["ctc"]) != {"L12", "L6", "aux"}:
        raise ValueError("Incomplete CTC taps")
    fixed = {"C", "F", "bg", "T", "bgT", "R", "bgR", "M", "bgM"}
    if not fixed.issubset(row["lp"]):
        raise ValueError("Missing neural model or silence scores")
    for name, vector in (row["lp"] | row["ctc"]).items():
        if len(vector) != n or not np.isfinite(vector).all():
            raise ValueError(f"Incomplete or nonfinite path column {name}")
    beams = set(BASE)
    if expanded:
        beams.update(("F32", "T32", "R32", "M32", "E"))
    if row["split"] == "val":
        beams.update(("nativeC32", "nativeF8", "C64", "C128", "ET", "ER", "EM", "ETM"))
    if beams - row["beam"].keys():
        raise ValueError("Missing independently generated proposal source")
    if any(not 0 <= j < n for ids in row["beam"].values() for j in ids):
        raise ValueError("Beam points outside path table")
    if any(key in row for key in ("ref", "reference", "label", "oracle", "edits")):
        raise ValueError("Proposal journals cannot contain labels")


def artifact_hashes(work, wave, *, matched):
    """Identify the exact calibration, validation and W8 inputs used for a frozen fit."""
    paths = [work / name for name in ("cohort.json", "w8_check.json", "w8.jsonl")]
    for directory in [work, work / "matched"] if matched else [work]:
        paths.extend(sorted(directory.glob("shard-*.jsonl")))
        paths.extend(sorted(directory.glob("model-*.json")))
    if matched:
        paths.append(work / "matched/profile.json")
    return {"wave4": file_sha256(wave)} | {str(path.relative_to(work)): file_sha256(path) for path in paths}


def read_generation(args, d):
    meta = json.loads((args.work / "cohort.json").read_text())
    workers = [json.loads((args.work / f"model-{i}.json").read_text()) for i in range(meta["workers"])]
    if not meta.get("val_only") or len({w["signature"] for w in workers}) != 1:
        raise ValueError("Model or validation lock mismatch")
    if (
        workers[0]["models"]["C"] != d["capacity"]["speech"]["checkpoint_sha256"]
        or meta["manifest"]["val_index_sha256"] != d["cohort"]["val_index_sha256"]
    ):
        raise ValueError("Wave 4 checkpoint or validation index hash mismatch")
    parity = json.loads((args.work / "w8_check.json").read_text())
    if (
        parity["weight_sha256"] != W8_SHA
        or max(parity["checks"].values()) > 1.0e-3
        or parity["tokenizer_sha256"] != d["capacity"]["packs"]["w8"]["tokenizerSHA256"]
        or parity["format"] != "sentPeriod"
    ):
        raise ValueError("Missing Wave 4 W8 verification")
    cache = ScoreCache(args.work / "w8.jsonl").data
    if len(cache) != parity["count"]:
        raise ValueError("Incomplete W8 scoring run")
    shared_errors, acoustic_deltas = [], defaultdict(list)
    native_matches = Counter()
    all_rows, initial_gaps = {}, []
    if "inherited" in meta:
        if args.calibration != "matched":
            raise ValueError("Extensions use matched training lists")
        meta["noise_profile"] = meta["inherited"]["profile"]
    matched = args.calibration == "matched" and "inherited" not in meta
    sig = workers[0]["signature"]
    if matched:
        directory = args.work / "matched"
        profile = json.loads((directory / "profile.json").read_text())
        meta["noise_profile"] = profile
        train_sig = fingerprint([sig, profile])
        matched_workers = [json.loads((directory / f"model-{i}.json").read_text()) for i in range(meta["workers"])]
        for worker_info in matched_workers:
            if worker_info["signature"] != train_sig:
                raise ValueError("Corrupt matched calibration manifest")
        workers = matched_workers

    def records():
        for row in shard_records(args.work):
            if row["signature"] != sig:
                raise ValueError("A generation shard contains a different model")
            if row["split"] == "train":
                initial_gaps.append(acoustic_gap(row))
                if matched:
                    continue
            yield row
        if matched:
            for row in shard_records(directory):
                if row["split"] != "train" or row["signature"] != train_sig:
                    raise ValueError("Matched calibration shards are train-only")
                yield row

    for row in records():
        i = row["trial"]
        key = row["split"], i
        if key in all_rows:
            raise ValueError("Duplicate or mismatched shard row")
        validate_generation_row(row, expanded=row["split"] == "val" or args.calibration == "matched")
        all_rows[key] = row
        lm = {}
        if row["split"] == "val":
            archived = archived_case(d, i)
            if (row["day"], row["bins"]) != (archived["day"], archived["bins"]):
                raise ValueError("Ledger metadata mismatch")
            lm.update(archived["lm"])
            row["surprisal"] = archived["surprisal"]
            # The archived C/F/bg values are authoritative on every shared path.
            # Keep a matched all-native control for the quantization boundary.
            lookup = {tuple(p): j for j, p in enumerate(archived["paths"])}
            for source in BASE:
                got = [row["paths"][j] for j in row["beam"][source]]
                wanted = [archived["paths"][j] for j in archived["beam"][source]]
                if got != wanted:
                    raise ValueError(f"Archived {source} paths changed")
                native_matches[source] += int(got[0] == row["paths"][row["beam"]["native" + source][0]])
            for text in set(row["texts"]).intersection(lm):
                if text:
                    if text not in cache:
                        raise ValueError("Missing shared W8 verification score")
                    shared_errors.append(abs(lm[text] - cache[text]["lp"]))
            native = row["lp"]
            row["native"] = {name: native[name] for name in ("C", "F", "bg")}
            for name in row["native"]:
                acoustic_deltas[name].extend(
                    abs(archived["lp"][name][lookup[tuple(p)]] - v)
                    for p, v in zip(row["paths"], native[name], strict=True)
                    if tuple(p) in lookup
                )
                native[name] = [
                    archived["lp"][name][lookup[tuple(p)]] if tuple(p) in lookup else v
                    for p, v in zip(row["paths"], native[name], strict=True)
                ]
        for text in row["texts"]:
            if text and text not in lm:
                if text not in cache:
                    raise ValueError("Missing period likelihood. Run --stage w8 on the full set of shards.")
                lm[text] = cache[text]["lp"]
        row["lm"] = lm
        if row["split"] == "train":
            t = next((row["texts"][j] for j in row["beam"]["C32"] if row["texts"][j]), None)
            row["surprisal"] = -lm[t] / len(t.split()) if t else 0.0
    train = [all_rows["train", i] for i in meta["calibration"]]
    val = [all_rows["val", i] for i in range(NUM_VAL)]
    if len(all_rows) != len(train) + NUM_VAL:
        raise ValueError("Unassigned rows in generation cache")
    if len(shared_errors) < 20022 or not np.isfinite(shared_errors).all() or max(shared_errors) > 1.0e-3:
        raise ValueError("W8 shared candidate parity failure")
    parity.update(shared_trial_texts=len(shared_errors), maximum_abs_nats=max(shared_errors))
    meta["native_control"] = {
        "common_paths": len(acoustic_deltas["C"]),
        "top_path_matches": dict(native_matches),
        "abs_nats_p50_p95_max": {k: np.percentile(v, [50, 95, 100]).tolist() for k, v in acoustic_deltas.items()},
    }
    meta.update(
        provenance=workers[0] | {"signature": sig, "calibration_signature": train_sig if matched else sig},
        greedy_checks=[w["greedy"] for w in workers],
        initial_median_gap=None if "inherited" in meta else float(np.median(initial_gaps)),
        w8=parity,
        sidecars={},
    )
    meta["artifact_sha256"] = artifact_hashes(args.work, args.wave4, matched=matched)
    proposed = read_repairs(args.extra_phoneme_json)
    if proposed and fingerprint(proposed) != meta["extra_proposals"]:
        raise ValueError("Generate neural and W8 scores for phoneme proposals before combining them")
    anchors = {}
    for paths, kind in ((args.extra_lm_json, "lm"), (args.extra_phoneme_json, "phone")):
        tables = []
        for path in paths:
            columns = load_sidecar(path, d, kind=kind)
            meta["sidecars"][path.name] = {
                "columns": {k: len(v) for k, v in columns.items()},
                "sha256": file_sha256(path),
            }
            if kind == "lm":
                anchors.update(columns)
            tables.extend(columns.values())
        if tables:
            attach_sidecars(train + val, tables, "extra_" + kind)
            miss = sidecar_missing_counts(train + val, "extra_" + kind)
            if miss["missing"]:
                print(
                    f"WARNING: incomplete extra_{kind} sidecar: missing {miss['missing']}/{miss['total']} "
                    f"candidate texts (train={miss['train_missing']}/{miss['train_total']}, "
                    f"val={miss['val_missing']}/{miss['val_total']}); restricted to complete pools only",
                    flush=True,
                )
    ctc_columns = load_ctc_columns(getattr(args, "extra_ctc_json", []), d, meta["sidecars"])
    if ctc_columns:
        meta["extra_ctc_coverage"] = attach_extra_ctc(train + val, ctc_columns, strict=True)
        clipped = {k: v["impossible"] for k, v in meta["extra_ctc_coverage"].items() if "impossible" in v}
        if clipped:
            print(f"Clipped impossible CTC paths: {clipped}", flush=True)
    cross_models = resolve_cross_family(getattr(args, "cross_family_models", None)) if args.cross_family else None
    if args.cross_family:
        meta["sidecars"]["cross_family"] = attach_cross_lm(
            train + val, args.work / "crosslm", anchors=anchors, models=cross_models
        )
    meta["complete_external"] = complete_external(train + val)
    meta["extra_ctc"] = extra_ctc_names(train + val)
    if getattr(args, "days39_44_adapt_json", None):
        adapt = load_days39_44_adapt(
            args.days39_44_adapt_json,
            val,
            arm_names=getattr(args, "days39_44_adapt_arms", DEFAULT_ADAPT_ARMS),
            cross_models=cross_models,
            w8_cache=cache,
        )
        meta["days39_44_adapt"] = adapt
        meta["sidecars"]["days39_44_adapt"] = {
            "filename": adapt["filename"],
            "sha256": adapt["sha256"],
            "target_days": adapt["target_days"],
            "arms": list(adapt["arms"]),
            "cross_lm_source": adapt["cross_lm_source"],
        }
    return meta, train, val


def teacher_agreement(row):
    """Sum reciprocal ranks from independent teachers, one vote per text and expert.

    Ranks come from the three original beam searches, before combining or
    shuffling candidates. A second tokenization never casts a second vote.
    """
    votes = Counter()
    for source in ("T32", "R32", "M32"):
        seen = set()
        for rank, j in enumerate(row["beam"][source], 1):
            text = row["texts"][j]
            if text and text not in seen:
                seen.add(text)
                votes[text] += 1.0 / rank
    return votes


def aligned_word_support(row, lp):
    """Average independent beam posteriors in C32 word and insertion slots."""
    beams, texts = row["beam"], row["texts"]
    anchor = next((texts[i] for i in beams["C32"] if texts[i]), "")
    words = anchor.split()
    slots = [Counter() for _ in range(2 * len(words) + 1)]
    aligned = {}
    for text in dict.fromkeys(texts):
        if not text:
            continue
        hyp = text.split()
        # Odd slots are words (None for deletion). Even slots are complete
        # insertion sequences, including the empty gap, at each boundary.
        values = [() if j % 2 == 0 else None for j in range(len(slots))]
        boundary = 0
        for i, j in aligned_indices(words, hyp):
            if i is None:
                values[2 * boundary] += (hyp[j],)
            else:
                values[2 * i + 1] = hyp[j] if j is not None else None
                boundary = i + 1
        aligned[text] = values
    count = 0
    for expert in ("C", "F", "T", "R", "M", *sorted(k for k in lp if k.startswith("X"))):
        source = {"C": "C32", "F": "F8"}.get(expert, expert + "32")
        scores = {}
        for idx in beams.get(source, ()):
            t = texts[idx]
            if t:
                scores[t] = max(scores.get(t, -math.inf), lp[expert][idx])
        if not scores:
            continue
        count += 1
        for t, prob in zip(scores, softmax(list(scores.values())), strict=True):
            for slot, value in zip(slots, aligned[t], strict=True):
                slot[value] += float(prob)
    return {
        t: sum(math.log(max(1e-4, slot[value] / count)) for slot, value in zip(slots, values, strict=True))
        for t, values in aligned.items()
    } if count else {t: 0.0 for t in aligned}


@dataclass
class RankData:
    """Two-stage ragged arrays. All path-level coefficients precede text pooling."""

    texts: list[list[str]]
    path0: np.ndarray
    path_x: np.ndarray
    other0: np.ndarray
    other_x: np.ndarray
    group_start: np.ndarray
    group: np.ndarray
    row_start: np.ndarray
    trial: np.ndarray

    def scores(self, weights, *, jacobian=False):
        path = self.path0 + np.einsum("ij,j->i", self.path_x, weights)
        peak = np.maximum.reduceat(path, self.group_start)
        best = np.minimum.reduceat(
            np.where(path == peak[self.group], np.arange(len(path)), len(path)), self.group_start
        )
        rel = np.exp(path - peak[self.group])
        denom = np.add.reduceat(rel, self.group_start)
        logits = peak + np.log(denom) + self.other0[best] + np.einsum("ij,j->i", self.other_x[best], weights)
        if not jacobian:
            return logits
        deriv = np.add.reduceat(rel[:, None] * self.path_x, self.group_start, axis=0)
        return logits, deriv / denom[:, None] + self.other_x[best]

    def probabilities(self, logits):
        shifted = logits - np.maximum.reduceat(logits, self.row_start)[self.trial]
        p = np.exp(shifted)
        return p / np.add.reduceat(p, self.row_start)[self.trial]

    def split(self, x):
        return np.split(x, self.row_start[1:])


def rank_data(rows, sources, names, meta, gate_threshold, *, shuffle=False, native=False, external=(),
              support_cache=None):
    """Features have no reference indices, ID-dependent values, edit counts or oracle signals."""
    prior = meta["prior_counts"]
    den = math.log(sum(prior.values()) + 0.1 * (1 + len(prior)))
    fields = [[], [], [], []]
    texts, starts, groups, trials, offsets = [], [], [], [], []
    gen = np.random.default_rng(SEED)
    for trial, row in enumerate(rows):
        lp = row["lp"] if not native else row["lp"] | row["native"]
        if "tokens" in names:
            lp = lp | {"tokens": list(map(len, row["paths"]))}
        votes = teacher_agreement(row) if "agreement" in names else None
        support = None
        if "word_support" in names:
            key = trial, native
            if support_cache is not None and key in support_cache:
                support = support_cache[key]
            else:
                support = aligned_word_support(row, lp)
                if support_cache is not None:
                    support_cache[key] = support
        by_text = {}
        for name in sources:
            for i in row["beam"][name]:
                t = row["texts"][i]
                if t:
                    by_text.setdefault(t, {}).setdefault(tuple(row["paths"][i]), i)
        span = row.get("span")
        masked = {}
        if span:
            a, b = (row["texts"][i] for i in span["indices"])
            value = 0.5 * np.clip(span["evidence"], -4.0, 4.0)
            masked = {a: value, b: -value}
        items = list(by_text.items())
        if shuffle:
            gen.shuffle(items)
        if not items:
            # Keep total failure as a single empty output in the denominator.
            items = [("", {})]
        texts.append([t for t, _ in items])
        offsets.append(len(starts))
        gate = float(expit((row["surprisal"] - gate_threshold) / 0.65))
        for t, token_ids in items:
            trials.append(trial)
            starts.append(len(groups))
            if not t:
                groups.append(len(starts) - 1)
                for dest, value in zip(fields, (0.0, [0.0] * len(names), 0.0, [0.0] * len(names)), strict=True):
                    dest.append(value)
                continue
            lm = row["lm"][t]
            words = t.split()
            uni = sum(math.log(prior.get(word, 0) + 0.1) - den for word in words)
            cross = {}
            if "cross" in row:
                fam, wordwise = row["cross"][t]
                cross["family"] = fam - lm
                cross["xgate"] = (1.0 - gate) * (fam - lm) + gate * (wordwise - lm)
            if "extra_lm" in names:
                cross["extra_lm"] = row["extra_lm"][t] - lm
            if "extra_phone" in names:
                cross["extra_phone"] = row["extra_phone"][t]
            if "extra_ctc" in row:
                for ctc_name, mapping in row["extra_ctc"].items():
                    if ctc_name in names:
                        cross[ctc_name] = mapping[t]
            # Fixed standalone sidecar contrasts are labeled exploratory and
            # require complete scores on their own pool, including both baselines.
            adjustment = 0.0
            if "lm" in external:
                adjustment += 0.20 * (row["extra_lm"][t] - lm)
            if "phone" in external:
                adjustment += 0.10 * row["extra_phone"][t]
            for i in token_ids.values():
                groups.append(len(starts) - 1)
                fields[0].append(0.75 * lp["C"][i] + 0.25 * lp["F"][i])
                fields[2].append(-0.22 * lp["bg"][i] + 0.60 * lm - len(words) + adjustment)
                fields[1].append([lp[n][i] if n in lp and not n.startswith("bg") else 0.0 for n in names])
                extras = {
                    "gate": gate * (uni - lm),
                    "agreement": votes[t] if votes is not None else 0.0,
                    "span": masked.get(t, 0.0),
                    "word_support": support[t] if support is not None else 0.0,
                    "words": len(words),
                    "qwen": lm,
                    **cross,
                    **{k: v[i] for k, v in row["ctc"].items()},
                }
                fields[3].append([-lp[n][i] if n.startswith("bg") else extras.get(n, 0.0) for n in names])
    return RankData(
        texts,
        *(np.asarray(field, dtype=np.float64) for field in fields),
        *map(np.asarray, (starts, groups, offsets, trials)),
    )


def listwise_objective(data, errors, active, scale, *, kl=0.04, l2=0.01):
    """Analytic gradient of train-only expected excess edits + KL(p || p_wave) + L2."""
    baseline = data.scores(np.zeros(len(scale)))
    risk = errors - np.minimum.reduceat(errors, data.row_start)[data.trial]
    factor = active.astype(float) / active.sum()

    def objective(z):
        logits, jac = data.scores(z / scale, jacobian=True)
        p = data.probabilities(logits)
        delta = logits - baseline
        term = risk + kl * delta
        centers = np.add.reduceat(p * term, data.row_start)
        current = np.logaddexp.reduceat(logits, data.row_start)
        old = np.logaddexp.reduceat(baseline, data.row_start)
        loss = np.dot(centers - kl * (current - old), factor) + 0.5 * l2 * np.dot(z, z)
        ds = factor[data.trial] * p * (term - centers[data.trial])
        grad = np.einsum("i,ij->j", ds, jac) / scale + l2 * z
        return loss, grad

    return objective


def _is_unfrozen_lm(names, unfreeze_lm=None):
    if unfreeze_lm is not None:
        return bool(unfreeze_lm)
    return "qwen" in names and (
        bool(set(names) & {"family", "xgate", "extra_lm"})
        or any(n.startswith(("X", "ctc_")) for n in names)
    )


def fit_weights(data, errors, active, names, *, close_weight=False, unfreeze_lm=None):
    if not active.any():
        raise ValueError("Empty calibration fold")
    zeros = np.zeros(len(names))
    base, dx = data.scores(zeros, jacobian=True)
    p = data.probabilities(base)
    center = np.add.reduceat(p[:, None] * dx, data.row_start, axis=0)
    var = np.add.reduceat(p[:, None] * (dx - center[data.trial]) ** 2, data.row_start, axis=0)
    scale = np.maximum(0.2, np.sqrt(var[active].mean(0)))
    sample_weights = active.astype(float)
    if close_weight:
        # The ablation doubles only *training* disagreements between the two
        # highest Wave 4 posterior candidates within a three-nat margin.
        for i, (s, e) in enumerate(zip(data.split(base), data.split(errors), strict=True)):
            if active[i] and len(s) >= 2:
                a, b = np.argsort(-s, kind="stable")[:2]
                if s[a] - s[b] <= 3.0 and e[a] != e[b]:
                    sample_weights[i] = 2.0
    objective = listwise_objective(data, errors, sample_weights, scale)
    unfrozen = _is_unfrozen_lm(names, unfreeze_lm)
    bounds = []
    for name, s in zip(names, scale, strict=True):
        lo, hi = {
            "gate": (0.0, 0.6),
            "xgate": (0.0, 1.6 if unfrozen else 0.6),
            "family": (0.0, 1.6 if unfrozen else 0.6),
            "extra_lm": (0.0, 1.6 if unfrozen else 0.6),
            "qwen": (-0.4, 1.6) if unfrozen else (-0.4, 0.4),
            # C/F are independent offsets from the Wave-4 KL/L2 anchor.
            "bg": (-0.22, 0.4),
            "C": (-0.75, 0.25),
            "F": (-0.25, 0.75),
            "tokens": (-1.0, 1.0),
            "words": (-3.0, 3.0) if unfrozen else (-2.0, 2.0),
        }.get(name, (0.0, 3.0) if name.startswith("ctc_") else (0.0, 1.0))
        if name.startswith("bg"):
            hi = 0.4
        bounds.append((lo * s, hi * s))
    result = minimize(
        objective,
        zeros,
        jac=True,
        bounds=bounds,
        method="L-BFGS-B",
        options={"maxiter": 150, "maxls": 40, "ftol": 1.0e-11},
    )
    if not np.isfinite(result.fun) or result.fun > objective(zeros)[0] + 1.0e-8:
        raise ValueError(f"Unstable listwise fit: {result.message}")
    return result.x / scale, {
        "objective": float(result.fun),
        "success": bool(result.success),
        "double_weight_trials": int((sample_weights == 2.0).sum()),
        "message": str(result.message),
        "scale": scale.tolist(),
    }


def fit_ranker(
    rows,
    meta,
    names,
    *,
    calibrate_mbr=True,
    sources=BASE,
    close_weight=False,
    max_dof=MAX_RANKER_DOF,
    unfreeze_lm=None,
):
    """Fit on disjoint /train lists only. Temperature and K use prompt-blocked cross-fitting."""
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("Only train calibration rows may enter a learned ranker")
    gated = bool(set(names) & {"gate", "xgate"})
    if len(names) + gated + (2 if calibrate_mbr else 0) > max_dof or len(names) != len(set(names)):
        raise ValueError(f"At most {max_dof} ranker parameters including MBR hyperparameters")
    ids = [r["trial"] for r in rows]
    if len(ids) != len(set(ids)) or sorted(ids) != sorted(meta["calibration"]):
        raise ValueError("Expected exactly the prompt-held calibration rows")
    labels = [meta["cal_labels"][str(i)] for i in ids]
    folds = np.array([int(fingerprint(text)[:12], 16) % 3 for text in labels])
    threshold = float(np.quantile([r["surprisal"] for r in rows], 0.875))
    data = rank_data(rows, sources, names, meta, threshold, shuffle=True)
    errors = np.array([word_errors(ref, t)[0] for ref, ts in zip(labels, data.texts, strict=True) for t in ts])
    unfrozen = _is_unfrozen_lm(names, unfreeze_lm)
    fit, diag = fit_weights(
        data, errors, np.ones(len(rows), dtype=bool), names, close_weight=close_weight, unfreeze_lm=unfrozen
    )
    model = {
        "names": list(names),
        "weights": fit.tolist(),
        "gate_threshold": threshold,
        "fit": diag,
        "tau": 1.0,
        "top_k": None,
        "close_weight": close_weight,
    }
    if sources != BASE:
        model["fit_sources"] = list(sources)
    if unfrozen:
        model["unfreeze_lm"] = True
    if calibrate_mbr:
        predictions = np.empty(len(errors))
        for fold in np.unique(folds):
            hold = folds == fold
            # Both feature scaling and the observable gate location exclude this fold.
            location = float(np.quantile([r["surprisal"] for r, use in zip(rows, hold, strict=True) if not use], 0.875))
            train_data = rank_data(rows, sources, names, meta, location, shuffle=True) if gated else data
            params, _ = fit_weights(
                train_data, errors, ~hold, names, close_weight=close_weight, unfreeze_lm=unfrozen
            )
            use = hold[data.trial]
            predictions[use] = train_data.scores(params)[use]
        options = [(t, k) for t in (1.0, 0.7, 1.3, 1.6, 2.0) for k in (None, 8, 16, 32)]
        totals = Counter({opt: 0 for opt in options})
        for ts, scores, err in zip(data.texts, data.split(predictions), data.split(errors), strict=True):
            dist = edit_matrix(ts)
            for option in options:
                winner = select_mbr(ts, scores, *option, distances=dist)
                totals[option] += int(err[winner])
        model["tau"], model["top_k"] = min(options, key=totals.get)
        model["train_oof_mbr_edits"] = min(totals.values())
        model["train_oof_map_edits"] = sum(
            int(e[s.argmax()]) for e, s in zip(data.split(errors), data.split(predictions), strict=True)
        )
    return model


@lru_cache(maxsize=16)
def day_draws(n_days):
    return np.random.default_rng(SEED).integers(n_days, size=(20000, n_days))


def paired(errors, baseline, days, words):
    """Cluster bootstrap on whole recording days. McNemar uses sentence correctness."""
    errors, baseline = np.asarray(errors), np.asarray(baseline)
    diff = errors - baseline
    wins = int(((errors == 0) & (baseline > 0)).sum())
    losses = int(((errors > 0) & (baseline == 0)).sum())
    labels, idx = np.unique(days, return_inverse=True)
    draws = day_draws(len(labels))
    per_day = np.bincount(idx, weights=diff)
    ref_n = np.bincount(idx, weights=words)
    boot = per_day[draws].sum(1)
    pp = 100 * boot / ref_n[draws].sum(1)
    return {
        "recording_days": len(labels),
        "delta_edits": int(diff.sum()),
        "delta_pp": 100 * int(diff.sum()) / int(sum(words)),
        "fixed_edits": int(-diff[diff < 0].sum()),
        "added_edits": int(diff[diff > 0].sum()),
        "improved_trials": int((diff < 0).sum()),
        "worsened_trials": int((diff > 0).sum()),
        "newly_exact": wins,
        "newly_wrong": losses,
        "mcnemar_p": float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0,
        "day_bootstrap_pp95": np.percentile(pp, [2.5, 97.5]).tolist(),
        "day_bootstrap_edits95": np.percentile(boot, [2.5, 97.5]).tolist(),
    }


def trial_strata(rows, seen_ids):
    day = np.array([r["day"] for r in rows])
    seen = np.isin(np.arange(len(day)), seen_ids)
    even = np.arange(len(day)) % 2 == 0
    high = np.array([r["surprisal"] > 8.5 for r in rows])
    return {
        "all": np.ones(len(rows), bool),
        "even": even,
        "odd": ~even,
        "seen_in_train": seen,
        "unseen_sentences": ~seen,
        "days_0_33": day < 34,
        "days_34_38": (day >= 34) & (day < 39),
        "days_39_44": day >= 39,
        "days_0_38": day < 39,
        "long": np.array([r["bins"] > 1500 for r in rows]),
        "high_surprisal": high,
        "ordinary_surprisal": ~high,
    }


@lru_cache(maxsize=500000)
def text_errors(ref, hyp):
    return editdistance.eval(ref.split(), hyp.split())


@lru_cache(maxsize=80000)
def alignment(ref, hyp):
    labels, ins = align_ref_words_full(ref, hyp)
    sd = Counter(x for _, x, _ in labels)
    return (sd["sub"], sd["del"], ins), labels


def report_arm(refs, predictions, pools, training_counts, masks, days, standards, a_pool):
    """Score only after selection. A reference never enters a proposal list."""
    if not len(predictions) == len(refs) == len(pools) or not all(
        pred in options for pred, options in zip(predictions, pools, strict=True)
    ):
        raise ValueError("Each trial requires a generated winner in its own pool")
    words, missing, oracle, sdi, novel = [], [], [], [], []
    added_pairs = omitted_pairs = expanded_trials = 0
    freq = {k: Counter() for k in ("unseen_0", "rare_1_4", "common")}
    for ref, pred, options, base in zip(refs, predictions, pools, a_pool, strict=True):
        ops, labels = alignment(ref, pred)
        words.append(len(labels))
        sdi.append(ops)
        novel.append(pred not in base)
        extra = set(options).difference(base)
        added_pairs += len(extra)
        omitted_pairs += len(set(base).difference(options))
        expanded_trials += int(bool(extra))
        lexicon = {word for t in options for word in t.split()}
        missing.append(sum(w not in lexicon for w, _, _ in labels))
        oracle.append(min(text_errors(ref, t) for t in options))
        for word, label, _ in labels:
            n = training_counts.get(word, 0)
            bucket = "unseen_0" if not n else "rare_1_4" if n < 5 else "common"
            freq[bucket][label] += 1
    words, missing, oracle, sdi, novel = map(np.asarray, (words, missing, oracle, sdi, novel))
    errors = sdi.sum(axis=1)
    if (errors < oracle).any():
        raise ValueError("Inconsistent oracle and alignment results")
    strata = {}
    days = np.asarray(days)
    for key, mask in masks.items():
        n = int(words[mask].sum())
        e, lower = int(errors[mask].sum()), int(oracle[mask].sum())
        strata[key] = {
            "trials": int(mask.sum()),
            "words": n,
            "edits": e,
            "wer_pct": 100 * e / n if n else None,
            "exact": int((errors[mask] == 0).sum()),
            "sdi": sdi[mask].sum(0).tolist(),
            "oracle": lower,
            "regret": e - lower,
            "missing": int(missing[mask].sum()),
            "missing_trials": int((missing[mask] > 0).sum()),
        }
        if key != "all" and n:
            # Restrict both members of each pair to the same subset before
            # resampling. Days without a trial in that stratum are excluded.
            strata[key]["paired"] = {
                name: paired(errors[mask], baseline[mask], days[mask], words[mask])
                for name, baseline in standards.items()
            }
    rates = {
        k: {
            "words": sum(v.values()),
            "substitutions": v["sub"],
            "deletions": v["del"],
            "sd_pct": 100 * (v["sub"] + v["del"]) / max(1, sum(v.values())),
        }
        for k, v in freq.items()
    }
    comp = {k: paired(errors, other, days, words) for k, other in standards.items()}
    delta = errors - standards["C32_MBR"]
    gains = {}
    for key, idx in (("novel", novel), ("in_A", ~novel)):
        change = delta[idx]
        gains[key] = {
            "trials": int(idx.sum()),
            "improved": int((change < 0).sum()),
            "worsened": int((change > 0).sum()),
            "delta_edits": int(change.sum()),
            "saved": int(-change[change < 0].sum()),
            "added": int(change[change > 0].sum()),
        }
    passes = all(delta[masks[k]].sum() < 0 for k in ("even", "odd", "unseen_sentences"))
    hold = all(delta[masks[k]].sum() <= 0 for k in ("days_0_38", "days_39_44"))
    return {
        "strata": strata,
        "frequencies": rates,
        "paired": comp,
        "novel_vs_A": gains,
        "proposals_vs_A": {
            "added_pairs": added_pairs,
            "omitted_pairs": omitted_pairs,
            "trials_with_new_text": expanded_trials,
        },
        "promotion": bool(passes),
        "era_noninferior": bool(hold),
        "pairs": sum(map(len, pools)),
        "edits_by_trial": errors.tolist(),
        "oracle_by_trial": oracle.tolist(),
    }


def _assemble_multi_teacher(primary_teachers, extra_all, extra_core, extra_bgs, tail, optional=(), *, max_dof=MAX_RANKER_DOF):
    """Include every extra teacher (and bgX* when within the regularized DOF cap)."""
    try:
        return _cap_features((*primary_teachers, *extra_all, *tail), optional, max_dof=max_dof)
    except ValueError:
        return _cap_features((*primary_teachers, *extra_core, *tail), (*extra_bgs, *optional), max_dof=max_dof)


def fit_catalog(train, meta, *, gate_b=False, word_support=False, expanded_fit=False):
    """Predeclared fits on the same generated calibration pool. No validation IDs."""
    models = {"A": {"names": [], "weights": [], "gate_threshold": 0.0, "tau": 1.0, "top_k": None}}
    lp0 = train[0]["lp"]
    extra = tuple(sorted((k for k in lp0 if k.startswith("X")), key=_extra_sort_key))
    extra_bgs = tuple("bg" + x for x in extra if ("bg" + x) in lp0)
    extra_all = tuple(f for x in extra for f in ((x, "bg" + x) if ("bg" + x) in lp0 else (x,)))
    experts = ("T", "R", "M", *extra)
    base = ("T", "bgT", "R", "bgR", "M", "bgM")
    specs = {name: ((name, "bg" + name) if ("bg" + name) in lp0 else (name,)) for name in experts}
    specs.update(
        TM=("T", "bgT", "M", "bgM"),
        TR=("T", "bgT", "R", "bgR"),
        RM=("R", "bgR", "M", "bgM"),
        TRM=base,
        L12=("L12",),
        L6=("L6",),
        aux=("aux",),
        ctc=("L12", "L6", "aux"),
        gate=("gate",),
        span=("span",),
        TRMctc=base + ("L12", "L6", "aux"),
        TRMspan=base + ("L12", "L6", "span"),
        TRMgate=base + ("L12", "L6", "gate"),
        calibrated=("T", "bgT", "R", "M", "L12", "L6", "gate", "words", "qwen"),
    )
    specs["mixture"] = ("C", "F", "T", "bgT", "R", "M", "L12", "L6", "gate")
    if {"T32", "R32", "M32"}.issubset(train[0]["beam"]):
        specs["agreement"] = ("agreement",)
        gate = "xgate" if "cross" in train[0] else "gate"
        specs["consensus"] = ("T", "bgT", "R", "M", "L6", "agreement", "tokens", "words", gate)
    if "cross" in train[0]:
        specs.update(
            family=("family",),
            xgate=("xgate",),
            TRMfamily=base + ("L12", "L6", "family"),
            TRMxgate=base + ("L12", "L6", "xgate"),
            mixgate=("C", "F", "T", "bgT", "R", "M", "L12", "L6", "xgate"),
            family_scaled=base + ("L12", "L6", "family", "qwen", "words"),
        )
    if extra:
        # Include ALL X0..X{k-1} teachers (+ bgX* when present); cleanly allow dropping dead M/bgM.
        specs["extra"] = _assemble_multi_teacher(
            ("T", "bgT", "R", "bgR"), extra_all, extra, extra_bgs, ("L12", "L6"), ("M", "bgM")
        )
        specs["extra_nom"] = _assemble_multi_teacher(
            ("T", "bgT", "R", "bgR"), extra_all, extra, extra_bgs, ("L12", "L6")
        )
        if "cross" in train[0]:
            specs["extra_gate"] = _assemble_multi_teacher(
                ("T", "bgT", "R"), extra_all, extra, extra_bgs, ("L12", "L6", "xgate"), ("M",)
            )
            specs["extra_family"] = _assemble_multi_teacher(
                ("T", "bgT", "R"), extra_all, extra, extra_bgs, ("L12", "L6", "family")
            )
            specs["extra_scaled"] = _assemble_multi_teacher(
                ("T", "bgT", "R"), extra_all, extra, extra_bgs, ("family", "qwen", "words"), ("L12", "L6")
            )
        else:
            specs["extra_scaled"] = _assemble_multi_teacher(
                ("T", "bgT", "R"), extra_all, extra, extra_bgs, ("qwen", "words"), ("L12", "L6")
            )
    complete = tuple(meta.get("complete_external", ()))
    extra_ctc = extra_ctc_names(train)
    if extra_ctc:
        specs["extra_ctc"] = _cap_features(extra_ctc)
    if complete or extra_ctc or (extra and "cross" in train[0]):
        if complete and not extra_ctc and len(extra) <= 1 and "cross" not in train[0]:
            specs["integrated"] = ("T", "bgT", "R", "M", "L6", *extra_all, *complete)
        else:
            lm_feat = ("family",) if "cross" in train[0] and "extra_lm" not in complete else ()
            specs["integrated"] = _assemble_multi_teacher(
                ("T", "bgT"),
                extra_all,
                extra,
                extra_bgs,
                (*complete, *extra_ctc, *lm_feat),
                ("R", "L6", *(() if extra or extra_ctc else ("M",))),
            )
        lm_scaled = ("family",) if "cross" in train[0] else ()
        specs["integrated_scaled"] = _assemble_multi_teacher(
            ("T", "bgT"),
            extra_all,
            extra,
            extra_bgs,
            (*complete, *extra_ctc, *lm_scaled, "qwen", "words"),
            ("R", "L6"),
        )
    specs["close"] = specs["calibrated"]
    gate_specs = {}
    fit_sources = BASE
    if gate_b or word_support or expanded_fit:
        if expanded_fit:
            fit_sources = (*BASE, "T32", *(x + "32" for x in extra))
            if any(set(fit_sources) - row["beam"].keys() for row in train):
                raise ValueError("Expanded fitting requires matched T32 and all X*32 training proposals")
        if any(row["split"] != "train" for row in train):
            raise ValueError("Gate B requires train calibration rows")
        folds = {int(fingerprint(meta["cal_labels"][str(row["trial"])])[:12], 16) % 3 for row in train}
        if len(folds) != 3:
            raise ValueError("Gate B requires three nonempty prompt-disjoint training folds")
        lm = ("family", "qwen", "words") if "cross" in train[0] else ("qwen", "words")
        core = ("C", "F", "bg", "T", "bgT")
        if "cross" in train[0]:
            gate_specs["family_unpinned"] = _assemble_multi_teacher(
                core, extra_all, extra, extra_bgs, lm, ("R", "bgR", "M", "bgM", "L12", "L6")
            )
        # Reserve a slot even when support is disabled so both fits have
        # exactly the same other features and tie-breaking prefers the simpler fit.
        integrated = _assemble_multi_teacher(
            core, extra_all, extra, extra_bgs, (*complete, *extra_ctc, *lm),
            ("R", "L6"), max_dof=MAX_RANKER_DOF - 1,
        )
        gate_specs["integrated_unpinned"] = integrated
        if word_support:
            gate_specs["integrated_unpinned_ws"] = (*integrated, "word_support")
        specs.update(gate_specs)
    for name, features in specs.items():
        sources = fit_sources if name in gate_specs else BASE
        model = fit_ranker(train, meta, features, close_weight=name == "close", sources=sources)
        if name in gate_specs:
            offsets = dict(zip(model["names"], model["weights"], strict=True))
            model["effective_cf"] = {key: weight + offsets[key] for key, weight in VIEWS.items()}
        models[name] = model
        print(
            "train",
            name,
            "OOF MAP/MBR",
            model["train_oof_map_edits"],
            model["train_oof_mbr_edits"],
            "tau/K",
            model["tau"],
            model["top_k"],
            flush=True,
        )
    primary = min(specs, key=lambda name: (models[name]["train_oof_mbr_edits"], len(specs[name])))
    return models, primary


def select_pool(train, meta, models, primary):
    """Compare generators on prompt-held training trials with their own fold's scorer.

    Refit each fold on the same training sources used to choose the scorer.
    Legacy models use C32 + F8 even when the evaluated generator is larger.
    """
    if any(row["split"] != "train" for row in train):
        raise ValueError("Generator selection requires training lists")
    labels = [meta["cal_labels"][str(row["trial"])] for row in train]
    folds = np.array([int(fingerprint(text)[:12], 16) % 3 for text in labels])
    extras = tuple(sorted((k for k in train[0]["beam"] if k.startswith("X")), key=_extra_sort_key))
    options = {
        "C32+F8": BASE,
        "E": ("E",),
        "C32+F8+E": (*BASE, "E"),
        "C32+F8+T32": (*BASE, "T32"),
        "C32+F8+R32": (*BASE, "R32"),
        "C32+F8+M32": (*BASE, "M32"),
        "C32+F8+F32": (*BASE, "F32"),
        **{"C32+F8+" + key: (*BASE, key) for key in extras},
        **({"C32+F8+T32+" + "+".join(extras): (*BASE, "T32", *extras)} if extras else {}),
        "union": (*BASE, "F32", "T32", "R32", "M32", "E", *extras),
    }
    options = {key: v for key, v in options.items() if all(k in train[0]["beam"] for k in v)}
    totals = {key: {"MAP": 0, "MBR": 0, "oracle": 0} for key in options}
    totals["Wave4"] = {"MAP": 0, "MBR": 0, "oracle": 0}
    fitted = models[primary]
    names = fitted["names"]
    for f in np.unique(folds):
        hold = folds == f
        threshold = float(np.quantile([row["surprisal"] for row, h in zip(train, hold, strict=True) if not h], 0.875))
        data = rank_data(train, fitted.get("fit_sources", BASE), names, meta, threshold, shuffle=True)
        errors = np.array([text_errors(ref, t) for ref, ts in zip(labels, data.texts, strict=True) for t in ts])
        weights, _ = fit_weights(
            data,
            errors,
            ~hold,
            names,
            close_weight=fitted.get("close_weight", False),
            unfreeze_lm=fitted.get("unfreeze_lm"),
        )
        rule = fitted | {"weights": weights.tolist(), "gate_threshold": threshold}
        evaluation = PoolEvaluator([row for row, h in zip(train, hold, strict=True) if h], meta)
        refs = [ref for ref, h in zip(labels, hold, strict=True) if h]
        for key, sources in {**options, "Wave4": BASE}.items():
            pool, predictions = evaluation.predict(sources, models["A"] if key == "Wave4" else rule)
            for method, choices in predictions.items():
                totals[key][method] += sum(text_errors(ref, t) for ref, t in zip(refs, choices, strict=True))
            totals[key]["oracle"] += sum(
                min(text_errors(ref, t) for t in ts) for ref, ts in zip(refs, pool, strict=True)
            )
    # The fixed archived rule wins exact ties, followed by the smaller, earlier pool.
    chosen = min(["Wave4", *options], key=lambda key: totals[key]["MBR"])
    print("Out-of-fold training generator selection", chosen, totals, flush=True)
    return {
        "selected": chosen,
        "rule": "A" if chosen == "Wave4" else primary,
        "sources": options.get(chosen, BASE),
        "totals": totals,
        "words": sum(len(ref.split()) for ref in labels),
    }


def experiment_plan(rows, models, primary):
    """Construct proposals from available sources only, frozen independently of validation errors."""
    plans = {"A": (BASE, "A"), "native.archive": (BASE, "A"), "native.fresh": (("nativeC32", "nativeF8"), "A")}
    extras = sorted((n for n in models if n.startswith("X")), key=_extra_sort_key)
    for expert in ("T", "M", "R", "TM", "TR", "RM", "TRM", *extras):
        additional = (expert + "32",) if expert.startswith("X") else tuple(k + "32" for k in expert)
        plans["B." + expert] = BASE, expert
        plans["C." + expert] = BASE + additional, "A"
        plans["D." + expert] = BASE + additional, expert
        synch = "E" if expert == "TRM" else "E" + expert
        if synch in rows[0]["beam"]:
            plans["E." + expert] = (synch,), expert
            plans["A+E." + expert] = BASE + (synch,), expert
    for k in ("L12", "L6", "aux", "ctc", "gate", "span", "TRMctc", "TRMgate", "TRMspan", "calibrated"):
        plans["B." + k] = BASE, k
    for name in (
        "close",
        "mixture",
        "agreement",
        "consensus",
        "family",
        "xgate",
        "TRMfamily",
        "TRMxgate",
        "mixgate",
        "family_scaled",
        "extra_nom",
        "extra_gate",
        "extra_family",
        "extra_scaled",
        "extra_ctc",
        "integrated_scaled",
    ):
        if name in models:
            plans["B." + name] = BASE, name
    for name in ("C64", "C128", "F32"):
        plans["wide." + name] = (name, "F8" if name != "F32" else "C32"), "A"
        plans["A+" + name] = BASE + (name,), "A"
    plans["E.calibrated"] = ("E",), "calibrated"
    plans["E.ctc"] = ("E",), "TRMctc"
    plans["E.gate"] = ("E",), "TRMgate"
    plans["A+E.gate"] = BASE + ("E",), "TRMgate"
    plans["primary"] = BASE, primary
    plans["primary.E"] = ("E",), primary
    plans["primary.A+E"] = BASE + ("E",), primary
    for name in ("B.T", "D.T", "B.TRM", "D.TRM", "E.TRM", "primary.A+E"):
        if name in plans:
            plans["native." + name] = plans[name]
    added = ("F32", "T32", "R32", "M32", "E", *(n + "32" for n in extras))
    if any(row["beam"].get("repair") for row in rows):
        added += ("repair",)
    plans["union"] = BASE + added, primary
    plans["union.ctc"] = BASE + added, "TRMctc"
    if "family_scaled" in models:
        plans["union.family_scaled"] = BASE + added, "family_scaled"
    if "integrated" in models:
        plans["B.integrated"] = BASE, "integrated"
        plans["union.integrated"] = BASE + added, "integrated"
    if "integrated_scaled" in models:
        plans["union.integrated_scaled"] = BASE + added, "integrated_scaled"
    for name in ("family_unpinned", "integrated_unpinned", "integrated_unpinned_ws"):
        if name in models:
            plans["B." + name] = BASE, name
            plans["union." + name] = BASE + added, name
            if "fit_sources" in models[name]:
                plans["matched." + name] = tuple(models[name]["fit_sources"]), name
    if "TRMxgate" in models:
        plans["D.TRMxgate"] = plans["D.TRM"][0], "TRMxgate"
        plans["E.TRMxgate"] = ("E",), "TRMxgate"
        plans["union.TRMxgate"] = BASE + added, "TRMxgate"
    if extras:
        plans["union.extra"] = BASE + added, "extra"
        for name in ("extra_nom", "extra_gate", "extra_family", "extra_scaled"):
            if name in models:
                plans["union." + name] = BASE + added, name
    for k in added:
        plans["without." + k] = BASE + tuple(x for x in added if x != k), primary
    return plans


class PoolEvaluator:
    """Cache distances by trial, never use labels for selection, never reward duplicate beams."""

    def __init__(self, rows, meta):
        self.rows = rows
        self.meta = meta
        self.vocab = []
        self.matrices = []
        # Expert evidence is independent of which candidate pool is evaluated.
        self.support_cache = {}
        for row in rows:
            texts = list(dict.fromkeys(row["texts"] + [""]))
            self.vocab.append({t: j for j, t in enumerate(texts)})
            self.matrices.append(edit_matrix(texts))

    def predict(self, sources, model, *, native=False, external=()):
        data = rank_data(
            self.rows,
            sources,
            model["names"],
            self.meta,
            model["gate_threshold"],
            shuffle=bool(model["names"]),
            native=native,
            external=external,
            support_cache=self.support_cache,
        )
        raw = data.scores(model["weights"])
        if not np.isfinite(raw).all():
            raise ValueError("Missing or invalid score in evaluation")
        map_text, mbr_text = [], []
        for i, (ts, s) in enumerate(zip(data.texts, data.split(raw), strict=True)):
            map_text.append(ts[int(s.argmax())])
            ids = [self.vocab[i][t] for t in ts]
            distances = self.matrices[i][np.ix_(ids, ids)]
            winner = select_mbr(ts, s, model["tau"], model["top_k"], distances=distances)
            mbr_text.append(ts[winner])
        return data.texts, {"MAP": map_text, "MBR": mbr_text}


def observable_diagnostics(train, val):
    def summary(rows):
        margins = []
        for row in rows:
            groups = sorted(pooled(row, BASE), key=lambda g: -g.acoustic)
            if len(groups) > 1:
                margins.append(groups[0].acoustic - groups[1].acoustic)
        probes = [row["span"] for row in rows if row["span"]]
        return {
            "trials": len(rows),
            "compression": dict(Counter(n for r in rows for n in r["compressed"])),
            "margin_p10_50_90": np.percentile(margins, [10, 50, 90]).tolist() if margins else [],
            "surprisal_p10_50_90": np.percentile([r["surprisal"] for r in rows], [10, 50, 90]).tolist(),
            "span": {
                "n": len(probes),
                "median_masked_bins": float(np.median([p["masked_bins"] for p in probes])),
                "mean_control_minus_masked": float(np.mean([p["evidence"] for p in probes])),
            }
            if probes
            else {"n": 0},
        }

    timing = {k: np.percentile([1000 * r["timing"][k] for r in val], [50, 95]).tolist() for k in val[0]["timing"]}
    return {"train": summary(train), "val": summary(val), "decoder_ms_p50_p95": timing}


def adapt_arm_plans(meta, models):
    """Describe separate days 39-44 adapted reporting rows (never modifying days 0-38)."""
    adapt = meta.get("days39_44_adapt")
    if not adapt:
        return {}
    plans = {}
    for arm_name, arm_rows in adapt["arms"].items():
        plans[f"adapt.{arm_name}.A"] = {
            "arm": arm_name,
            "rule": "A",
            "base_arm": "A",
            "target_days": list(adapt["target_days"]),
        }
        if "family" in models and arm_rows and all("cross" in r for r in arm_rows):
            plans[f"adapt.{arm_name}.family"] = {
                "arm": arm_name,
                "rule": "family",
                "base_arm": "B.family",
                "target_days": list(adapt["target_days"]),
            }
    return plans


def results_for_arms(meta, rows, refs, control, models, primary, plans):
    """Return reports and an opaque, per-trial candidate key for each decision."""
    masks = trial_strata(rows, meta["seen_ids"])
    days = np.array([row["day"] for row in rows])
    standards = {
        k: np.array([text_errors(ref, t) for ref, t in zip(refs, choices, strict=True)])
        for k, (choices, _) in control.items()
        if k in ("C16_MAP", "C32_MBR")
    }
    out, keys = {}, [{} for _ in refs]
    a_pool = control["C32_MBR"][1]

    def save(name, choices, pools):
        result = report_arm(refs, choices, pools, meta["train_counts"], masks, days, standards, a_pool)
        result["selected"] = []
        for i, text in enumerate(choices):
            key = fingerprint((i, text))[:16]
            if keys[i].setdefault(key, text) != text:
                raise RuntimeError("Nonunique per-trial candidate key")
            result["selected"].append(key)
        out[name] = result
        a = result["strata"]["all"]
        print(name, a["edits"], "oracle", a["oracle"], "regret", a["regret"], flush=True)

    for name, (pred, pool) in control.items():
        save("archive." + name, pred, pool)
    evals = PoolEvaluator(rows, meta)
    base_decisions = {}
    for key, (sources, rule) in plans.items():
        sidecars = key.split(".")[1].split("+") if key.startswith("sidecar.") else ()
        pool, pred = evals.predict(sources, models[rule], native=key.startswith("native."), external=sidecars)
        if key in ("A", "B.family"):
            base_decisions[key] = (pool, pred)
        for label, choices in pred.items():
            if key == "A" and choices != control["C32_" + label][0]:
                raise ValueError(f"Ragged scorer does not reproduce Wave 4 {label}")
            save(key + "." + label, choices, pool)

    if adapt := meta.get("days39_44_adapt"):
        adapt_plans = adapt_arm_plans(meta, models)
        row_index = {row["trial"]: pos for pos, row in enumerate(rows)}
        for arm_key, spec in adapt_plans.items():
            arm_rows = adapt["arms"][spec["arm"]]
            target_pos = {row_index[r["trial"]]: idx for idx, r in enumerate(arm_rows)}
            arm_eval = PoolEvaluator(arm_rows, meta)
            arm_pool, arm_pred = arm_eval.predict(BASE, models[spec["rule"]])
            base_pool, base_pred = base_decisions[spec["base_arm"]]
            full_pool = [arm_pool[target_pos[pos]] if pos in target_pos else base_pool[pos] for pos in range(len(rows))]
            for label in ("MAP", "MBR"):
                full_choices = [
                    arm_pred[label][target_pos[pos]] if pos in target_pos else base_pred[label][pos]
                    for pos in range(len(rows))
                ]
                # Enforce zero cross-day leakage: every non-target (days 0-38) decision must stay identical.
                if any(
                    full_choices[pos] != base_pred[label][pos]
                    for pos in range(len(rows))
                    if pos not in target_pos
                ):
                    raise ValueError(f"Cross-day leakage detected in {arm_key}.{label}")
                save(f"{arm_key}.{label}", full_choices, full_pool)

    day_columns = [r["day"] for r in rows]
    for k, result in out.items():
        prefix, label = k.rsplit(".", 1)
        if prefix.startswith("without."):
            full = out["union." + label]
            delta = np.asarray(result["edits_by_trial"]) - np.asarray(full["edits_by_trial"])
            name = prefix.split(".", 1)[1]
            result["change_from_removal"] = {
                "generator": name,
                "delta": int(delta.sum()),
                "unseen": int(delta[masks["unseen_sentences"]].sum()),
                "oracle_delta": result["strata"]["all"]["oracle"] - full["strata"]["all"]["oracle"],
            }
    return {
        "arms": out,
        "selected_texts": keys,
        "metadata": {
            "days": day_columns,
            "bins": [r["bins"] for r in rows],
            "seen_ids": meta["seen_ids"],
            "high_surprisal": np.flatnonzero(masks["high_surprisal"]).tolist(),
            "words": [len(t.split()) for t in refs],
        },
    }


def config_for_sidecars(rows, plans, primary):
    """Attach exploratory fixed-weight terms only to pools with complete coverage."""
    kinds = [k for k in ("extra_lm", "extra_phone") if k in rows[0]]
    report = {}
    if not kinds:
        return report
    for pool in ("A", "union"):
        sources = plans[pool][0]
        complete = []
        eligible = [
            {row["texts"][j] for source in sources for j in row["beam"][source] if row["texts"][j]} for row in rows
        ]
        total = sum(map(len, eligible))
        for kind in kinds:
            hits = sum(len(texts.intersection(row[kind])) for row, texts in zip(rows, eligible, strict=True))
            report[f"{pool}.{kind}"] = {"scored": hits, "required": total}
            if hits == total:
                complete.append(kind.removeprefix("extra_"))
        for label in complete + ["+".join(complete)] if len(complete) > 1 else complete:
            if primary != "integrated":
                plans[f"sidecar.{label}.{pool}"] = sources, primary
            if pool == "A":
                plans[f"sidecar.{label}.baseline"] = sources, "A"
            elif primary == "integrated":
                plans[f"sidecar.{label}.union"] = sources, "A"
    return report


def verify_results(args):
    """Independently verify every saved decision and oracle against the proposed texts.

    No scorer or optimizer is called. Both archive controls are rederived directly
    from the original Wave 4 file, independently of the neural generation shards.
    """
    d = wave4(args.wave4)
    checks, archive = replay(d)
    ledger = json.loads((args.out / "phase0_ledger.json").read_text())
    frozen = json.loads((args.work / "frozen.json").read_text())
    if (
        ledger.get("val_only") is not True
        or ledger["cohort"]["split"] != "val"
        or checks != ledger["replay"]
        or ledger["frozen_sha256"] != fingerprint(frozen)
    ):
        raise ValueError("Run lock, replay or frozen configuration mismatch")
    for name, value in frozen.items():
        if (ledger["calibration"] if name == "split_sha256" else ledger)[name] != value:
            raise ValueError(f"Result differs from frozen {name}")
    if "artifact_sha256" in frozen:
        hashes = artifact_hashes(args.work, args.wave4, matched="matched/profile.json" in frozen["artifact_sha256"])
        if hashes != frozen["artifact_sha256"]:
            raise ValueError("An input artifact changed since the training-only fit")
    for path in [
        *getattr(args, "extra_lm_json", []),
        *getattr(args, "extra_phoneme_json", []),
    ]:
        if file_sha256(path) != frozen["sidecars"].get(path.name, {}).get("sha256"):
            raise ValueError(f"External score ledger changed: {path.name}")
    for _, path, key in ctc_sources(getattr(args, "extra_ctc_json", [])):
        if file_sha256(path) != frozen["sidecars"].get(key, {}).get("sha256"):
            raise ValueError(f"External CTC ledger changed: {key}")
    adapt_raw = None
    if adapt_arms := frozen.get("adapt_arms"):
        adapt_path = getattr(args, "days39_44_adapt_json", None)
        adapt_meta = frozen.get("sidecars", {}).get("days39_44_adapt")
        if adapt_path is None or not adapt_meta or file_sha256(adapt_path) != adapt_meta.get("sha256"):
            raise ValueError("Days 39-44 adapt JSON missing or changed after fitting")
        adapt_raw = json.loads(adapt_path.read_text())
        if adapt_raw.get("val_only") is not True:
            raise ValueError("Expected validation-only days 39-44 adapt JSON")
    if cross := frozen.get("sidecars", {}).get("cross_family"):
        for lm in cross["models"].values():
            if file_sha256(args.work / "crosslm" / lm["filename"]) != lm["sha256"]:
                raise ValueError("Cross-family scores changed after fitting")
    rows = {}
    for row in shard_records(args.work):
        if row["split"] == "val":
            if row["trial"] in rows or row["signature"] != frozen["generator_sha256"]:
                raise ValueError("Invalid validation journal")
            rows[row["trial"]] = row
    if set(rows) != set(range(NUM_VAL)):
        raise ValueError("Missing validation trials")
    refs = [r["text"][0] for r in d["ledger"]["trials"]]
    words = [len(ref.split()) for ref in refs]
    if words != ledger["metadata"]["words"] or sum(words) != 4675:
        raise ValueError("Unexpected validation denominator")
    masks = {"all": np.ones(NUM_VAL, dtype=bool)}
    if "artifact_sha256" in frozen:
        cohort_info = json.loads((args.work / "cohort.json").read_text())
        raw = [archived_case(d, i) for i in range(NUM_VAL)]
        masks = trial_strata(raw, cohort_info["seen_ids"])
        if (
            ledger["metadata"]["days"] != [r["day"] for r in raw]
            or ledger["metadata"]["bins"] != [r["bins"] for r in raw]
            or ledger["metadata"]["seen_ids"] != cohort_info["seen_ids"]
            or ledger["metadata"]["high_surprisal"] != np.flatnonzero(masks["high_surprisal"]).tolist()
        ):
            raise ValueError("Validation strata changed after fitting")
    expected = {"archive." + arm for arm in archive}
    expected.update(f"{k}.{m}" for k in frozen["plans"] for m in ("MAP", "MBR"))
    if adapt_arms:
        expected.update(f"{k}.{m}" for k in adapt_arms for m in ("MAP", "MBR"))
    if set(ledger["arms"]) != expected:
        raise ValueError("One or more frozen arms were skipped or added")
    for name, arm in ledger["arms"].items():
        selections = [lookup[k] for lookup, k in zip(ledger["selected_texts"], arm["selected"], strict=True)]
        if name.startswith("archive."):
            wanted, pools = archive[name.removeprefix("archive.")]
            if wanted != selections:
                raise ValueError(f"Changed archive choices in {name}")
        elif adapt_arms and name.rsplit(".", 1)[0] in adapt_arms:
            spec = adapt_arms[name.rsplit(".", 1)[0]]
            base_sources = frozen["plans"][spec["base_arm"]][0]
            entries = {int(k): v for k, v in adapt_raw["arms"][spec["arm"]].items()}
            pools = []
            for i in range(NUM_VAL):
                if i in entries:
                    entry = entries[i]
                    texts = [normalize(t) for t in entry["texts"]]
                    pool = {
                        texts[j]
                        for bkey in ("beam_C32", "beam_F8")
                        for j in entry[bkey]
                        if texts[j]
                    } or {""}
                else:
                    pool = {
                        rows[i]["texts"][j]
                        for source in base_sources
                        for j in rows[i]["beam"][source]
                        if rows[i]["texts"][j]
                    } or {""}
                pools.append(pool)
        else:
            sources = frozen["plans"][name.rsplit(".", 1)[0]][0]
            pools = [
                {rows[i]["texts"][j] for source in sources for j in rows[i]["beam"][source] if rows[i]["texts"][j]}
                or {""}
                for i in range(NUM_VAL)
            ]
        for i, (ref, choice, pool) in enumerate(zip(refs, selections, pools, strict=True)):
            if choice not in pool or fingerprint((i, choice))[:16] != arm["selected"][i]:
                raise ValueError(f"{name} winner was not proposed for trial {i}")
            if word_errors(ref, choice)[0] != arm["edits_by_trial"][i]:
                raise ValueError(f"{name} edit count changed on trial {i}")
            if min(text_errors(ref, text) for text in pool) != arm["oracle_by_trial"][i]:
                raise ValueError(f"{name} oracle changed on trial {i}")
        stats = arm["strata"]["all"]
        if (
            sum(arm["edits_by_trial"]) != stats["edits"]
            or sum(arm["oracle_by_trial"]) != stats["oracle"]
            or sum(stats["sdi"]) != stats["edits"]
            or stats["edits"] - stats["oracle"] != stats["regret"]
            or not math.isclose(100.0 * stats["edits"] / sum(words), stats["wer_pct"])
            or sum(map(len, pools)) != arm["pairs"]
        ):
            raise ValueError(f"Inconsistent summaries in {name}")
        errors = np.asarray(arm["edits_by_trial"])
        oracle = np.asarray(arm["oracle_by_trial"])
        if set(arm["strata"]) != set(masks):
            raise ValueError(f"Missing or unexpected stratum in {name}")
        for group, mask in masks.items():
            if group == "all":
                continue
            subtotal = arm["strata"][group]
            n_words = int(np.asarray(words)[mask].sum())
            if (
                subtotal["words"] != n_words
                or subtotal["trials"] != mask.sum()
                or subtotal["edits"] != errors[mask].sum()
                or subtotal["oracle"] != oracle[mask].sum()
                or subtotal["regret"] != (errors - oracle)[mask].sum()
                or sum(subtotal["sdi"]) != subtotal["edits"]
                or subtotal["exact"] != (errors[mask] == 0).sum()
                or (n_words and not math.isclose(100.0 * subtotal["edits"] / n_words, subtotal["wer_pct"]))
            ):
                raise ValueError(f"Inconsistent {group} totals for {name}")
        if name == "selected.MBR":
            for group, mask in masks.items():
                if not mask.any():
                    continue
                compared = arm["paired"] if group == "all" else arm["strata"][group]["paired"]
                for key in ("C16_MAP", "C32_MBR"):
                    baseline = np.asarray(ledger["arms"]["archive." + key]["edits_by_trial"])
                    recalc = paired(
                        errors[mask],
                        baseline[mask],
                        np.asarray(ledger["metadata"]["days"])[mask],
                        np.asarray(words)[mask],
                    )
                    if any(not np.allclose(v, compared[key][k], atol=1e-11, rtol=1e-11) for k, v in recalc.items()):
                        raise ValueError(f"Inconsistent {group} paired comparison to {key}")
    if (args.out / "summary.md").read_text() != format_summary(ledger):
        raise ValueError("Markdown does not match the ledger")
    print(
        f"Verified {len(expected)} arms × {NUM_VAL} saved decisions, 4,675 words. "
        f"Ledger SHA-256 {file_sha256(args.out / 'phase0_ledger.json')}",
        flush=True,
    )


def format_summary(ledger):
    arms = ledger["arms"]
    primary = ledger["primary"]
    best = ledger["observed_lowest_mbr"]
    data = ledger["calibration"]
    diagnostic = ledger["diagnostics"]
    generator = ledger["generator_choice"]
    selected = arms["selected.MBR"]["strata"]["all"]
    selected_map = arms["selected.MAP"]["strata"]["all"]
    shifts = arms["selected.MBR"]["novel_vs_A"]
    novel, retained = shifts["novel"], shifts["in_A"]
    low = arms[best]["strata"]["all"]
    selected_pair = arms["selected.MBR"]["paired"]["C32_MBR"]
    first, last = selected_pair["day_bootstrap_pp95"]
    lines = [
        "# T15 validation-only end-of-turn ensemble",
        "",
        (
            f"Training folds selected **{generator['rule']}** on **{generator['selected']}**. "
            f"The training-selected MBR rule made **{selected['edits']} edits "
            f"({selected['wer_pct']:.2f}% WER)** in 4,675 words across 713 cued trials. "
            f"MAP with the same scores made {selected_map['edits']} edits ({selected_map['wer_pct']:.2f}%). "
            f"The lowest exploratory MBR count was {low['edits']} with `{best}` ({low['wer_pct']:.2f}%). "
            "Choosing the lowest validation count would introduce selection bias."
        ),
        "",
        (
            f"Compared with the 165-edit baseline, the selected rule saved {selected_pair['fixed_edits']} edits "
            f"and introduced {selected_pair['added_edits']}. The paired change was {selected_pair['delta_pp']:+.2f} "
            f"percentage points (95% day-bootstrap interval {first:+.2f} to {last:+.2f}). "
            f"Perfect selection from its pool would leave {selected['oracle']} edits. "
            f"Selection accounts for the other {selected['regret']}."
        ),
        "",
        (
            f"The selected rule chose a text outside the original pool on {novel['trials']} trials. "
            f"Those decisions saved {novel['saved']} edits and introduced {novel['added']}. "
            f"On the remaining {retained['trials']} trials, choosing among texts already in the pool "
            f"saved {retained['saved']} edits and introduced {retained['added']}."
        ),
        "",
        (
            f"The training-selected rule {'met' if selected['edits'] <= 140 else 'missed'} the 140-edit Phase 0 target "
            f"and {'met' if selected['edits'] <= 93 else 'missed'} the 93-edit final target. It "
            f"{'passed' if arms['selected.MBR']['promotion'] else 'missed'} the separate paired promotion rule "
            "requiring fewer edits than the 165-edit baseline on each parity and on unseen sentences."
        ),
        "",
        (
            "The archived C16 + F8 MAP replay matched all 713 choices at 175 edits. "
            "C32 + F8 matched 167 MAP and 165 MBR edits with a 67-edit oracle over 20,022 trial-text pairs. "
            "All results use a known turn boundary. They give no estimate of autonomous or live performance."
        ),
        "",
        "## Paired comparisons",
        "",
        (
            "Each row uses one transcript per trial, including empty outputs. "
            "Intervals resample all 41 recording days 20,000 times with predictions fixed. "
            "Changes are percentage points relative to the named baseline, with negative values favoring the new row. "
            "The exact two-sided McNemar test counts sentences that switch between correct and incorrect."
        ),
        "",
        "| Arm | Edits | WER | S/D/I | Oracle | Regret | Missing words | Improved / worse vs 165 | Δ vs 165 [95% CI] | p | Δ vs 175 [95% CI] | p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def delta(row):
        lo, hi = row["day_bootstrap_pp95"]
        return f"{row['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] | {row['mcnemar_p']:.4g}"

    headline = list(
        dict.fromkeys(
            [
                "archive.C16_MAP",
                "A.MAP",
                "A.MBR",
                "native.archive.MBR",
                "native.fresh.MBR",
                "B.T.MBR",
                "C.T.MBR",
                "D.T.MBR",
                "E.T.MBR",
                "B.R.MBR",
                "C.R.MBR",
                "D.R.MBR",
                "E.R.MBR",
                "B.M.MBR",
                "C.M.MBR",
                "D.M.MBR",
                "E.M.MBR",
                "B.TRM.MBR",
                "C.TRM.MBR",
                "D.TRM.MBR",
                "E.TRM.MBR",
                "A+F32.MBR",
                "wide.C64.MBR",
                "wide.C128.MBR",
                "B.L12.MBR",
                "B.L6.MBR",
                "B.aux.MBR",
                "B.ctc.MBR",
                "B.gate.MBR",
                "B.span.MBR",
                "B.TRMctc.MBR",
                "B.TRMgate.MBR",
                "B.calibrated.MBR",
                "B.close.MBR",
                "B.mixture.MBR",
                "B.agreement.MBR",
                "B.consensus.MBR",
                "B.extra_ctc.MBR",
                "B.integrated.MBR",
                "B.integrated_scaled.MBR",
                "B.family.MBR",
                "B.xgate.MBR",
                "B.TRMfamily.MBR",
                "B.family_scaled.MBR",
                "B.TRMxgate.MBR",
                "B.mixgate.MBR",
                "B.extra_nom.MBR",
                "B.extra_gate.MBR",
                "B.extra_family.MBR",
                "B.extra_scaled.MBR",
                "D.TRMxgate.MBR",
                "E.TRMxgate.MBR",
                "primary.MBR",
                "primary.E.MBR",
                "primary.A+E.MBR",
                *[x for x in arms if ".X" in x and x.endswith(".MBR")],
                "union.family_scaled.MBR",
                "union.extra.MBR",
                "union.extra_nom.MBR",
                "union.extra_gate.MBR",
                "union.extra_family.MBR",
                "union.extra_scaled.MBR",
                "union.integrated.MBR",
                "union.integrated_scaled.MBR",
                "union.MBR",
                "selected.MAP",
                "selected.MBR",
                "native.selected.MBR",
                *[x for x in arms if x.startswith("adapt.") and x.endswith(".MBR")],
                *[x for x in arms if x.startswith("sidecar.") and x.endswith(".MBR")],
                best,
            ]
        )
    )
    headline = [key for key in headline if key in arms]
    for key in headline:
        r = arms[key]
        v, paired_ = r["strata"]["all"], r["paired"]
        a = paired_["C32_MBR"]
        sdi = "/".join(map(str, v["sdi"]))
        lines.append(
            f"| `{key}` | {v['edits']} | {v['wer_pct']:.2f}% | {sdi} | {v['oracle']} | {v['regret']} | "
            f"{v['missing']} | {a['improved_trials']} / {a['worsened_trials']} | {delta(a)} | "
            f"{delta(paired_['C16_MAP'])} |"
        )
    lines += [
        "",
        "## Where the errors fall",
        "",
        (
            "Counts are word edits. The last two columns split the change from 165 by whether the winning text "
            "was absent from, or already in, the original C32 + F8 pool."
        ),
        "",
        "| Arm | Even | Odd | Seen (81) | Unseen (632) | Days 0–33 | 34–38 | 39–44 | >1,500 bins | NLL/w >8.5 | Novel Δ | Existing Δ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    fields = (
        "even",
        "odd",
        "seen_in_train",
        "unseen_sentences",
        "days_0_33",
        "days_34_38",
        "days_39_44",
        "long",
        "high_surprisal",
    )
    for key in headline:
        r = arms[key]
        counts = " | ".join(str(r["strata"][k]["edits"]) for k in fields)
        shifts = r["novel_vs_A"]
        lines.append(
            f"| `{key}` | {counts} | {shifts['novel']['delta_edits']:+d} | {shifts['in_A']['delta_edits']:+d} |"
        )
    if "E.TRM.MBR" in arms:
        beam = arms["E.TRM.MBR"]
        proposals = beam["proposals_vs_A"]
        winners = beam["novel_vs_A"]["novel"]
        lines += [
            "",
            (
                f"Step-synchronous E generated {beam['pairs']:,} distinct trial-text pairs, compared with "
                f"{arms['A.MBR']['pairs']:,} for A. E added {proposals['added_pairs']:,} new pairs on "
                f"{proposals['trials_with_new_text']} trials and omitted {proposals['omitted_pairs']:,} pairs from A. "
                f"The E.TRM MBR decision used a new text on {winners['trials']} trials, saving {winners['saved']} "
                f"edits and adding {winners['added']} on those trials."
            ),
        ]
    lines += [
        "",
        "### Training-selected MBR by stratum",
        "",
        (
            "Within each subset, paired intervals resample just the days represented in that subset. "
            "These strata overlap. Comparisons use the C32 + F8 MBR baseline on the same recordings."
        ),
        "",
        "| Subset | Days | Trials | Words | Edits | WER | Oracle | Regret | Δ [95% CI] | p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, row in arms["selected.MBR"]["strata"].items():
        if "paired" not in row:
            continue
        pair = row["paired"]["C32_MBR"]
        subset = "days " + "–".join(key.split("_")[1:]) if key.startswith("days_") else key.replace("_", " ")
        lines.append(
            f"| {subset} | {pair['recording_days']} | {row['trials']} | {row['words']} | "
            f"{row['edits']} | {row['wer_pct']:.2f}% | {row['oracle']} | {row['regret']} | {delta(pair)} |"
        )
    lines += [
        "",
        "## Word frequency and generator contributions",
        "",
        (
            "Each frequency cell gives substitutions plus deletions divided by reference words. "
            "Insertions have no reference frequency and count toward the overall WER."
        ),
        "",
        "| Arm | Unseen words | 1–4 training occurrences | 5+ occurrences | Insertions |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in dict.fromkeys(("A.MBR", "primary.MBR", "E.TRM.MBR", "union.MBR", "selected.MBR", best)):
        r = arms[key]
        cells = []
        for name in ("unseen_0", "rare_1_4", "common"):
            f = r["frequencies"][name]
            cells.append(f"{f['substitutions'] + f['deletions']}/{f['words']} ({f['sd_pct']:.2f}%)")
        lines.append(f"| `{key}` | {' | '.join(cells)} | {r['strata']['all']['sdi'][2]} |")
    lines += [
        "",
        (
            "Each removal keeps the union scorer fixed. Positive changes mean that removing the generator "
            "increased the error count."
        ),
        "",
        "| Removed generator | Edit change | Unseen sentence change | Oracle change |",
        "|---|---:|---:|---:|",
    ]
    for key, result in arms.items():
        if key.startswith("without.") and key.endswith(".MBR"):
            change = result["change_from_removal"]
            lines.append(
                f"| {change['generator']} | {change['delta']:+d} | {change['unseen']:+d} | "
                f"{change['oracle_delta']:+d} |"
            )
    lines += [
        "",
        "## Calibration and provenance",
        "",
        (
            f"- The primary learned scorer was {primary}. Held-out training decisions used the corresponding fold's "
            f"weights. On {generator['words']:,} training words the selected rule made "
            f"{generator['totals'][generator['selected']]['MBR']} edits compared with "
            f"{generator['totals']['Wave4']['MBR']} for the unmodified Wave 4 rule. These are selection diagnostics."
        ),
        (
            f"- {data['fit_n']:,} training examples supplied the word prior. {data['cal_n']:,} separate train "
            "examples supplied the calibration lists, grouped by normalized prompt across 45 days. "
            "Validation prompts were excluded from calibration. The archived neural checkpoints already saw the whole "
            "training set. One reproducible noisy rollout per calibration recording supplies the final lists."
        ),
        (
            f"- The median top-two acoustic margin was {diagnostic['train']['margin_p10_50_90'][1]:.3f} nats "
            f"on noisy calibration and {diagnostic['val']['margin_p10_50_90'][1]:.3f} on validation. "
            "The noise pilot matches archived acoustic margin quantiles without accessing validation errors. "
            "The learned ranker uses only the training lists."
        ),
        (
            "- A uses the archived C32 and padded F8 paths and scores. B adds forced teacher scores on A. "
            "C adds each teacher's Beam-32 proposals to A with A's rule. D uses the expanded pool and B's rule. "
            "E generates a fresh Beam-32 with step-synchronous token pooling. A+E unions those proposals with A."
        ),
        (
            "- T is the offline Small.en teacher. R is CORAL. M is the archived causal v3.1 Medium.en checkpoint. "
            "Each has a separately fitted silence term. Native controls rescore the archived or freshly generated "
            "C32 and F8 paths in floating point. Other arms keep archived scores on shared paths."
        ),
        (
            "- Every path uses the allowed token distribution through EOS. The ranker combines forced scores before "
            "pooling tokenizations. Fixed Qwen3.5-2B W8 period scores are extended with the same Metal pack. "
            "Blank-subtracted CTC uses L12 characters, L6 phonemes and the unflushed teacher adapter. "
            f"The paired candidate-only mask probe covered {diagnostic['val']['span']['n']} trials."
        ),
        (
            f"- The offline teacher compressed {diagnostic['val']['compression'].get('T', 0)} validation recordings "
            "to 1,500 bins. All recordings remain in the denominator."
        ),
        (
            "- The ranker minimizes posterior expected excess edits with L2 and posterior KL shrinkage. "
            "Three prompt-hash folds on training lists supply out-of-fold choices for temperature, K and the primary scorer. "
            "Only the two archived reproduction checks use validation parity fitting. Confidence intervals and p-values "
            "are descriptive across multiple correlated arms."
        ),
    ]
    if ledger.get("native_control"):
        native = ledger["native_control"]
        match = native["top_path_matches"]
        w8 = ledger["w8"]
        lines += [
            (
                f"- Across {native['common_paths']:,} shared token paths, the median absolute native score change "
                f"was {native['abs_nats_p50_p95_max']['C'][0]:.3f} nats for C and "
                f"{native['abs_nats_p50_p95_max']['F'][0]:.3f} for F. The top token paths matched on "
                f"{match['C32']}/713 causal and {match['F8']}/713 bidirectional trials."
            ),
            (
                f"- The pinned W8 pack matched all {w8['shared_trial_texts']:,} shared trial-text scores within "
                f"{w8['maximum_abs_nats']:.3g} nats. Each recording has one 24-bin causal and padded Pass-2 flush "
                "subject to encoder capacity. The offline teacher sees the unflushed signal."
            ),
        ]
    if "cross_family" in ledger.get("sidecars", {}):
        cross_models = ledger["sidecars"]["cross_family"]["models"]
        is_legacy_cross = set(cross_models) == set(CROSS_FAMILY)
        if is_legacy_cross:
            lines.append(
                "- The family feature averages Llama 3.1 8B and OPT 6.7B sentence log probabilities. "
                "The xgate feature shifts that average toward isolated word scores as top-candidate "
                "Qwen surprisal rises. Training folds set the strength and threshold."
            )
        else:
            model_list = ", ".join(f"{k} ({v['model_id']})" for k, v in cross_models.items())
            lines.append(
                f"- The family feature averages {len(cross_models)} cross-family LM sentence log probabilities: "
                f"{model_list}. The xgate feature shifts that average toward isolated word scores as top-candidate "
                "Qwen surprisal rises. Training folds set the strength and threshold."
            )
        fit = ledger["models"][generator["rule"]]
        coefficients = dict(zip(fit["names"], fit["weights"], strict=True))
        if "family" in coefficients:
            lm = coefficients["family"]
            if is_legacy_cross and "qwen" not in coefficients:
                lines.append(
                    f"- The selected sentence weights are {0.60 - lm:.4f} for Qwen and {lm / 2:.4f} each for "
                    "Llama and OPT. The family scores come from the same full-candidate run for training and validation."
                )
            else:
                total_lm = 0.60 + coefficients.get("qwen", 0.0)
                qwen_w = total_lm - lm
                each_w = lm / max(1, len(cross_models))
                names_str = ", ".join(cross_models)
                lines.append(
                    f"- The selected sentence weights are {qwen_w:.4f} for Qwen and {each_w:.4f} each for "
                    f"{names_str} (total LM weight {total_lm:.4f}). The family scores come from the same "
                    "full-candidate run for training and validation."
                )
        for item in cross_models.values():
            if "shared_trial_texts" in item:
                _, p95, worst = item["abs_nats_p50_p95_max"]
                lines.append(
                    f"- On {item['shared_trial_texts']:,} trial-text pairs shared with the external table, "
                    f"the absolute {item['model_id']} score difference was {p95:.5f} nats at the 95th percentile "
                    f"and {worst:.4f} at maximum."
                )
    if ledger.get("adapt_arms"):
        lines += [
            "",
            "### Days 39–44 adaptation (zero cross-day leakage)",
            "",
            (
                "Adapted rows replace only target days 39–44 with the corresponding adapted pool while leaving "
                "days 0–38 untouched relative to their paired unadapted baseline."
            ),
            "",
            "| Arm | Days 0–38 edits | Days 39–44 edits | Days 39–44 WER | Days 39–44 oracle | Days 39–44 regret | All edits |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        adapt_rows = ["A.MBR", "selected.MBR"] + [f"{k}.MBR" for k in ledger["adapt_arms"] if f"{k}.MBR" in arms]
        for key in dict.fromkeys(adapt_rows):
            if key not in arms:
                continue
            st = arms[key]["strata"]
            d038, d3944, dall = st["days_0_38"], st["days_39_44"], st["all"]
            lines.append(
                f"| `{key}` | {d038['edits']} | {d3944['edits']} | {d3944['wer_pct']:.2f}% | "
                f"{d3944['oracle']} | {d3944['regret']} | {dall['edits']} |"
            )
    if ledger.get("coverage"):
        if "integrated" in ledger.get("models", {}):
            lines.append(
                "- The integrated scorer fits additional external scores on training folds only. "
                "It requires every proposed training and validation text to have a score."
            )
        lines += [
            (
                "- Sidecar controls use fixed weights on completely scored pools only. The external LM "
                "term replaces 0.20 of the 0.60 Qwen coefficient with the mean sidecar score. The external "
                "phoneme term adds 0.10 times the normalized blank-subtracted score."
            )
        ]
        for label, details in ledger["coverage"].items():
            used = "included" if details["scored"] == details["required"] else "skipped"
            lines.append(f"  - `{label}` scored {details['scored']:,}/{details['required']:,} pairs and was {used}.")
    if ledger.get("models"):
        lines += [
            "",
            "### Out-of-fold training fits",
            "",
            (
                "The close-pair ablation doubles the training weight of disagreements within three nats. "
                "The mixture ablation can adjust the original C and F weights. Teacher agreement sums the "
                "reciprocal ranks of each text's first appearance in T32, R32 and M32. The consensus ablation "
                "adds this signal and separate word and BPE length terms. Fitted coefficients and "
                "diagnostics for every arm are in the ledger."
            ),
            "",
            "| Scorer | Parameters | MAP edits | MBR edits | Temperature | Top K |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, model in ledger["models"].items():
            if name == "A":
                continue
            params = len(model["names"]) + bool(set(model["names"]) & {"gate", "xgate"}) + 2
            lines.append(
                f"| `{name}` | {params} | {model['train_oof_map_edits']} | {model['train_oof_mbr_edits']} | "
                f"{model['tau']:.1f} | {model['top_k'] or 'all'} |"
            )
    lines += [
        "",
        "## Measured decoder time",
        "",
        "GPU wall time covers the individual beam search after encoding, excluding forced scoring and Qwen.",
        "",
        "| Search | p50 ms | p95 ms |",
        "|---|---:|---:|",
    ]
    for name, (p50, p95) in diagnostic["decoder_ms_p50_p95"].items():
        lines.append(f"| {name} | {p50:.1f} | {p95:.1f} |")
    lines += [
        "",
        (
            "The [machine-readable ledger](phase0_ledger.json) contains every MAP and MBR arm, "
            "word-frequency strata, leave-one-out checks, masked controls, calibration weights and per-trial decisions."
        ),
        "",
    ]
    return "\n".join(lines)


def combine(args):
    d = wave4(args.wave4)
    checks, control = replay(d)
    meta, train, rows = read_generation(args, d)
    supplied = meta["provenance"]["models"]
    if args.extra_teacher_ckpt:
        if len([name for name in supplied if name.startswith("X")]) != len(args.extra_teacher_ckpt):
            raise ValueError("Extra teachers must be included at --stage generate")
        for i, path in enumerate(args.extra_teacher_ckpt):
            if file_sha256(path) != supplied["X" + str(i)]:
                raise ValueError("Extra-teacher digest mismatch")
    if args.expanded_fit and args.calibration != "matched":
        raise ValueError("--expanded-fit requires matched calibration")
    models, primary = fit_catalog(
        train, meta, gate_b=args.gate_b, word_support=args.word_support, expanded_fit=args.expanded_fit
    )
    plans = experiment_plan(rows, models, primary)
    generator = select_pool(train, meta, models, primary)
    plans["selected"] = generator["sources"], generator["rule"]
    plans["native.selected"] = plans["selected"]
    coverage = config_for_sidecars(rows, plans, primary)
    adapt_plans = adapt_arm_plans(meta, models)
    frozen = {
        "models": models,
        "primary": primary,
        "plans": plans,
        "seed": SEED,
        "loss": {"kl": 0.04, "l2": 0.01},
        "split_sha256": meta["split_sha256"],
        "artifact_sha256": meta["artifact_sha256"],
        "calibration_signature": meta["provenance"]["calibration_signature"],
        "step_weights": STEP_WEIGHTS,
        "sidecars": meta["sidecars"],
        "generator_sha256": meta["provenance"]["signature"],
        "noise_profile": meta.get("noise_profile"),
        "initial_median_gap": meta["initial_median_gap"],
        "generator_choice": generator,
    }
    if adapt_plans:
        frozen["adapt_arms"] = adapt_plans
    write_json(args.work / "frozen.json", frozen, pretty=True)
    print("Training-only selection frozen", primary, fingerprint(frozen), flush=True)
    refs = [r["text"][0] for r in d["ledger"]["trials"]]
    results = results_for_arms(meta, rows, refs, control, models, primary, plans)
    arms = results["arms"]
    standard = arms["A.MBR"]["strata"]
    if (
        standard["all"]["edits"] != 165
        or standard["all"]["missing"] != 54
        or standard["all"]["exact"] != 603
        or standard["seen_in_train"]["trials"] != 81
        or standard["days_39_44"]["edits"] != 39
        or standard["long"]["trials"] != 34
        or standard["high_surprisal"]["edits"] != 53
    ):
        raise ValueError("Stratification disagrees with archived control")
    best = min((k for k in arms if k.endswith(".MBR")), key=lambda k: arms[k]["strata"]["all"]["edits"])
    summary = dict(
        schema_version=1,
        val_only=True,
        participant="T15",
        cohort={"split": "val", "trials": NUM_VAL, "words": 4675, "days": 41},
        replay=checks,
        provenance=meta["provenance"],
        greedy_checks=meta["greedy_checks"],
        calibration={k: meta[k] for k in ("cal_n", "fit_n", "calibration_days", "split_sha256")},
        frozen_sha256=fingerprint(frozen),
        w8=meta["w8"],
        native_control=meta["native_control"],
        coverage=coverage,
        diagnostics=observable_diagnostics(train, rows),
        observed_lowest_mbr=best,
        bootstrap={"resamples": 20000, "unit": "recording day", "seed": SEED},
        **{k: v for k, v in frozen.items() if k != "split_sha256"},
        **results,
    )
    markdown = format_summary(summary)
    write_json(args.out / "phase0_ledger.json", summary)
    (args.out / "summary.md").write_text(markdown)
    print("Complete", args.out, "selected", arms["selected.MBR"]["strata"]["all"], flush=True)


if __name__ == "__main__":
    main()
