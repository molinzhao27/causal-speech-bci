#!/usr/bin/env python3
"""T15 All-45 validation-only, frame-causal encoders with cued turn-end search.

Use a new --out-dir for each experiment. generate writes _causal_work, combine
freezes a result, verify independently refits and replays the frozen inputs.
combine-archived takes --archive-work .../_phase0_work as a read-only source.
Only text caches may be supersets of the admitted proposals. No test split.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_wer2_phase0 as phase

from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import fettuccine_data as fd
from bit_experiments import whisper_ensemble as we
from bit_experiments.textmetrics import aligned_indices, normalize, word_errors

BASE_CAUSAL = ("C32",)
ALL45 = "53132cc71705dd4dbb23cd5e2cf13eade3e06f1bb4a42baf09f0c167c4400c1e"
COHORT = "ebaa2c9ca249536633c0acc78f49b3022ee95db1655529dbb52a6b7e925a4ca2"
EN = ("f55c29c2951784e50e9772942bf63fd9ed2eb3f8201cb4cbf3762a16a72a8d2c", (50257, 50362), 50256)
# Only these historical checkpoints have audited frame-causal provenance.
ARCHIVED = {
    "C": "de1ec049977a1040403bc26a1a8bda082ed725f8d427dba1d3470174fa6bf49b",
    "R": "12c4615525157fb089f23bb1f9abf65b9ede946bdd075e9f0147c23656fd28f4",
    "M": "9a65367e9212ee55c9468f1e530df224e7000b617db7c86e9aa9848f2cf48ecf",
}
RECORD = ("split", "trial", "day", "bins")
BOUNDS = {"C": (-0.75, 1.00), "bg": (-0.22, 0.4), "words": (-3.0, 3.0), "qwen": (-0.4, 1.6), "family": (0.0, 1.6)}


def check_experts(names):
    if not names or tuple(names)[0] != "C" or len(set(names)) != len(names):
        raise ValueError("Require C first and distinct causal experts")
    for name in names:
        if (
            not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]*", name)
            or name.upper().startswith(("F", "T", "X", "E"))
            or name.startswith(("bg", "ctc_"))
            or name in {"word_support", "words", "agreement", "family", "qwen"}
            or name.upper() in {"AUX", "SPAN"}
            or re.fullmatch(r"L[0-9]+", name)
        ):
            raise ValueError(f"Forbidden expert {name}")


def step_weights(names, spec=None):
    check_experts(names)
    if spec and spec != "uniform":
        pairs = [s.replace("=", ":").split(":") for s in spec.split(",")]
        weights = {k.strip(): float(v) for k, v in pairs}
        if len(pairs) != len(names) or set(weights) != set(names):
            raise ValueError("Step weights must cover exactly the active causal experts")
    else:
        defaults = {} if spec or set(names) - ARCHIVED.keys() else {"C": 6, "R": 3, "M": 4}
        weights = {k: defaults.get(k, 1) for k in names}
    total = sum(weights.values())
    if not math.isfinite(total) or min(weights.values()) <= 0:
        raise ValueError("Expected finite positive step weights")
    return {k: weights[k] / total for k in names}


def bg(k):
    return "bg" if k == "C" else "bg" + k


def validate_row(row, names, *, fusion=False):
    check_experts(names)
    beams = {k + "32" for k in names} | ({"E_causal"} if fusion else set())
    if (
        set(row) - {*RECORD, "beam", "lp", "ctc", "paths", "texts", "signature"}
        or set(row["beam"]) != beams
        or set(row["lp"]) != set(names) | {bg(k) for k in names}
        or set(row["ctc"]) not in ({"L12", "L6"}, {"L24", "L12"})
    ):
        raise ValueError("Unexpected or missing causal proposals, scores or fields")
    n = len(row["paths"])
    indices = [j for ids in row["beam"].values() for j in ids]
    if (
        row["split"] not in ("train", "val")
        or not 0 <= row["day"] < 45
        or row["bins"] <= 0
        or not n
        or len(row["texts"]) != n
        or len(set(map(tuple, row["paths"]))) != n
        or any(type(j) is not int for j in indices)
        or set(indices) != set(range(n))
        or any(not ids or len(ids) > 32 for ids in row["beam"].values())
    ):
        raise ValueError("Invalid trial, duplicate or unproposed path")
    for vector in (*row["lp"].values(), *row["ctc"].values()):
        if np.shape(vector) != (n,) or not np.isfinite(vector).all():
            raise ValueError("Incomplete or nonfinite score vector")


def strip_archived(row, names):
    """Rebuild by positive selection, including physical removal of abandoned paths."""
    check_experts(names)
    beams = {k + "32": row["beam"][k + "32"] for k in names}
    keep = dict.fromkeys(j for ids in beams.values() for j in ids)
    if any(type(i) is not int or not 0 <= i < len(row["paths"]) for i in keep):
        raise ValueError("Invalid archived path index")
    remap = {j: i for i, j in enumerate(keep)}
    clean = {k: row[k] for k in RECORD}
    clean["beam"] = {k: [remap[i] for i in ids] for k, ids in beams.items()}
    for k in ("paths", "texts"):
        clean[k] = [row[k][j] for j in keep]
    for k, columns in (("ctc", ("L12", "L6")), ("lp", (*names, *map(bg, names)))):
        clean[k] = {col: [row[k][col][j] for j in keep] for col in columns}
    validate_row(clean, names)
    return clean


def check_run(info):
    opts = {**info.get("settings", {}), **info, **info.get("config", {})}
    manifest = dict(info.get("manifest") or {})
    held_out = info.get("holdout_cal_split", False)
    if held_out:
        expected = dict(holdout_cal_split=True, n_inner_train=6861, n_internal_cal=1211,
                        internal_cal_sha256=phase.T15_CAL_SPLIT_SHA256)
        if any(info.get(k) != v or manifest.pop(k, None) != v for k, v in expected.items()):
            raise ValueError("Unverified held-out T15 calibration split")
    if (
        info.get("model_kind") != "causal_fettuccine_whisper"
        or info.get("causal_unet") is not True
        or info.get("lookahead_bins") != 0
        or opts.get("unet_causal_mode") not in cw.FRAME_CAUSAL_MODES
        or info.get("dataset") != "brandman_2024_text"
        or info.get("in_channels") != 512
        or info.get("n_train") != (6861 if held_out else 8072)
        or info.get("extra_day_ids")
        or opts.get("extra_train_audit")
        or opts.get("extra_train_h5")
        or phase.fingerprint(manifest) != ALL45
    ):
        raise ValueError("Expected frame-causal zero-lookahead official T15 All-45 run")


def has_weights(directory):
    return any(
        (directory / filename).is_file()
        for filename in (
            "model.safetensors",
            "model.safetensors.index.json",
            "pytorch_model.bin",
            "pytorch_model.bin.index.json",
        )
    )


def backbone_for(path, root, override=None):
    local = path.parent / "backbone"
    if has_weights(local):
        return local
    if override is not None:
        return override
    # Some archived Medium.en runs retained only their config and tokenizer.
    cfg = local / "config.json"
    depth = json.loads(cfg.read_text())["encoder_layers"] if cfg.exists() else None
    if depth == 24 or path.parent.name == phase.CHECKPOINTS["M"]:
        medium = root / "whisper_medium_en_backbone"
        return medium if has_weights(medium) else root / "t15_all45_medium_2560_s42/backbone"
    return root / "t15_all45_small_frontier_s42/backbone"


def load_expert(path, backbone, device):
    info = fd.read_run_info(path.parent)
    check_run(info)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "run.json").write_text(json.dumps(info))
        (Path(tmp) / "backbone").symlink_to(backbone.resolve(strict=True))
        model, tokenizer = cw.load_causal_model(Path(tmp))
    key = we.tokenizer_key(tokenizer)
    if (
        not isinstance(model, cw.CausalFettuccineWhisper)
        or not model.adapter.causal
        or model.unet_causal_mode not in cw.FRAME_CAUSAL_MODES
        or model.lookahead_bins != 0
        or key != EN
        or model.whisper.config.vocab_size != 51864
        or model.whisper.config.eos_token_id != EN[2]
    ):
        raise ValueError("Incompatible causal encoder or Whisper .en vocabulary")
    state, digest = fd.load_checkpoint(path)
    fd.verify_training_days(state["manifest"], info["manifest"])
    cw.restore(model, state["model"])
    model.configure("zero_shot", adapt_augment="off")
    model.to(device).eval().requires_grad_(False)
    return phase.Expert(model, tokenizer, key, digest, we.ProjectedDecoder.silence(model, vocab_key=key))


@torch.inference_mode()
def generate_case(experts, weights, raw, day, split, trial):
    check_experts(experts)
    views = {}
    for name, expert in experts.items():
        if (
            not expert.causal
            or expert.model.lookahead_bins != 0
            or expert.model.unet_causal_mode not in cw.FRAME_CAUSAL_MODES
        ):
            raise ValueError("Noncausal expert")
        enc = phase.causal_encode(expert.model, raw, day)
        views[name] = we.ProjectedDecoder.from_encoder(expert.model, enc, vocab_key=expert.key)
        if name == "C":
            heads = we.sirloin_ctc(expert.model, enc)
    primary = experts["C"]
    plans = {k + "32": {k: 1.0} for k in experts}
    if len(experts) > 1:
        plans["E_causal"] = weights
    index, beams = {}, {}
    for source, mix in plans.items():
        found = we.ensemble_beam([views[k] for k in mix], list(mix.values()), primary.prompt, width=32)
        beams[source] = [index.setdefault(tuple(c.tokens), len(index)) for c in found]
    paths = list(index)
    texts = [normalize(t) for t in primary.tokenizer.batch_decode([list(p) for p in paths], skip_special_tokens=True)]
    lp, ctc = phase.score_paths(experts, views, heads, paths, texts)
    row = dict(split=split, trial=trial, day=day, bins=len(raw), paths=paths, texts=texts, beam=beams, lp=lp, ctc=ctc)
    validate_row(row, experts, fusion=len(experts) > 1)
    return row


def check_cohort(meta, wave):
    pinned = {k: meta[k] for k in ("manifest", "calibration", "cal_labels", "seen_ids", "split_sha256")}
    refs = {normalize(r["text"][0]) for r in wave["ledger"]["trials"]}
    if (
        meta.get("val_only") is not True
        or phase.fingerprint(pinned) != COHORT
        or wave["cohort"]["val_index_sha256"] != meta["manifest"]["val_index_sha256"]
        or refs.intersection(map(normalize, meta["cal_labels"].values()))
    ):
        raise ValueError("T15 All-45 manifest or prompt-disjoint calibration mismatch")


def generate(args):
    if args.workers < 1 or not 0 <= args.worker_id < args.workers:
        raise ValueError("Expected 0 <= worker_id < workers")
    work = args.out_dir / "_causal_work"
    paths = {}
    for k in (args.experts or "C").split(","):
        if k not in ARCHIVED or k in paths:
            raise ValueError("Use --causal-expert NAME=CKPT for additional experts")
        paths[k] = args.checkpoint_root / phase.CHECKPOINTS[k] / ("BEST.pt" if k == "M" else "FINAL_EMA.pt")
    custom = set()
    for item in args.causal_expert:
        name, value = item.split("=", 1)
        if name in custom:
            raise ValueError("Duplicate causal expert")
        paths[name] = Path(value)
        custom.add(name)
    weights = step_weights(paths, args.step_weights)
    torch.manual_seed(phase.SEED)
    with h5py.File(args.cache, "r") as cache:
        splits = {s: fd.CacheSplit(cache, s) for s in ("train", "val")}
        wave = phase.wave4(args.wave4)
        meta = phase.cohort(splits["train"], splits["val"], wave)
        meta.update(val_only=True, workers=args.workers, inherited={"profile": {"noise_sd": args.cal_noise}})
        check_cohort(meta, wave)
        experts, sources = {}, {}
        for k, path in paths.items():
            source = backbone_for(path, args.checkpoint_root, args.backbone_dir)
            experts[k] = load_expert(path, source, args.device)
            sources[k] = {"run": phase.file_sha256(path.parent / "run.json"), "backbone": backbone_hash(source)}
        info = dict(
            models={k: e.digest for k, e in experts.items()},
            sources=sources,
            tokenizer={k: e.key for k, e in experts.items()},
            weights=weights,
            code=code_hashes(),
            cohort=COHORT,
            cal_noise=args.cal_noise,
            causal=True,
        )
        info["signature"] = phase.fingerprint(info)
        work.mkdir(parents=True, exist_ok=(args.workers > 1))
        if args.worker_id == 0:
            phase.write_json(work / "cohort.json", meta)
        phase.write_json(work / f"model-{args.worker_id}.json", info)
        with (work / f"shard-{args.worker_id}.jsonl").open("x") as stream:
            for split, ids in (("train", meta["calibration"]), ("val", range(phase.NUM_VAL))):
                data = splits[split]
                for idx, i in enumerate(ids):
                    if idx % args.workers != args.worker_id:
                        continue
                    raw = data.spikes(i).float()
                    if split == "train" and args.cal_noise:
                        raw = phase.noisy_train(raw, i, noise_sd=args.cal_noise)
                    row = generate_case(experts, weights, raw.to(args.device), int(data.days[i]), split, i)
                    row["signature"] = info["signature"]
                    print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=stream, flush=True)


def backbone_hash(path):
    return phase.fingerprint({p.name: phase.file_sha256(p) for p in sorted(path.iterdir()) if p.is_file()})


def code_hashes():
    return {
        p.name: phase.file_sha256(p)
        for p in map(Path, (__file__, phase.__file__, we.__file__, cw.__file__, fd.__file__))
    }


def read_generation(work, wave, archived, requested, hashes):
    def read(path):
        hashes[str(path)] = phase.file_sha256(path)
        return json.loads(path.read_text())

    meta = read(work / "cohort.json")
    check_cohort(meta, wave)
    origin = read(work / "model-0.json")
    if archived:
        names = tuple((requested or "C,R,M").split(","))
        if not set(names) <= ARCHIVED.keys():
            raise ValueError("Unknown archived model")
        models = {k: ARCHIVED[k] for k in names}
    else:
        names = tuple(origin["models"])
        models = origin["models"]
        if (
            origin.get("causal") is not True
            or origin.get("cal_noise", 1.65) != meta.get("inherited", {}).get("profile", {}).get("noise_sd", 1.65)
            or origin["code"] != code_hashes()
            or origin["signature"] != phase.fingerprint({k: v for k, v in origin.items() if k != "signature"})
            or (requested and requested.split(",") != list(names))
        ):
            raise ValueError("Fresh generation provenance mismatch")
    check_experts(names)
    rows = {}
    sources = [(work, origin["signature"], {"val", "train"})]
    if archived and not meta.get("inherited"):
        matched = work / "matched"
        profile = read(matched / "profile.json")
        meta["inherited"] = {"profile": profile}
        sources = [
            (work, origin["signature"], {"val"}),
            (matched, phase.fingerprint([origin["signature"], profile]), {"train"}),
        ]
    for directory, signature, splits in sources:
        for i in range(meta["workers"]):
            info = read(directory / f"model-{i}.json")
            if info["signature"] != signature or any(
                info["models"][k] != models[k] or phase.fingerprint(info["tokenizer"][k]) != phase.fingerprint(EN)
                for k in names
            ):
                raise ValueError("Unexpected model digest or tokenizer")
            path = directory / f"shard-{i}.jsonl"
            hashes[str(path)] = phase.file_sha256(path)
            for r in phase.shard_records(directory, worker_index=i):
                if r["signature"] != signature:
                    raise ValueError("Shard signature mismatch")
                if r["split"] not in splits:
                    if directory == work and r["split"] == "train":
                        continue
                    raise ValueError("Unexpected split")
                key = r["split"], r["trial"]
                if key in rows:
                    raise ValueError("Duplicate trial")
                if archived:
                    r = strip_archived(r, names)
                else:
                    validate_row(r, names, fusion=len(names) > 1)
                if r["split"] == "val":
                    original = wave["ledger"]["trials"][r["trial"]]
                    if (r["day"], r["bins"]) != (original["day"], original["bins"]):
                        raise ValueError("Validation order mismatch")
                rows[key] = r
    keys = [("train", i) for i in meta["calibration"]] + [("val", i) for i in range(phase.NUM_VAL)]
    if set(rows) != set(keys):
        raise ValueError("Incomplete calibration or validation coverage")
    return meta, models, [rows[k] for k in keys]


def check_ctc(payload):
    models = payload.get("models", [])
    if isinstance(models, dict):
        models = list(models.values())
    declarations = [m.get("causal") for m in models]
    sources = (payload, payload.get("metadata", {}), payload.get("meta", {}))
    for source in sources:
        if "causal" in source:
            declarations.append(source["causal"])
    if (
        payload.get("val_only") is not True
        or not declarations
        or any(v is not True for v in declarations)
        or payload.get("adapt_days39_44", {}).get("mode", "none") not in ("none", "causal")
        or payload.get("cohort", {}).get("dataset", "t15") not in ("t15", "brandman_2024_text")
        or any(m.get("bidirectional") or m.get("lookahead_bins", 0) != 0 for m in (*sources, *models))
    ):
        raise ValueError("CTC sidecar must explicitly declare causal=true for every model")


def require_w8(args):
    if args.w8_cache is None and not getattr(args, "allow_missing_w8", False):
        raise ValueError("--w8-cache is required for scoring (legacy runs may use --allow-missing-w8)")


def valid_score(value):
    return type(value) in (float, int) and math.isfinite(value)


def attach_caches(args, work, rows, wave, hashes):
    require_w8(args)
    by_trial = {(r["split"], r["trial"]): r for r in rows}
    for alias, path, _ in phase.ctc_sources(args.extra_ctc_json):
        if not alias:
            raise ValueError("Expected --extra-ctc-json NAME=PATH")
        payload = json.loads(path.read_text())
        check_ctc(payload)
        for item in payload.get("rows", payload.get("trials", [])):
            r = by_trial.get((item.get("split", "val"), item.get("trial", item.get("id"))))
            if r is None or any(item.get(k, r[k]) != r[k] for k in ("day", "bins")):
                raise ValueError("CTC sidecar trial metadata mismatch")
        del payload
    sidecars = {}
    columns = phase.load_ctc_columns(args.extra_ctc_json, wave, sidecars)
    phase.attach_extra_ctc(rows, columns)
    hashes.update({k: v["sha256"] for k, v in sidecars.items()})
    texts = {t for row in rows for t in row["texts"] if t}
    lms = {}
    w8 = args.w8_cache or work / "w8.jsonl"
    if args.w8_cache or w8.exists():
        parity = w8.with_name("w8_check.json")
        if not w8.is_file() or not parity.is_file():
            raise ValueError("Missing W8 cache or parity report")
        check = json.loads(parity.read_text())
        cache = phase.ScoreCache(w8).data
        if (
            check["weight_sha256"] != phase.W8_SHA
            or check["count"] != len(cache)
            or check["format"] != "sentPeriod"
            or not check.get("checks")
            or any(not valid_score(v) or not 0 <= v <= 1e-3 for v in check["checks"].values())
            or check["tokenizer_sha256"] != wave["capacity"]["packs"]["w8"]["tokenizerSHA256"]
        ):
            raise ValueError("Unverified W8 cache")
        hashes.update({str(p): phase.file_sha256(p) for p in (w8, parity)})
        if any(t not in cache or not valid_score(cache[t].get("lp")) for t in texts):
            raise ValueError("Missing W8 candidate score")
        lms["qwen"] = {t: cache[t]["lp"] for t in texts}
    if args.cross_family:
        directory = args.cross_dir or work / "crosslm"
        path = directory / "manifest.json"
        manifest = None
        if path.is_file():
            manifest = json.loads(path.read_text())
            hashes[str(path)] = phase.file_sha256(path)
            if manifest.get("val_only") is not True:
                raise ValueError("Expected validation-only cross-family cache")
        models = phase.resolve_cross_family(args.cross_family_models)
        family = dict.fromkeys(texts, 0.0)
        clean_models = [k for k in models if k != "spoken_qwen2b_lora"]
        clean = dict.fromkeys(texts, 0.0) if len(clean_models) < len(models) else None
        for k, model_id in models.items():
            if manifest is not None and k not in manifest["models"]:
                raise ValueError(f"Missing LM cache for {k}")
            entry = manifest["models"][k] if manifest else None
            path = directory / (entry["filename"] if entry else f"{k}.json")
            if not path.is_file():
                raise ValueError(f"Missing LM cache for {k}")
            hashes[str(path)] = phase.file_sha256(path)
            obj = json.loads(path.read_text())
            if (
                (entry and hashes[str(path)] != entry["sha256"])
                or obj.get("val_only", bool(entry)) is not True
                or obj["model_id"] != model_id
                or obj["model_key"] != k
                or not 0 <= obj["batch_parity_diff"] <= 0.5
                or not isinstance(obj.get("text_scores"), dict)
                or any(not valid_score(obj["text_scores"].get(t)) for t in texts)
            ):
                raise ValueError(f"Invalid or incomplete LM cache for {k}")
            for t in texts:
                family[t] += obj["text_scores"][t] / len(models)
                if clean is not None and k in clean_models:
                    clean[t] += obj["text_scores"][t] / len(clean_models)
        if clean is not None and clean_models:
            lms["clean_family"] = clean
        lms["family"] = family
    if args.spoken_qwen2b_w4e8:
        path = args.spoken_qwen2b_w4e8
        obj = json.loads(path.read_text())
        size = obj.get("weight_bytes", obj.get("weightBytes", 0))
        if (
            obj.get("val_only") is not True
            or not 0 < size < 2_000_000_000
            or obj.get("model_key") != "spoken_qwen2b_w4e8"
        ):
            raise ValueError("Expected spoken_qwen2b_w4e8 validation cache with pack below 2.0 GB")
        hashes[str(path)] = phase.file_sha256(path)
        if not isinstance(obj.get("text_scores"), dict) or any(
            not valid_score(obj["text_scores"].get(t)) for t in texts
        ):
            raise ValueError("Missing spoken LM candidate score")
        lms["spoken"] = {t: obj["text_scores"][t] for t in texts}
    if any(not np.isfinite(list(scores.values())).all() for scores in lms.values()):
        raise ValueError("Nonfinite LM score")
    return tuple(columns), lms


def teacher_agreement(row, active):
    votes = Counter()
    for name in active:
        if name == "C":
            continue
        seen = set()
        for rank, i in enumerate(row["beam"][name + "32"], 1):
            t = row["texts"][i]
            if t and t not in seen:
                votes[t] += 1 / rank
                seen.add(t)
    return votes


def aligned_word_support(row, active, texts):
    """Phase 0 word/insertion slots, averaging only the admitted independent beams."""
    anchor = next((row["texts"][i] for i in row["beam"]["C32"] if row["texts"][i]), "").split()
    slots = [Counter() for _ in range(2 * len(anchor) + 1)]
    aligned = {}
    for t in texts:
        hyp = t.split()
        values = [() if j % 2 == 0 else None for j in range(len(slots))]
        boundary = 0
        for i, j in aligned_indices(anchor, hyp):
            if i is None:
                values[2 * boundary] += (hyp[j],)
            else:
                values[2 * i + 1] = hyp[j] if j is not None else None
                boundary = i + 1
        aligned[t] = values
    count = 0
    for name in active:
        scores = {}
        for i in row["beam"][name + "32"]:
            t = row["texts"][i]
            if t:
                scores[t] = max(scores.get(t, -math.inf), row["lp"][name][i])
        if scores:
            count += 1
            for t, prob in zip(scores, softmax(list(scores.values())), strict=True):
                for slot, value in zip(slots, aligned[t], strict=True):
                    slot[value] += prob
    return {
        t: sum(math.log(max(1e-4, slot[v] / max(1, count))) for slot, v in zip(slots, values, strict=True))
        for t, values in aligned.items()
    }


def rank_data(rows, active, lms, columns=(), *, fusion=False, prior_mode="wave4"):
    check_experts(active)
    if prior_mode not in ("wave4", "zero"):
        raise ValueError("Invalid prior mode")
    sources = BASE_CAUSAL + tuple(k + "32" for k in active[1:]) + (("E_causal",) if fusion else ())
    features = (
        *active,
        *map(bg, active),
        *sorted(rows[0]["ctc"]),
        *columns,
        *lms,
        "words",
        *(("agreement",) if len(active) > 1 else ()),
        "word_support",
    )
    texts, starts, groups, offsets, trials = [], [], [], [], []
    path0, path_x, other0, other_x = [], [], [], []
    for j, r in enumerate(rows):
        by_text = {}
        for source in sources:
            for i in r["beam"][source]:
                t = r["texts"][i]
                if t:
                    by_text.setdefault(t, {}).setdefault(tuple(r["paths"][i]), i)
        votes = teacher_agreement(r, active)
        support = aligned_word_support(r, active, by_text)
        texts.append(list(by_text) or [""])
        offsets.append(len(starts))
        lp = r["lp"]
        for t in texts[-1]:
            starts.append(len(groups))
            trials.append(j)
            if not t:
                groups.append(len(starts) - 1)
                path0.append(0.0)
                other0.append(0.0)
                path_x.append([0.0] * len(features))
                other_x.append([0.0] * len(features))
                continue
            try:
                extra = {k: table[t] for k, table in lms.items()}
            except KeyError as exc:
                raise ValueError("Missing candidate LM score") from exc
            if "family" in extra and "qwen" in extra:
                extra["family"] = extra["family"] - extra["qwen"]
            extra.update({k: r["extra_ctc"][k][t] for k in columns})
            extra.update(words=len(t.split()), agreement=votes[t], word_support=support[t])
            for i in by_text[t].values():
                groups.append(len(starts) - 1)
                path0.append(1.00 * lp["C"][i])
                path_x.append([lp[k][i] if k in active else 0.0 for k in features])
                # An absent Qwen column is allowed only in explicitly cache-free legacy runs.
                prior = 0.0
                if prior_mode == "wave4":
                    qwen = extra["qwen"] if "qwen" in lms else 0.0
                    prior = -0.22 * lp["bg"][i] + 0.60 * qwen - extra["words"]
                other0.append(prior)
                extra.update({bg(k): -lp[bg(k)][i] for k in active})
                extra.update({k: v[i] for k, v in r["ctc"].items()})
                other_x.append([extra.get(k, 0.0) for k in features])
    return features, phase.RankData(
        texts, *map(np.asarray, (path0, path_x, other0, other_x, starts, groups, offsets, trials))
    )


def fit_weights(data, errors, active, names, ws, ag=True):
    zeros = np.zeros(len(names))
    base, dx = data.scores(zeros, jacobian=True)
    prob = data.probabilities(base)[:, None]
    center = np.add.reduceat(prob * dx, data.row_start, axis=0)
    var = np.add.reduceat(prob * (dx - center[data.trial]) ** 2, data.row_start, axis=0)
    scale = np.maximum(0.2, np.sqrt(var[active].mean(0)))
    objective = phase.listwise_objective(data, errors, active, scale)
    bounds = []
    for name, s in zip(names, scale, strict=True):
        hi = 3.0 if name.startswith("ctc_") else 0.4 if name.startswith("bg") else 1.0
        lo, hi = BOUNDS.get(name, (0.0, hi))
        if name == "word_support" and not ws:
            hi = 0.0
        if name == "agreement" and not ag:
            hi = 0.0
        bounds.append((lo * s, hi * s))
    result = minimize(
        objective,
        zeros,
        jac=True,
        bounds=bounds,
        method="L-BFGS-B",
        options={"maxiter": 150, "maxls": 40, "ftol": 1e-11},
    )
    if not np.isfinite(result.fun) or result.fun > objective(zeros)[0] + 1e-8:
        raise ValueError(f"Unstable causal fit: {result.message}")
    return result.x / scale


def fit_ranker(rows, meta, active, lms, columns=(), *, fusion=False, prior_mode="wave4"):
    if any(r["split"] != "train" for r in rows) or [r["trial"] for r in rows] != meta["calibration"]:
        raise ValueError("Expected exactly the ordered train calibration split")
    labels = [normalize(meta["cal_labels"][str(r["trial"])]) for r in rows]
    folds = np.array([int(phase.fingerprint(t)[:12], 16) % 3 for t in labels])
    if len(set(folds)) != 3:
        raise ValueError("Expected three nonempty prompt folds")
    names, data = rank_data(rows, active, lms, columns, fusion=fusion, prior_mode=prior_mode)
    errors = np.array([word_errors(ref, t)[0] for ref, ts in zip(labels, data.texts, strict=True) for t in ts])
    ag_choices = (False, True) if "agreement" in names else (False,)
    oof = {}
    for ws in (False, True):
        for ag in ag_choices:
            scores = np.empty(len(errors))
            for fold in range(3):
                hold = folds == fold
                params = fit_weights(data, errors, ~hold, names, ws, ag)
                mask = hold[data.trial]
                scores[mask] = data.scores(params)[mask]
            oof[ws, ag] = data.split(scores)
    options = [(ws, ag, tau, k) for ws, ag in oof for tau in (1.0, 0.7, 1.3, 1.6, 2.0) for k in (None, 8, 16, 32)]
    totals = dict.fromkeys(options, 0)
    for j, (ts, err) in enumerate(zip(data.texts, data.split(errors), strict=True)):
        dist = phase.edit_matrix(ts)
        for ws, ag, tau, k in options:
            ix = phase.select_mbr(ts, oof[ws, ag][j], tau, k, distances=dist)
            totals[ws, ag, tau, k] += int(err[ix])
    ws, ag, tau, k = min(options, key=totals.get)
    weights = fit_weights(data, errors, np.ones(len(rows), bool), names, ws, ag)
    return dict(
        names=list(names),
        weights=weights.tolist(),
        ws=ws,
        agreement=ag,
        tau=tau,
        top_k=k,
        oof_edits={str(b): min(v for opt, v in totals.items() if opt[0] == b) for b in (False, True)},
    )


def day_sign_flip_p(errors, baseline, days):
    """Exact two-sided randomization test of the paired total edit difference.

    Convolve the two equally likely signs for each whole day. Python integers
    retain the exact multiplicities, including ties, without enumerating 2**41 draws.
    """
    deltas = Counter()
    for err, base, day in zip(errors, baseline, days, strict=True):
        deltas[day] += int(err) - int(base)
    observed = abs(sum(deltas.values()))
    counts = {0: 1}
    for delta in deltas.values():
        updated = Counter()
        for total, n in counts.items():
            updated[total + delta] += n
            updated[total - delta] += n
        counts = updated
    return sum(n for total, n in counts.items() if abs(total) >= observed) / (1 << len(deltas))


def metrics(errors, days, words, seen):
    ids = np.arange(len(errors))
    masks = {
        "even": ids % 2 == 0,
        "odd": ids % 2 == 1,
        "unseen": ~np.isin(ids, seen),
        "days_0_38": days <= 38,
        "days_39_44": days >= 39,
    }

    def summary(mask):
        n = int(words[mask].sum())
        edits = int(errors[mask].sum())
        return dict(edits=edits, words=n, wer_pct=100 * edits / n if n else None)

    ci = phase.paired(errors, np.zeros_like(errors), days, words)["day_bootstrap_pp95"]
    strata = {k: summary(m) for k, m in masks.items()}
    return dict(**summary(ids), day_bootstrap_95_pct=ci, strata=strata,
                unseen_prompt_edits=strata["unseen"]["edits"], unseen_prompt_wer=strata["unseen"]["wer_pct"])


def evaluate(args, archived):
    require_w8(args)
    work = args.archive_work if archived else args.out_dir / "_causal_work"
    wave = phase.wave4(args.wave4)
    hashes = {str(args.wave4.resolve()): phase.file_sha256(args.wave4)}
    meta, models, rows = read_generation(work, wave, archived, args.experts, hashes)
    noise = meta.get("inherited", {}).get("profile", {}).get("noise_sd", 1.65)
    if args.cal_noise != noise:
        raise ValueError(f"Calibration noise differs from generation ({noise}); pass the matching --cal-noise")
    columns, lms = attach_caches(args, work, rows, wave, hashes)
    train, val = rows[: -phase.NUM_VAL], rows[-phase.NUM_VAL :]
    names = tuple(models)
    main = {k: v for k, v in lms.items() if k not in ("spoken", "clean_family")}
    plans = {}
    for i in range(1, len(names) + 1):
        active = names[:i]
        key = "+".join(k + "32" for k in active)
        plans[key] = active, main, (), False
        if columns:
            plans[key + "+ctc"] = active, main, columns, False
    if not archived and len(names) > 1:
        plans[key + "+E_causal"] = names, main, columns, True
    if "spoken" in lms:
        plans["spoken_qwen2b_w4e8"] = ("C",), {"qwen": lms["spoken"]}, (), False
    # Without server LMs the ordinary rows are already the exact W8 controls.
    device_rows = {}
    if "qwen" in main:
        device_lm = {"qwen": main["qwen"]}
        for active in (("C",), ("C", "R", "M")):
            if not set(active) <= set(names):
                continue
            key = "+".join(k + "32" for k in active)
            label = key
            if "family" in main or key not in plans:
                label = "on_device_w8_only" if len(active) == 1 else "on_device_w8_only+" + key
                plans[label] = active, device_lm, (), False
            device_rows[key] = label
    if "clean_family" in lms:
        clean = dict(main, family=lms["clean_family"])
        plans["clean_no_spoken_lora"] = names, clean, (), False

    # Freeze the arm using only training folds, with plan order as the tie break.
    fits = {}
    for label, (active, lm, cols, fusion) in plans.items():
        fits[label] = fit_ranker(train, meta, active, lm, cols, fusion=fusion, prior_mode=args.prior_mode)
    selected = min(fits, key=lambda label: min(fits[label]["oof_edits"].values()))

    refs = [r["text"][0] for r in wave["ledger"]["trials"]]
    days = np.array([r["day"] for r in val])
    words = np.array([len(ref.split()) for ref in refs])
    results = {}
    server_lms = list(phase.resolve_cross_family(args.cross_family_models)) if args.cross_family else []
    for label, (active, lm, cols, fusion) in plans.items():
        fit = fits[label]
        features, data = rank_data(val, active, lm, cols, fusion=fusion, prior_mode=args.prior_mode)
        if list(features) != fit["names"]:
            raise ValueError("Training/validation feature mismatch")
        predictions = [
            ts[phase.select_mbr(ts, s, fit["tau"], fit["top_k"])]
            for ts, s in zip(data.texts, data.split(data.scores(fit["weights"])), strict=True)
        ]
        errors = np.array([word_errors(r, t)[0] for r, t in zip(refs, predictions, strict=True)])
        if label == "C32":
            baseline = errors
        paired = phase.paired(errors, baseline, days, words)
        paired["day_sign_flip_p"] = day_sign_flip_p(errors, baseline, days)
        stats = metrics(errors, days, words, meta["seen_ids"])
        used = server_lms if "family" in lm else []
        if label == "clean_no_spoken_lora":
            used = [k for k in used if k != "spoken_qwen2b_lora"]
        results[label] = dict(**stats, paired_vs_C32=paired, fit=fit, predictions=predictions, server_lms=used)
        print(label, stats["edits"], stats["wer_pct"], "ws", fit["ws"], flush=True)
    settings = dict(
        archive_work=str(work.resolve()),
        wave4=str(args.wave4.resolve()),
        experts=args.experts,
        allow_missing_w8=args.allow_missing_w8,
        prior_mode=args.prior_mode,
        cal_noise=noise,
        cross_family=args.cross_family,
        cross_family_models=args.cross_family_models,
        extra_ctc_json=[f"{name}={path.resolve()}" for name, path, _ in phase.ctc_sources(args.extra_ctc_json)],
    )
    for field in ("cross_dir", "w8_cache", "spoken_qwen2b_w4e8"):
        path = getattr(args, field)
        settings[field] = str(path.resolve()) if path else None
    return dict(
        val_only=True,
        archived=archived,
        cohort=COHORT,
        split_sha256=meta["split_sha256"],
        settings=settings,
        code_sha256=code_hashes(),
        models=models,
        inputs_sha256=hashes,
        on_device_w8_only=device_rows,
        selected_by_oof_arm=selected,
        selected_by_oof_train_edits=min(fits[selected]["oof_edits"].values()),
        selected_by_oof_val_edits=results[selected]["edits"],
        selected_by_oof_val_wer=results[selected]["wer_pct"],
        unseen_prompt_edits=results[selected]["unseen_prompt_edits"],
        unseen_prompt_wer=results[selected]["unseen_prompt_wer"],
        results=results,
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val-only", required=True, action="store_true")
    p.add_argument("--stage", required=True, choices=("generate", "combine", "combine-archived", "verify"))
    p.add_argument("--out-dir", "--out", type=Path, default=phase.PAPER / "wer2_causal")
    p.add_argument("--archive-work", "--phase0-work", "--work", type=Path, default=phase.OUT / "_phase0_work")
    p.add_argument("--wave4", type=Path, default=phase.WAVE)
    p.add_argument("--cache", type=Path, default=ROOT / "data/processed/t15_b2t25_cache.h5")
    p.add_argument("--checkpoint-root", type=Path, default=ROOT / "checkpoints")
    p.add_argument("--backbone-dir", type=Path)
    p.add_argument("--experts", help="C or C,R or C,R,M (default C for generate, C,R,M for archives)")
    p.add_argument("--causal-expert", action="append", default=[], metavar="NAME=CKPT")
    p.add_argument("--step-weights", help="uniform or C:6,R:3,M:4")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--worker-id", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--extra-ctc-json", action="append", type=phase.ctc_spec, default=[])
    p.add_argument("--cross-family", action="store_true")
    p.add_argument("--cross-family-models")
    p.add_argument("--cross-dir", "--cross-family-dir", "--lm-cache-dir", type=Path)
    p.add_argument("--w8-cache", type=Path)
    p.add_argument("--allow-missing-w8", action="store_true", help="Legacy replay without an explicit W8 cache")
    p.add_argument("--prior-mode", choices=("wave4", "zero"), default="wave4")
    p.add_argument("--cal-noise", type=float, default=1.65, help="0 bypasses all calibration perturbations")
    p.add_argument("--spoken-qwen2b-w4e8", type=Path)
    return p


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if not 0 <= args.cal_noise < math.inf:
        raise ValueError("Expected finite nonnegative --cal-noise")
    for field in ("out_dir", "archive_work", "wave4", "cross_dir", "w8_cache", "spoken_qwen2b_w4e8"):
        if getattr(args, field):
            setattr(args, field, getattr(args, field).resolve())
    if any(
        d.name in {"wer2_phase0", "wer2_gateA", "wer2_gateA_plus", "wer2_gateB_x0", "_phase0_work"}
        for d in (args.out_dir, *args.out_dir.parents)
    ) or args.out_dir.is_relative_to(args.archive_work.resolve()):
        raise ValueError("Use a separate causal output directory")
    if args.stage == "generate":
        generate(args)
        return
    if args.causal_expert or args.step_weights:
        raise ValueError("Specify checkpoints and step weights at generation only")
    if (args.cross_family_models or args.cross_dir) and not args.cross_family:
        raise ValueError("Expected --cross-family")
    frozen = args.out_dir / "causal_frozen.json"
    verify = args.stage == "verify"
    ledger = args.out_dir / "reproducibility_ledger.jsonl"
    if ledger.is_symlink() or frozen.is_symlink():
        raise ValueError("Ledger and frozen report must be local files")
    if verify:
        with ledger.open() as stream:
            initial = json.loads(next(stream))
        if initial["frozen_sha256"] != phase.file_sha256(frozen) or initial["code_sha256"] != code_hashes():
            raise ValueError("REPLAY_MISMATCH: Frozen input or evaluator changed")
        original = json.loads(frozen.read_text())
        archived = original["archived"]
        # Reconstruct optional score sources from the immutable combination.
        for field, value in original["settings"].items():
            if value is None or getattr(args, field) != cli.get_default(field):
                continue
            if field == "extra_ctc_json":
                value = [phase.ctc_spec(s) for s in value]
            elif field in ("archive_work", "wave4", "cross_dir", "w8_cache", "spoken_qwen2b_w4e8"):
                value = Path(value)
            setattr(args, field, value)
    else:
        if frozen.exists() or ledger.exists():
            raise FileExistsError("Frozen result exists. Use verify or another --out-dir")
        archived = args.stage == "combine-archived"
    report = evaluate(args, archived)
    if verify:
        if phase.fingerprint(report) != phase.fingerprint(original):
            raise ValueError("REPLAY_MISMATCH: Independent refit or input fingerprint differs from frozen result")
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with frozen.open("x") as f:
            json.dump(report, f, allow_nan=False)
    entries = {}
    for name, row in report["results"].items():
        entries[name] = {k: v for k, v in row.items() if k != "predictions"}
        passed = row["wer_pct"] < 3.0 and row["paired_vs_C32"]["day_bootstrap_pp95"][1] < 0
        entries[name]["gate"] = (
            ("REPLAY_VERIFIED" if verify else "PENDING") if passed else "REJECTED_NOISE"
        )
    record = dict(
        report,
        results=entries,
        stage=args.stage,
        frozen_sha256=phase.file_sha256(frozen),
        replay_status="REPLAY_VERIFIED" if verify else "PENDING",
        scope="causal-encoder, cued turn-end decoding on prepared features (BIT-val development; BIT-test locked)",
    )
    with ledger.open("a") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
