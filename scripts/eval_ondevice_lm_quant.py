#!/usr/bin/env python3
"""Track 3: On-Device LM Quantization, Parity & Latency Benchmark (T15 BIT-val ONLY).

Strictly --val-only (BIT-test is never accessed or scored) and T15 ONLY.

Capabilities (callable via CLI subcommands or imported in tests):
  1. `fold_qwen35_lora_safetensors`: Fold a Qwen3.5-2B-Base full-attention LoRA
     adapter (r=8, alpha=16 -> scale=2.0, 24 self_attn.{q,k,v,o}_proj tensors)
     directly into safetensors weights while asserting exact SHA-256 bit-equality
     on every DeltaNet (`linear_attn`), MLP, norm, and `embed_tokens` tensor.
  2. `stage_folded_hf_cache`: Stage a folded snapshot into a clean HF_HUB_CACHE
     directory so `scripts/export_qwen35_metal.py` exports real schema-2 linear
     W4E8/W8 packs with zero modifications to the exporter.
  3. Wave-4 C32+F8 corpus builder, `bci_replay_rs` Vulkan/CPU scorer & latency/RSS
     benchmark, BF16 vs quantized log-prob drift, and exact within-T15 BIT-val
     Wave-4 fixed-weight MAP & MBR WER + paired statistics.
  4. `OLMo-2-0425-1B` architecture audit, exact projected schema-2 W8/W4E8 pack
     size computation, and fake-quantized W8/W4E8 forward scoring on T15 BIT-val.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import eval_surprisal_multilm as esm
import export_qwen35_metal as qexp

T15_VAL_INDEX_SHA256 = qexp.T15_VAL_INDEX_SHA256
ALLOWED_LORA_SUFFIX_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.self_attn\.(q|k|v|o)_proj\.weight$"
)
MOLTENVK_ICD = "/opt/homebrew/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json"
HOMEBREW_LIB = "/opt/homebrew/lib"


# ---------------------------------------------------------------------------
# 1. Exact LoRA Safetensors Folding with DeltaNet / Embedding SHA-256 Guard
# ---------------------------------------------------------------------------

def tensor_raw_sha256(tensor: torch.Tensor) -> str:
    """Compute SHA-256 over the exact raw memory representation of a CPU tensor."""
    t = tensor.detach().cpu().contiguous()
    raw = t.view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _parse_adapter_lora_pairs(adapter_dir: Path) -> tuple[float, dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, Any]]:
    cfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Expected adapter_config.json and adapter_model.safetensors in {adapter_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("peft_type") != "LORA":
        raise ValueError(f"Unsupported peft_type: {cfg.get('peft_type')!r}")
    if cfg.get("use_dora") or cfg.get("use_rslora") or cfg.get("fan_in_fan_out"):
        raise ValueError("Unsupported LoRA variant (DoRA / rsLoRA / fan_in_fan_out)")

    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    if r <= 0:
        raise ValueError(f"Invalid LoRA rank r={r}")
    scale = alpha / float(r)

    raw_a: dict[str, torch.Tensor] = {}
    raw_b: dict[str, torch.Tensor] = {}
    with safe_open(weights_path, framework="pt", device="cpu") as f:
        for key in f.keys():
            if not key.startswith("base_model.model."):
                raise ValueError(f"Unexpected adapter key prefix: {key}")
            stripped = key[len("base_model.model.") :]
            if stripped.endswith(".lora_A.weight"):
                target = stripped[: -len(".lora_A.weight")] + ".weight"
                raw_a[target] = f.get_tensor(key)
            elif stripped.endswith(".lora_B.weight"):
                target = stripped[: -len(".lora_B.weight")] + ".weight"
                raw_b[target] = f.get_tensor(key)
            else:
                raise ValueError(f"Unexpected non-LoRA tensor in adapter: {key}")

    if set(raw_a.keys()) != set(raw_b.keys()):
        raise ValueError("Mismatched lora_A and lora_B keys in adapter")

    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for target in sorted(raw_a.keys()):
        if not ALLOWED_LORA_SUFFIX_RE.match(target):
            raise ValueError(
                f"Refusing to fold non-self_attn tensor {target!r}; "
                "DeltaNet, MLP, norm, and embedding weights must stay frozen"
            )
        pairs[target] = (raw_a[target], raw_b[target])

    return scale, pairs, cfg


def fold_qwen35_lora_safetensors(
    src_snapshot: Path | str,
    adapter_dir: Path | str,
    dst_snapshot: Path | str,
    *,
    expected_lora_modules: int | None = None,
) -> dict[str, Any]:
    """Fold full-attention LoRA weights directly into Qwen3.5 safetensors snapshot.

    Copies config/tokenizer/index files preserving outer `text_config`, applies
        W <- (W.float() + (alpha / r) * (B.float() @ A.float())).to(orig_dtype)
    strictly to `model.language_model.layers.{i}.self_attn.{q,k,v,o}_proj.weight`,
    and re-reads both snapshots to assert exact SHA-256 bit-equality on every
    DeltaNet (`linear_attn`), MLP, norm, and `embed_tokens` tensor.
    """
    src = Path(src_snapshot)
    adapter = Path(adapter_dir)
    dst = Path(dst_snapshot)
    if not src.is_dir():
        raise FileNotFoundError(f"Source snapshot not found: {src}")

    scale, lora_pairs, adapter_cfg = _parse_adapter_lora_pairs(adapter)
    if expected_lora_modules is not None and len(lora_pairs) != expected_lora_modules:
        raise ValueError(f"Expected {expected_lora_modules} LoRA modules, found {len(lora_pairs)}")

    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    # Copy all non-safetensor files (config.json, tokenizer.json, index json, etc.)
    safetensor_files: list[str] = []
    for item in sorted(src.iterdir()):
        if item.is_dir():
            continue
        if item.name.endswith(".safetensors"):
            safetensor_files.append(item.name)
        else:
            shutil.copy2(item, dst / item.name)

    index_path = src / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_names = sorted(set(weight_map.values()))
    else:
        shard_names = sorted(safetensor_files)
    if not shard_names:
        raise FileNotFoundError(f"No .safetensors shards found in {src}")

    stock_untouched_sha: dict[str, str] = {}
    folded_stats: dict[str, dict[str, Any]] = {}
    expected_folded_sha: dict[str, str] = {}
    seen_lora_targets: set[str] = set()

    for shard_name in shard_names:
        src_shard = src / shard_name
        dst_shard = dst / shard_name
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(src_shard, framework="pt", device="cpu") as f:
            metadata = f.metadata()
            for key in f.keys():
                w = f.get_tensor(key)
                if key in lora_pairs:
                    a, b = lora_pairs[key]
                    delta = scale * (b.float() @ a.float())
                    if tuple(delta.shape) != tuple(w.shape):
                        raise ValueError(
                            f"LoRA shape mismatch for {key}: W={tuple(w.shape)} vs B@A={tuple(delta.shape)}"
                        )
                    w_folded = (w.float() + delta).to(w.dtype)
                    if not torch.isfinite(w_folded).all():
                        raise ValueError(f"Non-finite values after folding {key}")
                    out_tensors[key] = w_folded
                    expected_folded_sha[key] = tensor_raw_sha256(w_folded)
                    diff = (w_folded.float() - w.float()).abs()
                    folded_stats[key] = {
                        "shape": list(w.shape),
                        "dtype": str(w.dtype),
                        "delta_l2": round(float(delta.norm().item()), 6),
                        "max_abs_diff": round(float(diff.max().item()), 6),
                    }
                    seen_lora_targets.add(key)
                else:
                    stock_untouched_sha[key] = tensor_raw_sha256(w)
                    out_tensors[key] = w
        save_file(out_tensors, str(dst_shard), metadata=metadata)
        del out_tensors

    missing = set(lora_pairs.keys()) - seen_lora_targets
    if missing:
        raise ValueError(f"LoRA targets missing from source snapshot: {sorted(missing)}")

    # Post-write independent SHA-256 verification across EVERY tensor in dst_snapshot
    verified_untouched = 0
    verified_deltanet = 0
    verified_mlp = 0
    verified_norm = 0
    verified_embed = 0
    verified_folded = 0

    for shard_name in shard_names:
        with safe_open(dst / shard_name, framework="pt", device="cpu") as f:
            for key in f.keys():
                t = f.get_tensor(key)
                actual_sha = tensor_raw_sha256(t)
                if key in expected_folded_sha:
                    if actual_sha != expected_folded_sha[key]:
                        raise AssertionError(f"Folded tensor SHA mismatch after write: {key}")
                    verified_folded += 1
                else:
                    if actual_sha != stock_untouched_sha[key]:
                        raise AssertionError(f"Untouched tensor mutated during fold: {key}")
                    verified_untouched += 1
                    if ".linear_attn." in key:
                        verified_deltanet += 1
                    elif ".mlp." in key:
                        verified_mlp += 1
                    elif "norm" in key:
                        verified_norm += 1
                    elif "embed_tokens" in key:
                        verified_embed += 1

    if verified_untouched != len(stock_untouched_sha):
        raise AssertionError(
            f"Untouched tensor count mismatch: verified {verified_untouched} vs {len(stock_untouched_sha)}"
        )

    return {
        "r": int(adapter_cfg["r"]),
        "lora_alpha": float(adapter_cfg["lora_alpha"]),
        "scale": scale,
        "folded_modules": verified_folded,
        "untouched_tensors_sha256_verified": verified_untouched,
        "deltanet_tensors_verified": verified_deltanet,
        "mlp_tensors_verified": verified_mlp,
        "norm_tensors_verified": verified_norm,
        "embed_tensors_verified": verified_embed,
        "folded_module_names": sorted(folded_stats.keys()),
        "max_delta_l2": round(max(v["delta_l2"] for v in folded_stats.values()), 6),
        "mean_delta_l2": round(float(np.mean([v["delta_l2"] for v in folded_stats.values()])), 6),
    }


def stage_folded_hf_cache(
    folded_snapshot: Path | str,
    cache_root: Path | str,
    *,
    model_id: str = "Qwen/Qwen3.5-2B-Base",
    revision: str = "folded",
) -> Path:
    """Stage a folded snapshot into standard HF_HUB_CACHE layout without modifying export_qwen35_metal.py."""
    src = Path(folded_snapshot).resolve()
    root = Path(cache_root).resolve()
    repo_dir = root / ("models--" + model_id.replace("/", "--"))
    snap_parent = repo_dir / "snapshots"
    refs_dir = repo_dir / "refs"
    snap_parent.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)

    target = snap_parent / revision
    if target.is_symlink() or target.exists():
        if target.is_symlink():
            target.unlink()
        else:
            shutil.rmtree(target)
    target.symlink_to(src, target_is_directory=True)
    # huggingface_hub reads refs/main verbatim without stripping trailing newlines.
    (refs_dir / "main").write_text(revision, encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# 2. Exact Wave-4 C32+F8 Corpus Builder & Evaluation Helpers
# ---------------------------------------------------------------------------

def load_wave4_and_pools(wave4_path: Path, h5_cache_path: Path | None) -> dict[str, Any]:
    wave4 = json.loads(wave4_path.read_text(encoding="utf-8"))
    if wave4.get("val_only") is not True or wave4.get("cohort", {}).get("split") != "val":
        raise ValueError(f"Expected val-only T15 wave4 JSON at {wave4_path}")
    rows = wave4["ledger"]["trials"]
    beams = wave4["nbest"]["trials"]
    if len(rows) != 713 or len(beams) != 713 or sum(r["words"] for r in rows) != 4675:
        raise ValueError("Unexpected T15 BIT-val cohort dimensions")

    pools = [esm.build_trial_pool(r, n, ("C32", "F8"), esm.WAVE4_W_PASS2) for r, n in zip(rows, beams, strict=True)]
    edit_mats = esm.precompute_edit_matrices(pools)
    days = np.array([tr["day"] for tr in pools], dtype=np.int32)
    words = np.array([tr["words"] for tr in pools], dtype=np.int32)
    oracle_edits = np.array([int(tr["edits"].min()) for tr in pools], dtype=np.int32)

    val_refs = [r["text"][0] for r in rows]
    seen_mask = None
    if h5_cache_path is not None and h5_cache_path.exists():
        import h5py
        from bit_experiments.textmetrics import normalize

        with h5py.File(h5_cache_path, "r") as f:
            train_sents = [str(s) for s in f["train"]["sentence"].asstr()[:]]
        train_norm = {normalize(s) for s in train_sents}
        seen_mask = np.array([normalize(r) in train_norm for r in val_refs], dtype=bool)

    builtin: dict[str, list[np.ndarray]] = {}
    for pk in ("w8", "w4", "sm"):
        if all(pk in n and "period" in n[pk] for n in beams):
            arrs = []
            for n, tr in zip(beams, pools, strict=True):
                pk_map = dict(zip(n["lm_text"], n[pk]["period"], strict=True))
                arrs.append(np.array([pk_map[j] for j in tr["text_ids"]], dtype=np.float64))
            builtin[pk] = arrs

    surprisal_w8 = np.array(
        [
            esm.observable_surprisal(tr["ac_top1_text"], float(builtin["w8"][i][tr["ac_top1_pos"]]))
            for i, tr in enumerate(pools)
        ],
        dtype=np.float64,
    )

    unique_c32f8_texts = sorted({t for tr in pools for t in tr["texts"]})

    # Verify exact Wave-4 baseline parity (167 MAP / 165 MBR / 67 Oracle)
    base_map_ed, base_mbr_ed = score_fixed_wave4(pools, edit_mats, builtin["w8"])
    if int(base_map_ed.sum()) != 167 or int(base_mbr_ed.sum()) != 165 or int(oracle_edits.sum()) != 67:
        raise AssertionError(
            f"Wave-4 baseline parity mismatch: MAP={base_map_ed.sum()} MBR={base_mbr_ed.sum()} Oracle={oracle_edits.sum()}"
        )

    return {
        "wave4": wave4,
        "rows": rows,
        "beams": beams,
        "pools": pools,
        "edit_mats": edit_mats,
        "days": days,
        "words": words,
        "oracle_edits": oracle_edits,
        "seen_mask": seen_mask,
        "builtin": builtin,
        "surprisal_w8": surprisal_w8,
        "unique_c32f8_texts": unique_c32f8_texts,
        "base_map_ed": base_map_ed,
        "base_mbr_ed": base_mbr_ed,
    }


def score_fixed_wave4(
    pools: Sequence[dict[str, Any]],
    edit_mats: Sequence[np.ndarray],
    lm_list: Sequence[np.ndarray],
    *,
    lam: float = esm.WAVE4_LAMBDA_LM,
    beta: float = esm.WAVE4_BETA_WORD,
    gamma_bg: float = esm.WAVE4_GAMMA_BG,
) -> tuple[np.ndarray, np.ndarray]:
    map_ed = np.zeros(len(pools), dtype=np.int32)
    mbr_ed = np.zeros(len(pools), dtype=np.int32)
    for i, tr in enumerate(pools):
        sc = tr["acoustic"] - gamma_bg * tr["bg"] + lam * lm_list[i] + beta * tr["n_words"]
        m_idx = esm.select_map(sc)
        r_idx = esm.select_mbr(sc, edit_mats[i], temperature=1.0)
        map_ed[i] = tr["edits"][m_idx]
        mbr_ed[i] = tr["edits"][r_idx]
    return map_ed, mbr_ed


def evaluate_score_map_wave4(
    ctx: dict[str, Any],
    text_to_score: dict[str, float],
    *,
    trial_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    pools = ctx["pools"]
    edit_mats = ctx["edit_mats"]
    days = ctx["days"]
    words = ctx["words"]
    oracle_edits = ctx["oracle_edits"]
    surprisal_w8 = ctx["surprisal_w8"]
    seen_mask = ctx["seen_mask"]
    base_map_ed = ctx["base_map_ed"]
    base_mbr_ed = ctx["base_mbr_ed"]

    if trial_indices is not None:
        idxs = list(trial_indices)
        pools = [pools[i] for i in idxs]
        edit_mats = [edit_mats[i] for i in idxs]
        days = days[idxs]
        words = words[idxs]
        oracle_edits = oracle_edits[idxs]
        surprisal_w8 = surprisal_w8[idxs]
        seen_mask = seen_mask[idxs] if seen_mask is not None else None
        base_map_ed = base_map_ed[idxs]
        base_mbr_ed = base_mbr_ed[idxs]

    lm_list = [np.array([float(text_to_score[t]) for t in tr["texts"]], dtype=np.float64) for tr in pools]
    map_ed, mbr_ed = score_fixed_wave4(pools, edit_mats, lm_list)

    return {
        "fixed_map": {
            "strata": esm.stratified_metrics(map_ed, oracle_edits, words, days, surprisal_w8, seen_mask),
            "vs_wave4_mbr_165": esm.paired_stats(map_ed, base_mbr_ed, words, days),
            "vs_wave4_map_167": esm.paired_stats(map_ed, base_map_ed, words, days),
        },
        "fixed_mbr_T1": {
            "strata": esm.stratified_metrics(mbr_ed, oracle_edits, words, days, surprisal_w8, seen_mask),
            "vs_wave4_mbr_165": esm.paired_stats(mbr_ed, base_mbr_ed, words, days),
            "vs_wave4_map_167": esm.paired_stats(mbr_ed, base_map_ed, words, days),
        },
    }


def logprob_drift_stats(
    ref_map: dict[str, float],
    cand_map: dict[str, float],
    texts: Sequence[str],
) -> dict[str, Any]:
    ref = np.array([float(ref_map[t]) for t in texts], dtype=np.float64)
    cand = np.array([float(cand_map[t]) for t in texts], dtype=np.float64)
    signed = cand - ref
    abs_diff = np.abs(signed)
    pearson = float(np.corrcoef(ref, cand)[0, 1]) if len(texts) > 1 else 1.0
    from scipy.stats import spearmanr

    spearman = float(spearmanr(ref, cand).statistic) if len(texts) > 1 else 1.0
    return {
        "n_texts": len(texts),
        "max_abs_diff": round(float(abs_diff.max()), 6),
        "p99_abs_diff": round(float(np.percentile(abs_diff, 99)), 6),
        "p95_abs_diff": round(float(np.percentile(abs_diff, 95)), 6),
        "median_abs_diff": round(float(np.median(abs_diff)), 6),
        "mean_abs_diff": round(float(abs_diff.mean()), 6),
        "mean_signed_diff": round(float(signed.mean()), 6),
        "std_signed_diff": round(float(signed.std()), 6),
        "pearson_r": round(pearson, 8),
        "spearman_r": round(spearman, 8),
    }


def write_qwen_corpus(path: Path, candidates: Sequence[str], fmt: str = "sentPeriod") -> Path:
    payload = {
        "split": "val",
        "val_index_sha256": T15_VAL_INDEX_SHA256,
        "format": fmt,
        "candidates": list(candidates),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def select_stratified_trial_indices(pools: Sequence[dict[str, Any]], n: int) -> list[int]:
    """Deterministic stratified subset spread evenly across the 713 T15 validation trials (sorted by day, id)."""
    order = sorted(range(len(pools)), key=lambda i: (pools[i]["day"], pools[i]["id"]))
    if n >= len(order):
        return sorted(order)
    picks = [order[int(round(k * (len(order) - 1) / (n - 1)))] for k in range(n)]
    return sorted(set(picks))


def build_latency_50trial_corpus(pools: Sequence[dict[str, Any]], out_path: Path, *, n_trials: int = 50, per_trial_k: int = 16) -> dict[str, Any]:
    """Build a realistic 50-trial T15 val turn-end rescoring corpus (exact 16 candidates/trial -> 1 batch/trial)."""
    trial_idxs = select_stratified_trial_indices(pools, n_trials)
    candidates: list[str] = []
    actual_counts: list[int] = []
    for idx in trial_idxs:
        tr = pools[idx]
        # Rank candidates by raw acoustic score (top-16 turn-end beam)
        order = np.argsort(-tr["acoustic"], kind="stable")
        picked = [tr["texts"][j] for j in order[:per_trial_k]]
        actual_counts.append(len(picked))
        # Pad rare <16 trials by repeating last candidate so every 16-item chunk aligns 1-to-1 with a trial
        while len(picked) < per_trial_k:
            picked.append(picked[-1])
        candidates.extend(picked)
    write_qwen_corpus(out_path, candidates, fmt="sentPeriod")
    return {
        "n_trials": len(trial_idxs),
        "trial_indices": trial_idxs,
        "per_trial_k": per_trial_k,
        "total_candidates": len(candidates),
        "min_unique_cands_per_trial": int(min(actual_counts)),
        "mean_unique_cands_per_trial": round(float(np.mean(actual_counts)), 2),
        "corpus_path": str(out_path),
    }


def run_bci_replay_qwen(
    bci_bin: Path,
    pack_dir: Path,
    corpus_path: Path,
    out_json: Path,
    *,
    backend: str = "vulkan",
    threads: int = 4,
    incremental: bool = False,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """Run bci_replay_rs --val-only --qwen35 under /usr/bin/time -l to capture report + peak RSS."""
    meta_path = out_json.with_suffix(".meta.json")
    if skip_existing and out_json.is_file() and out_json.stat().st_size > 0:
        try:
            report = json.loads(out_json.read_text(encoding="utf-8"))
            corpus_n = len(json.loads(corpus_path.read_text(encoding="utf-8"))["candidates"])
            scores = report.get("scores") if isinstance(report, dict) else None
            inc_ok = (not incremental) or bool(report.get("incremental_batches"))
            if isinstance(scores, list) and len(scores) == corpus_n and inc_ok:
                meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
                peak_rss_bytes = meta.get("peak_rss_bytes", report.get("vm_hwm_bytes"))
                peak_footprint_bytes = meta.get("peak_footprint_bytes")
                wall_sec = meta.get("wall_sec")
                print(f"[qwen] Reusing existing valid output: {out_json}", flush=True)
                return {
                    "report": report,
                    "wall_sec": wall_sec,
                    "peak_rss_bytes": peak_rss_bytes,
                    "peak_rss_mib": round(peak_rss_bytes / (1024**2), 2) if peak_rss_bytes is not None else None,
                    "peak_footprint_bytes": peak_footprint_bytes,
                    "peak_footprint_mib": round(peak_footprint_bytes / (1024**2), 2)
                    if peak_footprint_bytes is not None
                    else None,
                    "reused_existing": True,
                }
        except (json.JSONDecodeError, KeyError, OSError):
            pass

    env = os.environ.copy()
    if backend == "vulkan":
        env["VK_ICD_FILENAMES"] = MOLTENVK_ICD
        prev_dyld = env.get("DYLD_FALLBACK_LIBRARY_PATH", "")
        env["DYLD_FALLBACK_LIBRARY_PATH"] = f"{HOMEBREW_LIB}:{prev_dyld}" if prev_dyld else HOMEBREW_LIB

    cmd = [
        "/usr/bin/time",
        "-l",
        str(bci_bin),
        "--val-only",
        "--qwen35",
        str(pack_dir),
        "--corpus",
        str(corpus_path),
        "--backend",
        backend,
        "--threads",
        str(threads),
        "--out",
        str(out_json),
    ]
    if incremental:
        cmd.append("--incremental-qwen")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"bci_replay_rs failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    peak_rss_bytes = None
    peak_footprint_bytes = None
    for line in proc.stderr.splitlines():
        m = re.match(r"^\s*(\d+)\s+maximum resident set size", line)
        if m:
            peak_rss_bytes = int(m.group(1))
        m2 = re.match(r"^\s*(\d+)\s+peak memory footprint", line)
        if m2:
            peak_footprint_bytes = int(m2.group(1))

    meta_payload = {
        "wall_sec": round(wall_s, 3),
        "peak_rss_bytes": peak_rss_bytes,
        "peak_footprint_bytes": peak_footprint_bytes,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")

    report = json.loads(out_json.read_text(encoding="utf-8"))
    return {
        "report": report,
        "wall_sec": round(wall_s, 3),
        "peak_rss_bytes": peak_rss_bytes,
        "peak_rss_mib": round(peak_rss_bytes / (1024**2), 2) if peak_rss_bytes is not None else None,
        "peak_footprint_bytes": peak_footprint_bytes,
        "peak_footprint_mib": round(peak_footprint_bytes / (1024**2), 2) if peak_footprint_bytes is not None else None,
    }


def run_bci_replay_qwen_sharded(
    bci_bin: Path,
    pack_dir: Path,
    unique_texts: Sequence[str],
    full_corpus: Path,
    full_out: Path,
    *,
    backend: str = "vulkan",
    threads: int = 4,
    skip_existing: bool = False,
    shard_size: int = 0,
) -> dict[str, Any]:
    """Score full corpus via bci_replay_rs, optionally splitting at multiples of 16 for exact batch parity."""
    if shard_size <= 0 or shard_size >= len(unique_texts) or (skip_existing and full_out.is_file() and full_out.stat().st_size > 0):
        return run_bci_replay_qwen(
            bci_bin,
            pack_dir,
            full_corpus,
            full_out,
            backend=backend,
            threads=threads,
            incremental=False,
            skip_existing=skip_existing,
        )
    if shard_size % 16 != 0:
        raise ValueError(f"shard_size must be a multiple of 16 to preserve exact 16-item trie batches; got {shard_size}")

    all_scores: list[float] = []
    all_flat: list[float] = []
    total_wall = 0.0
    max_rss_bytes: int | None = None
    max_fp_bytes: int | None = None
    last_rep: dict[str, Any] = {}
    n_shards = (len(unique_texts) + shard_size - 1) // shard_size
    for idx in range(n_shards):
        lo = idx * shard_size
        hi = min(len(unique_texts), lo + shard_size)
        sub_corpus = full_out.parent / f"{full_out.stem}_shard{idx}_corpus.json"
        sub_out = full_out.parent / f"{full_out.stem}_shard{idx}.json"
        write_qwen_corpus(sub_corpus, unique_texts[lo:hi], fmt="sentPeriod")
        print(f"[qwen] Shard {idx + 1}/{n_shards} ({lo}:{hi}, {hi - lo} texts) -> {sub_out.name}", flush=True)
        res = run_bci_replay_qwen(
            bci_bin,
            pack_dir,
            sub_corpus,
            sub_out,
            backend=backend,
            threads=threads,
            incremental=False,
            skip_existing=skip_existing,
        )
        rep = res["report"]
        last_rep = rep
        all_scores.extend(float(x) for x in rep["scores"])
        all_flat.extend(float(x) for x in rep["flat_scores"])
        if res["wall_sec"] is not None:
            total_wall += float(res["wall_sec"])
        if res["peak_rss_bytes"] is not None:
            max_rss_bytes = res["peak_rss_bytes"] if max_rss_bytes is None else max(max_rss_bytes, res["peak_rss_bytes"])
        if res["peak_footprint_bytes"] is not None:
            max_fp_bytes = res["peak_footprint_bytes"] if max_fp_bytes is None else max(max_fp_bytes, res["peak_footprint_bytes"])

    merged_report = {
        "backend": last_rep.get("backend", backend),
        "schema": last_rep.get("schema"),
        "weight_bytes": last_rep.get("weight_bytes"),
        "vm_hwm_bytes": max_rss_bytes,
        "sharded_n_shards": n_shards,
        "shard_size": shard_size,
        "scores": all_scores,
        "flat_scores": all_flat,
    }
    full_out.write_text(json.dumps(merged_report), encoding="utf-8")
    meta_path = full_out.with_suffix(".meta.json")
    meta_path.write_text(
        json.dumps(
            {
                "wall_sec": round(total_wall, 3),
                "peak_rss_bytes": max_rss_bytes,
                "peak_footprint_bytes": max_fp_bytes,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "report": merged_report,
        "wall_sec": round(total_wall, 3),
        "peak_rss_bytes": max_rss_bytes,
        "peak_rss_mib": round(max_rss_bytes / (1024**2), 2) if max_rss_bytes is not None else None,
        "peak_footprint_bytes": max_fp_bytes,
        "peak_footprint_mib": round(max_fp_bytes / (1024**2), 2) if max_fp_bytes is not None else None,
    }


def extract_timing_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Extract per-mode all & warm (dropping batch 0) p50/p95/mean ms from a bci_replay_rs report."""
    out: dict[str, Any] = {
        "backend": report.get("backend"),
        "weight_bytes": report.get("weight_bytes"),
        "vm_hwm_bytes": report.get("vm_hwm_bytes"),
        "vm_rss_bytes": report.get("vm_rss_bytes"),
        "modes": {},
    }
    mode_timings = report.get("mode_timings", {})
    if isinstance(mode_timings, dict):
        for mode, stats in mode_timings.items():
            if not isinstance(stats, dict):
                continue
            chunk_ms = stats.get("chunk_ms")
            if isinstance(chunk_ms, list) and chunk_ms:
                arr = np.array([float(x) for x in chunk_ms], dtype=np.float64)
                warm = arr[1:] if len(arr) > 1 else arr
                out["modes"][mode] = {
                    "all": {
                        "count": int(len(arr)),
                        "p50_ms": round(float(np.percentile(arr, 50)), 3),
                        "p95_ms": round(float(np.percentile(arr, 95)), 3),
                        "mean_ms": round(float(arr.mean()), 3),
                        "max_ms": round(float(arr.max()), 3),
                    },
                    "warm": {
                        "count": int(len(warm)),
                        "p50_ms": round(float(np.percentile(warm, 50)), 3),
                        "p95_ms": round(float(np.percentile(warm, 95)), 3),
                        "mean_ms": round(float(warm.mean()), 3),
                        "max_ms": round(float(warm.max()), 3),
                    },
                    "reported_latency_ms": stats.get("latency_ms"),
                }
    inc_batches = report.get("incremental_batches")
    if isinstance(inc_batches, list) and inc_batches:
        all_ms = np.array([float(b["lm_ms"]) for b in inc_batches], dtype=np.float64)
        warm_ms = all_ms[1:] if len(all_ms) > 1 else all_ms
        cache_hits = [int(b.get("cache_hit_tokens", 0)) for b in inc_batches]
        out["incremental_lm_ms_all"] = {
            "count": int(len(all_ms)),
            "p50_ms": round(float(np.percentile(all_ms, 50)), 3),
            "p95_ms": round(float(np.percentile(all_ms, 95)), 3),
            "mean_ms": round(float(all_ms.mean()), 3),
            "max_ms": round(float(all_ms.max()), 3),
        }
        out["incremental_lm_ms_warm"] = {
            "count": int(len(warm_ms)),
            "p50_ms": round(float(np.percentile(warm_ms, 50)), 3),
            "p95_ms": round(float(np.percentile(warm_ms, 95)), 3),
            "mean_ms": round(float(warm_ms.mean()), 3),
            "max_ms": round(float(warm_ms.max()), 3),
        }
        out["mean_cache_hit_tokens"] = round(float(np.mean(cache_hits)), 2)
        out["incremental_sentence_max_abs"] = report.get("incremental_sentence_max_abs")
        out["incremental_token_max_abs"] = report.get("incremental_token_max_abs")
    return out


# ---------------------------------------------------------------------------
# 3. Fake Quantization (exact export_qwen35_metal.py + symmetric/per-row)
#    and OLMo-2-0425-1B Architecture & Quantization Sensitivity Audit
# ---------------------------------------------------------------------------

def fake_quantize_group32_qwen_format(w: torch.Tensor, bits: int, refine: int = 2) -> torch.Tensor:
    """Exact quantize -> dequantize matching `scripts/export_qwen35_metal.py:quantize()`."""
    if w.ndim != 2 or w.shape[1] % 32 != 0:
        raise ValueError(f"Expected 2D matrix with cols % 32 == 0, got {tuple(w.shape)}")
    orig_dtype = w.dtype
    orig_shape = w.shape
    q_np, params_np = qexp.quantize(w.detach().cpu(), bits, refine)
    if bits == 16:
        return torch.from_numpy(q_np).reshape(orig_shape).to(orig_dtype)
    if bits == 8:
        q = torch.from_numpy(q_np.view(np.int8)).float()
        scale = torch.from_numpy(params_np).float()
        deq = (q * scale).reshape(orig_shape)
        return deq.to(orig_dtype)
    if bits in (4, 6):
        q = torch.from_numpy(q_np).float()
        params = torch.from_numpy(params_np).float()
        scale = params[:, 0:1]
        bias = params[:, 1:2]
        deq = (q * scale + bias).reshape(orig_shape)
        return deq.to(orig_dtype)
    raise ValueError(f"Unsupported bits={bits}")


def fake_quantize_symmetric_group32_w4(w: torch.Tensor) -> torch.Tensor:
    """Group-32 symmetric signed int4 [-7, 7] with FP16 scale."""
    if w.ndim != 2 or w.shape[1] % 32 != 0:
        raise ValueError(f"Expected 2D matrix with cols % 32 == 0, got {tuple(w.shape)}")
    orig_dtype = w.dtype
    x = w.detach().cpu().float().reshape(-1, 32)
    scale = (x.abs().amax(dim=1, keepdim=True) / 7.0).half().clamp_min_(2**-24)
    q = torch.round(x / scale.float()).clamp_(-7, 7)
    return (q * scale.float()).reshape(w.shape).to(orig_dtype)


def fake_quantize_per_row_w8(w: torch.Tensor) -> torch.Tensor:
    """Per-row symmetric signed int8 [-127, 127] with FP16 scale."""
    if w.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {tuple(w.shape)}")
    orig_dtype = w.dtype
    x = w.detach().cpu().float()
    scale = (x.abs().amax(dim=1, keepdim=True) / 127.0).half().clamp_min_(2**-24)
    q = torch.round(x / scale.float()).clamp_(-127, 127)
    return (q * scale.float()).to(orig_dtype)


def project_olmo2_pack_bytes(model: Any, cfg: Any) -> dict[str, Any]:
    """Compute exact parameter count & projected schema-2 linear pack sizes for OLMo-2-0425-1B."""
    def align(offset: int, a: int) -> int:
        return (offset + a - 1) // a * a

    def matrix_bytes_schema2(rows: int, cols: int, bits: int) -> int:
        groups = cols // 32
        if bits == 8:
            # group-32 int8 codes (1B) + FP16 scale (2B per 32)
            return rows * cols + rows * groups * 2
        if bits == 4:
            # group-32 uint4 packed (0.5B) + FP16 scale + FP16 offset (4B per 32)
            return (rows * cols) // 2 + rows * groups * 4
        if bits == 16:
            return rows * cols * 2
        raise ValueError(bits)

    def matrix_bytes_per_row_w8(rows: int, cols: int) -> int:
        return rows * cols + rows * 2

    def matrix_bytes_sym_g32_w4(rows: int, cols: int) -> int:
        return (rows * cols) // 2 + rows * (cols // 32) * 2

    total_params = 0
    unique_params = 0
    seen_ptrs: set[int] = set()
    tensor_inventory: list[dict[str, Any]] = []

    tie_emb = bool(getattr(cfg, "tie_word_embeddings", False))
    for name, p in model.named_parameters():
        n_el = p.numel()
        total_params += n_el
        ptr = p.data_ptr()
        is_alias = ptr in seen_ptrs
        if not is_alias:
            seen_ptrs.add(ptr)
            unique_params += n_el
        tensor_inventory.append({
            "name": name,
            "shape": list(p.shape),
            "numel": int(n_el),
            "dtype": str(p.dtype),
            "is_tied_alias": is_alias,
        })

    # Compute exact byte sizes for:
    # (a) exact export_qwen35_metal.py schema-2 linear format (group-32 affine W4 / group-32 W8, FP32 norms, 256B align, 16KB page)
    # (b) per-row W8 + group-32 sym W4 variant (and both actual tying vs hypothetical tied embedding)
    def calc_pack(linear_bits: int, emb_bits: int, *, use_per_row_w8: bool = False, use_sym_w4: bool = False, force_tied: bool = False) -> int:
        off = 0
        for item in tensor_inventory:
            if item["is_tied_alias"]:
                continue
            if force_tied and item["name"] == "lm_head.weight":
                continue
            off = align(off, 256)
            shape = item["shape"]
            name = item["name"]
            if len(shape) == 2:
                rows, cols = shape
                is_emb = ("embed_tokens" in name) or (name == "lm_head.weight")
                b = emb_bits if is_emb else linear_bits
                if b == 8 and use_per_row_w8:
                    sz = matrix_bytes_per_row_w8(rows, cols)
                elif b == 4 and use_sym_w4:
                    sz = matrix_bytes_sym_g32_w4(rows, cols)
                else:
                    sz = matrix_bytes_schema2(rows, cols, b)
                off += sz
            else:
                off += int(item["numel"]) * 4
        return align(off, 16384)

    bytes_schema2_w8 = calc_pack(8, 8)
    bytes_schema2_w4e8 = calc_pack(4, 8)
    bytes_schema2_w4e8_if_tied = calc_pack(4, 8, force_tied=True)
    bytes_schema2_w8_if_tied = calc_pack(8, 8, force_tied=True)
    bytes_per_row_w8 = calc_pack(8, 8, use_per_row_w8=True)
    bytes_sym_g32_w4_per_row_e8 = calc_pack(4, 8, use_per_row_w8=True, use_sym_w4=True)

    # Architectural inspection on layer 0 & final norm
    layer0 = model.model.layers[0]
    attn0 = layer0.self_attn
    q_norm_shape = list(attn0.q_norm.weight.shape) if hasattr(attn0, "q_norm") else None
    k_norm_shape = list(attn0.k_norm.weight.shape) if hasattr(attn0, "k_norm") else None
    post_attn_norm_mean = float(layer0.post_attention_layernorm.weight.float().mean().item())
    post_ff_norm_mean = float(layer0.post_feedforward_layernorm.weight.float().mean().item())
    final_norm_mean = float(model.model.norm.weight.float().mean().item())
    has_input_ln = hasattr(layer0, "input_layernorm")

    return {
        "model_type": getattr(cfg, "model_type", None),
        "architectures": list(getattr(cfg, "architectures", []) or []),
        "num_hidden_layers": int(cfg.num_hidden_layers),
        "hidden_size": int(cfg.hidden_size),
        "intermediate_size": int(cfg.intermediate_size),
        "num_attention_heads": int(cfg.num_attention_heads),
        "num_key_value_heads": int(cfg.num_key_value_heads),
        "head_dim": int(cfg.hidden_size // cfg.num_attention_heads),
        "vocab_size": int(cfg.vocab_size),
        "rms_norm_eps": float(getattr(cfg, "rms_norm_eps", 0.0)),
        "rope_theta": float(getattr(cfg, "rope_theta", 0.0)),
        "tie_word_embeddings_config": tie_emb,
        "embed_and_lm_head_share_storage": bool(
            model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()
        ),
        "total_params_including_aliases": int(total_params),
        "unique_params": int(unique_params),
        "arch_verification": {
            "full_projection_qk_norm": (q_norm_shape == [int(cfg.hidden_size)] and k_norm_shape == [int(cfg.hidden_size)]),
            "q_norm_weight_shape": q_norm_shape,
            "k_norm_weight_shape": k_norm_shape,
            "has_pre_input_layernorm": has_input_ln,
            "post_norm_rmsnorm": (hasattr(layer0, "post_attention_layernorm") and hasattr(layer0, "post_feedforward_layernorm")),
            "un_offset_rmsnorm_means": {
                "layer0_post_attention_norm_mean": round(post_attn_norm_mean, 4),
                "layer0_post_feedforward_norm_mean": round(post_ff_norm_mean, 4),
                "final_norm_mean": round(final_norm_mean, 4),
            },
            "attention_bias": bool(getattr(cfg, "attention_bias", False)),
            "mlp_bias": bool(getattr(cfg, "mlp_bias", False)),
        },
        "projected_pack_bytes": {
            "schema2_g32_w8_actual": bytes_schema2_w8,
            "schema2_g32_w8_actual_gb": round(bytes_schema2_w8 / 1e9, 4),
            "schema2_g32_w8_actual_gib": round(bytes_schema2_w8 / (1024**3), 4),
            "schema2_g32_w4e8_actual": bytes_schema2_w4e8,
            "schema2_g32_w4e8_actual_gb": round(bytes_schema2_w4e8 / 1e9, 4),
            "schema2_g32_w4e8_actual_gib": round(bytes_schema2_w4e8 / (1024**3), 4),
            "schema2_g32_w8_if_tied": bytes_schema2_w8_if_tied,
            "schema2_g32_w8_if_tied_gb": round(bytes_schema2_w8_if_tied / 1e9, 4),
            "schema2_g32_w4e8_if_tied": bytes_schema2_w4e8_if_tied,
            "schema2_g32_w4e8_if_tied_gb": round(bytes_schema2_w4e8_if_tied / 1e9, 4),
            "per_row_w8_actual": bytes_per_row_w8,
            "per_row_w8_actual_gb": round(bytes_per_row_w8 / 1e9, 4),
            "sym_g32_w4_per_row_e8_actual": bytes_sym_g32_w4_per_row_e8,
            "sym_g32_w4_per_row_e8_actual_gb": round(bytes_sym_g32_w4_per_row_e8 / 1e9, 4),
        },
    }


def apply_fake_quant_olmo2(
    base_state: dict[str, torch.Tensor],
    model: Any,
    *,
    mode: str,
) -> dict[str, int]:
    """Load fake-quantized weights from `base_state` into `model` in-place.

    Modes:
      - `schema2_w8`: exact export_qwen35_metal.py group-32 W8 on all 2D matrices (incl. embed_tokens & lm_head)
      - `schema2_w4e8`: exact export_qwen35_metal.py group-32 affine W4 (refine=2) on linear layers, group-32 W8 on embed_tokens & lm_head
      - `per_row_w8`: per-row symmetric W8 on all 2D matrices
      - `sym_g32_w4_per_row_e8`: symmetric group-32 W4 on linear layers, per-row W8 on embed_tokens & lm_head
    """
    counts = {"linear_quantized": 0, "embed_quantized": 0, "fp_kept": 0}
    with torch.no_grad():
        for name, param in model.named_parameters():
            src = base_state[name]
            if src.ndim == 2:
                is_emb = ("embed_tokens" in name) or (name == "lm_head.weight")
                if mode == "schema2_w8":
                    q = fake_quantize_group32_qwen_format(src, 8, refine=2)
                elif mode == "schema2_w4e8":
                    q = fake_quantize_group32_qwen_format(src, 8 if is_emb else 4, refine=2)
                elif mode == "per_row_w8":
                    q = fake_quantize_per_row_w8(src)
                elif mode == "sym_g32_w4_per_row_e8":
                    q = fake_quantize_per_row_w8(src) if is_emb else fake_quantize_symmetric_group32_w4(src)
                else:
                    raise ValueError(f"Unknown fake-quant mode: {mode}")
                param.copy_(q.to(device=param.device, dtype=param.dtype))
                if is_emb:
                    counts["embed_quantized"] += 1
                else:
                    counts["linear_quantized"] += 1
            else:
                param.copy_(src.to(device=param.device, dtype=param.dtype))
                counts["fp_kept"] += 1
    return counts


# ---------------------------------------------------------------------------
# CLI Entrypoints
# ---------------------------------------------------------------------------

def cmd_fold(args: argparse.Namespace) -> None:
    if not args.val_only:
        raise ValueError("Expected --val-only")
    info = fold_qwen35_lora_safetensors(
        args.src_snapshot,
        args.adapter_dir,
        args.dst_snapshot,
        expected_lora_modules=args.expected_lora_modules,
    )
    if args.stage_hf_cache:
        staged = stage_folded_hf_cache(args.dst_snapshot, args.stage_hf_cache, model_id=args.model_id)
        info["staged_hf_snapshot"] = str(staged)
    print(json.dumps(info, indent=2))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def cmd_eval_qwen(args: argparse.Namespace) -> None:
    if not args.val_only:
        raise ValueError("Expected --val-only")
    ctx = load_wave4_and_pools(args.wave4_json, args.h5_cache)
    bf16_cache = json.loads(args.bf16_cache.read_text(encoding="utf-8"))
    bf16_scores: dict[str, float] = {k: float(v) for k, v in bf16_cache["text_scores"].items()}

    unique_texts = ctx["unique_c32f8_texts"]
    full_corpus = args.work_dir / "t15_val_c32f8_full_corpus.json"
    write_qwen_corpus(full_corpus, unique_texts, fmt="sentPeriod")

    lat_corpus = args.work_dir / "t15_val_50trial_latency_corpus.json"
    lat_meta = build_latency_50trial_corpus(ctx["pools"], lat_corpus, n_trials=50, per_trial_k=16)

    # BF16 reference evaluation
    out: dict[str, Any] = {
        "val_only": True,
        "participant": "T15",
        "split": "val",
        "val_index_sha256": T15_VAL_INDEX_SHA256,
        "unique_c32f8_texts": len(unique_texts),
        "latency_50trial_meta": lat_meta,
        "bf16_spoken_qwen2b_lora": evaluate_score_map_wave4(ctx, bf16_scores),
        "packs": {},
    }

    # Evaluate wave4 archived stock w8 and w4 as apples-to-apples controls
    stock_w8_map: dict[str, float] = {}
    stock_w4_map: dict[str, float] = {}
    for i, tr in enumerate(ctx["pools"]):
        for t, s8, s4 in zip(tr["texts"], ctx["builtin"]["w8"][i], ctx["builtin"]["w4"][i], strict=True):
            stock_w8_map[t] = float(s8)
            stock_w4_map[t] = float(s4)
    out["archived_stock_w8"] = evaluate_score_map_wave4(ctx, stock_w8_map)
    out["archived_stock_w4"] = evaluate_score_map_wave4(ctx, stock_w4_map)

    for spec in args.pack:
        label, pack_path_str = spec.split("=", 1)
        pack_dir = Path(pack_path_str)
        manifest = json.loads((pack_dir / "qwen35_manifest.json").read_text(encoding="utf-8"))
        print(f"[qwen] Scoring full 713-trial C32+F8 ({len(unique_texts)} unique) for {label} on Vulkan...", flush=True)
        full_out = args.work_dir / f"bci_full_{label}_vulkan.json"
        full_run = run_bci_replay_qwen_sharded(
            args.bci_bin,
            pack_dir,
            unique_texts,
            full_corpus,
            full_out,
            backend="vulkan",
            threads=4,
            skip_existing=args.skip_existing,
            shard_size=args.full_shard_size,
        )
        rep = full_run["report"]
        trie_scores = rep["scores"]
        flat_scores = rep["flat_scores"]
        if len(trie_scores) != len(unique_texts):
            raise RuntimeError(f"Expected {len(unique_texts)} scores, got {len(trie_scores)}")
        trie_vs_flat_max = float(max(abs(a - b) for a, b in zip(trie_scores, flat_scores, strict=True)))
        pack_score_map = dict(zip(unique_texts, (float(x) for x in trie_scores), strict=True))

        # Compare against BF16 spoken_qwen2b_lora (or archived stock w4/w8 if stock pack)
        drift_vs_bf16_spoken = logprob_drift_stats(bf16_scores, pack_score_map, unique_texts)
        drift_vs_archived_w4 = logprob_drift_stats(stock_w4_map, pack_score_map, unique_texts)
        drift_vs_archived_w8 = logprob_drift_stats(stock_w8_map, pack_score_map, unique_texts)

        # Evaluate full 713-trial Wave-4 C32+F8 WER
        wer_eval = evaluate_score_map_wave4(ctx, pack_score_map)

        # Save compact score map for downstream 2-family combo check
        scores_cache_path = args.work_dir / f"scores_{label}.json"
        scores_cache_path.write_text(json.dumps(pack_score_map), encoding="utf-8")

        # Latency & peak RSS on 50-trial realistic corpus (Vulkan + CPU 4-thread, incremental + trie)
        print(f"[qwen] Benchmarking 50-trial latency & RSS for {label} (Vulkan + CPU-4t)...", flush=True)
        lat_vk_out = args.work_dir / f"bci_lat50_{label}_vulkan.json"
        lat_vk = run_bci_replay_qwen(
            args.bci_bin,
            pack_dir,
            lat_corpus,
            lat_vk_out,
            backend="vulkan",
            threads=4,
            incremental=True,
            skip_existing=args.skip_existing,
        )
        lat_cpu_out = args.work_dir / f"bci_lat50_{label}_cpu4.json"
        lat_cpu = run_bci_replay_qwen(
            args.bci_bin,
            pack_dir,
            lat_corpus,
            lat_cpu_out,
            backend="cpu",
            threads=4,
            incremental=True,
            skip_existing=args.skip_existing,
        )

        out["packs"][label] = {
            "pack_dir": str(pack_dir),
            "schema": manifest.get("schema"),
            "layout": manifest.get("layout"),
            "weight_bytes": int(manifest["weightBytes"]),
            "weight_gb": round(int(manifest["weightBytes"]) / 1e9, 4),
            "weight_gib": round(int(manifest["weightBytes"]) / (1024**3), 4),
            "weight_sha256": manifest.get("weightSHA256"),
            "full_713_vulkan_wall_sec": full_run["wall_sec"],
            "full_713_vulkan_peak_rss_mib": full_run["peak_rss_mib"],
            "trie_vs_flat_max_abs_diff": round(trie_vs_flat_max, 8),
            "drift_vs_bf16_spoken": drift_vs_bf16_spoken,
            "drift_vs_archived_stock_w4": drift_vs_archived_w4,
            "drift_vs_archived_stock_w8": drift_vs_archived_w8,
            "wave4_c32f8_eval": wer_eval,
            "latency_50trial_vulkan": {
                "wall_sec": lat_vk["wall_sec"],
                "peak_rss_mib": lat_vk["peak_rss_mib"],
                "peak_footprint_mib": lat_vk["peak_footprint_mib"],
                "timings": extract_timing_summary(lat_vk["report"]),
            },
            "latency_50trial_cpu_4t": {
                "wall_sec": lat_cpu["wall_sec"],
                "peak_rss_mib": lat_cpu["peak_rss_mib"],
                "peak_footprint_mib": lat_cpu["peak_footprint_mib"],
                "timings": extract_timing_summary(lat_cpu["report"]),
            },
            "scores_cache_path": str(scores_cache_path),
        }
        print(
            f"[qwen] {label}: MAP={wer_eval['fixed_map']['strata']['overall']['edits']} "
            f"({wer_eval['fixed_map']['strata']['overall']['wer_pct']:.2f}%), "
            f"MBR={wer_eval['fixed_mbr_T1']['strata']['overall']['edits']} "
            f"({wer_eval['fixed_mbr_T1']['strata']['overall']['wer_pct']:.2f}%), "
            f"drift_med={drift_vs_bf16_spoken['median_abs_diff']:.4f}, "
            f"r={drift_vs_bf16_spoken['pearson_r']:.6f}",
            flush=True,
        )

    for spec in args.latency_only_pack:
        label, pack_path_str = spec.split("=", 1)
        pack_dir = Path(pack_path_str)
        manifest = json.loads((pack_dir / "qwen35_manifest.json").read_text(encoding="utf-8"))
        print(f"[qwen] Benchmarking 50-trial latency, RSS & archived-W4 parity for {label}...", flush=True)
        lat_vk_out = args.work_dir / f"bci_lat50_{label}_vulkan.json"
        lat_vk = run_bci_replay_qwen(
            args.bci_bin,
            pack_dir,
            lat_corpus,
            lat_vk_out,
            backend="vulkan",
            threads=4,
            incremental=True,
            skip_existing=args.skip_existing,
        )
        lat_cpu_out = args.work_dir / f"bci_lat50_{label}_cpu4.json"
        lat_cpu = run_bci_replay_qwen(
            args.bci_bin,
            pack_dir,
            lat_corpus,
            lat_cpu_out,
            backend="cpu",
            threads=4,
            incremental=True,
            skip_existing=args.skip_existing,
        )
        lat_cands = json.loads(lat_corpus.read_text(encoding="utf-8"))["candidates"]
        vk_map = dict(zip(lat_cands, (float(x) for x in lat_vk["report"]["scores"]), strict=True))
        cpu_map = dict(zip(lat_cands, (float(x) for x in lat_cpu["report"]["scores"]), strict=True))
        uniq_lat = sorted(set(lat_cands))
        out["packs"][label] = {
            "pack_dir": str(pack_dir),
            "mode": "latency_and_50trial_parity_control",
            "schema": manifest.get("schema"),
            "layout": manifest.get("layout"),
            "weight_bytes": int(manifest["weightBytes"]),
            "weight_gb": round(int(manifest["weightBytes"]) / 1e9, 4),
            "weight_gib": round(int(manifest["weightBytes"]) / (1024**3), 4),
            "weight_sha256": manifest.get("weightSHA256"),
            "parity_50trial_vs_archived_stock_w4": logprob_drift_stats(stock_w4_map, vk_map, uniq_lat),
            "parity_50trial_cpu_vs_vulkan": logprob_drift_stats(vk_map, cpu_map, uniq_lat),
            "latency_50trial_vulkan": {
                "wall_sec": lat_vk["wall_sec"],
                "peak_rss_mib": lat_vk["peak_rss_mib"],
                "peak_footprint_mib": lat_vk["peak_footprint_mib"],
                "timings": extract_timing_summary(lat_vk["report"]),
            },
            "latency_50trial_cpu_4t": {
                "wall_sec": lat_cpu["wall_sec"],
                "peak_rss_mib": lat_cpu["peak_rss_mib"],
                "peak_footprint_mib": lat_cpu["peak_footprint_mib"],
                "timings": extract_timing_summary(lat_cpu["report"]),
            },
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


def cmd_eval_olmo2(args: argparse.Namespace) -> None:
    if not args.val_only:
        raise ValueError("Expected --val-only")
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    ctx = load_wave4_and_pools(args.wave4_json, args.h5_cache)
    bf16_cache = json.loads(args.bf16_cache.read_text(encoding="utf-8"))
    bf16_scores: dict[str, float] = {k: float(v) for k, v in bf16_cache["text_scores"].items()}

    if args.max_trials and args.max_trials < 713:
        trial_indices = select_stratified_trial_indices(ctx["pools"], args.max_trials)
        target_texts = sorted({t for idx in trial_indices for t in ctx["pools"][idx]["texts"]})
    else:
        trial_indices = None
        target_texts = ctx["unique_c32f8_texts"]

    device = torch.device("mps" if (args.device == "auto" and torch.backends.mps.is_available()) else ("cpu" if args.device == "auto" else args.device))
    dtype = torch.bfloat16 if device.type in ("mps", "cuda") else torch.float32
    print(f"[olmo2] Loading {args.model_id} on {device} ({dtype}) for {len(target_texts)} texts...", flush=True)

    cfg = AutoConfig.from_pretrained(args.model_id, cache_dir=str(args.hf_cache))
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, cache_dir=str(args.hf_cache))
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        cache_dir=str(args.hf_cache),
        torch_dtype=dtype,
    )
    model.eval()
    arch_audit = project_olmo2_pack_bytes(model, cfg)
    print(f"[olmo2] Audit: unique_params={arch_audit['unique_params']:,}, "
          f"tied={arch_audit['embed_and_lm_head_share_storage']}, "
          f"W8={arch_audit['projected_pack_bytes']['schema2_g32_w8_actual_gb']} GB, "
          f"W4E8={arch_audit['projected_pack_bytes']['schema2_g32_w4e8_actual_gb']} GB", flush=True)

    # Save CPU copy of base weights before moving to MPS
    base_state = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
    model.to(device)

    prefix_ids = esm.build_lm_prefix_ids(tokenizer, args.model_id, for_word=False)
    if prefix_ids != list(bf16_cache["sent_prefix_ids"]):
        raise AssertionError(
            f"OLMo-2 prefix mismatch: local={prefix_ids} vs cached={bf16_cache['sent_prefix_ids']}"
        )
    seqs = [esm.encode_candidate_sequence(tokenizer, t, prefix_ids, formatted=True) for t in target_texts]

    # Quick BF16 sanity parity check on first 64 texts against Franklin BF16 cache
    sample_n = min(64, len(target_texts))
    t0 = time.perf_counter()
    bf16_local_sample = esm.score_sequences_exact_batches(model, seqs[:sample_n], device, batch_size=args.batch_size)
    bf16_sample_sec = time.perf_counter() - t0
    bf16_sample_drift = logprob_drift_stats(
        bf16_scores,
        dict(zip(target_texts[:sample_n], bf16_local_sample, strict=True)),
        target_texts[:sample_n],
    )
    print(f"[olmo2] Local MPS BF16 parity vs Franklin cache (n={sample_n}, {bf16_sample_sec:.2f}s): "
          f"max={bf16_sample_drift['max_abs_diff']:.4f}, med={bf16_sample_drift['median_abs_diff']:.4f}", flush=True)

    results: dict[str, Any] = {
        "val_only": True,
        "participant": "T15",
        "split": "val",
        "model_id": args.model_id,
        "device": str(device),
        "compute_dtype": str(dtype),
        "n_trials_evaluated": len(trial_indices) if trial_indices is not None else 713,
        "n_unique_texts": len(target_texts),
        "sent_prefix_ids": prefix_ids,
        "arch_audit": arch_audit,
        "bf16_local_vs_franklin_sample64": bf16_sample_drift,
        "bf16_cached_eval": evaluate_score_map_wave4(ctx, bf16_scores, trial_indices=trial_indices),
        "quant_modes": {},
    }

    for mode in args.quant_modes:
        t_q = time.perf_counter()
        q_counts = apply_fake_quant_olmo2(base_state, model, mode=mode)
        if device.type == "mps":
            torch.mps.synchronize()
        t_s = time.perf_counter()
        lps = esm.score_sequences_exact_batches(model, seqs, device, batch_size=args.batch_size)
        if device.type == "mps":
            torch.mps.synchronize()
        score_sec = time.perf_counter() - t_s
        score_map = dict(zip(target_texts, (float(x) for x in lps), strict=True))
        drift = logprob_drift_stats(bf16_scores, score_map, target_texts)
        wer_eval = evaluate_score_map_wave4(ctx, score_map, trial_indices=trial_indices)

        scores_cache_path = args.work_dir / f"scores_olmo2_{mode}.json"
        scores_cache_path.parent.mkdir(parents=True, exist_ok=True)
        scores_cache_path.write_text(json.dumps(score_map), encoding="utf-8")

        results["quant_modes"][mode] = {
            "quant_counts": q_counts,
            "quantize_sec": round(t_s - t_q, 2),
            "score_sec": round(score_sec, 2),
            "drift_vs_bf16": drift,
            "wave4_c32f8_eval": wer_eval,
            "scores_cache_path": str(scores_cache_path),
        }
        print(
            f"[olmo2] {mode}: MAP={wer_eval['fixed_map']['strata']['overall']['edits']} "
            f"({wer_eval['fixed_map']['strata']['overall']['wer_pct']:.2f}%), "
            f"MBR={wer_eval['fixed_mbr_T1']['strata']['overall']['edits']} "
            f"({wer_eval['fixed_mbr_T1']['strata']['overall']['wer_pct']:.2f}%), "
            f"drift_med={drift['median_abs_diff']:.4f}, r={drift['pearson_r']:.6f} ({score_sec:.1f}s)",
            flush=True,
        )

    del model, base_state
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_fold = sub.add_parser("fold", help="Fold Qwen3.5 LoRA into safetensors with SHA-256 invariance verification")
    p_fold.add_argument("--val-only", action="store_true", required=True)
    p_fold.add_argument("--src-snapshot", type=Path, required=True)
    p_fold.add_argument("--adapter-dir", type=Path, required=True)
    p_fold.add_argument("--dst-snapshot", type=Path, required=True)
    p_fold.add_argument("--expected-lora-modules", type=int, default=24)
    p_fold.add_argument("--stage-hf-cache", type=Path, default=None)
    p_fold.add_argument("--model-id", default="Qwen/Qwen3.5-2B-Base")
    p_fold.add_argument("--out-json", type=Path, default=None)
    p_fold.set_defaults(func=cmd_fold)

    p_qwen = sub.add_parser("eval-qwen", help="Score & benchmark exported Qwen3.5 linear packs via bci_replay_rs")
    p_qwen.add_argument("--val-only", action="store_true", required=True)
    p_qwen.add_argument("--wave4-json", type=Path, default=ROOT / "results/paper1/wave4_accuracy_ablations.json")
    p_qwen.add_argument("--h5-cache", type=Path, default=Path("data/data/t15_b2t25_cache.h5"))
    p_qwen.add_argument("--bf16-cache", type=Path, required=True)
    p_qwen.add_argument("--bci-bin", type=Path, default=ROOT / "mobile/android_bci/target/release/bci_replay_rs")
    p_qwen.add_argument("--pack", action="append", required=True, help="label=/path/to/pack")
    p_qwen.add_argument("--latency-only-pack", action="append", default=[], help="label=/path/to/pack for 50-trial latency/parity control")
    p_qwen.add_argument("--work-dir", type=Path, required=True)
    p_qwen.add_argument("--out-json", type=Path, required=True)
    p_qwen.add_argument("--skip-existing", action="store_true", help="Reuse valid non-empty bci_replay_rs JSON outputs in --work-dir")
    p_qwen.add_argument("--full-shard-size", type=int, default=0, help="Optional multiple-of-16 shard size for full corpus scoring")
    p_qwen.set_defaults(func=cmd_eval_qwen)

    p_olmo = sub.add_parser("eval-olmo2", help="Audit OLMo-2-0425-1B architecture & fake-quantized W8/W4E8 sensitivity")
    p_olmo.add_argument("--val-only", action="store_true", required=True)
    p_olmo.add_argument("--model-id", default="allenai/OLMo-2-0425-1B")
    p_olmo.add_argument("--hf-cache", type=Path, required=True)
    p_olmo.add_argument("--wave4-json", type=Path, default=ROOT / "results/paper1/wave4_accuracy_ablations.json")
    p_olmo.add_argument("--h5-cache", type=Path, default=Path("data/data/t15_b2t25_cache.h5"))
    p_olmo.add_argument("--bf16-cache", type=Path, required=True)
    p_olmo.add_argument("--work-dir", type=Path, required=True)
    p_olmo.add_argument("--out-json", type=Path, required=True)
    p_olmo.add_argument("--max-trials", type=int, default=0, help="0 = full 713 T15 BIT-val trials")
    p_olmo.add_argument("--batch-size", type=int, default=64)
    p_olmo.add_argument("--device", default="auto")
    p_olmo.add_argument(
        "--quant-modes",
        nargs="+",
        default=["schema2_w8", "schema2_w4e8", "per_row_w8", "sym_g32_w4_per_row_e8"],
    )
    p_olmo.set_defaults(func=cmd_eval_olmo2)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
