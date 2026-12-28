#!/usr/bin/env python3
"""Stage B: Leak-Free Spoken + Cross-Family Distilled Qwen3.5-2B-Base LoRA.

Strictly --val-only. BIT-val references serve only as a one-way exclusion list
for corpus construction. Checkpoint selection uses /train calibration only.

Pipeline:
  1. Build a 50k clean everyday conversational English sentence corpus in $TMPDIR
     from public HuggingFace dialogue files (`roskoN/dailydialog` +
     `Adapting/empathetic_dialogues_v2`), filtered to 4-16 clean spoken words
     (stripped of URLs/headers/disfluencies, zero Harvard/IEEE sentences, excluding
     exact matches and normalized 4-grams from T15 /train and /val).
  2. Pre-score the 50k sentences with cross-family teachers
     (`allenai/OLMo-2-1124-7B` and `facebook/opt-6.7b`) in BF16.
  3. Train LoRA strictly on Qwen3.5 full-attention projections
     (`self_attn.{q_proj,k_proj,v_proj,o_proj}` ONLY — keeping all DeltaNet
     `linear_attn` layers, embeddings, MLPs, visual blocks, and lm_head 100% frozen
     for clean W4E8 folding/export):
       L = 0.5 * L_CE(spoken)
         + 0.5 * KL(P_Qwen2B_frozen || P_Qwen2B_LoRA)
         + 0.25 * ((logP_theta(x) - mean_logP_OLMo2_OPT(x)) / |x|)^2
     Save LoRA adapters at steps 500, 1000, 1500 into $TMPDIR.
  4. Select the winning checkpoint STRICTLY on the 1,211 `/train` calibration split
     from `_phase0_work/matched/shard-*.jsonl` + `_phase0_work/cohort.json`
     (ZERO BIT-val selection!).
  5. Fold winning LoRA (`W <- W + BA`), verify zero remaining LoRA modules & logit
     parity, score all unique Wave-4 + `_phase0_work` texts & words, and save ONLY
     the tiny LoRA adapter (~3-10 MB) + JSON score cache (`spoken_qwen2b_lora.json`).
"""
from __future__ import annotations

import argparse
import ast
import csv
import gc
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_surprisal_multilm as mlm
from bit_experiments.textmetrics import normalize, word_errors

ALLOWED_ATTN_LEAVES = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})
FORBIDDEN_LORA_SUBSTRINGS = (
    "linear_attn",
    "deltanet",
    "embed_tokens",
    "embed",
    "lm_head",
    "visual",
    "vision",
    "mtp",
    "mlp",
    "conv1d",
    "norm",
)

# Public everyday spoken dialogue files (plain zip/csv — zero custom dataset scripts or pyarrow needed)
DAILYDIALOG_URL = "https://huggingface.co/datasets/roskoN/dailydialog/resolve/main/train.zip"
DAILYDIALOG_VAL_URL = "https://huggingface.co/datasets/roskoN/dailydialog/resolve/main/validation.zip"
EMPATHETIC_V2_URL = "https://huggingface.co/datasets/Adapting/empathetic_dialogues_v2/resolve/main/train.csv"

_URL_RE = re.compile(r"https?://\S+|www\.\S+|\S+@\S+\.\S+", re.IGNORECASE)
_BRACKET_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)|<[^>]*>")
_SPEAKER_RE = re.compile(r"^\s*(?:speaker\s*\d+|person\s*[ab12]|user|assistant|system|man|woman)\s*:\s*", re.IGNORECASE)
_SPACE_PUNCT_RE = re.compile(r"\s+([?.!,;:])")
_CONTRACT_RE = re.compile(r"\b([a-zA-Z]+)\s*'\s*(t|s|m|re|ve|ll|d)\b", re.IGNORECASE)
_DISFLUENCY_EDGE_RE = re.compile(r"^(?:(?:uh+|um+|erm+|hmm+|hm+|ah+|er)\b[\s,]*)+", re.IGNORECASE)
_CLEAN_WORD_RE = re.compile(r"^[a-z]+(?:'[a-z]+)?$")
_SENT_SPLIT_RE = re.compile(r"[.!?]+")

# Small canary list of well-known Harvard/IEEE sentence phrases to ensure strict zero Harvard/IEEE inclusion
_HARVARD_SNIPPETS = (
    "birch canoe slid on the smooth planks",
    "glue the sheet to the dark blue background",
    "it's easy to tell the depth of a well",
    "these days a chicken leg is a rare dish",
    "rice is often served in round bowls",
    "the juice of lemons makes fine punch",
    "the box was thrown beside the parked truck",
    "the hogs were fed chopped corn and garbage",
    "four hours of steady work faced us",
    "a large size in stockings is hard to sell",
)


# ---------------------------------------------------------------------------
# 1. Zero-Leakage Everyday Spoken English Corpus Builder
# ---------------------------------------------------------------------------

def clean_spoken_sentence(raw: str, *, min_words: int = 4, max_words: int = 16) -> list[str]:
    """Detokenize, strip URLs/headers/brackets/disfluencies, split sentences, return clean 4-16 word strings."""
    if not raw or not isinstance(raw, str):
        return []
    s = raw.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'").replace("_comma_", ",")
    s = _URL_RE.sub(" ", s)
    s = _BRACKET_RE.sub(" ", s)
    s = _SPEAKER_RE.sub("", s)
    # Fix DailyDialog tokenization artifacts: "don ' t" -> "don't", "I ' m" -> "I'm", "do n't" -> "don't"
    s = re.sub(r"\b(ca|wo|sha|do|does|did|is|are|was|were|have|has|had|would|could|should|must|might)\s+n't\b", r"\1n't", s, flags=re.IGNORECASE)
    s = _CONTRACT_RE.sub(r"\1'\2", s)
    s = _SPACE_PUNCT_RE.sub(r"\1", s)

    out: list[str] = []
    for part in _SENT_SPLIT_RE.split(s):
        part = _DISFLUENCY_EDGE_RE.sub("", part.strip())
        if not part:
            continue
        # Reject fragments containing digits, hashes, or code/markup symbols
        if any(ch.isdigit() or ch in "#@$%^*_=+{}|\\/<>" for ch in part):
            continue
        norm = normalize(part)
        if not norm:
            continue
        words = norm.split()
        if not (min_words <= len(words) <= max_words):
            continue
        if not all(_CLEAN_WORD_RE.match(w) for w in words):
            continue
        if any(h in norm for h in _HARVARD_SNIPPETS):
            continue
        out.append(norm)
    return out


def _hf_headers() -> dict[str, str]:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not tok:
        tp = Path.home() / ".cache/huggingface/token"
        if tp.exists():
            tok = tp.read_text().strip()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _download_bytes(url: str, dest: Path) -> bytes:
    if dest.exists() and dest.stat().st_size > 0:
        return dest.read_bytes()
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=_hf_headers())
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    return data


def build_spoken_corpus(
    work_dir: Path,
    *,
    num_sentences: int = 50_000,
    seed: int = 42,
    exclude_train_h5: Path | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Screen each unique normalized sentence against T15 train and val before sampling."""
    import h5py

    if exclude_train_h5 is None or not exclude_train_h5.is_file():
        raise ValueError("A T15 --exclude-train-h5 cache is required for 4-gram decontamination")
    with h5py.File(exclude_train_h5, "r") as cache:
        if cache.attrs.get("dataset", "brandman_2024_text") != "brandman_2024_text":
            raise ValueError("Expected T15 exclusion cache")
        refs = {split: [normalize(t) for t in cache[f"{split}/sentence"].asstr()[:]]
                for split in ("train", "val")}
    if not all(any(texts) for texts in refs.values()):
        raise ValueError("Expected nonempty train and val reference lists")
    exact = {split: set(texts) for split, texts in refs.items()}
    grams = {split: {gram for t in texts for gram in mlm.extract_ngrams(t.split(), 4)}
             for split, texts in exact.items()}
    screen_sha = hashlib.sha256(json.dumps(refs, sort_keys=True).encode()).hexdigest()
    # Re-screen cached raw downloads rather than trusting a pre-screening corpus cache.
    corpus_cache = work_dir / f"spoken_corpus_{num_sentences}_s{seed}.json"
    excluded = {f"excluded_t15_{split}_{kind}": 0 for split in refs for kind in ("exact", "4gram")}
    excluded_total = 0
    raw_dir = work_dir / "raw_spoken"
    dd_bytes = _download_bytes(DAILYDIALOG_URL, raw_dir / "dailydialog_train.zip")
    dd_val_bytes = _download_bytes(DAILYDIALOG_VAL_URL, raw_dir / "dailydialog_val.zip")
    ed_bytes = _download_bytes(EMPATHETIC_V2_URL, raw_dir / "empathetic_v2_train.csv")

    by_source: dict[str, list[str]] = {"dailydialog": [], "empathetic_v2": []}
    seen: set[str] = set()

    def add_candidate(sent: str, source: str) -> None:
        nonlocal excluded_total
        if sent in seen:
            return
        seen.add(sent)
        candidate = mlm.extract_ngrams(sent.split(), 4)
        reject = False
        for split in refs:
            if sent in exact[split]:
                excluded[f"excluded_t15_{split}_exact"] += 1
                reject = True
            elif not candidate.isdisjoint(grams[split]):
                excluded[f"excluded_t15_{split}_4gram"] += 1
                reject = True
        if reject:
            excluded_total += 1
            return
        by_source[source].append(sent)

    for zbytes in (dd_bytes, dd_val_bytes):
        zf = zipfile.ZipFile(io.BytesIO(zbytes))
        for name in zf.namelist():
            if name.endswith(".txt") and "dialogues_" in name and "act" not in name and "emotion" not in name:
                text = zf.read(name).decode("utf-8", errors="replace")
                for line in text.splitlines():
                    for utt in line.split("__eou__"):
                        for sent in clean_spoken_sentence(utt):
                            add_candidate(sent, "dailydialog")

    reader = csv.DictReader(io.StringIO(ed_bytes.decode("utf-8", errors="replace")))
    for row in reader:
        hist_raw = row.get("chat_history") or ""
        try:
            turns = ast.literal_eval(hist_raw) if hist_raw.startswith("[") else [hist_raw]
        except Exception:
            turns = [hist_raw]
        if isinstance(turns, str):
            turns = [turns]
        for utt in list(turns) + [row.get("sys_response") or "", row.get("situation") or ""]:
            for sent in clean_spoken_sentence(str(utt)):
                add_candidate(sent, "empathetic_v2")

    rng = random.Random(seed)
    for src in by_source:
        rng.shuffle(by_source[src])

    # Balanced mix (~50% DailyDialog, ~50% EmpatheticDialogues v2) up to num_sentences
    half = num_sentences // 2
    dd_take = by_source["dailydialog"][:half]
    ed_take = by_source["empathetic_v2"][: num_sentences - len(dd_take)]
    if len(dd_take) + len(ed_take) < num_sentences:
        rem = num_sentences - len(dd_take) - len(ed_take)
        extra = by_source["dailydialog"][len(dd_take) :] + by_source["empathetic_v2"][len(ed_take) :]
        selected = dd_take + ed_take + extra[:rem]
    else:
        selected = dd_take + ed_take
    rng.shuffle(selected)

    stats = {
        "dailydialog_pool": len(by_source["dailydialog"]),
        "empathetic_v2_pool": len(by_source["empathetic_v2"]),
        "total_clean_unique": len(seen) - excluded_total,
        **excluded,
        "excluded_unique": excluded_total,
        "exclusion_sha256": screen_sha,
        "exclusion_ngram_order": 4,
        "selected": len(selected),
        "word_len_min": min(len(s.split()) for s in selected) if selected else 0,
        "word_len_max": max(len(s.split()) for s in selected) if selected else 0,
        "word_len_mean": round(float(np.mean([len(s.split()) for s in selected])), 2) if selected else 0.0,
        "val_access": "exclusion_only",
        "test_accessed": False,
    }
    print(f"[corpus] Built spoken corpus: {json.dumps(stats)}", flush=True)
    corpus_cache.parent.mkdir(parents=True, exist_ok=True)
    corpus_cache.write_text(json.dumps({"stats": stats, "sentences": selected}))
    return selected, stats


# ---------------------------------------------------------------------------
# 2. Strict Full-Attention LoRA Filtering & Verification
# ---------------------------------------------------------------------------

def select_full_attention_lora_targets(model: nn.Module) -> list[str]:
    """Return ONLY full-attention `self_attn.{q_proj,k_proj,v_proj,o_proj}` nn.Linear module names.

    Explicitly excludes DeltaNet (`linear_attn`), embeddings (`embed_tokens`), `lm_head`,
    `mlp`, `visual`, `mtp`, `conv1d`, and norms so W4E8 export/folding remains 100% clean.
    """
    targets: list[str] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in ALLOWED_ATTN_LEAVES:
            continue
        low = name.lower()
        if any(bad in low for bad in FORBIDDEN_LORA_SUBSTRINGS):
            continue
        if "self_attn" not in low:
            continue
        targets.append(name)
    if not targets:
        raise RuntimeError(
            "Found zero eligible full-attention q_proj/k_proj/v_proj/o_proj modules! "
            "Refusing to fall back to unfiltered target_modules."
        )
    return sorted(targets)


def assert_only_full_attention_trainable(model: nn.Module) -> dict[str, int]:
    """Hard-assert that EVERY trainable parameter is a LoRA matrix on `self_attn.{q,k,v,o}_proj`."""
    trainable_names: list[str] = []
    trainable_params = 0
    total_params = 0
    for name, param in model.named_parameters():
        n = param.numel()
        total_params += n
        if not param.requires_grad:
            continue
        trainable_params += n
        trainable_names.append(name)
        low = name.lower()
        if "lora_" not in low:
            raise AssertionError(f"Non-LoRA parameter is trainable: {name}")
        if "self_attn" not in low:
            raise AssertionError(f"Non-self_attn parameter is trainable: {name}")
        if any(bad in low for bad in FORBIDDEN_LORA_SUBSTRINGS):
            raise AssertionError(f"Forbidden layer parameter is trainable: {name}")
        if not any(f".{leaf}." in low for leaf in ALLOWED_ATTN_LEAVES):
            raise AssertionError(f"Unexpected attention projection is trainable: {name}")

    if not trainable_names:
        raise AssertionError("Zero trainable LoRA parameters found!")
    return {
        "trainable_tensors": len(trainable_names),
        "trainable_params": trainable_params,
        "total_params": total_params,
    }


def assert_zero_lora_modules(model: nn.Module) -> None:
    """Confirm merge_and_unload folded all LoRA adapters cleanly with zero residual LoRA weights."""
    leftover = [n for n, _ in model.named_parameters() if "lora_" in n.lower()]
    if leftover:
        raise AssertionError(f"Found unfolded LoRA parameters after merge_and_unload: {leftover[:5]}")


# ---------------------------------------------------------------------------
# 3. Spoken + Cross-Family Distillation Loss (exact, unit-testable)
# ---------------------------------------------------------------------------

def compute_spoken_distill_loss(
    student_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    teacher_logp: torch.Tensor,
    *,
    ce_weight: float = 0.5,
    kl_weight: float = 0.5,
    teacher_mse_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute combined spoken CE + frozen-Qwen KL + cross-family teacher log-prob MSE.

    Args:
      student_logits: [B, T, V] logits from LoRA-adapted Qwen3.5-2B
      ref_logits:     [B, T, V] detached logits from frozen base Qwen3.5-2B
      input_ids:      [B, T] token IDs
      loss_mask:      [B, T-1] float/bool mask == 1.0 on candidate target positions (predicting input_ids[:, t+1])
      teacher_logp:   [B] mean sentence total logP from cross-family teachers (0.5 * (OLMo2 + OPT))
    """
    shift_student = student_logits[:, :-1, :].float()
    shift_ref = ref_logits[:, :-1, :].detach().float()
    targets = input_ids[:, 1:]
    mask = loss_mask.float()

    log_p_student = F.log_softmax(shift_student, dim=-1)
    log_p_ref = F.log_softmax(shift_ref, dim=-1)

    # 1. Per-token spoken cross-entropy over candidate tokens
    tok_logp_student = log_p_student.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)  # [B, T-1]
    tok_count = mask.sum().clamp(min=1.0)
    ce_loss = -(tok_logp_student * mask).sum() / tok_count

    # 2. Forward KL(P_frozen || P_LoRA) = sum_v P_ref(v) * (log P_ref(v) - log P_student(v))
    p_ref = log_p_ref.exp()
    tok_kl = (p_ref * (log_p_ref - log_p_student)).sum(dim=-1)  # [B, T-1]
    kl_loss = (tok_kl * mask).sum() / tok_count

    # 3. Cross-family teacher length-normalized sentence log-prob MSE:
    #    ((logP_theta(x) - mean_logP_OLMo2_OPT(x)) / |x|)^2
    seq_logp_student = (tok_logp_student * mask).sum(dim=-1)  # [B]
    seq_len = mask.sum(dim=-1).clamp(min=1.0)  # [B]
    norm_diff = (seq_logp_student - teacher_logp.float()) / seq_len
    teacher_mse = (norm_diff * norm_diff).mean()

    total = ce_weight * ce_loss + kl_weight * kl_loss + teacher_mse_weight * teacher_mse
    metrics = {
        "loss": float(total.detach().item()),
        "ce": float(ce_loss.detach().item()),
        "kl": float(kl_loss.detach().item()),
        "teacher_mse": float(teacher_mse.detach().item()),
    }
    return total, metrics


# ---------------------------------------------------------------------------
# 4. Teacher Pre-Scoring Helper (2-GPU parallel subprocesses)
# ---------------------------------------------------------------------------

def prescore_teachers_on_spoken(
    sentences: Sequence[str],
    teacher_specs: Sequence[tuple[str, str]],
    work_dir: Path,
    *,
    teacher_devices: Sequence[str],
    batch_size: int = 128,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Score `sentences` with each teacher LM (in parallel subprocesses across `teacher_devices`)."""
    out_path = work_dir / "teacher_mean_logp.json"
    identity = hashlib.sha256(json.dumps([list(sentences), list(teacher_specs)]).encode()).hexdigest()
    if out_path.exists():
        cached = json.loads(out_path.read_text())
        if cached.get("input_sha256") == identity and len(cached.get("mean_logp", [])) == len(sentences):
            print(f"[teachers] Reusing cached teacher scores at {out_path}", flush=True)
            return np.array(cached["mean_logp"], dtype=np.float32), cached["meta"]

    sent_file = work_dir / "spoken_sentences_for_teachers.json"
    sent_file.write_text(json.dumps({"val_only": True, "texts": list(sentences)}))

    runner_code = """
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import eval_surprisal_multilm as mlm
sent_path, key, mid, out_cache, bs = sys.argv[2:7]
sents = json.loads(Path(sent_path).read_text())["texts"]
mlm.score_hf_model_on_wave4(key, mid, sents, [], Path(out_cache), device_str="cuda:0", batch_size=int(bs))
"""

    def run_one(idx_spec: tuple[int, tuple[str, str]]) -> tuple[str, Path]:
        idx, (key, mid) = idx_spec
        cache_p = work_dir / f"teacher_{key}.json"
        if cache_p.exists():
            d = json.loads(cache_p.read_text())
            if d.get("model_id") == mid and set(sentences) <= d.get("text_scores", {}).keys():
                return key, cache_p
        env = os.environ.copy()
        dev_id = teacher_devices[idx % len(teacher_devices)]
        if dev_id != "cpu":
            vis = [x.strip() for x in env.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
            if len(teacher_devices) == 1 and vis:
                env["CUDA_VISIBLE_DEVICES"] = vis[0]
            elif vis and dev_id.isdigit() and int(dev_id) < len(vis):
                env["CUDA_VISIBLE_DEVICES"] = vis[int(dev_id)]
            else:
                env["CUDA_VISIBLE_DEVICES"] = dev_id
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-c",
                runner_code,
                str(ROOT / "scripts"),
                str(sent_file),
                key,
                mid,
                str(cache_p),
                str(batch_size),
            ],
            env=env,
            check=True,
        )
        return key, cache_p

    t0 = time.time()
    max_workers = max(1, min(len(teacher_specs), len(teacher_devices)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        scored_paths = dict(pool.map(run_one, enumerate(teacher_specs)))

    per_teacher = []
    meta: dict[str, Any] = {"teachers": {}, "elapsed_sec": round(time.time() - t0, 2)}
    for key, mid in teacher_specs:
        obj = json.loads(scored_paths[key].read_text())
        tscores = obj["text_scores"]
        arr = np.array([float(tscores[s]) for s in sentences], dtype=np.float64)
        per_teacher.append(arr)
        meta["teachers"][key] = {
            "model_id": mid,
            "elapsed_sec": obj.get("elapsed_sec"),
            "mean_logp": round(float(arr.mean()), 4),
        }

    mean_arr = np.mean(per_teacher, axis=0)
    out_path.write_text(
        json.dumps(
            {
                "num_sentences": len(sentences),
                "input_sha256": identity,
                "meta": meta,
                "mean_logp": [round(float(x), 5) for x in mean_arr],
            }
        )
    )
    print(f"[teachers] Scored {len(sentences)} spoken sentences across {len(teacher_specs)} teachers in {time.time()-t0:.1f}s", flush=True)
    return mean_arr.astype(np.float32), meta


# ---------------------------------------------------------------------------
# 5. Strict `/train`-Only Calibration Checkpoint Selector (ZERO BIT-val access!)
# ---------------------------------------------------------------------------

def load_train_calibration_pools(phase0_work: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Load ONLY the 1,211 `/train` calibration split from `_phase0_work/matched/shard-*.jsonl`.

    HARD GUARD: Strictly ignores all `val` rows and raises if any `test` split is seen.
    """
    cohort = json.loads((phase0_work / "cohort.json").read_text())
    if cohort.get("val_only") is not True:
        raise ValueError("Expected val_only=True in cohort.json")
    cal_ids = set(int(x) for x in cohort["calibration"])
    cal_labels = {int(k): str(v) for k, v in cohort["cal_labels"].items()}

    matched_dir = phase0_work / "matched"
    pools: list[dict[str, Any]] = []
    unique_texts: set[str] = set()
    seen_trials: set[int] = set()

    for sp in sorted(matched_dir.glob("shard-*.jsonl")):
        with sp.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                split = row.get("split")
                if split == "test":
                    raise ValueError("BIT-test is strictly locked")
                if split != "train":
                    continue
                tid = int(row["trial"])
                if tid not in cal_ids or tid in seen_trials:
                    continue
                seen_trials.add(tid)

                # Exact Wave-4 C32+F8 path pooling at w_pass2=0.25
                lp = row["lp"]
                groups: dict[str, list[tuple[float, float]]] = {}
                for p in dict.fromkeys(p for src in ("C32", "F8") for p in row["beam"].get(src, ())):
                    t = row["texts"][p]
                    if not t:
                        continue
                    a = (1.0 - mlm.WAVE4_W_PASS2) * float(lp["C"][p]) + mlm.WAVE4_W_PASS2 * float(lp["F"][p])
                    groups.setdefault(t, []).append((a, float(lp["bg"][p])))
                if not groups:
                    continue

                texts = list(groups.keys())
                unique_texts.update(texts)
                acoustic = []
                bg_list = []
                for t in texts:
                    pairs = groups[t]
                    peak, bg = max(pairs, key=lambda pair: pair[0])
                    acoustic.append(peak + math.log(sum(math.exp(x - peak) for x, _ in pairs)))
                    bg_list.append(bg)

                ref = cal_labels[tid]
                edits = [int(word_errors(ref, t)[0]) for t in texts]
                pools.append(
                    {
                        "trial": tid,
                        "day": int(row["day"]),
                        "ref": ref,
                        "words": len(ref.split()),
                        "texts": texts,
                        "edits": np.array(edits, dtype=np.int32),
                        "acoustic": np.array(acoustic, dtype=np.float64),
                        "bg": np.array(bg_list, dtype=np.float64),
                        "n_words": np.array([len(t.split()) for t in texts], dtype=np.float64),
                    }
                )

    if len(pools) != len(cal_ids):
        raise ValueError(f"Expected {len(cal_ids)} matched /train calibration trials, found {len(pools)}")
    pools.sort(key=lambda r: r["trial"])
    return pools, sorted(unique_texts)


def evaluate_scores_on_train_cal(
    cal_pools: Sequence[dict[str, Any]],
    edit_mats: Sequence[np.ndarray],
    text_scores: dict[str, float],
) -> dict[str, Any]:
    """Evaluate MAP and word-edit MBR WER strictly on the 1,211 `/train` calibration pools."""
    map_edits = 0
    mbr_edits = 0
    oracle_edits = 0
    total_words = 0
    for i, tr in enumerate(cal_pools):
        lm = np.array([text_scores[t] for t in tr["texts"]], dtype=np.float64)
        sc = (
            tr["acoustic"]
            - mlm.WAVE4_GAMMA_BG * tr["bg"]
            + mlm.WAVE4_LAMBDA_LM * lm
            + mlm.WAVE4_BETA_WORD * tr["n_words"]
        )
        map_edits += int(tr["edits"][mlm.select_map(sc)])
        mbr_edits += int(tr["edits"][mlm.select_mbr(sc, edit_mats[i], temperature=1.0)])
        oracle_edits += int(tr["edits"].min())
        total_words += int(tr["words"])
    return {
        "trials": len(cal_pools),
        "words": total_words,
        "map_edits": map_edits,
        "map_wer_pct": round(100.0 * map_edits / max(total_words, 1), 3),
        "mbr_edits": mbr_edits,
        "mbr_wer_pct": round(100.0 * mbr_edits / max(total_words, 1), 3),
        "oracle_edits": oracle_edits,
    }


# ---------------------------------------------------------------------------
# 6. Length-Bucketed Training Loop
# ---------------------------------------------------------------------------

def build_length_bucketed_batches(
    encoded_items: Sequence[tuple[list[int], int, float]],
    micro_batch_size: int,
    *,
    seed: int,
) -> list[list[tuple[list[int], int, float]]]:
    """Group examples into nearly equal-length micro-batches to minimize padding in DeltaNet layers."""
    rng = random.Random(seed)
    by_len: dict[int, list[tuple[list[int], int, float]]] = {}
    for item in encoded_items:
        by_len.setdefault(len(item[0]), []).append(item)

    batches: list[list[tuple[list[int], int, float]]] = []
    leftovers: list[tuple[list[int], int, float]] = []
    for seq_len in sorted(by_len.keys()):
        bucket = by_len[seq_len]
        rng.shuffle(bucket)
        full_end = (len(bucket) // micro_batch_size) * micro_batch_size
        for off in range(0, full_end, micro_batch_size):
            batches.append(bucket[off : off + micro_batch_size])
        leftovers.extend(bucket[full_end:])

    # Pack small leftovers sorted by length so residual padding is minimal (1-2 tokens)
    leftovers.sort(key=lambda x: len(x[0]))
    for off in range(0, len(leftovers), micro_batch_size):
        chunk = leftovers[off : off + micro_batch_size]
        if len(chunk) >= 2:
            batches.append(chunk)
    rng.shuffle(batches)
    return batches


def collate_micro_batch(
    chunk: Sequence[tuple[list[int], int, float]],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(ids) for ids, _, _ in chunk)
    bsz = len(chunk)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    loss_mask = torch.zeros((bsz, max_len - 1), dtype=torch.float32)
    teacher_lp = torch.zeros(bsz, dtype=torch.float32)

    for i, (ids, start, tlp) in enumerate(chunk):
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        attn_mask[i, :L] = 1
        # Position t predicts token t+1; candidate tokens live at [start .. L-1] -> mask[start-1 : L-1] = 1
        loss_mask[i, start - 1 : L - 1] = 1.0
        teacher_lp[i] = float(tlp)

    return (
        input_ids.to(device, non_blocking=True),
        attn_mask.to(device, non_blocking=True),
        loss_mask.to(device, non_blocking=True),
        teacher_lp.to(device, non_blocking=True),
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val-only", action="store_true", required=True, help="Required: BIT-test is strictly locked")
    p.add_argument("--base-model", default="Qwen/Qwen3.5-2B-Base")
    p.add_argument("--wave4-json", type=Path, default=ROOT / "results/paper1/wave4_accuracy_ablations.json")
    p.add_argument("--phase0-work", type=Path, required=True, help="Path to `_phase0_work` (uses ONLY /train cal for ckpt selection)")
    p.add_argument("--exclude-train-h5", "--exclude-cache", type=Path,
                   default=ROOT / "data/processed/t15_b2t25_cache.h5",
                   help="Required T15 reference cache for train/val 4-gram exclusion")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results/paper1/wer2_compact_lm")
    p.add_argument("--work-dir", type=Path, default=None, help="Scratch directory (defaults to $TMPDIR/spoken_qwen_lora)")
    p.add_argument("--num-sentences", type=int, default=50_000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--micro-batch-size", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=1500)
    p.add_argument("--checkpoint-steps", default="500,1000,1500")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--min-lr", type=float, default=5e-6)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--ce-weight", type=float, default=0.5)
    p.add_argument("--kl-weight", type=float, default=0.5)
    p.add_argument("--teacher-mse-weight", type=float, default=0.25)
    p.add_argument("--teachers", default="olmo2_7b=allenai/OLMo-2-1124-7B,opt_6_7b=facebook/opt-6.7b")
    p.add_argument("--teacher-devices", default="0,1", help="Comma-separated GPU IDs for parallel teacher pre-scoring")
    p.add_argument("--train-device", default="cuda:0")
    p.add_argument("--score-batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.val_only:
        raise ValueError("BIT-test is strictly locked; --val-only is required")
    if args.batch_size % args.micro_batch_size != 0:
        raise ValueError("--batch-size must be divisible by --micro-batch-size")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    work_dir = args.work_dir or (Path(os.environ.get("TMPDIR", "/tmp")) / "spoken_qwen_lora")
    work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Zero-leakage everyday spoken corpus
    sentences, corpus_stats = build_spoken_corpus(
        work_dir,
        num_sentences=args.num_sentences,
        seed=args.seed,
        exclude_train_h5=args.exclude_train_h5,
    )

    if len(sentences) < args.micro_batch_size:
        raise ValueError("Insufficient decontaminated sentences for a training microbatch")

    # Stage 2: Cross-family teacher pre-scoring (OLMo-2-7B + OPT-6.7B)
    teacher_specs = mlm.parse_model_specs(args.teachers.split(","))
    teacher_devs = [d.strip() for d in args.teacher_devices.split(",") if d.strip()]
    teacher_mean_lp, teacher_meta = prescore_teachers_on_spoken(
        sentences,
        teacher_specs,
        work_dir,
        teacher_devices=teacher_devs,
        batch_size=args.score_batch_size,
    )

    # Stage 3: Load Qwen3.5-2B-Base & attach strict full-attention-only LoRA
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer

    t_load = time.time()
    print(f"[lora] Loading base model {args.base_model} on {args.train_device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    base_model = mlm._load_hf_model_any_arch(args.base_model, dtype, args.train_device)
    base_model.config.use_cache = False

    exact_targets = select_full_attention_lora_targets(base_model)
    print(f"[lora] Selected {len(exact_targets)} full-attention targets (sample: {exact_targets[:4]})", flush=True)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=exact_targets,
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    param_stats = assert_only_full_attention_trainable(model)
    print(f"[lora] Verified strict full-attention-only LoRA: {json.dumps(param_stats)} (loaded in {time.time()-t_load:.1f}s)", flush=True)

    device = mlm._resolve_input_device(model, torch.device(args.train_device))
    sent_prefix = mlm.build_lm_prefix_ids(tokenizer, args.base_model, for_word=False)
    word_prefix = mlm.build_lm_prefix_ids(tokenizer, args.base_model, for_word=True)

    # Encode all spoken sentences with exact sentPeriod convention
    encoded_items: list[tuple[list[int], int, float]] = []
    for s, tlp in zip(sentences, teacher_mean_lp, strict=True):
        ids, start = mlm.encode_candidate_sequence(tokenizer, s, sent_prefix, formatted=True)
        if len(ids) > start:
            encoded_items.append((ids, start, float(tlp)))

    grad_accum = args.batch_size // args.micro_batch_size
    ckpt_steps = sorted({int(x.strip()) for x in args.checkpoint_steps.split(",") if x.strip()})
    max_steps = max(args.max_steps, max(ckpt_steps) if ckpt_steps else args.max_steps)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    def lr_for_step(step: int) -> float:
        warmup = min(50, max(1, max_steps // 30))
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = min(1.0, (step - warmup) / max(1, max_steps - warmup))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    # Stage 3b: Train LoRA for max_steps (~1 epoch)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_log: list[dict[str, float]] = []
    ckpt_dirs: dict[int, Path] = {}
    step = 0
    epoch = 0
    t_train = time.time()

    while step < max_steps:
        epoch += 1
        micro_batches = build_length_bucketed_batches(encoded_items, args.micro_batch_size, seed=args.seed + epoch)
        accum_metrics = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "teacher_mse": 0.0}
        accum_cnt = 0

        for chunk in micro_batches:
            input_ids, attn_mask, loss_mask, teacher_lp = collate_micro_batch(chunk, pad_id, device)
            with torch.no_grad(), model.disable_adapter():
                ref_logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
            student_logits = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits
            loss, m = compute_spoken_distill_loss(
                student_logits,
                ref_logits,
                input_ids,
                loss_mask,
                teacher_lp,
                ce_weight=args.ce_weight,
                kl_weight=args.kl_weight,
                teacher_mse_weight=args.teacher_mse_weight,
            )
            (loss / grad_accum).backward()
            del student_logits, ref_logits, loss

            for k in accum_metrics:
                accum_metrics[k] += m[k]
            accum_cnt += 1

            if accum_cnt == grad_accum:
                step += 1
                lr_now = lr_for_step(step)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                avg_m = {k: round(v / grad_accum, 5) for k, v in accum_metrics.items()}
                avg_m["step"] = step
                avg_m["lr"] = round(lr_now, 8)
                if step == 1 or step % 50 == 0 or step in ckpt_steps:
                    loss_log.append(avg_m)
                    print(
                        f"[lora] step={step:4d}/{max_steps} lr={lr_now:.2e} "
                        f"loss={avg_m['loss']:.4f} ce={avg_m['ce']:.4f} "
                        f"kl={avg_m['kl']:.5f} t_mse={avg_m['teacher_mse']:.4f} "
                        f"elapsed={time.time()-t_train:.1f}s",
                        flush=True,
                    )
                if step in ckpt_steps:
                    cdir = work_dir / f"ckpt_step_{step}"
                    if cdir.exists():
                        shutil.rmtree(cdir)
                    model.save_pretrained(str(cdir))
                    ckpt_dirs[step] = cdir
                    print(f"[lora] Saved LoRA checkpoint step={step} -> {cdir}", flush=True)

                accum_metrics = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "teacher_mse": 0.0}
                accum_cnt = 0
                if step >= max_steps:
                    break

    train_elapsed = time.time() - t_train
    print(f"[lora] Finished {step} steps in {train_elapsed:.1f}s", flush=True)

    # Free optimizer state before calibration & full scoring
    del optimizer, trainable_params
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stage 4: Strict `/train`-ONLY calibration checkpoint selection (ZERO BIT-val access!)
    print(f"[cal] Loading 1,211 /train calibration pools from {args.phase0_work}...", flush=True)
    cal_pools, cal_texts = load_train_calibration_pools(args.phase0_work)
    cal_edit_mats = mlm.precompute_edit_matrices(cal_pools)
    cal_seqs = [mlm.encode_candidate_sequence(tokenizer, t, sent_prefix, formatted=True) for t in cal_texts]
    print(f"[cal] Evaluating steps [0, {', '.join(map(str, ckpt_steps))}] on {len(cal_pools)} /train trials ({len(cal_texts)} texts)...", flush=True)

    model.eval()
    cal_results: dict[str, Any] = {}

    # Step 0 frozen baseline
    t0_cal = time.time()
    with model.disable_adapter():
        lps0 = mlm.score_sequences_exact_batches(model, cal_seqs, device, batch_size=args.score_batch_size)
    cal_results["step_0_frozen"] = evaluate_scores_on_train_cal(
        cal_pools, cal_edit_mats, dict(zip(cal_texts, lps0, strict=True))
    )
    print(f"[cal] step=0 (frozen): {json.dumps(cal_results['step_0_frozen'])} ({time.time()-t0_cal:.1f}s)", flush=True)

    # Drop live PEFT wrapper and reload each saved adapter cleanly on base_model for selection
    base_clean = model.unload()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best_trained_step = ckpt_steps[0]
    best_trained_key = (10**9, 10**9)

    for st in ckpt_steps:
        t_st = time.time()
        pm = PeftModel.from_pretrained(base_clean, str(ckpt_dirs[st]), is_trainable=False)
        pm.eval()
        lps = mlm.score_sequences_exact_batches(pm, cal_seqs, device, batch_size=args.score_batch_size)
        res = evaluate_scores_on_train_cal(cal_pools, cal_edit_mats, dict(zip(cal_texts, lps, strict=True)))
        cal_results[f"step_{st}"] = res
        print(f"[cal] step={st}: {json.dumps(res)} ({time.time()-t_st:.1f}s)", flush=True)
        # Rank strictly by /train calibration MBR edits, breaking ties by MAP edits
        rank_key = (int(res["mbr_edits"]), int(res["map_edits"]))
        if rank_key < best_trained_key:
            best_trained_key = rank_key
            best_trained_step = st
        base_clean = pm.unload()
        del pm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(
        f"[cal] Selected best LoRA checkpoint on /train cal: step={best_trained_step} "
        f"(MBR={cal_results[f'step_{best_trained_step}']['mbr_edits']}, "
        f"MAP={cal_results[f'step_{best_trained_step}']['map_edits']} vs "
        f"frozen MBR={cal_results['step_0_frozen']['mbr_edits']}, MAP={cal_results['step_0_frozen']['map_edits']})",
        flush=True,
    )

    # Copy ONLY the tiny winning LoRA adapter (~3-10 MB) to out_dir/spoken_qwen2b_lora_adapter
    adapter_dest = args.out_dir / "spoken_qwen2b_lora_adapter"
    if adapter_dest.exists():
        shutil.rmtree(adapter_dest)
    shutil.copytree(ckpt_dirs[best_trained_step], adapter_dest)
    adapter_bytes = sum(p.stat().st_size for p in adapter_dest.rglob("*") if p.is_file())
    print(f"[lora] Saved tiny winning adapter ({adapter_bytes / (1024**2):.2f} MiB) -> {adapter_dest}", flush=True)

    # Stage 5: Fold LoRA (W <- W + BA), verify fold parity, and score all Wave-4 + _phase0_work texts
    pm_best = PeftModel.from_pretrained(base_clean, str(adapter_dest), is_trainable=False)
    pm_best.eval()
    sample_seqs = [cal_seqs[i] for i in mlm.stratified_indices([len(ids) for ids, _ in cal_seqs])]
    pre_fold_lps = mlm.score_sequences_exact_batches(pm_best, sample_seqs, device, batch_size=8)

    merged_model = pm_best.merge_and_unload()
    merged_model.eval()
    assert_zero_lora_modules(merged_model)
    post_fold_lps = mlm.score_sequences_exact_batches(merged_model, sample_seqs, device, batch_size=8)
    fold_parity_max_diff = max(abs(a - b) for a, b in zip(pre_fold_lps, post_fold_lps, strict=True))
    print(f"[lora] Folded W <- W + BA verified (0 LoRA modules, fold_parity_max_diff={fold_parity_max_diff:.2e})", flush=True)

    # Score full union of Wave-4 + _phase0_work texts & words
    wave4 = json.loads(args.wave4_json.read_text())
    target_texts, target_words = mlm.collect_scoring_targets(wave4, phase0_work=args.phase0_work)
    print(f"[score] Scoring folded spoken_qwen2b_lora on {len(target_texts)} texts + {len(target_words)} words...", flush=True)

    t_sc = time.time()
    text_seqs = [mlm.encode_candidate_sequence(tokenizer, t, sent_prefix, formatted=True) for t in target_texts]
    word_seqs = [
        (list(word_prefix) + tokenizer.encode(mlm.format_unigram_word(w), add_special_tokens=False), len(word_prefix))
        for w in target_words
    ]
    batch_parity = mlm.verify_stratified_parity(merged_model, text_seqs, device, batch_size=args.score_batch_size)
    text_lps = mlm.score_sequences_exact_batches(merged_model, text_seqs, device, batch_size=args.score_batch_size)
    word_lps = mlm.score_sequences_exact_batches(merged_model, word_seqs, device, batch_size=args.score_batch_size)
    score_elapsed = time.time() - t_sc
    print(f"[score] Scored folded spoken_qwen2b_lora in {score_elapsed:.1f}s (batch_parity={batch_parity:.2e})", flush=True)

    cache_dest = args.out_dir / "lm_caches" / "spoken_qwen2b_lora.json"
    cache_dest.parent.mkdir(parents=True, exist_ok=True)
    score_payload = {
        "val_only": True,
        "model_key": "spoken_qwen2b_lora",
        "model_id": f"{args.base_model}+spoken_lora_step{best_trained_step}",
        "dtype": str(dtype),
        "sent_prefix_ids": list(sent_prefix),
        "word_prefix_ids": list(word_prefix),
        "batch_parity_diff": float(batch_parity),
        "fold_parity_max_diff": float(fold_parity_max_diff),
        "selected_step_on_train_cal": int(best_trained_step),
        "corpus_stats": corpus_stats,
        "elapsed_sec": round(score_elapsed, 2),
        "text_scores": {t: round(lp, 5) for t, lp in zip(target_texts, text_lps, strict=True)},
        "word_scores": {w: round(lp, 5) for w, lp in zip(target_words, word_lps, strict=True)},
    }
    tmp = cache_dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(score_payload))
    os.replace(tmp, cache_dest)

    report = {
        "val_only": True,
        "zero_val_or_test_selection_leakage": True,
        "base_model": args.base_model,
        "lora_config": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": exact_targets,
            "param_stats": param_stats,
        },
        "loss_weights": {
            "ce": args.ce_weight,
            "kl": args.kl_weight,
            "teacher_mse": args.teacher_mse_weight,
        },
        "corpus_stats": corpus_stats,
        "teacher_meta": teacher_meta,
        "train_steps": step,
        "train_elapsed_sec": round(train_elapsed, 2),
        "loss_log": loss_log,
        "train_cal_selection": cal_results,
        "selected_step_on_train_cal": int(best_trained_step),
        "adapter_dir": str(adapter_dest),
        "adapter_bytes": adapter_bytes,
        "fold_parity_max_diff": float(fold_parity_max_diff),
        "scored_texts": len(target_texts),
        "scored_words": len(target_words),
        "score_elapsed_sec": round(score_elapsed, 2),
    }
    (args.out_dir / "spoken_lora_train_report.json").write_text(json.dumps(report, indent=2))
    print(f"[done] Wrote {cache_dest} and {args.out_dir / 'spoken_lora_train_report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
