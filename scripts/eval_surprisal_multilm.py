#!/usr/bin/env python3
"""Track 3.3: Cross-Family External LMs + Observable Surprisal-Gated LM Weighting.

Strictly --val-only (BIT-test is never accessed or scored).

Two stages (run together via --mode all, or separately via --mode score / --mode eval):
  1. score: Score all unique non-empty Wave-4 candidate texts (22,213 strings across
     713 T15 BIT-val trials) plus all unique single words (for a zero-leakage general
     English word-unigram log-prior) in BF16 across multiple independent ungated base
     LM families (e.g. Qwen3.5-9B-Base, Qwen3.5-4B-Base, OPT-6.7B, Llama-3.1-8B,
     OLMo-2-1124-7B). Uses exact equal-length batching (zero padding tokens) so
     hybrid DeltaNet/SSM layers (Qwen3.5) match batch-size-1 scoring identically.
  2. eval: Reproduce the Wave-4 C32+F8 baseline (167 MAP / 165 MBR / 67 oracle),
     evaluate single-family LMs, cross-family ensembles, observable surprisal-gated
     LM weighting toward the word-unigram prior, optional 4-gram-decontaminated
     spoken-register n-gram adaptation, and calibrated word-edit MBR strictly under
     both parity 2-fold CV and 41-day leave-one-recording-day-out CV.
     Exports compact `multilm_scores_wave4.json` ready for downstream combiners.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bit_experiments.textmetrics import normalize

DEFAULT_MODELS = (
    "qwen35_9b=Qwen/Qwen3.5-9B-Base",
    "qwen35_4b=Qwen/Qwen3.5-4B-Base",
    "opt_6_7b=facebook/opt-6.7b",
    "llama31_8b=NousResearch/Meta-Llama-3.1-8B",
    "olmo2_7b=allenai/OLMo-2-1124-7B",
)

FALLBACK_MODELS = {
    "llama31_8b": ("mistralai/Mistral-7B-v0.3", "Qwen/Qwen2.5-7B"),
    "olmo2_7b": ("mistralai/Mistral-7B-v0.3", "Qwen/Qwen2.5-7B"),
    "qwen35_9b": ("Qwen/Qwen3.5-4B-Base",),
}

# Exact Wave-4 sentPeriod scoring defaults (2B W8)
WAVE4_W_PASS2 = 0.25
WAVE4_GAMMA_BG = 0.22
WAVE4_LAMBDA_LM = 0.60
WAVE4_BETA_WORD = -1.0
HIGH_SURPRISAL_THRESHOLD = 8.5

# Estimated W4 / packed on-device weight footprints (GB) for compact shippable LMs
COMPACT_FOOTPRINT_GB: dict[str, float] = {
    "sm": 0.77,
    "w4": 1.34,
    "w8": 1.91,
    "spoken_qwen2b_lora": 1.34,
    "olmo2_1b": 0.60,
    "opt_1_3b": 0.68,
    "opt_2_7b": 1.40,
    "llama32_1b": 0.68,
    "llama32_3b": 1.65,
    "gemma3_1b": 0.58,
    "gemma3_4b": 2.10,
    "smollm2_1_7b": 0.90,
}

COMPACT_NON_QWEN_KEYS: tuple[str, ...] = (
    "olmo2_1b",
    "opt_1_3b",
    "opt_2_7b",
    "llama32_1b",
    "llama32_3b",
    "gemma3_1b",
    "gemma3_4b",
    "smollm2_1_7b",
)

IDENTICAL_MODEL_MIRRORS: tuple[frozenset[str], ...] = (
    frozenset({"NousResearch/Meta-Llama-3.1-8B", "unsloth/Llama-3.1-8B", "meta-llama/Llama-3.1-8B"}),
)


# ---------------------------------------------------------------------------
# Formatting & tokenization (matches Wave-4 sentPeriod exact)
# ---------------------------------------------------------------------------

def format_sent_period(text: str) -> str:
    """Match Wave-4 / Rust `Qwen35Format::SentPeriod`: capitalize initial ASCII letter
    and standalone 'i', and append a period."""
    s = text.strip()
    if not s:
        return ""
    chars = list(s)
    n = len(chars)
    for idx, ch in enumerate(chars):
        if idx == 0 and ch.isascii() and ch.isalpha():
            chars[idx] = ch.upper()
        elif ch == "i":
            prev_alpha = idx > 0 and chars[idx - 1].isascii() and chars[idx - 1].isalpha()
            next_alpha = idx + 1 < n and chars[idx + 1].isascii() and chars[idx + 1].isalpha()
            if not prev_alpha and not next_alpha:
                chars[idx] = "I"
    return "".join(chars) + "."


def format_unigram_word(word: str) -> str:
    """Format an isolated English word for zero-leakage unigram LM scoring."""
    w = word.strip().lower()
    if not w:
        return ""
    if w == "i" or w.startswith("i'"):
        return "I" + w[1:]
    return w


def build_lm_prefix_ids(tokenizer: Any, model_id: str, *, for_word: bool = False) -> list[int]:
    """Return a non-empty BOS/context prefix token list so the very first candidate token is scored.

    - Qwen3.5 / Qwen2.5: Wave-4 `sentPeriod` uses [BOS_or_EOS, newline].
    - Models with a dedicated BOS token (OPT `</s>`, Llama-3.1 `<|begin_of_text|>`, Mistral `<s>`):
      use `[bos_token_id]` (for OPT this matches Card et al. 2024 / `rescoring.py`).
    - Models without a BOS token: `[eos_token_id, newline]`.
    """
    low = model_id.lower()
    bos = getattr(tokenizer, "bos_token_id", None)
    eos = getattr(tokenizer, "eos_token_id", None)
    nl_ids = tokenizer.encode("\n", add_special_tokens=False)
    if "qwen" in low:
        anchor = bos if bos is not None else eos
        if anchor is None:
            raise ValueError(f"Tokenizer for {model_id} has neither bos_token_id nor eos_token_id")
        return [int(anchor)] + ([int(t) for t in nl_ids] if nl_ids else [])
    if bos is not None:
        return [int(bos)]
    if eos is not None:
        return [int(eos)] + ([int(t) for t in nl_ids] if (nl_ids and not for_word) else [])
    raise ValueError(f"Cannot build non-empty LM prefix for {model_id}")


def encode_candidate_sequence(
    tokenizer: Any,
    text: str,
    prefix_ids: Sequence[int],
    *,
    formatted: bool = True,
) -> tuple[list[int], int]:
    """Encode prefix + candidate body + independent period seam (matches qwen35_reference.py)."""
    if formatted:
        sent = format_sent_period(text)
        if sent.endswith("."):
            body_ids = tokenizer.encode(sent[:-1], add_special_tokens=False)
            suffix_ids = tokenizer.encode(".", add_special_tokens=False)
            return list(prefix_ids) + list(body_ids) + list(suffix_ids), len(prefix_ids)
        body_ids = tokenizer.encode(sent, add_special_tokens=False)
        return list(prefix_ids) + list(body_ids), len(prefix_ids)
    body_ids = tokenizer.encode(text, add_special_tokens=False)
    return list(prefix_ids) + list(body_ids), len(prefix_ids)


# ---------------------------------------------------------------------------
# Exact equal-length batch LM scoring (BF16 on GPU, zero padding tokens)
# ---------------------------------------------------------------------------

def _resolve_input_device(model: Any, fallback: Any) -> Any:
    """Find the device holding the token embedding table (safe for device_map='auto' & VLMs)."""
    try:
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            return emb.weight.device
    except Exception:
        pass
    for attr in ("language_model", "model", "llm"):
        sub = getattr(model, attr, None)
        if sub is not None and hasattr(sub, "get_input_embeddings"):
            try:
                emb = sub.get_input_embeddings()
                if emb is not None and hasattr(emb, "weight"):
                    return emb.weight.device
            except Exception:
                pass
    try:
        return next(model.parameters()).device
    except StopIteration:
        return fallback


def score_sequences_exact_batches(
    model: Any,
    sequences: Sequence[tuple[list[int], int]],
    device: Any,
    *,
    batch_size: int = 128,
) -> list[float]:
    """Compute exact sum log P(ids[start:]) using equal-length micro-batches (zero padding).

    Grouping by exact sequence length eliminates padding tokens completely, ensuring
    identical numerics to batch_size=1 even for hybrid SSM/DeltaNet models (Qwen3.5)
    and looped/MoE architectures (Inkling-2). Fully safe under multi-GPU device_map='auto'.
    """
    import torch

    input_dev = _resolve_input_device(model, device)
    n = len(sequences)
    out = [0.0] * n
    by_len: dict[int, list[int]] = defaultdict(list)
    for idx, (ids, start) in enumerate(sequences):
        if len(ids) <= start:
            out[idx] = 0.0
        else:
            by_len[len(ids)].append(idx)

    # Sort descending by length so large-memory batches execute first (fast OOM detection)
    for seq_len in sorted(by_len.keys(), reverse=True):
        idxs = by_len[seq_len]
        for off in range(0, len(idxs), batch_size):
            chunk_idxs = idxs[off : off + batch_size]
            batch_ids = torch.tensor(
                [sequences[i][0] for i in chunk_idxs],
                dtype=torch.long,
                device=input_dev,
            )
            with torch.inference_mode():
                logits = model(input_ids=batch_ids, use_cache=False).logits
                targets = batch_ids[:, 1:].to(logits.device)
                # Compute per-token NLL via cross_entropy without materializing an extra [B, T, V] fp32 log_softmax tensor!
                bsz, tm1, vocab = logits[:, :-1, :].shape
                nll = torch.nn.functional.cross_entropy(
                    logits[:, :-1, :].reshape(bsz * tm1, vocab).float(),
                    targets.reshape(bsz * tm1),
                    reduction="none",
                ).reshape(bsz, tm1)
                tok_lp = (-nll).cpu().numpy()
                del logits, nll, targets
            for row_i, orig_i in enumerate(chunk_idxs):
                start = sequences[orig_i][1]
                # Position `t` in tok_lp predicts batch_ids[:, t + 1].
                # To score tokens at positions [start .. seq_len-1], slice tok_lp[start-1:].
                if start < 1:
                    raise ValueError(f"Prefix must have >= 1 token to score token 0; got start={start}")
                out[orig_i] = float(tok_lp[row_i, start - 1 :].sum())
    return out


def probe_hf_model_access(model_id: str) -> tuple[bool, int]:
    """Lightweight HTTP HEAD/GET probe against config.json to skip gated 401/403 repos cleanly."""
    import urllib.error
    import urllib.request

    url = f"https://huggingface.co/{model_id}/raw/main/config.json"
    headers = {}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        tok_path = Path.home() / ".cache/huggingface/token"
        if tok_path.exists():
            token = tok_path.read_text().strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return (200 <= resp.status < 400), int(resp.status)
    except urllib.error.HTTPError as err:
        return False, int(err.code)
    except Exception:
        # Don't block offline/local-cache loads on transient network probe errors
        return True, 0


class _CudaPropsCompat:
    """Provide PyTorch 2.7+ CUDA property fallbacks (memory_clock_rate/memory_bus_width)
    needed by transformers 5.x MoE dispatch (e.g. Inkling-2) on PyTorch 2.6."""

    def __init__(self, inner: Any):
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        if name == "memory_clock_rate":
            return getattr(self._inner, "memory_clock_rate", 10_000_000)
        if name == "memory_bus_width":
            return getattr(self._inner, "memory_bus_width", 384)
        return getattr(self._inner, name)


def _install_cuda_props_compat() -> None:
    import torch

    if not torch.cuda.is_available():
        return
    try:
        props = torch.cuda.get_device_properties(0)
        if hasattr(props, "memory_clock_rate") and hasattr(props, "memory_bus_width"):
            return
    except Exception:
        return
    orig = torch.cuda.get_device_properties
    if getattr(orig, "_bit_compat_wrapped", False):
        return

    def _wrapped(device: Any = None) -> Any:
        return _CudaPropsCompat(orig(device))

    _wrapped._bit_compat_wrapped = True  # type: ignore[attr-defined]
    torch.cuda.get_device_properties = _wrapped


def _compute_auto_max_memory(model_id: str) -> dict[Any, str] | None:
    """Compute per-GPU max_memory dynamically from visible CUDA devices (safe on 24 GB A5500 & 48 GB A6000)."""
    import torch

    if not torch.cuda.is_available():
        return None
    n_gpus = torch.cuda.device_count()
    if n_gpus <= 0:
        return None
    max_mem: dict[Any, str] = {}
    for idx in range(n_gpus):
        total_gib = int(torch.cuda.get_device_properties(idx).total_memory // (1024**3))
        if n_gpus == 1:
            reserve = max(4, int(round(total_gib * 0.18)))
        elif idx == n_gpus - 1:
            # Reserve extra headroom on the last GPU where lm_head computes FP32 vocab logits
            reserve = max(5, int(round(total_gib * 0.25)))
        else:
            reserve = max(3, int(round(total_gib * 0.16)))
        max_mem[idx] = f"{max(4, total_gib - reserve)}GiB"
    if "inkling" in model_id.lower():
        max_mem["cpu"] = "64GiB"
    return max_mem


def _load_hf_model_any_arch(model_id: str, dtype: Any, device_str: str) -> Any:
    """Load CausalLM or Multimodal ConditionalGeneration (Gemma-3, Inkling-2) cleanly."""
    import torch
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

    _install_cuda_props_compat()

    try:
        from transformers import AutoModelForImageTextToText
    except ImportError:
        AutoModelForImageTextToText = None

    try:
        import accelerate  # noqa: F401
        has_accelerate = True
    except ImportError:
        has_accelerate = False

    trust_rc = "inkling" in model_id.lower()
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_rc)
    archs = " ".join(getattr(cfg, "architectures", None) or ())

    load_kwargs: dict[str, Any] = {"trust_remote_code": trust_rc}
    if device_str == "auto":
        if not has_accelerate:
            raise RuntimeError("device='auto' requires accelerate")
        load_kwargs["device_map"] = "auto"
        load_kwargs["low_cpu_mem_usage"] = True
        max_mem = _compute_auto_max_memory(model_id)
        if max_mem is not None:
            load_kwargs["max_memory"] = max_mem
    elif has_accelerate:
        load_kwargs["low_cpu_mem_usage"] = True
        if device_str != "cpu":
            load_kwargs["device_map"] = {"": device_str}

    # Prefer AutoModelForImageTextToText for multimodal ConditionalGeneration wrappers (Gemma-3, Inkling-2)
    loaders: list[Any] = [AutoModelForCausalLM]
    if "ConditionalGeneration" in archs and AutoModelForImageTextToText is not None:
        loaders = [AutoModelForImageTextToText, AutoModelForCausalLM, AutoModel]
    elif AutoModelForImageTextToText is not None:
        loaders = [AutoModelForCausalLM, AutoModelForImageTextToText, AutoModel]
    else:
        loaders = [AutoModelForCausalLM, AutoModel]

    last_msg = ""
    for loader in loaders:
        try:
            try:
                model = loader.from_pretrained(model_id, dtype=dtype, **load_kwargs)
            except TypeError:
                model = loader.from_pretrained(model_id, torch_dtype=dtype, **load_kwargs)
            if device_str not in ("cpu", "auto") and not has_accelerate:
                model = model.to(device_str)
            return model
        except Exception as exc:
            last_msg = f"{type(exc).__name__}: {exc}"
            del exc
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
    raise RuntimeError(f"All model loaders failed for {model_id}: {last_msg}")


def _cleanup_hf_tmp_model(model_id: str) -> None:
    """Delete this model's downloaded shard folder inside HF_HOME (when inside /tmp) to keep scratch clean."""
    import shutil

    hf_home = os.environ.get("HF_HOME", "")
    if not hf_home or not hf_home.startswith("/tmp"):
        return
    slug = "models--" + model_id.replace("/", "--")
    for sub in ("hub", ""):
        cand = Path(hf_home) / sub / slug if sub else Path(hf_home) / slug
        if cand.exists():
            shutil.rmtree(cand, ignore_errors=True)


def stratified_indices(lengths: Sequence[int], sample_size: int = 256, seed: int = 42) -> list[int]:
    """One random draw per equal-frequency length stratum, with randomized ties."""
    if sample_size < 256:
        raise ValueError("Parity requires a sample of at least 256 when available")
    if not len(lengths):
        return []
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(lengths))
    order = order[np.argsort(np.asarray(lengths)[order], kind="stable")]
    return [int(rng.choice(group)) for group in np.array_split(order, min(sample_size, len(order)))]


def verify_stratified_parity(
    model: Any, sequences: Sequence[tuple[list[int], int]], device: Any, *,
    batch_size: int = 128, sample_size: int = 256, seed: int = 42,
    atol: float = 0.1, rtol: float = 0.0, reference_scores: Sequence[float] | None = None,
) -> float:
    """Compare summed log probabilities with singleton or cached scores, in nats."""
    if not (0 <= atol < math.inf and 0 <= rtol < math.inf) or batch_size < 1:
        raise ValueError("Invalid parity tolerances or batch size")
    if reference_scores is not None and len(reference_scores) != len(sequences):
        raise ValueError("Parity references must cover the input sequences")
    valid = [i for i, (ids, start) in enumerate(sequences) if len(ids) > start]
    if not valid:
        raise ValueError("No nonempty texts for parity verification")
    indices = [valid[i] for i in stratified_indices([len(sequences[i][0]) for i in valid], sample_size, seed)]
    sample = [sequences[i] for i in indices]
    expected = (score_sequences_exact_batches(model, sample, device, batch_size=1)
                if reference_scores is None else [reference_scores[i] for i in indices])
    # Avoid singleton batches, including the final remainder of each length bucket.
    counts = Counter(len(ids) for ids, _ in sample)
    extra = {}
    for item in sample:
        length = len(item[0])
        if counts[length] % max(2, batch_size) == 1:
            extra[length] = item
    padded = sample + list(extra.values())
    actual = score_sequences_exact_batches(model, padded, device, batch_size=max(2, batch_size))[:len(sample)]
    worst = 0.0
    for a, b in zip(actual, expected, strict=True):
        diff = abs(a - b)
        if not math.isfinite(diff) or diff > atol + rtol * abs(b):
            raise ValueError(f"LM parity failed: absolute difference {diff:.6g} nats")
        worst = max(worst, diff)
    return float(worst)


def verify_batch_parity(model: Any, sequences: Sequence[tuple[list[int], int]], device: Any) -> float:
    return verify_stratified_parity(model, sequences, device)


def _compatible_model_id(cached_id: str, target_id: str) -> bool:
    if not cached_id or not target_id:
        return False
    if cached_id == target_id:
        return True
    for group in IDENTICAL_MODEL_MIRRORS:
        if cached_id in group and target_id in group:
            return True
    return False


def _load_seed_scores(
    model_key: str,
    model_id: str,
    cache_path: Path,
    seed_cache_dirs: Sequence[Path],
) -> tuple[dict[str, float], dict[str, float], dict[str, Any] | None]:
    """Merge existing cached scores for `model_key` from `cache_path` and any `seed_cache_dirs`."""
    text_scores: dict[str, float] = {}
    word_scores: dict[str, float] = {}
    meta: dict[str, Any] | None = None

    candidates: list[Path] = []
    if cache_path.exists():
        candidates.append(cache_path)
    for d in seed_cache_dirs:
        if not d.is_dir():
            continue
        direct = d / f"{model_key}.json"
        if direct.exists():
            candidates.append(direct)
        for p in sorted(d.glob(f"{model_key}-*.json")):
            if p.is_file():
                candidates.append(p)

    seen_paths: set[Path] = set()
    for path in candidates:
        rp = path.resolve()
        if rp in seen_paths:
            continue
        seen_paths.add(rp)
        try:
            obj = json.loads(path.read_text())
        except Exception:
            continue
        if obj.get("model_key") != model_key:
            continue
        if not _compatible_model_id(str(obj.get("model_id", "")), model_id):
            continue
        tmap = obj.get("text_scores")
        wmap = obj.get("word_scores")
        if isinstance(tmap, dict):
            for k, v in tmap.items():
                if k not in text_scores and math.isfinite(float(v)):
                    text_scores[k] = float(v)
        if isinstance(wmap, dict):
            for k, v in wmap.items():
                if k not in word_scores and math.isfinite(float(v)):
                    word_scores[k] = float(v)
        if meta is None:
            meta = obj
    return text_scores, word_scores, meta


def extract_phase0_work_texts(phase0_work: Path) -> tuple[list[str], list[str]]:
    """Extract all unique non-empty candidate texts and words across `_phase0_work` (val + matched train cal).

    Strictly enforces val-only / train-cal invariants (never allows a `test` split).
    """
    cohort_path = phase0_work / "cohort.json"
    if cohort_path.exists():
        cohort = json.loads(cohort_path.read_text())
        if cohort.get("val_only") is not True:
            raise ValueError(f"Expected val_only=True in {cohort_path}")

    texts: set[str] = set()
    words: set[str] = set()

    crosslm_dir = phase0_work / "crosslm"
    if crosslm_dir.is_dir():
        for prop_path in sorted(crosslm_dir.glob("proposals-*.json")):
            obj = json.loads(prop_path.read_text())
            if obj.get("val_only") is not True:
                raise ValueError(f"Expected val_only=True in {prop_path}")
            texts.update(t for t in obj.get("texts", []) if isinstance(t, str) and t)
            words.update(w for w in obj.get("words", []) if isinstance(w, str) and w)

    for shard_dir in (phase0_work, phase0_work / "matched"):
        if not shard_dir.is_dir():
            continue
        for sp in sorted(shard_dir.glob("shard-*.jsonl")):
            with sp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    split = row.get("split")
                    if split not in ("train", "val"):
                        raise ValueError(f"Forbidden split {split!r} in {sp} (BIT-test is locked)")
                    for t in row.get("texts", ()):
                        if isinstance(t, str) and t:
                            texts.add(t)

    for t in texts:
        words.update(t.split())
    return sorted(texts), sorted(words)


def load_extra_texts_json(path: Path) -> list[str]:
    """Load additional normalized texts from a JSON list or dict with `texts` (rejects val_only=False)."""
    obj = json.loads(path.read_text())
    if isinstance(obj, list):
        raw = obj
    elif isinstance(obj, dict):
        if obj.get("val_only") is False:
            raise ValueError(f"Refusing non-val_only extra texts file: {path}")
        raw = obj.get("texts", [])
    else:
        raise ValueError(f"Unsupported extra texts JSON structure in {path}")
    return sorted({t for t in raw if isinstance(t, str) and t})


def collect_scoring_targets(
    wave4: dict[str, Any],
    *,
    phase0_work: Path | None = None,
    extra_texts_json: Path | None = None,
) -> tuple[list[str], list[str]]:
    """Return sorted unique texts & words across Wave-4 + optional `_phase0_work` + optional extra JSON."""
    rows = wave4["ledger"]["trials"]
    beams = wave4["nbest"]["trials"]
    texts = {r["text"][j] for r, n in zip(rows, beams, strict=True) for j in n["lm_text"] if r["text"][j]}
    words = {w for t in texts for w in t.split()}

    if phase0_work is not None:
        p0_texts, p0_words = extract_phase0_work_texts(phase0_work)
        texts.update(p0_texts)
        words.update(p0_words)
    if extra_texts_json is not None:
        ex_texts = load_extra_texts_json(extra_texts_json)
        texts.update(ex_texts)
        words.update(w for t in ex_texts for w in t.split())
    return sorted(texts), sorted(words)


def export_phase0_multilm_scores(
    out_dir: Path,
    lm_caches: dict[str, dict[str, Any]],
    target_texts: Sequence[str],
    target_words: Sequence[str],
) -> Path:
    """Write merged compact `phase0_multilm_scores.json` over all `target_texts` & `target_words`."""
    texts = list(target_texts)
    words = list(target_words)
    models: dict[str, str] = {}
    scores: dict[str, list[float | None]] = {}
    word_scores: dict[str, list[float | None]] = {}
    coverage: dict[str, dict[str, int]] = {}

    for key in sorted(lm_caches.keys()):
        cdict = lm_caches[key]
        tmap = cdict.get("text_scores", {})
        wmap = cdict.get("word_scores", {})
        t_vec: list[float | None] = []
        missing_t = 0
        for t in texts:
            v = tmap.get(t)
            if v is None:
                missing_t += 1
                t_vec.append(None)
            else:
                t_vec.append(round(float(v), 5))
        w_vec: list[float | None] = []
        missing_w = 0
        for w in words:
            v = wmap.get(w)
            if v is None:
                missing_w += 1
                w_vec.append(None)
            else:
                w_vec.append(round(float(v), 5))
        models[key] = str(cdict.get("model_id", key))
        scores[key] = t_vec
        word_scores[key] = w_vec
        coverage[key] = {
            "texts_scored": len(texts) - missing_t,
            "texts_missing": missing_t,
            "words_scored": len(words) - missing_w,
            "words_missing": missing_w,
        }

    payload = {
        "schema_version": 2,
        "val_only": True,
        "text_count": len(texts),
        "word_count": len(words),
        "models": models,
        "coverage": coverage,
        "texts": texts,
        "words": words,
        "scores": scores,
        "word_scores": word_scores,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "phase0_multilm_scores.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")))
    os.replace(tmp, dest)
    return dest


def score_hf_model_on_wave4(
    model_key: str,
    model_id: str,
    unique_texts: list[str],
    unique_words: list[str],
    cache_path: Path,
    *,
    device_str: str = "cuda:0",
    batch_size: int = 128,
    cleanup_tmp_cache: bool = True,
    seed_cache_dirs: Sequence[Path] = (),
    parity_atol: float = 0.1,
    parity_rtol: float = 0.0,
) -> dict[str, Any]:
    """Load one HF CausalLM/VLM in BF16, score all missing unique texts & words, save JSON cache."""
    import torch
    from transformers import AutoTokenizer

    existing_text_scores, existing_word_scores, seed_meta = _load_seed_scores(
        model_key, model_id, cache_path, seed_cache_dirs
    )
    missing_texts = [t for t in unique_texts if t not in existing_text_scores]
    missing_words = [w for w in unique_words if w not in existing_word_scores]

    if not missing_texts and not missing_words and seed_meta is not None:
        payload = {
            "val_only": True,
            "model_key": model_key,
            "model_id": str(seed_meta.get("model_id", model_id)),
            "dtype": str(seed_meta.get("dtype", "torch.bfloat16")),
            "sent_prefix_ids": list(seed_meta.get("sent_prefix_ids", [])),
            "word_prefix_ids": list(seed_meta.get("word_prefix_ids", [])),
            "batch_parity_diff": float(seed_meta.get("batch_parity_diff", 0.0)),
            "elapsed_sec": 0.0,
            "reused_from_seed": True,
            "parity": {"n": 0, "source": "cache_only"},
            "text_scores": {t: round(float(existing_text_scores[t]), 5) for t in unique_texts},
            "word_scores": {w: round(float(existing_word_scores[w]), 5) for w in unique_words},
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload))
        os.replace(tmp, cache_path)
        print(
            f"[score] 100% cache/seed hit for {model_key} ({len(unique_texts)} texts, {len(unique_words)} words) -> {cache_path}",
            flush=True,
        )
        return payload

    ok_http, status_code = probe_hf_model_access(model_id)
    if not ok_http:
        raise PermissionError(f"HF repo {model_id} returned HTTP {status_code} (gated/unavailable)")

    t0 = time.time()
    print(
        f"[score] Loading {model_key} = {model_id} on {device_str} "
        f"(reused={len(unique_texts) - len(missing_texts)}, missing_texts={len(missing_texts)}, "
        f"missing_words={len(missing_words)}, HF_HOME={os.environ.get('HF_HOME')})...",
        flush=True,
    )
    trust_rc = "inkling" in model_id.lower()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_rc)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    if device_str == "cpu":
        dtype = torch.float32
    model = _load_hf_model_any_arch(model_id, dtype, device_str)
    model.eval()
    device = _resolve_input_device(model, torch.device("cpu" if device_str == "cpu" else "cuda:0"))

    sent_prefix = build_lm_prefix_ids(tokenizer, model_id, for_word=False)
    word_prefix = build_lm_prefix_ids(tokenizer, model_id, for_word=True)

    text_seqs = [encode_candidate_sequence(tokenizer, t, sent_prefix, formatted=True) for t in missing_texts]
    word_seqs = [
        (list(word_prefix) + tokenizer.encode(format_unigram_word(w), add_special_tokens=False), len(word_prefix))
        for w in missing_words
    ]

    eff_batch_size = min(batch_size, 16) if device_str == "auto" else batch_size
    parity_opts = dict(batch_size=eff_batch_size, atol=parity_atol, rtol=parity_rtol)
    overlap_texts = [t for t in unique_texts if t in existing_text_scores]
    ov_seqs = [encode_candidate_sequence(tokenizer, t, sent_prefix, formatted=True) for t in overlap_texts]
    parity_sample = text_seqs + ov_seqs or word_seqs
    parity_diff = verify_stratified_parity(model, parity_sample, device, **parity_opts)
    seed_parity_max_diff = None
    if overlap_texts:
        seed_parity_max_diff = verify_stratified_parity(
            model, ov_seqs, device, reference_scores=[existing_text_scores[t] for t in overlap_texts], **parity_opts
        )
    print(f"[score] {model_key}: loaded in {time.time()-t0:.1f}s, prefix={sent_prefix}, batch_parity_diff={parity_diff:.2e}", flush=True)

    t1 = time.time()
    text_lps = score_sequences_exact_batches(model, text_seqs, device, batch_size=eff_batch_size) if text_seqs else []
    word_lps = score_sequences_exact_batches(model, word_seqs, device, batch_size=eff_batch_size) if word_seqs else []
    elapsed = time.time() - t1
    print(f"[score] {model_key}: scored {len(missing_texts)} new texts + {len(missing_words)} new words in {elapsed:.1f}s", flush=True)

    merged_texts = dict(existing_text_scores)
    for t, lp in zip(missing_texts, text_lps, strict=True):
        merged_texts[t] = float(lp)
    merged_words = dict(existing_word_scores)
    for w, lp in zip(missing_words, word_lps, strict=True):
        merged_words[w] = float(lp)

    payload = {
        "val_only": True,
        "model_key": model_key,
        "model_id": model_id,
        "dtype": str(dtype),
        "sent_prefix_ids": list(sent_prefix),
        "word_prefix_ids": list(word_prefix),
        "batch_parity_diff": float(parity_diff),
        "seed_parity_max_diff": seed_parity_max_diff,
        "parity": dict(parity_opts, seed=42, n=min(256, sum(len(ids) > start for ids, start in parity_sample)),
                       seed_overlap_n=min(256, len(ov_seqs))),
        "elapsed_sec": round(elapsed, 2),
        "text_scores": {t: round(merged_texts[t], 5) for t in unique_texts},
        "word_scores": {w: round(merged_words[w], 5) for w in unique_words},
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, cache_path)

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if cleanup_tmp_cache:
        _cleanup_hf_tmp_model(model_id)
    return payload


# ---------------------------------------------------------------------------
# Zero-leakage unigram prior & 4-gram-decontaminated spoken-register n-gram LM
# ---------------------------------------------------------------------------

def sentence_unigram_score(text: str, word_logp: dict[str, float], oov_floor: float = -16.0) -> float:
    """Sum isolated per-word log-probabilities across the normalized words of `text`."""
    words = text.split()
    if not words:
        return 0.0
    return float(sum(word_logp.get(w, oov_floor) for w in words))


def extract_ngrams(words: Sequence[str], n: int) -> set[tuple[str, ...]]:
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def decontaminate_train_sentences(
    train_sentences: Sequence[str],
    val_references: Sequence[str],
    *,
    ngram_order: int = 4,
) -> tuple[list[str], dict[str, int]]:
    """Strictly remove any /train sentence that matches a val reference verbatim OR shares
    any n-gram (default 4-gram) with any val reference. Never touches BIT-test."""
    val_norm = [normalize(s) for s in val_references]
    val_exact = set(val_norm)
    val_ngrams: set[tuple[str, ...]] = set()
    for s in val_norm:
        w = s.split()
        val_ngrams.update(extract_ngrams(w, ngram_order))
        # Also block exact 3-grams for short 3-word val sentences
        if 0 < len(w) < ngram_order:
            val_ngrams.add(tuple(w))

    kept = []
    removed_exact = 0
    removed_ngram = 0
    for s in train_sentences:
        ns = normalize(s)
        if not ns:
            continue
        if ns in val_exact:
            removed_exact += 1
            continue
        w = ns.split()
        if extract_ngrams(w, ngram_order) & val_ngrams:
            removed_ngram += 1
            continue
        if 0 < len(w) < ngram_order and tuple(w) in val_ngrams:
            removed_ngram += 1
            continue
        kept.append(ns)

    # Hard verification: zero surviving exact or 4-gram overlap
    for ns in kept:
        assert ns not in val_exact
        assert not (extract_ngrams(ns.split(), ngram_order) & val_ngrams)

    return kept, {
        "total_train": len(train_sentences),
        "kept_decontaminated": len(kept),
        "removed_exact": removed_exact,
        "removed_ngram": removed_ngram,
    }


class SmoothedSpokenNgramLM:
    """Simple interpolated Laplace/backoff 3-gram spoken-register LM fitted on decontaminated /train."""

    def __init__(self, sentences: Sequence[str], *, alpha1: float = 0.2, alpha2: float = 0.5, alpha3: float = 0.3):
        self.uni: Counter[str] = Counter()
        self.bi: Counter[tuple[str, str]] = Counter()
        self.tri: Counter[tuple[str, str, str]] = Counter()
        self.bi_ctx: Counter[str] = Counter()
        self.tri_ctx: Counter[tuple[str, str]] = Counter()
        for s in sentences:
            toks = ["<s>", "<s>", *s.split(), "</s>"]
            for i in range(2, len(toks)):
                w = toks[i]
                self.uni[w] += 1
                self.bi[(toks[i - 1], w)] += 1
                self.bi_ctx[toks[i - 1]] += 1
                self.tri[(toks[i - 2], toks[i - 1], w)] += 1
                self.tri_ctx[(toks[i - 2], toks[i - 1])] += 1
        self.total = max(1, sum(self.uni.values()))
        self.vocab_size = max(1, len(self.uni))
        self.w1, self.w2, self.w3 = alpha1, alpha2, alpha3

    def score(self, text: str) -> float:
        toks = ["<s>", "<s>", *text.split(), "</s>"]
        total_lp = 0.0
        for i in range(2, len(toks)):
            w = toks[i]
            p1 = (self.uni[w] + 0.1) / (self.total + 0.1 * (self.vocab_size + 5000))
            c_b = self.bi_ctx[toks[i - 1]]
            p2 = (self.bi[(toks[i - 1], w)] + 0.5 * p1) / (c_b + 0.5) if c_b > 0 else p1
            c_t = self.tri_ctx[(toks[i - 2], toks[i - 1])]
            p3 = (self.tri[(toks[i - 2], toks[i - 1], w)] + 0.5 * p2) / (c_t + 0.5) if c_t > 0 else p2
            p = self.w1 * p1 + self.w2 * p2 + self.w3 * p3
            total_lp += math.log(max(p, 1e-12))
        return total_lp


# ---------------------------------------------------------------------------
# Observable Surprisal Gating (strictly zero reference access)
# ---------------------------------------------------------------------------

def observable_surprisal(ac_top1_text: str, ac_top1_lm_logp: float) -> float:
    """Compute observable per-word surprisal u = -log P_LM(y_ac1) / max(1, word_count).

    Strictly uses only the top-1 acoustic hypothesis and a frozen LM score (zero reference access).
    """
    wc = max(1, len(ac_top1_text.split()))
    return float(-ac_top1_lm_logp / wc)


def surprisal_gate(u: float, tau: float, scale: float) -> float:
    """Smooth sigmoid gate g(u) in (0, 1): ~0 for normal sentences (u << tau), ->1 for high-surprisal (u >> tau)."""
    if scale <= 0:
        raise ValueError("Gate scale must be positive")
    z = (u - tau) / scale
    if z >= 40.0:
        return 1.0
    if z <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def gated_lm_contribution(
    sent_logp: float,
    unigram_logp: float,
    u: float,
    *,
    lam_sent: float,
    eta: float,
    tau: float,
    scale: float,
    lam_uni: float = 0.0,
) -> float:
    """Interpolate from sentence LM toward word-unigram prior as observable surprisal u rises.

    g = sigmoid((u - tau) / scale)
    score = (1 - eta * g) * lam_sent * sent_logp + (eta * g) * lam_uni * unigram_logp
    """
    g = surprisal_gate(u, tau, scale)
    w_sent = (1.0 - eta * g) * lam_sent
    w_uni = (eta * g) * lam_uni
    return w_sent * sent_logp + w_uni * unigram_logp


# ---------------------------------------------------------------------------
# Exact Wave-4 acoustic pooling, MAP, word-edit MBR & cross-fitting
# ---------------------------------------------------------------------------

def word_distance(a: Sequence[str], b: Sequence[str]) -> int:
    row = list(range(len(b) + 1))
    for x in a:
        prev, row = row, [row[0] + 1]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
    return row[-1]


def build_trial_pool(
    ledger_row: dict[str, Any],
    nbest_row: dict[str, Any],
    pools: Sequence[str],
    w_pass2: float,
) -> dict[str, Any]:
    """Pool distinct paths across `pools` into normalized texts using exact Wave-4 rules.

    Returns dict with:
      - `text_ids`: list of ledger text indices in first-occurrence order
      - `texts`: normalized candidate strings
      - `edits`: reference edit counts per candidate (ONLY used for evaluation/training-fold fit)
      - `acoustic`: pooled log-sum-exp acoustic score per candidate
      - `bg`: silence background score of the highest-scoring path per candidate
      - `n_words`: word count per candidate
      - `ac_top1_idx`: index into `text_ids` of the first nonempty C32 path (or pool top-1)
    """
    forced = nbest_row["forced"]
    groups: dict[int, list[tuple[float, float]]] = {}
    for p in dict.fromkeys(p for pool in pools for p in nbest_row["beam"][pool]):
        j = nbest_row["text"][p]
        if ledger_row["text"][j]:
            a = (1.0 - w_pass2) * forced["C"][p] + w_pass2 * forced["F"][p]
            groups.setdefault(j, []).append((a, forced["bg"][p]))

    text_ids = list(groups.keys())
    texts = [ledger_row["text"][j] for j in text_ids]
    edits = [int(ledger_row["edits"][j]) for j in text_ids]
    acoustic = []
    bg_list = []
    for j in text_ids:
        pairs = groups[j]
        peak, bg = max(pairs, key=lambda pair: pair[0])
        a = peak + math.log(sum(math.exp(x - peak) for x, _ in pairs))
        acoustic.append(a)
        bg_list.append(bg)

    # Top-1 acoustic candidate from C32 (strictly observable, zero reference access)
    c32_top1_j = next(nbest_row["text"][p] for p in nbest_row["beam"]["C32"] if ledger_row["text"][nbest_row["text"][p]])
    ac_top1_pos = text_ids.index(c32_top1_j) if c32_top1_j in text_ids else 0

    return {
        "id": int(ledger_row["id"]),
        "day": int(ledger_row["day"]),
        "block": int(ledger_row["block"]),
        "words": int(ledger_row["words"]),
        "bins": int(ledger_row["bins"]),
        "text_ids": text_ids,
        "texts": texts,
        "edits": np.array(edits, dtype=np.int32),
        "acoustic": np.array(acoustic, dtype=np.float64),
        "bg": np.array(bg_list, dtype=np.float64),
        "n_words": np.array([len(t.split()) for t in texts], dtype=np.float64),
        "ac_top1_pos": ac_top1_pos,
        "ac_top1_text": ledger_row["text"][c32_top1_j],
    }


def precompute_edit_matrices(pool_trials: Sequence[dict[str, Any]]) -> list[np.ndarray]:
    mats = []
    for tr in pool_trials:
        toks = [t.split() for t in tr["texts"]]
        k = len(toks)
        d = np.zeros((k, k), dtype=np.float64)
        for i in range(k):
            for j in range(i + 1, k):
                dist = word_distance(toks[i], toks[j])
                d[i, j] = d[j, i] = dist
        mats.append(d)
    return mats


def select_map(scores: np.ndarray) -> int:
    """Argmax with exact first-occurrence tie-break."""
    return int(np.argmax(scores))


def select_mbr(scores: np.ndarray, edit_mat: np.ndarray, *, temperature: float = 1.0, top_k: int | None = None) -> int:
    """Word-edit MBR minimizing posterior expected edit distance; ties break by higher MAP score then list order."""
    if temperature <= 0:
        raise ValueError("MBR temperature must be positive")
    n = len(scores)
    if n == 1:
        return 0
    order = np.argsort(-scores, kind="stable")
    if top_k is not None and top_k < n:
        order = order[:top_k]
    sub_scores = scores[order]
    scaled = (sub_scores - sub_scores[0]) / temperature
    mass = np.exp(np.maximum(scaled, -80.0))
    mass /= mass.sum()
    sub_mat = edit_mat[np.ix_(order, order)]
    risks = sub_mat @ mass
    best_local = min(range(len(order)), key=lambda idx: (float(risks[idx]), float(-sub_scores[idx]), int(order[idx])))
    return int(order[best_local])


def crossfit_choices(err_matrix: np.ndarray, fold_labels: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    """Out-of-fold selection: err_matrix has shape [n_configs, n_trials]. Ties pick smaller index."""
    choices: dict[int, int] = {}
    out_err = np.zeros(err_matrix.shape[1], dtype=np.int32)
    for fold in sorted(set(int(x) for x in fold_labels)):
        mask = fold_labels == fold
        train_totals = err_matrix[:, ~mask].sum(axis=1)
        best_cfg = int(np.argmin(train_totals))
        choices[fold] = best_cfg
        out_err[mask] = err_matrix[best_cfg, mask]
    return out_err, choices


def paired_stats(
    arm_edits: np.ndarray,
    base_edits: np.ndarray,
    words: np.ndarray,
    days: np.ndarray,
    *,
    n_boot: int = 20_000,
    seed: int = 42713,
) -> dict[str, Any]:
    """Exact McNemar on exact-sentence correctness + 20,000-draw paired recording-day bootstrap."""
    from scipy.stats import binomtest

    delta = arm_edits - base_edits
    arm_exact = arm_edits == 0
    base_exact = base_edits == 0
    fixed_sent = int(np.sum(arm_exact & ~base_exact))
    lost_sent = int(np.sum(~arm_exact & base_exact))
    p_mcnemar = float(binomtest(fixed_sent, fixed_sent + lost_sent).pvalue) if (fixed_sent + lost_sent) else 1.0

    uniq_days = np.unique(days)
    day_totals = np.array([[delta[days == d].sum(), words[days == d].sum()] for d in uniq_days], dtype=np.float64)
    draws = np.random.default_rng(seed).integers(len(uniq_days), size=(n_boot, len(uniq_days)))
    boot_delta, boot_words = day_totals[draws].sum(axis=1).T
    ci_lo, ci_hi = np.percentile(100.0 * boot_delta / np.maximum(boot_words, 1.0), [2.5, 97.5])

    total_words = int(words.sum())
    return {
        "delta_edits": int(delta.sum()),
        "delta_wer_pp": round(100.0 * float(delta.sum()) / max(total_words, 1), 4),
        "trials_improved": int(np.sum(delta < 0)),
        "trials_worsened": int(np.sum(delta > 0)),
        "edits_saved": int(-delta[delta < 0].sum()),
        "edits_added": int(delta[delta > 0].sum()),
        "sentences_fixed": fixed_sent,
        "sentences_lost": lost_sent,
        "mcnemar_exact_p": round(p_mcnemar, 6),
        "day_boot_ci95_pp": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
    }


def stratified_metrics(
    arm_edits: np.ndarray,
    oracle_edits: np.ndarray,
    words: np.ndarray,
    days: np.ndarray,
    surprisal_w8: np.ndarray,
    seen_mask: np.ndarray | None,
) -> dict[str, Any]:
    """Compute overall + required strata (seen/unseen, eras, Day 13/21, high/low surprisal)."""
    strata: list[tuple[str, np.ndarray]] = [
        ("overall", np.ones(len(arm_edits), dtype=bool)),
        ("days_0_33", days <= 33),
        ("days_34_38", (days >= 34) & (days <= 38)),
        ("days_39_44", days >= 39),
        ("day_13", days == 13),
        ("day_21", days == 21),
        ("high_surprisal_gt8.5", surprisal_w8 > HIGH_SURPRISAL_THRESHOLD),
        ("low_surprisal_le8.5", surprisal_w8 <= HIGH_SURPRISAL_THRESHOLD),
    ]
    if seen_mask is not None:
        strata.insert(1, ("seen_in_train", seen_mask))
        strata.insert(2, ("unseen_sentences", ~seen_mask))

    out = {}
    for name, mask in strata:
        n = int(mask.sum())
        w = int(words[mask].sum())
        ed = int(arm_edits[mask].sum())
        orc = int(oracle_edits[mask].sum())
        out[name] = {
            "trials": n,
            "words": w,
            "edits": ed,
            "wer_pct": round(100.0 * ed / max(w, 1), 3),
            "oracle_edits": orc,
            "regret": ed - orc,
        }
    return out


# ---------------------------------------------------------------------------
# Cross-family blending & evaluation suite
# ---------------------------------------------------------------------------

def simplex_grid(n_models: int, step: float = 0.25) -> list[tuple[float, ...]]:
    """Deterministic coarse simplex grid of non-negative weights summing to 1.0."""
    ticks = int(round(1.0 / step))
    results: list[tuple[float, ...]] = []

    def rec(rem_models: int, rem_ticks: int, prefix: list[int]) -> None:
        if rem_models == 1:
            results.append(tuple(x / ticks for x in (*prefix, rem_ticks)))
            return
        for k in range(rem_ticks + 1):
            rec(rem_models - 1, rem_ticks - k, [*prefix, k])

    rec(n_models, ticks, [])
    return results


def load_seen_in_train_and_decontam(
    cache_path: Path | None,
    val_references: Sequence[str],
) -> tuple[np.ndarray | None, SmoothedSpokenNgramLM | None, dict[str, Any] | None]:
    if cache_path is None or not cache_path.exists():
        return None, None, None
    import h5py

    with h5py.File(cache_path, "r") as f:
        train_sents = [str(s) for s in f["train"]["sentence"].asstr()[:]]
    train_norm_set = {normalize(s) for s in train_sents}
    seen_mask = np.array([normalize(r) in train_norm_set for r in val_references], dtype=bool)
    decontam_sents, decontam_stats = decontaminate_train_sentences(train_sents, val_references, ngram_order=4)
    ngram_lm = SmoothedSpokenNgramLM(decontam_sents)
    return seen_mask, ngram_lm, decontam_stats


def parse_model_specs(specs: Sequence[str]) -> list[tuple[str, str]]:
    out = []
    for raw in specs:
        raw = raw.strip()
        if not raw:
            continue
        if "=" not in raw:
            raise ValueError(f"Expected key=hf_model_id, got {raw!r}")
        k, v = raw.split("=", 1)
        out.append((k.strip(), v.strip()))
    return out


def run_score_stage(
    wave4: dict[str, Any],
    model_specs: list[tuple[str, str]],
    cache_dir: Path,
    *,
    device: str,
    batch_size: int,
    phase0_work: Path | None = None,
    extra_texts_json: Path | None = None,
    seed_cache_dirs: Sequence[Path] = (),
    parity_atol: float = 0.1,
    parity_rtol: float = 0.0,
) -> dict[str, dict[str, Any]]:
    unique_texts, unique_words = collect_scoring_targets(
        wave4, phase0_work=phase0_work, extra_texts_json=extra_texts_json
    )
    print(
        f"[score] Extracted {len(unique_texts)} unique candidate texts and {len(unique_words)} unique words "
        f"(phase0_work={phase0_work}, extra_texts_json={extra_texts_json})",
        flush=True,
    )

    loaded: dict[str, dict[str, Any]] = {}
    for key, primary_id in model_specs:
        candidates_ids = [primary_id, *FALLBACK_MODELS.get(key, ())]
        cache_path = cache_dir / f"{key}.json"
        succeeded = False
        for mid in candidates_ids:
            try:
                loaded[key] = score_hf_model_on_wave4(
                    key,
                    mid,
                    unique_texts,
                    unique_words,
                    cache_path,
                    device_str=device,
                    batch_size=batch_size,
                    seed_cache_dirs=seed_cache_dirs, parity_atol=parity_atol, parity_rtol=parity_rtol,
                )
                succeeded = True
                break
            except Exception as exc:
                print(f"[score] WARNING: failed {key}={mid}: {type(exc).__name__}: {exc}", flush=True)
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                _cleanup_hf_tmp_model(mid)
        if not succeeded:
            print(f"[score] ERROR: skipped {key} after trying {candidates_ids}", flush=True)
    return loaded


def run_eval_stage(
    wave4: dict[str, Any],
    lm_caches: dict[str, dict[str, Any]],
    out_dir: Path,
    *,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    rows = wave4["ledger"]["trials"]
    beams = wave4["nbest"]["trials"]
    assert wave4["val_only"] and wave4["cohort"]["split"] == "val"
    assert len(rows) == len(beams) == 713 and sum(r["words"] for r in rows) == 4675

    val_refs = [r["text"][0] for r in rows]
    seen_mask, ngram_lm, decontam_stats = load_seen_in_train_and_decontam(cache_path, val_refs)

    # Build C32 + F8 pools at w = 0.25 (exact Wave-4 parity) and also C16 + F8 control
    pool_c32f8 = [build_trial_pool(r, n, ("C32", "F8"), WAVE4_W_PASS2) for r, n in zip(rows, beams, strict=True)]
    edit_mats = precompute_edit_matrices(pool_c32f8)

    days = np.array([tr["day"] for tr in pool_c32f8], dtype=np.int32)
    words = np.array([tr["words"] for tr in pool_c32f8], dtype=np.int32)
    folds = np.arange(len(pool_c32f8), dtype=np.int32) % 2
    oracle_edits = np.array([int(tr["edits"].min()) for tr in pool_c32f8], dtype=np.int32)

    # Extract per-trial LM arrays aligned to pool_c32f8[i]["text_ids"]
    # Also include Wave-4 packed mobile Qwen3.5 anchors (`w4` = 2B W4E8, `sm` = 0.8B W8) when present!
    builtin_pack_keys = ["w8"]
    for pk in ("w4", "sm"):
        if all(pk in n and "period" in n[pk] for n in beams):
            builtin_pack_keys.append(pk)

    lm_names = builtin_pack_keys + sorted(lm_caches.keys())
    per_trial_lm: dict[str, list[np.ndarray]] = {name: [] for name in lm_names}
    for i, (r, n, tr) in enumerate(zip(rows, beams, pool_c32f8, strict=True)):
        for pk in builtin_pack_keys:
            pk_map = dict(zip(n["lm_text"], n[pk]["period"], strict=True))
            per_trial_lm[pk].append(np.array([pk_map[j] for j in tr["text_ids"]], dtype=np.float64))
        for key, cdict in lm_caches.items():
            tscores = cdict["text_scores"]
            per_trial_lm[key].append(np.array([tscores[t] for t in tr["texts"]], dtype=np.float64))

    # Build zero-leakage general English word-unigram log-prior (averaged across scored base LMs)
    if lm_caches:
        all_words = set()
        for cdict in lm_caches.values():
            all_words.update(cdict["word_scores"].keys())
        word_logp_avg = {
            w: float(np.mean([cdict["word_scores"][w] for cdict in lm_caches.values() if w in cdict["word_scores"]]))
            for w in all_words
        }
        # Zero-center unigram per-word offset using general-English vocabulary mean (zero reference access!)
        # so adding unigram plausibility on high-surprisal trials never induces a length/deletion bias.
        vocab_mean_uni = float(np.median(list(word_logp_avg.values()))) if word_logp_avg else 0.0
        unigram_scores = [
            np.array(
                [sentence_unigram_score(t, word_logp_avg) - vocab_mean_uni * len(t.split()) for t in tr["texts"]],
                dtype=np.float64,
            )
            for tr in pool_c32f8
        ]
    else:
        word_logp_avg = {}
        vocab_mean_uni = 0.0
        unigram_scores = [np.zeros(len(tr["texts"]), dtype=np.float64) for tr in pool_c32f8]

    decontam_ngram_scores = (
        [np.array([ngram_lm.score(t) for t in tr["texts"]], dtype=np.float64) for tr in pool_c32f8]
        if ngram_lm is not None
        else None
    )

    # Observable surprisal using Wave-4 Qwen2B W8 on C32 top-1 (zero reference access!)
    surprisal_w8 = np.array(
        [
            observable_surprisal(tr["ac_top1_text"], float(per_trial_lm["w8"][i][tr["ac_top1_pos"]]))
            for i, tr in enumerate(pool_c32f8)
        ],
        dtype=np.float64,
    )

    # 1. Exact Wave-4 Baseline Parity Check (167 MAP / 165 MBR / 67 Oracle)
    def score_fixed(lm_list: Sequence[np.ndarray], lam: float = WAVE4_LAMBDA_LM, beta: float = WAVE4_BETA_WORD):
        map_ed = np.zeros(len(pool_c32f8), dtype=np.int32)
        mbr_ed = np.zeros(len(pool_c32f8), dtype=np.int32)
        map_sel, mbr_sel = [], []
        for i, tr in enumerate(pool_c32f8):
            sc = tr["acoustic"] - WAVE4_GAMMA_BG * tr["bg"] + lam * lm_list[i] + beta * tr["n_words"]
            m_idx = select_map(sc)
            r_idx = select_mbr(sc, edit_mats[i], temperature=1.0)
            map_ed[i] = tr["edits"][m_idx]
            mbr_ed[i] = tr["edits"][r_idx]
            map_sel.append(tr["text_ids"][m_idx])
            mbr_sel.append(tr["text_ids"][r_idx])
        return map_ed, mbr_ed, map_sel, mbr_sel

    base_map_ed, base_mbr_ed, base_map_sel, base_mbr_sel = score_fixed(per_trial_lm["w8"])
    assert int(base_map_ed.sum()) == 167, f"Expected Wave-4 C32+F8 MAP=167, got {base_map_ed.sum()}"
    assert int(base_mbr_ed.sum()) == 165, f"Expected Wave-4 C32+F8 MBR=165, got {base_mbr_ed.sum()}"
    assert int(oracle_edits.sum()) == 67, f"Expected Wave-4 C32+F8 Oracle=67, got {oracle_edits.sum()}"

    results: dict[str, Any] = {
        "val_only": True,
        "cohort": {"split": "val", "trials": 713, "words": 4675, "days": int(len(np.unique(days)))},
        "models_scored": {k: v["model_id"] for k, v in lm_caches.items()},
        "seen_in_train_count": int(seen_mask.sum()) if seen_mask is not None else None,
        "unseen_sentences_count": int((~seen_mask).sum()) if seen_mask is not None else None,
        "decontam_stats": decontam_stats,
        "arms": {},
    }

    def record_arm(name: str, edits: np.ndarray, *, extra: dict[str, Any] | None = None) -> None:
        entry = {
            "strata": stratified_metrics(edits, oracle_edits, words, days, surprisal_w8, seen_mask),
            "vs_wave4_mbr_165": paired_stats(edits, base_mbr_ed, words, days),
            "vs_wave4_map_167": paired_stats(edits, base_map_ed, words, days),
        }
        if extra:
            entry.update(extra)
        results["arms"][name] = entry

    record_arm("baseline_w8_c32f8_map", base_map_ed)
    record_arm("baseline_w8_c32f8_mbr_T1", base_mbr_ed)

    # 2. Single-model LM evaluation (at Wave-4 fixed recipe AND cross-fitted (lam, beta))
    lam_grid = (0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.75)
    beta_grid = (-1.5, -1.0, -0.5, 0.0)
    for name in lm_names:
        m_ed, r_ed, _, _ = score_fixed(per_trial_lm[name])
        record_arm(f"single_{name}_fixed_map", m_ed)
        record_arm(f"single_{name}_fixed_mbr_T1", r_ed)

        # Cross-fitted (lam, beta) for this LM
        cfgs = [(lam, beta) for lam in lam_grid for beta in beta_grid]
        err_map = np.zeros((len(cfgs), len(pool_c32f8)), dtype=np.int32)
        err_mbr = np.zeros((len(cfgs), len(pool_c32f8)), dtype=np.int32)
        for ci, (lam, beta) in enumerate(cfgs):
            em, er, _, _ = score_fixed(per_trial_lm[name], lam=lam, beta=beta)
            err_map[ci] = em
            err_mbr[ci] = er
        cv_map, ch_map = crossfit_choices(err_map, folds)
        day_map, _ = crossfit_choices(err_map, days)
        cv_mbr, ch_mbr = crossfit_choices(err_mbr, folds)
        day_mbr, _ = crossfit_choices(err_mbr, days)
        record_arm(
            f"single_{name}_cv_map",
            cv_map,
            extra={"parity_choices": {str(k): cfgs[v] for k, v in ch_map.items()}, "lodo_edits": int(day_map.sum())},
        )
        record_arm(
            f"single_{name}_cv_mbr_T1",
            cv_mbr,
            extra={"parity_choices": {str(k): cfgs[v] for k, v in ch_mbr.items()}, "lodo_edits": int(day_mbr.sum())},
        )

    # 3. Cross-family LM ensembles (equal-weight + parity/LODO cross-fitted simplex weights)
    best_ens_lm = per_trial_lm["w8"]
    best_ens_weights: dict[str, float] = {"w8": 1.0}
    if len(lm_names) >= 2:
        # Equal-weight average across all available LMs
        eq_lm = [
            sum(per_trial_lm[k][i] for k in lm_names) / len(lm_names)
            for i in range(len(pool_c32f8))
        ]
        eq_map, eq_mbr, _, _ = score_fixed(eq_lm)
        record_arm("ensemble_equal_all_fixed_map", eq_map, extra={"weights": {k: round(1.0 / len(lm_names), 4) for k in lm_names}})
        record_arm("ensemble_equal_all_fixed_mbr_T1", eq_mbr, extra={"weights": {k: round(1.0 / len(lm_names), 4) for k in lm_names}})

        # Pairwise blends with w8 (0.25, 0.50, 0.75)
        for other in lm_names:
            if other == "w8":
                continue
            p_cfgs = [0.0, 0.25, 0.50, 0.75, 1.0]
            p_err_mbr = np.zeros((len(p_cfgs), len(pool_c32f8)), dtype=np.int32)
            for ci, alpha in enumerate(p_cfgs):
                blended = [(1.0 - alpha) * per_trial_lm["w8"][i] + alpha * per_trial_lm[other][i] for i in range(len(pool_c32f8))]
                _, er, _, _ = score_fixed(blended)
                p_err_mbr[ci] = er
            cv_p, ch_p = crossfit_choices(p_err_mbr, folds)
            day_p, _ = crossfit_choices(p_err_mbr, days)
            record_arm(
                f"pair_w8_plus_{other}_cv_mbr_T1",
                cv_p,
                extra={"parity_alpha_other": {str(k): p_cfgs[v] for k, v in ch_p.items()}, "lodo_edits": int(day_p.sum())},
            )

        # True cross-family ensembles: 1 representative per independent LM family.
        # Within a family that has multiple sizes (e.g. gemma3_12b vs gemma3_27b),
        # keep the better-performing fixed-recipe size rather than hardcoding the largest.
        family_groups = [
            ("qwen35", ["w8", "w4", "sm", "spoken_qwen2b_lora"]),
            ("olmo2", ["olmo2_7b", "olmo2_1b"]),
            ("opt", ["opt_6_7b", "opt_2_7b", "opt_1_3b"]),
            ("llama3", ["llama31_8b", "llama32_3b", "llama32_1b"]),
            ("gemma3", ["gemma3_12b", "gemma3_27b", "gemma3_4b", "gemma3_1b"]),
            ("smollm2", ["smollm2_1_7b"]),
            ("mistral", ["mistral_small_24b"]),
            ("qwen3", ["qwen3_14b"]),
            ("inkling2", ["inkling2_mini"]),
        ]
        all_single_mbr = {k: score_fixed(per_trial_lm[k])[1] for k in per_trial_lm}

        # Compact on-device (<2 GB W4) 2-family combos: Qwen3.5 mobile anchors x compact non-Qwen LMs
        compact_anchors = [a for a in ("w4", "sm", "spoken_qwen2b_lora", "w8") if a in per_trial_lm]
        compact_partners = [p for p in COMPACT_NON_QWEN_KEYS if p in per_trial_lm]
        for anchor in compact_anchors:
            for partner in compact_partners:
                est_gb = round(
                    COMPACT_FOOTPRINT_GB.get(anchor, 0.0) + COMPACT_FOOTPRINT_GB.get(partner, 0.0), 2
                )
                meta_pair = {
                    "base_model": anchor,
                    "partner_model": partner,
                    "est_w4_gb": est_gb,
                    "under_2gb_w4": est_gb <= 2.05,
                }
                eq_pair = [
                    0.5 * per_trial_lm[anchor][i] + 0.5 * per_trial_lm[partner][i]
                    for i in range(len(pool_c32f8))
                ]
                eq_pm, eq_pr, _, _ = score_fixed(eq_pair)
                record_arm(
                    f"compact_2fam_{anchor}_plus_{partner}_eq_map",
                    eq_pm,
                    extra={**meta_pair, "weights": {anchor: 0.5, partner: 0.5}},
                )
                record_arm(
                    f"compact_2fam_{anchor}_plus_{partner}_eq_mbr_T1",
                    eq_pr,
                    extra={**meta_pair, "weights": {anchor: 0.5, partner: 0.5}},
                )
                p_cfgs = [0.0, 0.25, 0.50, 0.75, 1.0]
                p_err_map = np.zeros((len(p_cfgs), len(pool_c32f8)), dtype=np.int32)
                p_err_mbr = np.zeros((len(p_cfgs), len(pool_c32f8)), dtype=np.int32)
                for ci, alpha in enumerate(p_cfgs):
                    blended = [
                        (1.0 - alpha) * per_trial_lm[anchor][i] + alpha * per_trial_lm[partner][i]
                        for i in range(len(pool_c32f8))
                    ]
                    em, er, _, _ = score_fixed(blended)
                    p_err_map[ci] = em
                    p_err_mbr[ci] = er
                cv_pm, ch_pm = crossfit_choices(p_err_map, folds)
                day_pm, _ = crossfit_choices(p_err_map, days)
                cv_pr, ch_pr = crossfit_choices(p_err_mbr, folds)
                day_pr, _ = crossfit_choices(p_err_mbr, days)
                record_arm(
                    f"compact_2fam_{anchor}_plus_{partner}_cv_map",
                    cv_pm,
                    extra={
                        **meta_pair,
                        "parity_alpha_partner": {str(k): p_cfgs[v] for k, v in ch_pm.items()},
                        "lodo_edits": int(day_pm.sum()),
                    },
                )
                record_arm(
                    f"compact_2fam_{anchor}_plus_{partner}_cv_mbr_T1",
                    cv_pr,
                    extra={
                        **meta_pair,
                        "parity_alpha_partner": {str(k): p_cfgs[v] for k, v in ch_pr.items()},
                        "lodo_edits": int(day_pr.sum()),
                    },
                )
        one_per_family: list[str] = []
        for _fam, members in family_groups:
            present = [m for m in members if m in per_trial_lm]
            if not present:
                continue
            # Also skip any model whose standalone fixed MBR is catastrophic (> 240 edits, e.g. unquantized MoE mismatch)
            sane = [m for m in present if int(all_single_mbr[m].sum()) <= 240]
            if not sane:
                continue
            best_m = min(sane, key=lambda m: int(all_single_mbr[m].sum()))
            one_per_family.append(best_m)
        if len(one_per_family) >= 2:
            eq_fam_lm = [
                sum(per_trial_lm[k][i] for k in one_per_family) / len(one_per_family)
                for i in range(len(pool_c32f8))
            ]
            eq_fm, eq_fr, _, _ = score_fixed(eq_fam_lm)
            record_arm(
                f"ensemble_equal_{len(one_per_family)}fam_fixed_map",
                eq_fm,
                extra={"weights": {k: round(1.0 / len(one_per_family), 4) for k in one_per_family}},
            )
            record_arm(
                f"ensemble_equal_{len(one_per_family)}fam_fixed_mbr_T1",
                eq_fr,
                extra={"weights": {k: round(1.0 / len(one_per_family), 4) for k in one_per_family}},
            )

        # Clean 2-family (w8 + opt_6_7b) and 3-family (w8 + olmo2_7b + opt_6_7b) 0-DOF controls
        if all(k in per_trial_lm for k in ("w8", "opt_6_7b")):
            lm_2fam = [0.5 * per_trial_lm["w8"][i] + 0.5 * per_trial_lm["opt_6_7b"][i] for i in range(len(pool_c32f8))]
            m2, r2, _, _ = score_fixed(lm_2fam)
            record_arm("ensemble_equal_2fam_w8_opt_fixed_map", m2, extra={"weights": {"w8": 0.5, "opt_6_7b": 0.5}})
            record_arm("ensemble_equal_2fam_w8_opt_fixed_mbr_T1", r2, extra={"weights": {"w8": 0.5, "opt_6_7b": 0.5}})

        if all(k in per_trial_lm for k in ("w8", "olmo2_7b", "opt_6_7b")):
            lm_3fam = [
                (per_trial_lm["w8"][i] + per_trial_lm["olmo2_7b"][i] + per_trial_lm["opt_6_7b"][i]) / 3.0
                for i in range(len(pool_c32f8))
            ]
            m3, r3, _, _ = score_fixed(lm_3fam)
            record_arm(
                "ensemble_equal_3fam_w8_olmo2_opt_fixed_map",
                m3,
                extra={"weights": {"w8": 0.3333, "olmo2_7b": 0.3333, "opt_6_7b": 0.3333}},
            )
            record_arm(
                "ensemble_equal_3fam_w8_olmo2_opt_fixed_mbr_T1",
                r3,
                extra={"weights": {"w8": 0.3333, "olmo2_7b": 0.3333, "opt_6_7b": 0.3333}},
            )

        # Strictly out-of-fold Top-K equal-weight family ensemble (zero weight overfit, K in {2, 3, 4, 5})
        if len(one_per_family) >= 3:
            single_mbr_errs = {k: score_fixed(per_trial_lm[k])[1] for k in one_per_family}
            for k_top in (2, 3, 4, 5):
                if k_top > len(one_per_family):
                    continue
                cv_top_map = np.zeros(len(pool_c32f8), dtype=np.int32)
                cv_top_mbr = np.zeros(len(pool_c32f8), dtype=np.int32)
                fold_picks = {}
                for fold in (0, 1):
                    mask = folds == fold
                    ranked_fams = sorted(one_per_family, key=lambda name: int(single_mbr_errs[name][~mask].sum()))[:k_top]
                    fold_picks[str(fold)] = ranked_fams
                    blended = [sum(per_trial_lm[nm][i] for nm in ranked_fams) / k_top for i in range(len(pool_c32f8))]
                    em, er, _, _ = score_fixed(blended)
                    cv_top_map[mask] = em[mask]
                    cv_top_mbr[mask] = er[mask]
                # LODO Top-K
                lodo_mbr = np.zeros(len(pool_c32f8), dtype=np.int32)
                for d_id in np.unique(days):
                    dmask = days == d_id
                    rf = sorted(one_per_family, key=lambda name: int(single_mbr_errs[name][~dmask].sum()))[:k_top]
                    blended = [sum(per_trial_lm[nm][i] for nm in rf) / k_top for i in range(len(pool_c32f8))]
                    _, er, _, _ = score_fixed(blended)
                    lodo_mbr[dmask] = er[dmask]
                record_arm(
                    f"ensemble_oof_top{k_top}_equal_map",
                    cv_top_map,
                    extra={"parity_families": fold_picks},
                )
                record_arm(
                    f"ensemble_oof_top{k_top}_equal_mbr_T1",
                    cv_top_mbr,
                    extra={"parity_families": fold_picks, "lodo_edits": int(lodo_mbr.sum())},
                )

        # Low-DOF simplex search over top-4 distinct families (step=0.25 -> 35 weight vectors, zero overfit)
        if len(one_per_family) > 4:
            # Order by fixed-recipe MBR on each training fold? Use fixed canonical diverse 4-tuple for clean grid,
            # preferring top-ranked families by fixed single_mbr across the whole pool only after OOF top-K above,
            # OR restrict simplex strictly to top-4 selected inside each fold!
            single_mbr_errs = {k: score_fixed(per_trial_lm[k])[1] for k in one_per_family}
            ens_keys = sorted(one_per_family, key=lambda name: int(single_mbr_errs[name].sum()))[:4]
        else:
            ens_keys = one_per_family if len(one_per_family) >= 2 else lm_names[:4]
        grid_w = simplex_grid(len(ens_keys), step=0.25)
        ens_cfgs = [(w_vec, lam) for w_vec in grid_w for lam in (0.55, 0.60)]
        err_ens_map = np.zeros((len(ens_cfgs), len(pool_c32f8)), dtype=np.int32)
        err_ens_mbr = np.zeros((len(ens_cfgs), len(pool_c32f8)), dtype=np.int32)
        for ci, (w_vec, lam) in enumerate(ens_cfgs):
            blended = [
                sum(w_vec[m] * per_trial_lm[ens_keys[m]][i] for m in range(len(ens_keys)) if w_vec[m] > 0)
                for i in range(len(pool_c32f8))
            ]
            em, er, _, _ = score_fixed(blended, lam=lam)
            err_ens_map[ci] = em
            err_ens_mbr[ci] = er

        cv_ens_map, ch_em = crossfit_choices(err_ens_map, folds)
        day_ens_map, _ = crossfit_choices(err_ens_map, days)
        cv_ens_mbr, ch_er = crossfit_choices(err_ens_mbr, folds)
        day_ens_mbr, _ = crossfit_choices(err_ens_mbr, days)

        record_arm(
            "ensemble_crossfamily_cv_map",
            cv_ens_map,
            extra={
                "model_keys": ens_keys,
                "parity_choices": {str(k): {"weights": list(ens_cfgs[v][0]), "lam": ens_cfgs[v][1]} for k, v in ch_em.items()},
                "lodo_edits": int(day_ens_map.sum()),
            },
        )
        record_arm(
            "ensemble_crossfamily_cv_mbr_T1",
            cv_ens_mbr,
            extra={
                "model_keys": ens_keys,
                "parity_choices": {str(k): {"weights": list(ens_cfgs[v][0]), "lam": ens_cfgs[v][1]} for k, v in ch_er.items()},
                "lodo_edits": int(day_ens_mbr.sum()),
            },
        )

        # Clean 0-DOF equal-weight distinct-family ensemble as reference for surprisal gating
        best_ens_weights = {k: round(1.0 / len(ens_keys), 4) for k in ens_keys}
        best_ens_lm = [
            sum(per_trial_lm[k][i] for k in ens_keys) / len(ens_keys)
            for i in range(len(pool_c32f8))
        ]

    # Observable surprisal under the reference ensemble LM (zero reference access)
    surprisal_ens = np.array(
        [
            observable_surprisal(tr["ac_top1_text"], float(best_ens_lm[i][tr["ac_top1_pos"]]))
            for i, tr in enumerate(pool_c32f8)
        ],
        dtype=np.float64,
    )

    # 4. Observable Surprisal-Gated LM Weighting (strictly cross-fitted on parity & LODO folds)
    def run_surprisal_gate_suite(
        tag: str,
        lm_list: Sequence[np.ndarray],
        surp_vec: np.ndarray,
        uni_list: Sequence[np.ndarray],
        *,
        use_unigram: bool,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        taus = (8.0, 9.0)
        scales = (1.0,)
        etas = (0.0, 0.25, 0.40)
        lam_sents = (0.55, 0.60)
        lam_unis = (0.0, 0.25) if use_unigram else (0.0,)
        temps = (1.0,)

        cfgs = [
            (lam_s, eta, tau, sc, lam_u, temp)
            for lam_s in lam_sents
            for eta in etas
            for tau in taus
            for sc in scales
            for lam_u in lam_unis
            for temp in temps
            if not (eta == 0.0 and (tau != taus[0] or sc != scales[0] or lam_u != 0.0))
        ]
        err_map = np.zeros((len(cfgs), len(pool_c32f8)), dtype=np.int32)
        err_mbr = np.zeros((len(cfgs), len(pool_c32f8)), dtype=np.int32)
        for ci, (lam_s, eta, tau, sc, lam_u, temp) in enumerate(cfgs):
            for i, tr in enumerate(pool_c32f8):
                g = surprisal_gate(float(surp_vec[i]), tau, sc)
                w_sent = (1.0 - eta * g) * lam_s
                w_uni = (eta * g) * lam_u
                tot = (
                    tr["acoustic"]
                    - WAVE4_GAMMA_BG * tr["bg"]
                    + w_sent * lm_list[i]
                    + w_uni * uni_list[i]
                    + WAVE4_BETA_WORD * tr["n_words"]
                )
                err_map[ci, i] = tr["edits"][select_map(tot)]
                err_mbr[ci, i] = tr["edits"][select_mbr(tot, edit_mats[i], temperature=temp)]

        cv_map, ch_map = crossfit_choices(err_map, folds)
        day_map, _ = crossfit_choices(err_map, days)
        cv_mbr, ch_mbr = crossfit_choices(err_mbr, folds)
        day_mbr, _ = crossfit_choices(err_mbr, days)

        def fmt_cfg(c):
            return {"lam_sent": c[0], "eta": c[1], "tau": c[2], "scale": c[3], "lam_uni": c[4], "T": c[5]}

        record_arm(
            f"surprisal_gated_{tag}_cv_map",
            cv_map,
            extra={"parity_choices": {str(k): fmt_cfg(cfgs[v]) for k, v in ch_map.items()}, "lodo_edits": int(day_map.sum())},
        )
        record_arm(
            f"surprisal_gated_{tag}_cv_mbr",
            cv_mbr,
            extra={"parity_choices": {str(k): fmt_cfg(cfgs[v]) for k, v in ch_mbr.items()}, "lodo_edits": int(day_mbr.sum())},
        )
        return cv_mbr, {str(k): fmt_cfg(cfgs[v]) for k, v in ch_mbr.items()}

    # 4a. Surprisal gating on Wave-4 Qwen2B W8 alone (downweight + unigram)
    run_surprisal_gate_suite("w8_downweight", per_trial_lm["w8"], surprisal_w8, unigram_scores, use_unigram=False)
    if lm_caches:
        run_surprisal_gate_suite("w8_plus_unigram", per_trial_lm["w8"], surprisal_w8, unigram_scores, use_unigram=True)
        # 4b. Surprisal gating on Clean Cross-Family Ensembles + Zero-Centered Unigram
        run_surprisal_gate_suite("crossfamily_downweight", best_ens_lm, surprisal_ens, unigram_scores, use_unigram=False)
        best_gated_mbr, best_gated_cfg = run_surprisal_gate_suite(
            "crossfamily_plus_unigram", best_ens_lm, surprisal_ens, unigram_scores, use_unigram=True
        )
        if all(k in per_trial_lm for k in ("w8", "opt_6_7b")):
            lm_w8_opt = [0.5 * per_trial_lm["w8"][i] + 0.5 * per_trial_lm["opt_6_7b"][i] for i in range(len(pool_c32f8))]
            surp_2f = np.array(
                [observable_surprisal(tr["ac_top1_text"], float(lm_w8_opt[i][tr["ac_top1_pos"]])) for i, tr in enumerate(pool_c32f8)]
            )
            run_surprisal_gate_suite("2fam_w8_opt_plus_unigram", lm_w8_opt, surp_2f, unigram_scores, use_unigram=True)
        if all(k in per_trial_lm for k in ("w8", "olmo2_7b", "opt_6_7b")):
            lm_3f = [
                (per_trial_lm["w8"][i] + per_trial_lm["olmo2_7b"][i] + per_trial_lm["opt_6_7b"][i]) / 3.0
                for i in range(len(pool_c32f8))
            ]
            surp_3f = np.array(
                [observable_surprisal(tr["ac_top1_text"], float(lm_3f[i][tr["ac_top1_pos"]])) for i, tr in enumerate(pool_c32f8)]
            )
            run_surprisal_gate_suite("3fam_w8_olmo2_opt_plus_unigram", lm_3f, surp_3f, unigram_scores, use_unigram=True)
    else:
        best_gated_mbr, best_gated_cfg = base_mbr_ed, {}

    # 5. Optional 4-gram-decontaminated spoken-register n-gram adaptation check
    if decontam_ngram_scores is not None:
        ng_weights = (0.0, 0.05, 0.10, 0.15, 0.25)
        err_ng = np.zeros((len(ng_weights), len(pool_c32f8)), dtype=np.int32)
        for ci, w_ng in enumerate(ng_weights):
            for i, tr in enumerate(pool_c32f8):
                tot = (
                    tr["acoustic"]
                    - WAVE4_GAMMA_BG * tr["bg"]
                    + WAVE4_LAMBDA_LM * best_ens_lm[i]
                    + w_ng * decontam_ngram_scores[i]
                    + WAVE4_BETA_WORD * tr["n_words"]
                )
                err_ng[ci, i] = tr["edits"][select_mbr(tot, edit_mats[i], temperature=1.0)]
        cv_ng, ch_ng = crossfit_choices(err_ng, folds)
        day_ng, _ = crossfit_choices(err_ng, days)
        record_arm(
            "crossfamily_plus_decontam_4gram_spoken_cv_mbr",
            cv_ng,
            extra={"parity_w_ngram": {str(k): ng_weights[v] for k, v in ch_ng.items()}, "lodo_edits": int(day_ng.sum())},
        )

    # 6. Export compact `multilm_scores_wave4.json` for Agent 1's combiner (all 22,258 lm_text entries!)
    compact_trials = []
    for i, (r, n) in enumerate(zip(rows, beams, strict=True)):
        lm_text_ids = n["lm_text"]
        texts_all = [r["text"][j] for j in lm_text_ids]
        entry = {
            "id": int(r["id"]),
            "day": int(r["day"]),
            "seen_in_train": bool(seen_mask[i]) if seen_mask is not None else None,
            "surprisal_w8": round(float(surprisal_w8[i]), 4),
            "surprisal_ens": round(float(surprisal_ens[i]), 4),
            "lm_text": lm_text_ids,
            "scores": {
                "w8": [round(float(x), 4) for x in n["w8"]["period"]],
                "unigram_lm": [round(sentence_unigram_score(t, word_logp_avg), 4) for t in texts_all]
                if word_logp_avg
                else None,
            },
        }
        for key, cdict in lm_caches.items():
            entry["scores"][key] = [round(float(cdict["text_scores"][t]), 4) for t in texts_all]
        if ngram_lm is not None:
            entry["scores"]["decontam_spoken_3gram"] = [round(float(ngram_lm.score(t)), 4) for t in texts_all]
        compact_trials.append(entry)

    out_dir.mkdir(parents=True, exist_ok=True)
    compact_payload = {
        "schema_version": 1,
        "val_only": True,
        "cohort": results["cohort"],
        "models": {"w8": "Qwen/Qwen3.5-2B-Base (Wave-4 W8 cached)", **{k: v["model_id"] for k, v in lm_caches.items()}},
        "reference_ensemble_weights": best_ens_weights,
        "best_surprisal_gated_cfg": best_gated_cfg,
        "trials": compact_trials,
    }
    (out_dir / "multilm_scores_wave4.json").write_text(json.dumps(compact_payload))
    (out_dir / "multilm_summary.json").write_text(json.dumps(results, indent=2))
    write_markdown_report(results, out_dir / "multilm_summary.md")
    return results


def write_markdown_report(results: dict[str, Any], path: Path) -> None:
    lines = [
        "# Track 3.3: Cross-Family External LMs + Observable Surprisal-Gated Weighting",
        "",
        f"- **Split:** `--val-only` (`713` T15 BIT-val trials, `4,675` words, `{results['cohort']['days']}` days; BIT-test strictly locked)",
        f"- **Scored External LMs:** `{json.dumps(results['models_scored'])}`",
    ]
    if results.get("seen_in_train_count") is not None:
        lines.append(
            f"- **Leakage Audit Split:** `seen_in_train = {results['seen_in_train_count']}` trials, "
            f"`unseen_sentences = {results['unseen_sentences_count']}` trials"
        )
    if results.get("decontam_stats"):
        lines.append(f"- **4-gram Decontamination:** `{json.dumps(results['decontam_stats'])}`")
    lines.extend(
        [
            "",
            "| Arm | Total Edits (WER) | LODO Edits | Δ vs 165 | Unseen (632) | Seen (81) | High-Surp (91) | Day 13 / 21 | Days 39–44 | McNemar p | Day 95% CI (pp) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for name, arm in results["arms"].items():
        st = arm["strata"]
        ov = st["overall"]
        un = st.get("unseen_sentences", {}).get("edits", "—")
        sn = st.get("seen_in_train", {}).get("edits", "—")
        hi = st["high_surprisal_gt8.5"]["edits"]
        d13 = st["day_13"]["edits"]
        d21 = st["day_21"]["edits"]
        d39 = st["days_39_44"]["edits"]
        lodo = arm.get("lodo_edits", "—")
        vs = arm["vs_wave4_mbr_165"]
        ci = f"[{vs['day_boot_ci95_pp'][0]:+.2f}, {vs['day_boot_ci95_pp'][1]:+.2f}]"
        lines.append(
            f"| `{name}` | **{ov['edits']}** ({ov['wer_pct']:.2f}%) | {lodo} | {vs['delta_edits']:+d} | "
            f"{un} | {sn} | {hi} | {d13} / {d21} | {d39} | {vs['mcnemar_exact_p']:.4f} | {ci} |"
        )

    compact_arms = [
        (name, arm)
        for name, arm in results["arms"].items()
        if name.startswith("compact_2fam_") and name.endswith(("_eq_mbr_T1", "_cv_mbr_T1"))
    ]
    if compact_arms:
        lines.extend(
            [
                "",
                "## Compact On-Device 2-Family Combos (Wave-4 C32+F8 MBR, Sorted by Edits)",
                "",
                "| Combo Arm | Est. W4 GB | <=2 GB? | Edits (WER) | LODO | Δ vs 165 | Unseen | High-Surp | McNemar p | Day 95% CI (pp) |",
                "|---|---:|:---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for name, arm in sorted(compact_arms, key=lambda kv: (kv[1]["strata"]["overall"]["edits"], kv[0])):
            st = arm["strata"]
            ov = st["overall"]
            un = st.get("unseen_sentences", {}).get("edits", "—")
            hi = st["high_surprisal_gt8.5"]["edits"]
            lodo = arm.get("lodo_edits", "—")
            vs = arm["vs_wave4_mbr_165"]
            ci = f"[{vs['day_boot_ci95_pp'][0]:+.2f}, {vs['day_boot_ci95_pp'][1]:+.2f}]"
            gb = arm.get("est_w4_gb", 0.0)
            u2 = "yes" if arm.get("under_2gb_w4") else "no"
            lines.append(
                f"| `{name}` | {gb:.2f} | {u2} | **{ov['edits']}** ({ov['wer_pct']:.2f}%) | {lodo} | "
                f"{vs['delta_edits']:+d} | {un} | {hi} | {vs['mcnemar_exact_p']:.4f} | {ci} |"
            )

    lines.append("")
    path.write_text("\n".join(lines))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val-only", action="store_true", required=True, help="Required: strictly lock BIT-test")
    p.add_argument("--wave4-json", type=Path, default=ROOT / "results/paper1/wave4_accuracy_ablations.json")
    p.add_argument("--cache", type=Path, default=None, help="Optional T15 h5 cache for seen/unseen & decontam check")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results/paper1/wer2_multilm_adapt")
    p.add_argument("--mode", choices=("score", "eval", "all"), default="all")
    p.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated key=hf_model_id list to score in BF16",
    )
    p.add_argument(
        "--phase0-work",
        type=Path,
        default=None,
        help="Optional `_phase0_work` directory; scores union of Wave-4 + matched train cal + val texts and writes phase0_multilm_scores.json",
    )
    p.add_argument(
        "--extra-texts-json",
        type=Path,
        default=None,
        help="Optional JSON file (list of texts or {val_only: true, texts: [...]}) to include in scoring targets",
    )
    p.add_argument(
        "--seed-cache-dir",
        action="append",
        type=Path,
        default=[],
        help="Optional directory of previously scored per-model JSON caches to reuse matching scores without re-scoring",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--parity-atol", type=float, default=0.1)
    p.add_argument("--parity-rtol", type=float, default=0.0)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.val_only:
        raise ValueError("BIT-test is strictly locked; --val-only is required")
    wave4 = json.loads(args.wave4_json.read_text())
    cache_dir = args.out_dir / "lm_caches"
    model_specs = parse_model_specs(args.models.split(","))

    lm_caches: dict[str, dict[str, Any]] = {}
    if args.mode in ("score", "all"):
        run_score_stage(
            wave4,
            model_specs,
            cache_dir,
            device=args.device,
            batch_size=args.batch_size,
            phase0_work=args.phase0_work,
            extra_texts_json=args.extra_texts_json,
            seed_cache_dirs=args.seed_cache_dir, parity_atol=args.parity_atol, parity_rtol=args.parity_rtol,
        )

    # Always load ALL cached LM JSONs (preserving previously scored models so waves merge cleanly!)
    if cache_dir.is_dir():
        for p in sorted(cache_dir.glob("*.json")):
            if p.name.endswith("_adapted_extra.json"):
                continue
            data = json.loads(p.read_text())
            if "model_key" in data and "text_scores" in data and "word_scores" in data:
                lm_caches[data["model_key"]] = data

    if args.mode in ("eval", "all"):
        if args.phase0_work is not None or args.extra_texts_json is not None:
            target_texts, target_words = collect_scoring_targets(
                wave4, phase0_work=args.phase0_work, extra_texts_json=args.extra_texts_json
            )
            p0_path = export_phase0_multilm_scores(args.out_dir, lm_caches, target_texts, target_words)
            print(
                f"[eval] Exported merged {p0_path} ({len(lm_caches)} models, {len(target_texts)} texts, {len(target_words)} words)",
                flush=True,
            )

        summary = run_eval_stage(wave4, lm_caches, args.out_dir, cache_path=args.cache)
        print("\n=== Track 3.3 Summary (Top Arms) ===", flush=True)
        ranked = sorted(summary["arms"].items(), key=lambda kv: kv[1]["strata"]["overall"]["edits"])
        for name, arm in ranked[:15]:
            ov = arm["strata"]["overall"]
            hi = arm["strata"]["high_surprisal_gt8.5"]
            print(
                f"  {name:52s}: {ov['edits']:3d} ({ov['wer_pct']:.2f}%) | "
                f"hi_surp={hi['edits']:2d} | Δ165={arm['vs_wave4_mbr_165']['delta_edits']:+d}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
