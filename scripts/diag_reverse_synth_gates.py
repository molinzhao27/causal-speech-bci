#!/usr/bin/env python3
"""Zero-training falsification diagnostics & encoding-model rescoring CLI (--val-only).

Implements four pre-training diagnostic gates for Paper 1 reverse-synthesis / OOV decoding:
  1. ``stem_gap``: Modality-gap audit between neural ``GELU(GELU(A_raw(X)))`` and audio
     ``S(M) = GELU(conv2(GELU(conv1(M))))`` across layer 0 and sampled encoder layers,
     including the exact ``-0.07354`` double-GELU floor violation, K-fold linear modality
     probes, and optional phoneme-centroid Procrustes alignment.
  2. ``adapter_ood``: Frozen-adapter OOV locus gate fitting a regularized multi-class linear
     phoneme probe strictly on ``/train`` (excluding any hidden words) via streaming normal
     equations (``ridge``) or bounded float32 reservoir subsampling (``logistic``), and
     scoring stratified frame accuracy & collapsed PER across ``seen``, ``rare``,
     ``oov_seen_diphones``, ``oov_unseen_diphones`` (and ``hidden`` /
     ``hidden_but_seen_by_checkpoint``), optionally comparing real trials against clean
     compositional renders from ``CanonicalPhonemeSynth(noise_mode="mean_only")``.
  3. ``t12_overlap``: Cross-subject real-data lexical/diphone/triphone overlap between two
     ``--val-only`` caches (e.g., T15 and T12) in both directions.
  4. ``enc_rescore``: Encoding-model N-best likelihood rescoring using ``DayCanonicalMap`` +
     ``CanonicalPhonemeSynth.score_trial_loglik`` fitted strictly on ``/train`` with leak-free
     within-day parity-fold cross-validation and paired trial-bootstrap 95% CIs.
     Requires a per-trial N-best file (``trials.jsonl`` from ``eval_ood_rerank_ilme_mbr.py``,
     ``chunk_<ms>_<policy>.jsonl`` from ``eval_causal_streaming.py --save-nbest``, or a JSON
     file containing ``{"trials": [{"trial_id", "reference", "hypotheses": [...]}]}``);
     aggregated ``summary.json`` files without per-trial hypotheses are rejected.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import editdistance
import h5py
import numpy as np
from scipy.linalg import det as scipy_det
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bit_experiments import causal_fettuccine_whisper as cw  # noqa: E402
from bit_experiments import fettuccine_data as fd  # noqa: E402
from bit_experiments.compositional_synth import (  # noqa: E402
    CanonicalPhonemeSynth,
    DayCanonicalMap,
    NeuralTrial,
    PhonemeSpan,
    extract_phoneme_spans_from_ctc,
    filter_hidden_trials,
    normalize_words,
    partition_word_strata,
    word_diphones_triphones,
)
from bit_experiments.subword_ctc import PhonemeTokenizer  # noqa: E402
from bit_experiments.textmetrics import aligned_indices, normalize, word_errors  # noqa: E402

ALL_CHECKS: tuple[str, ...] = ("stem_gap", "adapter_ood", "t12_overlap", "enc_rescore")
PRIMARY_STRATA: tuple[str, ...] = ("seen", "rare", "oov_seen_diphones", "oov_unseen_diphones")

# Algebraic lower bound of GELU(GELU(x)): min_x GELU(x) occurs at x ≈ -0.7517915 (-0.1699712),
# and GELU(-0.1699712) ≈ -0.0735153. Using -0.07354 leaves fp32 rounding headroom so neural
# outputs never falsely trigger while capturing audio entries in [-0.170, -0.07354).
DOUBLE_GELU_FLOOR: float = -0.07354
EXACT_DOUBLE_GELU_FLOOR: float = float(
    F.gelu(F.gelu(torch.tensor(-0.7517915241, dtype=torch.float64))).item()
)

DEFAULT_ALPHA_GRID: tuple[float, ...] = (
    0.0,
    1e-5,
    3e-5,
    1e-4,
    3e-4,
    1e-3,
    3e-3,
    1e-2,
    3e-2,
    0.1,
    0.3,
    1.0,
    3.0,
    10.0,
    30.0,
    100.0,
)


# --------------------------------------------------------------------------- #
# Strict --val-only lock & shared data / G2P / alignment helpers
# --------------------------------------------------------------------------- #

def validate_val_only(split: str = "val", *, allow_test: bool = False) -> str:
    """Enforce the strict ``--val-only`` lock; never permit ``/test`` access."""
    if allow_test:
        raise ValueError("Refusing allow_test=True: strictly --val-only (test split is locked)")
    norm = str(split).strip().lower()
    if norm != "val":
        raise ValueError(f"Refusing --split {split!r}: strictly --val-only (test split is locked)")
    return norm


def load_excluded_words(path: str | Path | None) -> list[str]:
    """Load excluded/hidden word list from plain text (1 word/line) or JSON."""
    if path is None:
        return []
    p = Path(path)
    raw = p.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    words: list[str] = []
    if p.suffix.lower() == ".json" or raw.startswith(("[", "{")):
        obj = json.loads(raw)
        if isinstance(obj, list):
            words = [str(w) for w in obj]
        elif isinstance(obj, dict):
            for key in ("hidden_words", "exclude_words", "excluded_words", "words"):
                if key in obj and isinstance(obj[key], list):
                    words = [str(w) for w in obj[key]]
                    break
            else:
                raise ValueError(f"Unrecognized JSON excluded-words schema in {p}")
        else:
            raise ValueError(f"Expected JSON list or dict in {p}")
    else:
        for line in raw.splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                words.extend(line.split())
    return sorted({tok for w in words for tok in normalize_words(w)})


def excluded_words_sha256(words: Iterable[str] | None) -> str:
    """Canonical SHA-256 hex digest of the sorted normalized excluded-word list."""
    norm = sorted({tok for w in (words or ()) for tok in normalize_words(w)})
    payload = json.dumps(norm, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def check_checkpoint_excluded_words(
    excluded_words: Sequence[str],
    *,
    checkpoint_dir: str | Path | None = None,
    nbest_path: str | Path | None = None,
    allow_checkpoint_seen_hidden: bool = False,
) -> dict[str, Any]:
    """Verify whether a checkpoint recorded a matching ``excluded_words_sha256`` in ``run.json``.

    If ``excluded_words`` is non-empty and checkpoint provenance metadata exists without a
    matching ``excluded_words_sha256`` (or ``hidden_words_sha256``), raises ``ValueError``
    unless ``allow_checkpoint_seen_hidden=True`` is explicitly passed.
    """
    norm_hidden = sorted({tok for w in excluded_words for tok in normalize_words(w)})
    if not norm_hidden:
        return {
            "checkpoint_saw_hidden_words": False,
            "excluded_words_sha256": None,
            "checkpoint_excluded_words_sha256": None,
            "checked_metadata_path": None,
        }

    expected_sha = excluded_words_sha256(norm_hidden)
    sources: list[tuple[str, Path | None, dict[str, Any] | None]] = []

    if checkpoint_dir is not None:
        run_json = Path(checkpoint_dir) / "run.json"
        if run_json.is_file():
            sources.append(("checkpoint_dir", run_json, json.loads(run_json.read_text(encoding="utf-8"))))
        else:
            sources.append(("checkpoint_dir", run_json, None))

    if nbest_path is not None:
        nb_parent = Path(nbest_path).parent
        sibling_run = nb_parent / "run.json"
        sibling_summary = nb_parent / "summary.json"
        nb_meta: dict[str, Any] | None = None
        nb_meta_path: Path | None = None
        if sibling_run.is_file():
            nb_meta = json.loads(sibling_run.read_text(encoding="utf-8"))
            nb_meta_path = sibling_run
        elif sibling_summary.is_file():
            summary_obj = json.loads(sibling_summary.read_text(encoding="utf-8"))
            ckpt_ref = summary_obj.get("checkpoint_dir")
            if ckpt_ref and (Path(ckpt_ref) / "run.json").is_file():
                nb_meta_path = Path(ckpt_ref) / "run.json"
                nb_meta = json.loads(nb_meta_path.read_text(encoding="utf-8"))
            elif any(
                k in summary_obj
                for k in ("checkpoint_sha256", "excluded_words_sha256", "hidden_words_sha256")
            ):
                nb_meta = summary_obj
                nb_meta_path = sibling_summary
        sources.append(("nbest_path", nb_meta_path, nb_meta))

    # Pure in-memory unit-test helper calls with no checkpoint_dir or nbest_path.
    if not sources:
        return {
            "checkpoint_saw_hidden_words": bool(allow_checkpoint_seen_hidden),
            "excluded_words_sha256": expected_sha,
            "checkpoint_excluded_words_sha256": None,
            "checked_metadata_path": None,
        }

    # C2 fail-closed: EVERY supplied external artifact (checkpoint_dir and/or nbest_path)
    # must present metadata recording the exact matching excluded_words_sha256 unless
    # --allow-checkpoint-seen-hidden is explicitly passed.
    checked_paths: list[str] = []
    recorded_shas: list[str | None] = []
    missing_or_mismatched: list[str] = []
    for label, m_path, m_obj in sources:
        if m_obj is None:
            missing_or_mismatched.append(f"{label}: missing provenance metadata ({m_path})")
            recorded_shas.append(None)
            continue
        checked_paths.append(str(m_path))
        rec_sha = m_obj.get("excluded_words_sha256") or m_obj.get("hidden_words_sha256")
        recorded_shas.append(str(rec_sha) if rec_sha is not None else None)
        if rec_sha != expected_sha:
            missing_or_mismatched.append(
                f"{label} ({m_path}): expected={expected_sha}, found={rec_sha!r}"
            )

    if not missing_or_mismatched:
        return {
            "checkpoint_saw_hidden_words": False,
            "excluded_words_sha256": expected_sha,
            "checkpoint_excluded_words_sha256": expected_sha,
            "checked_metadata_path": checked_paths[0] if len(checked_paths) == 1 else checked_paths,
        }

    if not allow_checkpoint_seen_hidden:
        detail = "; ".join(missing_or_mismatched)
        raise ValueError(
            f"Excluded-word provenance check failed closed ({detail}). "
            f"Cannot verify that the checkpoint/n-best producer excluded these hidden words. "
            f"Pass --allow-checkpoint-seen-hidden to explicitly acknowledge this and stratify "
            f"hidden words under 'hidden_but_seen_by_checkpoint' against the full training set."
        )

    first_sha = next((s for s in recorded_shas if s is not None), None)
    return {
        "checkpoint_saw_hidden_words": True,
        "excluded_words_sha256": expected_sha,
        "checkpoint_excluded_words_sha256": first_sha,
        "checked_metadata_path": (
            checked_paths[0] if len(checked_paths) == 1 else (checked_paths or None)
        ),
    }


@lru_cache(maxsize=1)
def default_g2p_word_fn() -> Callable[[str], list[str]]:
    """Build a cached word -> ARPAbet phoneme-list G2P function using ``phoneme_ctc_encoder``."""
    enc = fd.phoneme_ctc_encoder()
    id_to_piece = list(PhonemeTokenizer().id_to_piece)

    @lru_cache(maxsize=65536)
    def g2p_word(word: str) -> list[str]:
        norm = normalize(word)
        if not norm:
            return []
        ids = enc(norm)
        return [id_to_piece[i] for i in ids if 0 <= i < len(id_to_piece) and id_to_piece[i] not in ("BLANK", "SIL")]

    return g2p_word


def sentence_to_phones(
    text: str,
    g2p_word_fn: Callable[[str], Sequence[str]],
    *,
    include_sil: bool = True,
) -> list[str]:
    """Convert normalized sentence text to a phoneme list with optional ``SIL`` delimiters."""
    words = normalize_words(text)
    if not words:
        return ["SIL"] if include_sil else []
    phones: list[str] = ["SIL"] if include_sil else []
    for w_idx, w in enumerate(words):
        wp = [str(p) for p in g2p_word_fn(w) if p and str(p) not in ("BLANK", "SIL")]
        if not wp:
            continue
        if phones and phones[-1] != "SIL" and w_idx > 0:
            phones.append("SIL")
        phones.extend(wp)
    if include_sil and (not phones or phones[-1] != "SIL"):
        phones.append("SIL")
    return phones


def uniform_spans_for_phones(phones: Sequence[str], n_bins: int) -> list[PhonemeSpan]:
    """Allocate non-overlapping monotonic 50 Hz spans uniformly across ``[0, n_bins)``."""
    seq = [str(p) for p in phones if p]
    if not seq or n_bins <= 0:
        return []
    if n_bins < len(seq):
        return [PhonemeSpan(seq[i], i, i + 1) for i in range(n_bins)]
    edges = np.round(np.linspace(0, n_bins, len(seq) + 1)).astype(np.int64)
    # Enforce strictly positive duration >= 1 per span.
    pts = [0]
    for i in range(1, len(seq)):
        lo = pts[-1] + 1
        hi = n_bins - (len(seq) - i)
        pts.append(int(min(max(int(edges[i]), lo), hi)))
    pts.append(n_bins)
    return [PhonemeSpan(seq[i], pts[i], pts[i + 1]) for i in range(len(seq))]


def spans_from_word_intervals(
    text: str,
    word_intervals_ms: Sequence[tuple[int, int]] | None,
    n_bins: int,
    g2p_word_fn: Callable[[str], Sequence[str]],
    *,
    bin_ms: float = 20.0,
) -> list[PhonemeSpan]:
    """Convert per-word ``(start_ms, end_ms)`` intervals into monotonic 50 Hz ``PhonemeSpan``s."""
    words = normalize_words(text)
    if not words or n_bins <= 0:
        return uniform_spans_for_phones(["SIL"], n_bins)
    if word_intervals_ms is None or len(word_intervals_ms) != len(words):
        return uniform_spans_for_phones(sentence_to_phones(text, g2p_word_fn, include_sil=True), n_bins)

    spans: list[PhonemeSpan] = []
    cursor = 0
    for w_idx, (word, (s_ms, e_ms)) in enumerate(zip(words, word_intervals_ms, strict=True)):
        wp = [str(p) for p in g2p_word_fn(word) if p and str(p) not in ("BLANK", "SIL")]
        if not wp:
            continue
        s_bin = max(cursor, min(n_bins - 1, int(round(float(s_ms) / bin_ms))))
        e_bin = max(s_bin + 1, min(n_bins, int(round(float(e_ms) / bin_ms))))
        if s_bin > cursor:
            spans.append(PhonemeSpan("SIL", cursor, s_bin))
        if e_bin > s_bin:
            sub = uniform_spans_for_phones(wp, e_bin - s_bin)
            for sp in sub:
                spans.append(PhonemeSpan(sp.phone, s_bin + sp.start, s_bin + sp.end))
            cursor = spans[-1].end
        if cursor >= n_bins:
            break
    if cursor < n_bins:
        spans.append(PhonemeSpan("SIL", cursor, n_bins))
    return spans


def load_word_alignments_npz(path: str | Path) -> dict[str, dict[int, list[tuple[int, int]] | None]]:
    """Load ``train`` and ``val`` word intervals from a verified historical alignment ``.npz``."""
    p = Path(path)
    if p.suffix == ".json":
        p = p.with_suffix(".npz")
    if not p.exists():
        raise FileNotFoundError(f"Alignment NPZ not found: {p}")
    out: dict[str, dict[int, list[tuple[int, int]] | None]] = {}
    with np.load(p, allow_pickle=False) as z:
        for split_name in ("train", "val"):
            if f"{split_name}/trial_ids" not in z.files:
                continue
            trial_ids = z[f"{split_name}/trial_ids"].tolist()
            flat_iv = z[f"{split_name}/word_intervals_ms"]
            iv_offs = z[f"{split_name}/word_intervals_offsets"]
            iv_valid = z[f"{split_name}/word_intervals_valid"]
            split_map: dict[int, list[tuple[int, int]] | None] = {}
            for pos, tid in enumerate(trial_ids):
                if bool(iv_valid[pos]):
                    lo, hi = int(iv_offs[pos]), int(iv_offs[pos + 1])
                    split_map[int(tid)] = [(int(a), int(b)) for a, b in flat_iv[lo:hi].tolist()]
                else:
                    split_map[int(tid)] = None
            out[split_name] = split_map
    return out


def load_cache_splits(
    cache_path: str | Path,
    *,
    max_train: int = 0,
    max_val: int = 0,
    load_spikes: bool = True,
    load_train_spikes: bool | None = None,
    load_val_spikes: bool | None = None,
) -> tuple[str, int, list[dict[str, Any]], list[dict[str, Any]]]:
    """Open ONLY ``/train`` and ``/val`` from an HDF5 neural cache (never ``/test``)."""
    want_train_spikes = load_spikes if load_train_spikes is None else bool(load_train_spikes)
    want_val_spikes = load_spikes if load_val_spikes is None else bool(load_val_spikes)
    with h5py.File(cache_path, "r") as f:
        train_split = fd.CacheSplit(f, "train", allow_test=False)
        val_split = fd.CacheSplit(f, "val", allow_test=False)
        dataset = train_split.dataset
        in_channels = train_split.in_channels

        def _read(
            split_obj: fd.CacheSplit,
            split_name: str,
            limit: int,
            read_spikes: bool,
        ) -> list[dict[str, Any]]:
            n_total = len(split_obj.days)
            if 0 < limit < n_total:
                # Day-stratified round-robin selection so capped runs cover all recording days.
                by_day: dict[int, list[int]] = defaultdict(list)
                for idx_i, d_i in enumerate(split_obj.days.tolist()):
                    by_day[int(d_i)].append(idx_i)
                selected: list[int] = []
                day_queues = [by_day[d] for d in sorted(by_day)]
                pos = 0
                while len(selected) < limit:
                    progressed = False
                    for q in day_queues:
                        if pos < len(q):
                            selected.append(q[pos])
                            progressed = True
                            if len(selected) >= limit:
                                break
                    if not progressed:
                        break
                    pos += 1
                indices = sorted(selected)
            else:
                indices = list(range(n_total))
            all_sents = split_obj.group["sentence"].asstr()[:]
            rows: list[dict[str, Any]] = []
            for i in indices:
                lo, hi = int(split_obj.offsets[i]), int(split_obj.offsets[i + 1])
                rec: dict[str, Any] = {
                    "trial_id": i,
                    "day": int(split_obj.days[i]),
                    "text": str(all_sents[i]),
                    "n_bins": hi - lo,
                    "split": split_name,
                }
                if read_spikes:
                    rec["spikes"] = split_obj.spikes(i).numpy().astype(np.float32, copy=False)
                rows.append(rec)
            return rows

        train_rows = _read(train_split, "train", max_train, want_train_spikes)
        val_rows = _read(val_split, "val", max_val, want_val_spikes)
    return dataset, in_channels, train_rows, val_rows


def load_audio_rehearsal_mels(
    path: str | Path,
    *,
    max_utterances: int = 0,
) -> tuple[list[torch.Tensor], list[str]]:
    """Read ``[80, T_mel]`` float32 mel tensors and transcripts from an audio rehearsal HDF5 cache."""
    mels: list[torch.Tensor] = []
    texts: list[str] = []
    with h5py.File(path, "r") as f:
        log_mel = f["log_mel"]
        offsets = f["offsets"][:]
        sents = f["sentence"].asstr()[:] if "sentence" in f else [""] * (len(offsets) - 1)
        n = len(offsets) - 1
        if max_utterances > 0:
            n = min(n, max_utterances)
        for i in range(n):
            lo, hi = int(offsets[i]), int(offsets[i + 1])
            arr = np.asarray(log_mel[lo:hi], dtype=np.float32)  # [T_mel, 80]
            if arr.ndim != 2 or arr.shape[0] == 0:
                continue
            mels.append(torch.from_numpy(arr.T.copy()))  # [80, T_mel]
            texts.append(str(sents[i]))
    return mels, texts


def load_causal_checkpoint(
    checkpoint_dir: str | Path,
    *,
    device: str | torch.device = "cpu",
    audio_rehearsal: bool = False,
    weights_file: str | Path | None = None,
) -> tuple[cw.CausalFettuccineWhisper, Any]:
    """Load a frozen ``CausalFettuccineWhisper`` checkpoint for diagnostic inference.

    Fails closed with ``FileNotFoundError`` if ``BEST.pt`` (or ``weights_file``) is missing so
    an unrestored randomly initialized model is never silently evaluated.
    """
    ckpt_dir = Path(checkpoint_dir)
    weights_path = Path(weights_file) if weights_file is not None else (ckpt_dir / "BEST.pt")
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint weights file not found: {weights_path} "
            f"(refusing to run an unrestored randomly initialized model)"
        )
    model, tokenizer = cw.load_causal_model(ckpt_dir, audio_rehearsal=audio_rehearsal)
    ckpt, _ = fd.load_checkpoint(weights_path)
    if "model" not in ckpt:
        raise ValueError(f"Checkpoint file {weights_path} is missing the 'model' state dict")
    cw.restore(model, ckpt["model"])
    model.configure("zero_shot", adapt_augment="off")
    model.to(torch.device(device)).eval()
    return model, tokenizer


# --------------------------------------------------------------------------- #
# Check 1: stem_gap (A(X) vs. S(M) Modality-Gap Audit)
# --------------------------------------------------------------------------- #

def sample_encoder_layers(num_layers: int) -> list[int]:
    """Select layer 0 (inputs_embeds) plus 0, L//3, 2*L//3, L for any encoder depth L."""
    if num_layers < 0:
        raise ValueError(f"num_layers must be >= 0, got {num_layers}")
    return sorted({0, num_layers // 3, (2 * num_layers) // 3, num_layers})


def _capture_encoder_layers(
    model: cw.CausalFettuccineWhisper,
    *,
    mode: str,
    inputs: Sequence[torch.Tensor],
    day_ids: Sequence[int] | None = None,
    layer_indices: Sequence[int] | None = None,
    batch_size: int = 4,
    causal_stem: bool = True,
    bidirectional: bool = False,
) -> tuple[dict[int, list[np.ndarray]], list[np.ndarray]]:
    """Capture per-item layer-0 ``inputs_embeds``, sampled encoder layers, and raw adapter outs.

    Works for both ``mode="neural"`` and ``mode="audio"`` across any encoder depth, safely
    bypassing the singleton incremental shortcut in ``model.encode`` and disabling
    ``fast_causal_attn`` automatically via standard layer forward hooks.
    """
    if mode not in ("neural", "audio"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'neural' or 'audio'")
    encoder = model.whisper.model.encoder
    num_layers = len(encoder.layers)
    layers = sorted(set(sample_encoder_layers(num_layers) if layer_indices is None else layer_indices))
    device = next(model.parameters()).device
    sink = int(getattr(model, "prefix_sink_bins", 0))
    max_enc_pos = int(encoder.embed_positions.num_embeddings)
    max_audio_enc_frames = max(1, max_enc_pos - sink)

    captured_by_layer: dict[int, list[np.ndarray]] = {k: [] for k in layers}
    captured_adapter_raw: list[np.ndarray] = []

    holder: dict[str, Any] = {}
    orig_tail = model._encoder_tail

    def wrapped_tail(inputs_embeds, neural, trial_lens, valid_lengths, *, bidirectional=False, audio=False):
        holder["inputs_embeds"] = inputs_embeds.detach()
        holder["neural"] = neural.detach()
        holder["trial_lens"] = list(trial_lens)
        return orig_tail(
            inputs_embeds,
            neural,
            trial_lens,
            valid_lengths,
            bidirectional=bidirectional,
            audio=audio,
        )

    hook_layers = [k for k in layers if 0 < k < num_layers]
    # Register a hook on at least one layer (if any exist) so use_fast_frame_ln is disabled
    # cleanly if we need intermediate outputs; layer L comes straight from out.last_hidden_state.
    handles = []

    def _make_hook(layer_k: int):
        def _hook(_mod, _inp, out):
            tensor = out[0] if isinstance(out, tuple) else out
            holder[f"layer_{layer_k}"] = tensor.detach()
        return _hook

    for k in hook_layers:
        handles.append(encoder.layers[k - 1].register_forward_hook(_make_hook(k)))

    model._encoder_tail = wrapped_tail  # type: ignore[method-assign]
    try:
        with torch.inference_mode():
            for start in range(0, len(inputs), max(1, batch_size)):
                batch = list(inputs[start : start + batch_size])
                b_days = list(day_ids[start : start + batch_size]) if day_ids is not None else None
                real_count = len(batch)
                holder.clear()

                if mode == "neural":
                    batch_dev = [x.to(device=device, dtype=torch.float32) for x in batch]
                    # Avoid _encode_chunks singleton shortcut so _encoder_tail & hooks always execute.
                    if len(batch_dev) == 1:
                        batch_dev = batch_dev + [batch_dev[0][:1]]
                        if b_days is not None:
                            b_days = b_days + [b_days[0]]
                    opts = fd.day_options(model, b_days) if b_days is not None else {}
                    out = model.encode(batch_dev, apply_jitter=False, bidirectional=bidirectional, **opts)
                else:
                    max_mel_frames = max(1, 2 * max_audio_enc_frames - 1)
                    batch_dev = [m[:, :max_mel_frames].to(device=device, dtype=torch.float32) for m in batch]
                    out = model.encode_audio_rehearsal(
                        batch_dev, bidirectional=bidirectional, causal_stem=causal_stem
                    )

                lens = holder["trial_lens"]
                inp_e = holder["inputs_embeds"].float().cpu().numpy().astype(np.float32, copy=False)
                raw_a = holder["neural"].float().cpu().numpy().astype(np.float32, copy=False)
                final_h = out.last_hidden_state.detach().float().cpu().numpy().astype(np.float32, copy=False)

                for i in range(real_count):
                    t_len = int(lens[i])
                    captured_adapter_raw.append(raw_a[i, :t_len].copy())
                    if 0 in captured_by_layer:
                        captured_by_layer[0].append(inp_e[i, :t_len].copy())
                    for k in hook_layers:
                        arr_k = holder[f"layer_{k}"].float().cpu().numpy().astype(np.float32, copy=False)
                        captured_by_layer[k].append(arr_k[i, sink : sink + t_len].copy())
                    if num_layers in captured_by_layer and num_layers > 0:
                        captured_by_layer[num_layers].append(final_h[i, sink : sink + t_len].copy())
    finally:
        model._encoder_tail = orig_tail  # type: ignore[method-assign]
        for h in handles:
            h.remove()

    return captured_by_layer, captured_adapter_raw


def _fit_modality_linear_probe(
    z_neural: np.ndarray,
    z_audio: np.ndarray,
    *,
    n_splits: int = 5,
    max_frames_per_modality: int = 4000,
    seed: int = 42,
    c_reg: float = 1.0,
) -> dict[str, Any]:
    """Stratified K-fold L2-regularized linear logistic probe separating neural vs audio frames."""
    rng = np.random.default_rng(seed)
    if len(z_neural) == 0 or len(z_audio) == 0:
        raise ValueError("Both modalities must provide at least one frame for linear probing")

    n_n = min(len(z_neural), max_frames_per_modality)
    n_a = min(len(z_audio), max_frames_per_modality)
    idx_n = rng.choice(len(z_neural), size=n_n, replace=False) if n_n < len(z_neural) else np.arange(len(z_neural))
    idx_a = rng.choice(len(z_audio), size=n_a, replace=False) if n_a < len(z_audio) else np.arange(len(z_audio))

    x_all = np.concatenate([z_neural[idx_n], z_audio[idx_a]], axis=0).astype(np.float64, copy=False)
    y_all = np.concatenate([np.zeros(n_n, dtype=np.int64), np.ones(n_a, dtype=np.int64)], axis=0)

    eff_splits = min(int(n_splits), int(n_n), int(n_a))
    if eff_splits < 2:
        return {
            "n_neural_frames": int(n_n),
            "n_audio_frames": int(n_a),
            "n_splits": eff_splits,
            "auroc": float("nan"),
            "accuracy": float("nan"),
        }

    skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=int(seed))
    oof_probs = np.zeros(len(y_all), dtype=np.float64)
    oof_preds = np.zeros(len(y_all), dtype=np.int64)
    for tr_idx, va_idx in skf.split(x_all, y_all):
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x_all[tr_idx])
        x_va = scaler.transform(x_all[va_idx])
        clf = LogisticRegression(C=float(c_reg), max_iter=500, solver="lbfgs")
        clf.fit(x_tr, y_all[tr_idx])
        oof_probs[va_idx] = clf.predict_proba(x_va)[:, 1]
        oof_preds[va_idx] = clf.predict(x_va)

    return {
        "n_neural_frames": int(n_n),
        "n_audio_frames": int(n_a),
        "n_splits": int(eff_splits),
        "auroc": float(roc_auc_score(y_all, oof_probs)),
        "accuracy": float(accuracy_score(y_all, oof_preds)),
    }


def _row_cosine_mean(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    denom = na * nb
    valid = denom > 1e-12
    if not np.any(valid):
        return 0.0
    dots = np.sum(a[valid] * b[valid], axis=1) / denom[valid]
    return float(np.mean(dots))


def compute_phoneme_centroid_alignment(
    neural_frames: np.ndarray,
    neural_labels: Sequence[str],
    audio_frames: np.ndarray,
    audio_labels: Sequence[str],
    *,
    ignore_labels: Iterable[str] = ("BLANK", "SIL", ""),
) -> dict[str, Any]:
    """Compute per-phoneme centroid cosine similarity raw, mean-centered, and after Procrustes."""
    ignore = set(ignore_labels)
    if len(neural_frames) != len(neural_labels):
        raise ValueError("neural_frames and neural_labels length mismatch")
    if len(audio_frames) != len(audio_labels):
        raise ValueError("audio_frames and audio_labels length mismatch")

    def _centroids(frames: np.ndarray, labels: Sequence[str]) -> dict[str, np.ndarray]:
        arr = np.asarray(frames, dtype=np.float64)
        lab_arr = np.asarray(labels, dtype=object)
        if len(lab_arr) == 0:
            return {}
        keep = ~np.isin(lab_arr, list(ignore)) if ignore else np.ones(len(lab_arr), dtype=bool)
        if not np.any(keep):
            return {}
        valid_frames = arr[keep]
        valid_labs = lab_arr[keep]
        uniq, inv, counts = np.unique(valid_labs, return_inverse=True, return_counts=True)
        sums = np.zeros((len(uniq), valid_frames.shape[1]), dtype=np.float64)
        np.add.at(sums, inv, valid_frames)
        return {str(p): sums[i] / float(counts[i]) for i, p in enumerate(uniq)}

    c_n = _centroids(np.asarray(neural_frames), neural_labels)
    c_a = _centroids(np.asarray(audio_frames), audio_labels)
    shared = sorted(set(c_n) & set(c_a))
    if not shared:
        return {
            "n_shared_phonemes": 0,
            "shared_phonemes": [],
            "raw_mean_cosine": None,
            "centered_mean_cosine": None,
            "procrustes_mean_cosine": None,
            "procrustes_so_mean_cosine": None,
        }

    mat_n = np.stack([c_n[p] for p in shared], axis=0)  # [P, D]
    mat_a = np.stack([c_a[p] for p in shared], axis=0)  # [P, D]
    raw_cos = _row_cosine_mean(mat_n, mat_a)

    mat_n_c = mat_n - mat_n.mean(axis=0, keepdims=True)
    mat_a_c = mat_a - mat_a.mean(axis=0, keepdims=True)
    centered_cos = _row_cosine_mean(mat_n_c, mat_a_c)

    # Orthogonal Procrustes: argmin_{R in O(D)} ||mat_n_c @ R - mat_a_c||_F
    u, _, vt = np.linalg.svd(mat_n_c.T @ mat_a_c, full_matrices=True)
    r_orth = u @ vt
    proc_cos = _row_cosine_mean(mat_n_c @ r_orth, mat_a_c)

    u_so = u.copy()
    if float(scipy_det(r_orth)) < 0.0:
        u_so[:, -1] *= -1.0
    r_so = u_so @ vt
    proc_so_cos = _row_cosine_mean(mat_n_c @ r_so, mat_a_c)

    return {
        "n_shared_phonemes": len(shared),
        "shared_phonemes": shared,
        "raw_mean_cosine": raw_cos,
        "centered_mean_cosine": centered_cos,
        "procrustes_mean_cosine": proc_cos,
        "procrustes_so_mean_cosine": proc_so_cos,
    }


def _span_frame_labels_array(spans: Sequence[PhonemeSpan], n_bins: int) -> np.ndarray:
    """Vectorized span-to-frame label indexing using NumPy slice assignment."""
    labels = np.full(int(n_bins), "", dtype=object)
    for sp in spans:
        lo = max(0, int(sp.start))
        hi = min(int(sp.end), int(n_bins))
        if hi > lo:
            labels[lo:hi] = sp.phone
    return labels


def _labels_from_spans(spans: Sequence[PhonemeSpan], n_bins: int) -> list[str]:
    return _span_frame_labels_array(spans, n_bins).tolist()


def run_stem_gap(
    model: cw.CausalFettuccineWhisper,
    neural_trials: Sequence[torch.Tensor],
    audio_mels: Sequence[torch.Tensor],
    *,
    neural_days: Sequence[int] | None = None,
    neural_spans: Sequence[Sequence[PhonemeSpan]] | None = None,
    audio_spans: Sequence[Sequence[PhonemeSpan]] | None = None,
    layer_indices: Sequence[int] | None = None,
    batch_size: int = 4,
    causal_stem: bool = True,
    bidirectional: bool = False,
    n_splits: int = 5,
    max_frames_per_modality: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Check 1 (``stem_gap``): double-GELU floor audit + layerwise modality probes."""
    if not hasattr(model, "audio_stem"):
        raise ValueError("Model must be loaded with audio_rehearsal=True for stem_gap")
    if not neural_trials or not audio_mels:
        raise ValueError("stem_gap requires non-empty neural_trials and audio_mels")

    num_layers = len(model.whisper.model.encoder.layers)
    layers = sorted(set(sample_encoder_layers(num_layers) if layer_indices is None else layer_indices))
    if 0 not in layers:
        layers = [0, *layers]

    neural_by_layer, _ = _capture_encoder_layers(
        model,
        mode="neural",
        inputs=neural_trials,
        day_ids=neural_days,
        layer_indices=layers,
        batch_size=batch_size,
        bidirectional=bidirectional,
    )
    audio_by_layer, _ = _capture_encoder_layers(
        model,
        mode="audio",
        inputs=audio_mels,
        layer_indices=layers,
        batch_size=batch_size,
        causal_stem=causal_stem,
        bidirectional=bidirectional,
    )

    z_neural_0 = np.concatenate(neural_by_layer[0], axis=0)
    z_audio_0 = np.concatenate(audio_by_layer[0], axis=0)

    layer0_range = {
        "neural_floor_bound": DOUBLE_GELU_FLOOR,
        "exact_double_gelu_floor": EXACT_DOUBLE_GELU_FLOOR,
        "min_z_neural": float(z_neural_0.min()),
        "max_z_neural": float(z_neural_0.max()),
        "mean_z_neural": float(z_neural_0.mean()),
        "std_z_neural": float(z_neural_0.std()),
        "min_z_audio": float(z_audio_0.min()),
        "max_z_audio": float(z_audio_0.max()),
        "mean_z_audio": float(z_audio_0.mean()),
        "std_z_audio": float(z_audio_0.std()),
        "frac_neural_below_neural_floor": float((z_neural_0 < DOUBLE_GELU_FLOOR).mean()),
        "frac_audio_below_neural_floor": float((z_audio_0 < DOUBLE_GELU_FLOOR).mean()),
        "audio_entries_below_neural_floor": int((z_audio_0 < DOUBLE_GELU_FLOOR).sum()),
        "audio_entries_total": int(z_audio_0.size),
        "neural_entries_total": int(z_neural_0.size),
    }

    per_layer: dict[str, dict[str, Any]] = {}
    for k in layers:
        zn = np.concatenate(neural_by_layer[k], axis=0)
        za = np.concatenate(audio_by_layer[k], axis=0)
        probe = _fit_modality_linear_probe(
            zn,
            za,
            n_splits=n_splits,
            max_frames_per_modality=max_frames_per_modality,
            seed=seed + k,
        )
        probe["neural_l2_norm_mean"] = float(np.linalg.norm(zn, axis=1).mean())
        probe["audio_l2_norm_mean"] = float(np.linalg.norm(za, axis=1).mean())
        if neural_spans is not None and audio_spans is not None:
            n_labs: list[str] = []
            for arr, sp_list in zip(neural_by_layer[k], neural_spans, strict=True):
                n_labs.extend(_labels_from_spans(sp_list, len(arr)))
            a_labs: list[str] = []
            for arr, sp_list in zip(audio_by_layer[k], audio_spans, strict=True):
                a_labs.extend(_labels_from_spans(sp_list, len(arr)))
            probe["phoneme_centroid_alignment"] = compute_phoneme_centroid_alignment(
                zn, n_labs, za, a_labs
            )
        per_layer[str(k)] = probe

    return {
        "check": "stem_gap",
        "split": "val",
        "num_encoder_layers": num_layers,
        "sampled_layers": layers,
        "n_neural_trials": len(neural_trials),
        "n_audio_utterances": len(audio_mels),
        "causal_stem": bool(causal_stem),
        "bidirectional": bool(bidirectional),
        "layer0_range_audit": layer0_range,
        "by_layer": per_layer,
    }


# --------------------------------------------------------------------------- #
# Check 2: adapter_ood (Adapter OOV Locus Gate)
# --------------------------------------------------------------------------- #

def _map_spans_to_words(
    text: str,
    spans: Sequence[PhonemeSpan],
    g2p_word_fn: Callable[[str], Sequence[str]],
) -> list[tuple[str, list[PhonemeSpan]]]:
    """Align non-SIL ``PhonemeSpan``s to the normalized words of ``text``."""
    words = normalize_words(text)
    if not words:
        return []
    # Path 1: split spans on SIL boundaries if group count matches normalized word count.
    groups: list[list[PhonemeSpan]] = []
    cur: list[PhonemeSpan] = []
    for sp in spans:
        if sp.phone in ("SIL", "BLANK"):
            if cur:
                groups.append(cur)
                cur = []
        else:
            cur.append(sp)
    if cur:
        groups.append(cur)
    if len(groups) == len(words):
        return list(zip(words, groups, strict=True))

    # Path 2: partition flat non-SIL spans by each word's G2P phoneme count.
    flat = [sp for sp in spans if sp.phone not in ("SIL", "BLANK")]
    expected = [
        [str(p) for p in g2p_word_fn(w) if p and str(p) not in ("BLANK", "SIL")]
        for w in words
    ]
    total_exp = sum(len(e) for e in expected)
    if total_exp == len(flat) and total_exp > 0:
        out: list[tuple[str, list[PhonemeSpan]]] = []
        pos = 0
        for w, ep in zip(words, expected, strict=True):
            out.append((w, flat[pos : pos + len(ep)]))
            pos += len(ep)
        return out

    # Path 3: proportional fallback across flat non-SIL spans.
    if not flat:
        return [(w, []) for w in words]
    weights = np.array([max(1, len(e)) for e in expected], dtype=np.float64)
    edges = np.round(np.cumsum(np.r_[0.0, weights]) / weights.sum() * len(flat)).astype(np.int64)
    out = []
    for i, w in enumerate(words):
        lo, hi = int(edges[i]), int(edges[i + 1])
        out.append((w, flat[lo:hi]))
    return out


class _LinearPhonemeProbe:
    """Fast regularized multi-class linear phoneme classifier (ridge or logistic)."""

    def __init__(
        self,
        classes: list[str],
        mean: np.ndarray,
        scale: np.ndarray,
        weight: np.ndarray,
        bias: np.ndarray,
        probe_type: str,
    ) -> None:
        self.classes = classes
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.mean = mean
        self.scale = scale
        self.weight = weight  # [D, K]
        self.bias = bias      # [K]
        self.probe_type = probe_type

    @classmethod
    def fit(
        cls,
        x: np.ndarray,
        y_labels: Sequence[str],
        *,
        probe_type: str = "ridge",
        ridge_alpha: float = 10.0,
        c_reg: float = 1.0,
    ) -> _LinearPhonemeProbe:
        x64 = np.asarray(x, dtype=np.float64)
        if x64.ndim != 2 or len(x64) == 0:
            raise ValueError("Probe training features must be non-empty 2D array")
        classes = sorted(set(str(lab) for lab in y_labels))
        if len(classes) < 2:
            raise ValueError(f"Need at least 2 phoneme classes to fit probe, got {classes}")
        c2i = {c: i for i, c in enumerate(classes)}
        y_idx = np.asarray([c2i[str(lab)] for lab in y_labels], dtype=np.int64)

        mean = x64.mean(axis=0)
        std = x64.std(axis=0)
        scale = np.where(std > 1e-8, std, 1.0)
        xz = (x64 - mean) / scale
        n, d = xz.shape
        k = len(classes)

        if probe_type == "ridge":
            # Exact closed-form ridge regression onto one-hot class indicators with unpenalized bias.
            y_oh = np.zeros((n, k), dtype=np.float64)
            y_oh[np.arange(n), y_idx] = 1.0
            y_mean = y_oh.mean(axis=0)
            yc = y_oh - y_mean[None, :]
            gram = xz.T @ xz
            gram[np.diag_indices(d)] += float(ridge_alpha)
            rhs = xz.T @ yc
            w = np.linalg.solve(gram, rhs)
            b = y_mean
            return cls(classes, mean, scale, w, b, "ridge")
        if probe_type == "logistic":
            clf = LogisticRegression(C=float(c_reg), max_iter=300, solver="lbfgs")
            clf.fit(xz, y_idx)
            if clf.coef_.shape[0] == 1 and k == 2:
                w = np.stack([-clf.coef_[0], clf.coef_[0]], axis=1)
                b = np.array([-clf.intercept_[0], clf.intercept_[0]], dtype=np.float64)
            else:
                w = clf.coef_.T.astype(np.float64, copy=True)
                b = clf.intercept_.astype(np.float64, copy=True)
            return cls(classes, mean, scale, w, b, "logistic")
        raise ValueError(f"Unsupported probe_type={probe_type!r}; expected 'ridge' or 'logistic'")

    def predict(self, x: np.ndarray) -> list[str]:
        xz = (np.asarray(x, dtype=np.float64) - self.mean) / self.scale
        logits = xz @ self.weight + self.bias[None, :]
        idx = np.argmax(logits, axis=1)
        return [self.classes[int(i)] for i in idx]


class _StreamingRidgeAccumulator:
    """Single-pass streaming normal equations (Chan batch Welford) for standardized ridge probe.

    Memory is strictly ``O(D^2 + D*K)`` (~5 MB for D=768, K=42) regardless of total frame count.
    Matches full-matrix ``_LinearPhonemeProbe.fit(..., probe_type="ridge")`` to floating-point
    precision without ever concatenating training frame matrices in RAM.
    """

    def __init__(self) -> None:
        self.classes: list[str] = []
        self.class_to_idx: dict[str, int] = {}
        self.n: int = 0
        self.d: int | None = None
        self.mean_x: np.ndarray | None = None
        self.m2_xx: np.ndarray | None = None
        self.mean_y: np.ndarray | None = None
        self.m2_xy: np.ndarray | None = None

    def _ensure_classes(self, labels: Iterable[str]) -> None:
        added = 0
        for lab in labels:
            s = str(lab)
            if s not in self.class_to_idx:
                self.class_to_idx[s] = len(self.classes)
                self.classes.append(s)
                added += 1
        if added and self.mean_y is not None and self.m2_xy is not None:
            self.mean_y = np.pad(self.mean_y, (0, added), mode="constant")
            self.m2_xy = np.pad(self.m2_xy, ((0, 0), (0, added)), mode="constant")

    def update(self, x_batch: np.ndarray, y_idx: np.ndarray) -> None:
        m = int(len(x_batch))
        if m == 0:
            return
        x64 = np.asarray(x_batch, dtype=np.float64)
        if x64.ndim != 2:
            raise ValueError(f"Expected 2D batch features, got shape {x64.shape}")
        d = int(x64.shape[1])
        k = len(self.classes)
        if self.d is None:
            self.d = d
            self.mean_x = np.zeros(d, dtype=np.float64)
            self.m2_xx = np.zeros((d, d), dtype=np.float64)
            self.mean_y = np.zeros(k, dtype=np.float64)
            self.m2_xy = np.zeros((d, k), dtype=np.float64)
        elif d != self.d:
            raise ValueError(f"Inconsistent feature dim in streaming ridge: {d} vs {self.d}")

        assert self.mean_x is not None and self.m2_xx is not None
        assert self.mean_y is not None and self.m2_xy is not None

        mean_xb = x64.mean(axis=0)
        dx_b = x64 - mean_xb[None, :]
        m2_xx_b = dx_b.T @ dx_b

        y_oh = np.zeros((m, k), dtype=np.float64)
        y_oh[np.arange(m), y_idx] = 1.0
        mean_yb = y_oh.mean(axis=0)
        # Since sum_i dx_b[i] == 0, dx_b.T @ (y_oh - mean_yb) == dx_b.T @ y_oh identically.
        m2_xy_b = dx_b.T @ y_oh

        n_a = self.n
        n_new = n_a + m
        if n_a == 0:
            self.mean_x = mean_xb
            self.m2_xx = m2_xx_b
            self.mean_y = mean_yb
            self.m2_xy = m2_xy_b
            self.n = n_new
            return

        delta_x = mean_xb - self.mean_x
        delta_y = mean_yb - self.mean_y
        w = (float(n_a) * float(m)) / float(n_new)
        self.mean_x = self.mean_x + delta_x * (float(m) / float(n_new))
        self.mean_y = self.mean_y + delta_y * (float(m) / float(n_new))
        self.m2_xx += m2_xx_b + w * np.outer(delta_x, delta_x)
        self.m2_xy += m2_xy_b + w * np.outer(delta_x, delta_y)
        self.n = n_new

    def update_trial_spans(self, feat: np.ndarray, spans: Sequence[PhonemeSpan]) -> int:
        if not spans or len(feat) == 0:
            return 0
        self._ensure_classes(sp.phone for sp in spans)
        n_f = len(feat)
        cls_ids = np.full(n_f, -1, dtype=np.int64)
        for sp in spans:
            lo = max(0, int(sp.start))
            hi = min(n_f, int(sp.end))
            if hi > lo:
                cls_ids[lo:hi] = self.class_to_idx[sp.phone]
        valid = cls_ids >= 0
        count = int(np.count_nonzero(valid))
        if count > 0:
            self.update(feat[valid], cls_ids[valid])
        return count

    def finalize(self, *, ridge_alpha: float = 10.0) -> _LinearPhonemeProbe:
        if (
            self.n == 0
            or self.d is None
            or self.mean_x is None
            or self.m2_xx is None
            or self.mean_y is None
            or self.m2_xy is None
        ):
            raise ValueError("No aligned training frames available to fit phoneme probe")
        if len(self.classes) < 2:
            raise ValueError(f"Need at least 2 phoneme classes to fit probe, got {self.classes}")

        order = np.argsort(self.classes)
        classes = [self.classes[int(i)] for i in order]
        mean_y = self.mean_y[order]
        m2_xy = self.m2_xy[:, order]

        mean = self.mean_x.copy()
        var = np.maximum(np.diag(self.m2_xx) / float(self.n), 0.0)
        std = np.sqrt(var)
        scale = np.where(std > 1e-8, std, 1.0)

        gram = self.m2_xx / np.outer(scale, scale)
        gram[np.diag_indices(self.d)] += float(ridge_alpha)
        rhs = m2_xy / scale[:, None]
        w = np.linalg.solve(gram, rhs)
        b = mean_y.copy()
        return _LinearPhonemeProbe(classes, mean, scale, w, b, "ridge")


class _FrameReservoirSampler:
    """Bounded float32 Algorithm-R reservoir sampler for non-streaming probes (e.g., logistic)."""

    def __init__(self, max_frames: int, *, seed: int = 42) -> None:
        if max_frames < 1:
            raise ValueError(f"max_frames must be >= 1, got {max_frames}")
        self.max_frames = int(max_frames)
        self.rng = np.random.default_rng(seed)
        self.classes: list[str] = []
        self.class_to_idx: dict[str, int] = {}
        self.buf_x: np.ndarray | None = None
        self.buf_y: np.ndarray = np.empty(self.max_frames, dtype=np.int64)
        self.count: int = 0
        self.seen: int = 0

    def _ensure_classes(self, labels: Iterable[str]) -> None:
        for lab in labels:
            s = str(lab)
            if s not in self.class_to_idx:
                self.class_to_idx[s] = len(self.classes)
                self.classes.append(s)

    def update(self, x_batch: np.ndarray, y_idx: np.ndarray) -> None:
        m = int(len(x_batch))
        if m == 0:
            return
        xf32 = np.asarray(x_batch, dtype=np.float32)
        if self.buf_x is None:
            self.buf_x = np.empty((self.max_frames, xf32.shape[1]), dtype=np.float32)
        fill = min(self.max_frames - self.count, m)
        if fill > 0:
            self.buf_x[self.count : self.count + fill] = xf32[:fill]
            self.buf_y[self.count : self.count + fill] = y_idx[:fill]
            self.count += fill
            self.seen += fill
        rem = m - fill
        if rem > 0:
            global_k = np.arange(self.seen + 1, self.seen + rem + 1, dtype=np.float64)
            j = np.floor(self.rng.random(rem) * global_k).astype(np.int64)
            hits = np.flatnonzero(j < self.max_frames)
            if hits.size > 0:
                slots = j[hits]
                src = fill + hits
                self.buf_x[slots] = xf32[src]
                self.buf_y[slots] = y_idx[src]
            self.seen += rem

    def update_trial_spans(self, feat: np.ndarray, spans: Sequence[PhonemeSpan]) -> int:
        if not spans or len(feat) == 0:
            return 0
        self._ensure_classes(sp.phone for sp in spans)
        n_f = len(feat)
        cls_ids = np.full(n_f, -1, dtype=np.int64)
        for sp in spans:
            lo = max(0, int(sp.start))
            hi = min(n_f, int(sp.end))
            if hi > lo:
                cls_ids[lo:hi] = self.class_to_idx[sp.phone]
        valid = cls_ids >= 0
        count = int(np.count_nonzero(valid))
        if count > 0:
            self.update(feat[valid], cls_ids[valid])
        return count

    def arrays(self) -> tuple[np.ndarray, list[str]]:
        if self.buf_x is None or self.count == 0:
            raise ValueError("No aligned training frames available to fit phoneme probe")
        x_out = self.buf_x[: self.count]
        y_out = [self.classes[int(i)] for i in self.buf_y[: self.count].tolist()]
        return x_out, y_out


def _collapse_phones(
    seq: Sequence[str] | np.ndarray,
    *,
    ignore: Iterable[str] = ("BLANK", "SIL", ""),
) -> list[str]:
    arr = np.asarray(seq, dtype=object)
    if arr.size == 0:
        return []
    if arr.size > 1:
        keep = np.empty(arr.size, dtype=bool)
        keep[0] = True
        keep[1:] = arr[1:] != arr[:-1]
        vals = arr[keep]
    else:
        vals = arr
    ign = list(set(ignore))
    if ign and vals.size > 0:
        vals = vals[~np.isin(vals, ign)]
    return [str(v) for v in vals.tolist()]


class _StrataScoreAccumulator:
    """Streaming accumulator for stratified frame accuracy and collapsed PER."""

    def __init__(
        self,
        *,
        hidden_words: set[str],
        checkpoint_saw_hidden_words: bool = False,
    ) -> None:
        self.hidden_words = set(hidden_words)
        self.hidden_key = (
            "hidden_but_seen_by_checkpoint" if checkpoint_saw_hidden_words else "hidden"
        )
        strata_keys = ["overall", *PRIMARY_STRATA, "oov_all"]
        if self.hidden_words:
            strata_keys.append(self.hidden_key)
        self.acc: dict[str, dict[str, int]] = {
            k: {"words": 0, "frames": 0, "frame_correct": 0, "ref_phones": 0, "phone_edits": 0}
            for k in strata_keys
        }

    def update_trial(
        self,
        tr: NeuralTrial,
        preds: Sequence[str] | np.ndarray,
        row_strata: Sequence[str],
        word_stratum: Mapping[str, str],
        g2p_word_fn: Callable[[str], Sequence[str]],
    ) -> None:
        pred_arr = np.asarray(preds, dtype=object)
        n_f = int(pred_arr.size)
        gold_arr = _span_frame_labels_array(tr.spans, n_f)
        correct_cumsum = np.empty(n_f + 1, dtype=np.int64)
        correct_cumsum[0] = 0
        if n_f > 0:
            np.cumsum(pred_arr == gold_arr, dtype=np.int64, out=correct_cumsum[1:])

        word_groups = _map_spans_to_words(tr.text, tr.spans, g2p_word_fn)
        for w_idx, (word, w_spans) in enumerate(word_groups):
            if not w_spans:
                continue
            st = row_strata[w_idx] if w_idx < len(row_strata) else word_stratum.get(word, "seen")
            target_groups = ["overall", st]
            if st in ("oov_seen_diphones", "oov_unseen_diphones"):
                target_groups.append("oov_all")
            if self.hidden_words and word in self.hidden_words:
                target_groups.append(self.hidden_key)

            starts = np.fromiter((max(0, sp.start) for sp in w_spans), dtype=np.int64, count=len(w_spans))
            ends = np.fromiter((min(n_f, sp.end) for sp in w_spans), dtype=np.int64, count=len(w_spans))
            valid = ends > starts
            w_frames = int(np.sum(ends[valid] - starts[valid])) if np.any(valid) else 0
            w_correct = (
                int(np.sum(correct_cumsum[ends[valid]] - correct_cumsum[starts[valid]]))
                if np.any(valid)
                else 0
            )

            w_start = max(0, w_spans[0].start)
            w_end = min(n_f, w_spans[-1].end)
            ref_phones = [sp.phone for sp in w_spans]
            pred_collapsed = _collapse_phones(pred_arr[w_start:w_end])
            p_edits = int(editdistance.eval(ref_phones, pred_collapsed))
            for g in target_groups:
                self.acc[g]["words"] += 1
                self.acc[g]["frames"] += w_frames
                self.acc[g]["frame_correct"] += w_correct
                self.acc[g]["ref_phones"] += len(ref_phones)
                self.acc[g]["phone_edits"] += p_edits

    def finalize(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, c in self.acc.items():
            out[k] = {
                "n_words": c["words"],
                "n_frames": c["frames"],
                "frame_accuracy": c["frame_correct"] / c["frames"] if c["frames"] > 0 else None,
                "n_ref_phones": c["ref_phones"],
                "phone_edits": c["phone_edits"],
                "collapsed_per": c["phone_edits"] / c["ref_phones"] if c["ref_phones"] > 0 else None,
            }
        return out


def _score_probe_by_strata(
    val_trials: Sequence[NeuralTrial],
    val_feats: Sequence[np.ndarray],
    probe_predict_fn: Callable[[np.ndarray], list[str]],
    strata_info: Mapping[str, Any],
    g2p_word_fn: Callable[[str], Sequence[str]],
    *,
    hidden_words: set[str],
    checkpoint_saw_hidden_words: bool = False,
) -> dict[str, Any]:
    """Compute frame accuracy and collapsed PER stratified by ``partition_word_strata``."""
    scorer = _StrataScoreAccumulator(
        hidden_words=hidden_words,
        checkpoint_saw_hidden_words=checkpoint_saw_hidden_words,
    )
    token_strata = strata_info["token_strata"]
    word_stratum = strata_info["word_stratum"]
    for t_idx, (tr, feat) in enumerate(zip(val_trials, val_feats, strict=True)):
        scorer.update_trial(tr, probe_predict_fn(feat), token_strata[t_idx], word_stratum, g2p_word_fn)
    return scorer.finalize()


def _extract_adapter_batch_no_hooks(
    model: cw.CausalFettuccineWhisper,
    trials: Sequence[torch.Tensor],
    day_ids: Sequence[int] | None = None,
    *,
    return_post_gelu: bool = False,
) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
    """Compute raw adapter ``A(X)`` (and optional post-GELU layer 0) directly with zero encoder hooks."""
    device = next(model.parameters()).device
    proj = getattr(model.adapter, "project", None)
    adapter_dtype = proj.weight.dtype if proj is not None else next(model.adapter.parameters()).dtype
    cap = model.neural_capacity
    xs = [
        (x[:cap] if cap is not None else x).to(device=device, dtype=torch.float32)
        for x in trials
    ]
    trial_lens = [len(x) for x in xs]
    valid_lengths = torch.tensor(trial_lens, dtype=torch.long, device=device)

    with torch.inference_mode():
        raw = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True, padding_value=-100.0)
        pad = raw.eq(-100.0).all(-1, keepdim=True)
        if model.condition == "closed_form_shift_scale":
            raw = model.pre_adapter(raw).masked_fill(pad, -100.0)
        zero_mask: torch.Tensor | None = None
        if model.rezero_masks_after_day_input:
            raw, zero_mask = model.augment(raw, apply_jitter=False, return_zero_mask=True)
            raw = raw.masked_fill(pad, 0.0)
        else:
            raw = model.augment(raw, apply_jitter=False).masked_fill(pad, 0.0)
        if model.condition != "closed_form_shift_scale":
            raw = model.pre_adapter(raw).masked_fill(pad, 0.0)
        if model.causal_input_center_tau_bins:
            raw = cw.center_causal_inputs(raw, model.causal_input_center_tau_bins)[0].masked_fill(pad, 0.0)
        if model.day_input is not None and day_ids is not None:
            raw = model.day_input(raw, list(day_ids)).masked_fill(pad, 0.0)
        if zero_mask is not None:
            raw = raw.masked_fill(zero_mask, 0.0)
        raw = raw.to(dtype=adapter_dtype)
        if "_compiled_padded_fn" in model.adapter.__dict__:
            neural = model.adapter(raw, lengths=valid_lengths)
        else:
            adapter_fn = model.__dict__.get("_compiled_adapter_fn") or model.adapter
            neural = adapter_fn(raw, lengths=valid_lengths)

        raw_np = neural.detach().float().cpu().numpy().astype(np.float32, copy=False)
        raw_list = [raw_np[i, :t_len].copy() for i, t_len in enumerate(trial_lens)]

        post_list: list[np.ndarray] | None = None
        if return_post_gelu:
            encoder = model.whisper.model.encoder
            inputs_embeds = F.gelu(encoder.conv1(neural.transpose(1, 2)))
            inputs_embeds = F.gelu(encoder.conv2(inputs_embeds)).permute(0, 2, 1)
            post_np = inputs_embeds.detach().float().cpu().numpy().astype(np.float32, copy=False)
            post_list = [post_np[i, :t_len].copy() for i, t_len in enumerate(trial_lens)]
    return raw_list, post_list


def _extract_model_adapter_features(
    model: cw.CausalFettuccineWhisper,
    trials: Sequence[NeuralTrial],
    *,
    tap: str = "raw",
    batch_size: int = 4,
) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
    """Extract frozen adapter features (and optional aux phoneme CTC logits) per trial.

    For ``tap="raw"`` and ``tap="post_gelu"``, runs the adapter directly with zero forward
    hooks on Whisper encoder layers (and skips encoder layers entirely). For ``tap="encoder"``,
    reads ``last_hidden_state`` with zero intermediate layer hooks so SDPA fast path stays enabled.
    """
    if tap not in ("raw", "post_gelu", "encoder"):
        raise ValueError(f"Unsupported adapter tap={tap!r}; expected 'raw', 'post_gelu', or 'encoder'")
    tensors = [torch.from_numpy(np.asarray(tr.spikes, dtype=np.float32)) for tr in trials]
    days = [int(tr.day) for tr in trials]

    if tap in ("raw", "post_gelu"):
        feats: list[np.ndarray] = []
        raw_adapter: list[np.ndarray] = []
        for start in range(0, len(tensors), max(1, batch_size)):
            b_x = tensors[start : start + batch_size]
            b_d = days[start : start + batch_size]
            raw_b, post_b = _extract_adapter_batch_no_hooks(
                model, b_x, day_ids=b_d, return_post_gelu=(tap == "post_gelu")
            )
            raw_adapter.extend(raw_b)
            feats.extend(raw_b if tap == "raw" else (post_b or raw_b))
    else:
        num_layers = len(model.whisper.model.encoder.layers)
        by_layer, raw_adapter = _capture_encoder_layers(
            model,
            mode="neural",
            inputs=tensors,
            day_ids=days,
            layer_indices=[num_layers],
            batch_size=batch_size,
        )
        feats = by_layer[num_layers]

    aux_ctc_logits: list[np.ndarray] | None = None
    if getattr(model, "phoneme_ctc_head", None) is not None:
        head = model.phoneme_ctc_head
        device = next(head.parameters()).device
        dtype = next(head.parameters()).dtype
        aux_ctc_logits = []
        with torch.inference_mode():
            for arr in raw_adapter:
                t = torch.from_numpy(arr).to(device=device, dtype=dtype)
                lp = head(t).float().log_softmax(-1).cpu().numpy().astype(np.float32, copy=False)
                aux_ctc_logits.append(lp)
    return feats, aux_ctc_logits


def _resolve_canonical_dataset(dataset: str | None, in_channels: int) -> str | None:
    """Pass dataset name to ``DayCanonicalMap`` when channel count matches physical T15/T12 arrays."""
    if dataset == "brandman_2024_text" and in_channels == 512:
        return dataset
    if dataset == "willett_2023_text" and in_channels == 256:
        return dataset
    return None


def run_adapter_ood(
    train_trials: Sequence[NeuralTrial],
    val_trials: Sequence[NeuralTrial],
    *,
    model: cw.CausalFettuccineWhisper | None = None,
    feature_fn: Callable[[np.ndarray, int], np.ndarray] | None = None,
    g2p_word_fn: Callable[[str], Sequence[str]] | None = None,
    excluded_words: Iterable[str] | None = None,
    checkpoint_dir: str | Path | None = None,
    allow_checkpoint_seen_hidden: bool = False,
    adapter_tap: str = "raw",
    probe_type: str = "ridge",
    ridge_alpha: float = 10.0,
    probe_max_frames: int = 200000,
    max_train_trials: int = 0,
    eval_clean_renders: bool = False,
    rotation_mode: str = "identity",
    dataset: str | None = None,
    batch_size: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Check 2 (``adapter_ood``): streaming frozen-adapter phoneme probe stratified by word frequency."""
    if (model is None) == (feature_fn is None):
        raise ValueError("Specify exactly one of model or feature_fn for adapter_ood")
    if probe_type not in ("ridge", "logistic"):
        raise ValueError(f"Unsupported probe_type={probe_type!r}; expected 'ridge' or 'logistic'")
    if not train_trials or not val_trials:
        raise ValueError("adapter_ood requires non-empty train_trials and val_trials")

    if max_train_trials > 0:
        train_trials = list(train_trials[: int(max_train_trials)])

    g2p = default_g2p_word_fn() if g2p_word_fn is None else g2p_word_fn
    hidden_list = sorted({tok for w in (excluded_words or ()) for tok in normalize_words(w)})
    hidden_set = set(hidden_list)

    provenance = check_checkpoint_excluded_words(
        hidden_list,
        checkpoint_dir=checkpoint_dir,
        allow_checkpoint_seen_hidden=allow_checkpoint_seen_hidden,
    )
    checkpoint_saw_hidden = bool(provenance["checkpoint_saw_hidden_words"])

    # Strictly enforce train-only and val-only splits.
    for tr in train_trials:
        if tr.split != "train":
            raise ValueError(f"Non-train trial passed to adapter_ood train_trials: split={tr.split!r}")
    for tr in val_trials:
        if tr.split != "val":
            raise ValueError(f"Non-val trial passed to adapter_ood val_trials: split={tr.split!r}")

    kept_idx, excluded_idx = filter_hidden_trials([tr.text for tr in train_trials], hidden_set)
    train_kept = [train_trials[i] for i in kept_idx]
    if not train_kept:
        raise ValueError("All training trials were excluded by excluded_words")

    # Verify zero excluded-word leakage into training trials used for probe / synth.
    if hidden_set:
        for tr in train_kept:
            if set(normalize_words(tr.text)) & hidden_set:
                raise RuntimeError("Leakage guard failed: hidden word survived train filtering")

    def _extract_batch(trials_batch: Sequence[NeuralTrial]) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
        if feature_fn is not None:
            return [np.asarray(feature_fn(tr.spikes, tr.day), dtype=np.float32) for tr in trials_batch], None
        assert model is not None
        return _extract_model_adapter_features(
            model, trials_batch, tap=adapter_tap, batch_size=max(1, len(trials_batch))
        )

    id_to_piece = list(PhonemeTokenizer().id_to_piece)
    piece_to_id = {p: i for i, p in enumerate(id_to_piece)}

    def _resolve_trial_spans(
        tr: NeuralTrial,
        ctc_lp: np.ndarray | None,
    ) -> tuple[NeuralTrial, str]:
        if tr.spans:
            return tr, "provided"
        phones = sentence_to_phones(tr.text, g2p, include_sil=True)
        spans: list[PhonemeSpan] = []
        src = "uniform_fallback"
        if ctc_lp is not None:
            pids = [piece_to_id[p] for p in phones if p in piece_to_id]
            if pids:
                spans = extract_phoneme_spans_from_ctc(
                    ctc_lp, pids, id_to_piece, n_bins=len(tr.spikes)
                )
                if spans:
                    src = "phoneme_ctc_viterbi"
        if not spans:
            spans = uniform_spans_for_phones(phones, len(tr.spikes))
        return (
            NeuralTrial(
                spikes=tr.spikes,
                day=tr.day,
                text=tr.text,
                spans=tuple(spans),
                split=tr.split,
            ),
            src,
        )

    # Pass 1 (streaming): extract A(X) batch-by-batch and accumulate normal equations (ridge)
    # or bounded float32 reservoir (logistic). Never materialize all training features at once!
    eff_bs = max(1, int(batch_size))
    ridge_acc = _StreamingRidgeAccumulator() if probe_type == "ridge" else None
    reservoir = (
        _FrameReservoirSampler(max_frames=max(1, int(probe_max_frames) or 200000), seed=seed)
        if probe_type == "logistic"
        else None
    )
    train_kept_aligned: list[NeuralTrial] = []
    train_span_sources: set[str] = set()
    n_train_frames_seen = 0

    for start in range(0, len(train_kept), eff_bs):
        batch_tr = train_kept[start : start + eff_bs]
        batch_feats, batch_ctc = _extract_batch(batch_tr)
        for i, (tr, feat) in enumerate(zip(batch_tr, batch_feats, strict=True)):
            ctc_i = batch_ctc[i] if batch_ctc is not None else None
            tr_al, src = _resolve_trial_spans(tr, ctc_i)
            train_span_sources.add(src)
            if eval_clean_renders:
                train_kept_aligned.append(tr_al)
            if ridge_acc is not None:
                n_train_frames_seen += ridge_acc.update_trial_spans(feat, tr_al.spans)
            else:
                assert reservoir is not None
                n_train_frames_seen += reservoir.update_trial_spans(feat, tr_al.spans)
        del batch_feats, batch_ctc

    if ridge_acc is not None:
        probe = ridge_acc.finalize(ridge_alpha=ridge_alpha)
        n_train_frames_fit = int(ridge_acc.n)
    else:
        assert reservoir is not None
        x_res, y_res = reservoir.arrays()
        probe = _LinearPhonemeProbe.fit(x_res, y_res, probe_type="logistic")
        n_train_frames_fit = int(len(x_res))

    if train_span_sources == {"provided"}:
        train_span_src = "provided"
    elif "phoneme_ctc_viterbi" in train_span_sources:
        train_span_src = "phoneme_ctc_viterbi"
    else:
        train_span_src = "uniform_fallback"

    # Build word strata: when checkpoint saw hidden words (--allow-checkpoint-seen-hidden),
    # stratify against the checkpoint's actual full training texts so hidden words are NOT
    # falsely placed into OOV strata.
    strata_train_texts = (
        [tr.text for tr in train_trials] if checkpoint_saw_hidden else [tr.text for tr in train_kept]
    )
    strata_info = partition_word_strata(
        strata_train_texts,
        [tr.text for tr in val_trials],
        g2p,
        hidden_words=hidden_set if hidden_set else None,
        split="val",
    )

    # Pass 2 (streaming): score /val batch-by-batch without keeping all val features in RAM.
    real_scorer = _StrataScoreAccumulator(
        hidden_words=hidden_set,
        checkpoint_saw_hidden_words=checkpoint_saw_hidden,
    )
    aux_ctc_scorer: _StrataScoreAccumulator | None = None
    val_aligned: list[NeuralTrial] = []
    val_span_sources: set[str] = set()
    token_strata = strata_info["token_strata"]
    word_stratum = strata_info["word_stratum"]

    for start in range(0, len(val_trials), eff_bs):
        batch_tr = val_trials[start : start + eff_bs]
        batch_feats, batch_ctc = _extract_batch(batch_tr)
        if batch_ctc is not None and aux_ctc_scorer is None:
            aux_ctc_scorer = _StrataScoreAccumulator(
                hidden_words=hidden_set,
                checkpoint_saw_hidden_words=checkpoint_saw_hidden,
            )
        for i, (tr, feat) in enumerate(zip(batch_tr, batch_feats, strict=True)):
            t_idx = start + i
            ctc_i = batch_ctc[i] if batch_ctc is not None else None
            tr_al, src = _resolve_trial_spans(tr, ctc_i)
            val_span_sources.add(src)
            if eval_clean_renders:
                val_aligned.append(tr_al)
            real_scorer.update_trial(tr_al, probe.predict(feat), token_strata[t_idx], word_stratum, g2p)
            if ctc_i is not None and aux_ctc_scorer is not None:
                ctc_preds = [id_to_piece[int(idx)] for idx in np.argmax(ctc_i, axis=1).tolist()]
                aux_ctc_scorer.update_trial(tr_al, ctc_preds, token_strata[t_idx], word_stratum, g2p)
        del batch_feats, batch_ctc

    if val_span_sources == {"provided"}:
        val_span_src = "provided"
    elif "phoneme_ctc_viterbi" in val_span_sources:
        val_span_src = "phoneme_ctc_viterbi"
    else:
        val_span_src = "uniform_fallback"

    real_metrics = real_scorer.finalize()

    result: dict[str, Any] = {
        "check": "adapter_ood",
        "split": "val",
        "adapter_tap": adapter_tap if model is not None else "custom_feature_fn",
        "probe_type": probe.probe_type,
        "probe_streaming_normal_eqs": bool(probe.probe_type == "ridge"),
        "probe_max_frames": int(probe_max_frames),
        "ridge_alpha": float(ridge_alpha),
        "n_probe_classes": len(probe.classes),
        "n_train_trials_total": len(train_trials),
        "n_train_trials_kept": len(train_kept),
        "n_train_trials_excluded_hidden": len(excluded_idx),
        "n_train_frames": n_train_frames_fit,
        "n_train_frames_seen": int(n_train_frames_seen),
        "n_val_trials": len(val_trials),
        "n_hidden_words": len(hidden_set),
        "checkpoint_saw_hidden_words": checkpoint_saw_hidden,
        "excluded_words_sha256": provenance["excluded_words_sha256"],
        "checkpoint_excluded_words_sha256": provenance["checkpoint_excluded_words_sha256"],
        "train_span_source": train_span_src,
        "val_span_source": val_span_src,
        "strata_counts": dict(strata_info["strata_counts"]),
        "real_val": real_metrics,
    }

    if aux_ctc_scorer is not None:
        result["aux_phoneme_ctc_val"] = aux_ctc_scorer.finalize()

    if eval_clean_renders:
        eff_dataset = _resolve_canonical_dataset(dataset, train_kept_aligned[0].spikes.shape[1])
        canonical_map = DayCanonicalMap.fit(
            train_kept_aligned,
            dataset=eff_dataset,
            split="train",
            rotation_mode=rotation_mode,
        )
        synth = CanonicalPhonemeSynth.fit(
            train_kept_aligned,
            canonical_map,
            split="train",
            excluded_words=hidden_set if hidden_set else None,
        )
        rng = np.random.default_rng(seed)
        available_days = set(canonical_map.days)
        clean_scorer = _StrataScoreAccumulator(
            hidden_words=hidden_set,
            checkpoint_saw_hidden_words=checkpoint_saw_hidden,
        )
        for start in range(0, len(val_aligned), eff_bs):
            batch_val = val_aligned[start : start + eff_bs]
            clean_batch: list[NeuralTrial] = []
            for tr in batch_val:
                target_day = tr.day if tr.day in available_days else canonical_map.ref_day
                phones = [sp.phone for sp in tr.spans]
                durs = [sp.duration for sp in tr.spans]
                clean_spikes, clean_spans = synth.synthesize(
                    phones,
                    target_day,
                    rng,
                    noise_mode="mean_only",
                    durations=durs,
                )
                clean_batch.append(
                    NeuralTrial(
                        spikes=clean_spikes,
                        day=target_day,
                        text=tr.text,
                        spans=tuple(clean_spans),
                        split="val",
                    )
                )
            clean_feats, _ = _extract_batch(clean_batch)
            for i, (tr_c, feat_c) in enumerate(zip(clean_batch, clean_feats, strict=True)):
                t_idx = start + i
                clean_scorer.update_trial(tr_c, probe.predict(feat_c), token_strata[t_idx], word_stratum, g2p)
            del clean_batch, clean_feats
        clean_metrics = clean_scorer.finalize()
        result["clean_renders_val"] = clean_metrics

        real_seen = real_metrics["seen"]["collapsed_per"]
        real_oov = real_metrics["oov_all"]["collapsed_per"]
        clean_seen = clean_metrics["seen"]["collapsed_per"]
        clean_oov = clean_metrics["oov_all"]["collapsed_per"]
        result["clean_render_gate_summary"] = {
            "real_oov_minus_seen_per_pp": (
                100.0 * (real_oov - real_seen)
                if real_oov is not None and real_seen is not None
                else None
            ),
            "clean_render_oov_minus_seen_per_pp": (
                100.0 * (clean_oov - clean_seen)
                if clean_oov is not None and clean_seen is not None
                else None
            ),
        }

    return result


# --------------------------------------------------------------------------- #
# Check 3: t12_overlap (Cross-Subject Real-Data Overlap Check)
# --------------------------------------------------------------------------- #

def _direction_overlap_report(
    src_name: str,
    dst_name: str,
    src_train_texts: Sequence[str],
    src_val_texts: Sequence[str],
    dst_train_texts: Sequence[str],
    g2p_word_fn: Callable[[str], Sequence[str]],
) -> dict[str, Any]:
    """Measure overlap of ``src`` unseen ``/val`` words and n-grams in ``dst`` ``/train``."""
    src_strata = partition_word_strata(src_train_texts, src_val_texts, g2p_word_fn, split="val")
    src_train_counts: Counter[str] = Counter(src_strata["train_word_counts"])
    src_train_diphones: Counter[tuple[str, str]] = Counter(src_strata["train_diphone_counts"])
    src_train_triphones: Counter[tuple[str, str, str]] = Counter(src_strata["train_triphone_counts"])

    dst_train_counts: Counter[str] = Counter()
    dst_train_diphones: Counter[tuple[str, str]] = Counter()
    dst_train_triphones: Counter[tuple[str, str, str]] = Counter()
    ngram_cache: dict[str, tuple[list[tuple[str, str]], list[tuple[str, str, str]]]] = {}

    def _ngrams(w: str):
        res = ngram_cache.get(w)
        if res is None:
            res = word_diphones_triphones(w, g2p_word_fn, include_word_boundaries=False)
            ngram_cache[w] = res
        return res

    for text in dst_train_texts:
        for w in normalize_words(text):
            dst_train_counts[w] += 1
            dp, tp = _ngrams(w)
            dst_train_diphones.update(dp)
            dst_train_triphones.update(tp)

    unseen_val_tokens = 0
    unseen_val_word_counts: Counter[str] = Counter()
    overlap_tokens_ge1 = 0
    overlap_tokens_ge5 = 0
    substrata_overlap: dict[str, dict[str, int]] = {
        "oov_seen_diphones": {"tokens": 0, "in_other_ge1": 0, "in_other_ge5": 0},
        "oov_unseen_diphones": {"tokens": 0, "in_other_ge1": 0, "in_other_ge5": 0},
    }

    # Diphone / triphone coverage under src_train alone, dst_train alone, and pooled.
    cov_counts = {
        "all_diphones_total": 0,
        "all_diphones_src": 0,
        "all_diphones_other": 0,
        "all_diphones_pooled": 0,
        "all_triphones_total": 0,
        "all_triphones_src": 0,
        "all_triphones_other": 0,
        "all_triphones_pooled": 0,
        "oov_diphones_total": 0,
        "oov_diphones_src": 0,
        "oov_diphones_other": 0,
        "oov_diphones_pooled": 0,
        "oov_triphones_total": 0,
        "oov_triphones_src": 0,
        "oov_triphones_other": 0,
        "oov_triphones_pooled": 0,
    }

    for text, row_strata in zip(src_val_texts, src_strata["token_strata"], strict=True):
        for w, st in zip(normalize_words(text), row_strata, strict=True):
            dp, tp = _ngrams(w)
            cov_counts["all_diphones_total"] += len(dp)
            cov_counts["all_diphones_src"] += sum(1 for d in dp if src_train_diphones[d] >= 1)
            cov_counts["all_diphones_other"] += sum(1 for d in dp if dst_train_diphones[d] >= 1)
            cov_counts["all_diphones_pooled"] += sum(
                1 for d in dp if (src_train_diphones[d] + dst_train_diphones[d]) >= 1
            )
            cov_counts["all_triphones_total"] += len(tp)
            cov_counts["all_triphones_src"] += sum(1 for t in tp if src_train_triphones[t] >= 1)
            cov_counts["all_triphones_other"] += sum(1 for t in tp if dst_train_triphones[t] >= 1)
            cov_counts["all_triphones_pooled"] += sum(
                1 for t in tp if (src_train_triphones[t] + dst_train_triphones[t]) >= 1
            )

            if src_train_counts[w] == 0:
                unseen_val_tokens += 1
                unseen_val_word_counts[w] += 1
                oc = dst_train_counts[w]
                if oc >= 1:
                    overlap_tokens_ge1 += 1
                if oc >= 5:
                    overlap_tokens_ge5 += 1
                if st in substrata_overlap:
                    substrata_overlap[st]["tokens"] += 1
                    if oc >= 1:
                        substrata_overlap[st]["in_other_ge1"] += 1
                    if oc >= 5:
                        substrata_overlap[st]["in_other_ge5"] += 1

                cov_counts["oov_diphones_total"] += len(dp)
                cov_counts["oov_diphones_src"] += sum(1 for d in dp if src_train_diphones[d] >= 1)
                cov_counts["oov_diphones_other"] += sum(1 for d in dp if dst_train_diphones[d] >= 1)
                cov_counts["oov_diphones_pooled"] += sum(
                    1 for d in dp if (src_train_diphones[d] + dst_train_diphones[d]) >= 1
                )
                cov_counts["oov_triphones_total"] += len(tp)
                cov_counts["oov_triphones_src"] += sum(1 for t in tp if src_train_triphones[t] >= 1)
                cov_counts["oov_triphones_other"] += sum(1 for t in tp if dst_train_triphones[t] >= 1)
                cov_counts["oov_triphones_pooled"] += sum(
                    1 for t in tp if (src_train_triphones[t] + dst_train_triphones[t]) >= 1
                )

    unseen_types = sorted(unseen_val_word_counts.keys())
    overlap_types_ge1 = [w for w in unseen_types if dst_train_counts[w] >= 1]
    overlap_types_ge5 = [w for w in unseen_types if dst_train_counts[w] >= 5]

    def _ratio(num: int, den: int) -> float:
        return float(num / den) if den > 0 else 0.0

    top_overlapping = sorted(
        (
            {
                "word": w,
                "src_val_count": int(unseen_val_word_counts[w]),
                "other_train_count": int(dst_train_counts[w]),
            }
            for w in overlap_types_ge1
        ),
        key=lambda r: (-r["src_val_count"], -r["other_train_count"], r["word"]),
    )[:30]

    return {
        "direction": f"{src_name}_unseen_val_in_{dst_name}_train",
        "total_val_tokens": int(src_strata["total_val_tokens"]),
        "unique_val_types": int(src_strata["unique_val_words"]),
        "strata_counts": dict(src_strata["strata_counts"]),
        "unseen_val_tokens": int(unseen_val_tokens),
        "unseen_val_types": int(len(unseen_types)),
        "overlap_tokens_ge1": int(overlap_tokens_ge1),
        "overlap_tokens_ge1_frac": _ratio(overlap_tokens_ge1, unseen_val_tokens),
        "overlap_tokens_ge5": int(overlap_tokens_ge5),
        "overlap_tokens_ge5_frac": _ratio(overlap_tokens_ge5, unseen_val_tokens),
        "overlap_types_ge1": int(len(overlap_types_ge1)),
        "overlap_types_ge1_frac": _ratio(len(overlap_types_ge1), len(unseen_types)),
        "overlap_types_ge5": int(len(overlap_types_ge5)),
        "overlap_types_ge5_frac": _ratio(len(overlap_types_ge5), len(unseen_types)),
        "by_oov_stratum": substrata_overlap,
        "ngram_coverage": {
            "val_all_diphones": {
                "total": cov_counts["all_diphones_total"],
                "src_train_frac": _ratio(cov_counts["all_diphones_src"], cov_counts["all_diphones_total"]),
                "other_train_frac": _ratio(cov_counts["all_diphones_other"], cov_counts["all_diphones_total"]),
                "pooled_train_frac": _ratio(cov_counts["all_diphones_pooled"], cov_counts["all_diphones_total"]),
            },
            "val_all_triphones": {
                "total": cov_counts["all_triphones_total"],
                "src_train_frac": _ratio(cov_counts["all_triphones_src"], cov_counts["all_triphones_total"]),
                "other_train_frac": _ratio(cov_counts["all_triphones_other"], cov_counts["all_triphones_total"]),
                "pooled_train_frac": _ratio(cov_counts["all_triphones_pooled"], cov_counts["all_triphones_total"]),
            },
            "val_oov_diphones": {
                "total": cov_counts["oov_diphones_total"],
                "src_train_frac": _ratio(cov_counts["oov_diphones_src"], cov_counts["oov_diphones_total"]),
                "other_train_frac": _ratio(cov_counts["oov_diphones_other"], cov_counts["oov_diphones_total"]),
                "pooled_train_frac": _ratio(cov_counts["oov_diphones_pooled"], cov_counts["oov_diphones_total"]),
            },
            "val_oov_triphones": {
                "total": cov_counts["oov_triphones_total"],
                "src_train_frac": _ratio(cov_counts["oov_triphones_src"], cov_counts["oov_triphones_total"]),
                "other_train_frac": _ratio(cov_counts["oov_triphones_other"], cov_counts["oov_triphones_total"]),
                "pooled_train_frac": _ratio(cov_counts["oov_triphones_pooled"], cov_counts["oov_triphones_total"]),
            },
        },
        "top_overlapping_unseen_words": top_overlapping,
    }


def run_t12_overlap(
    primary_cache: str | Path,
    other_cache: str | Path,
    *,
    g2p_word_fn: Callable[[str], Sequence[str]] | None = None,
    split: str = "val",
    allow_test: bool = False,
) -> dict[str, Any]:
    """Run Check 3 (``t12_overlap``): bidirectional unseen-word and n-gram overlap."""
    validate_val_only(split, allow_test=allow_test)
    g2p = default_g2p_word_fn() if g2p_word_fn is None else g2p_word_fn

    p_ds, _, p_train_rows, p_val_rows = load_cache_splits(primary_cache, load_spikes=False)
    o_ds, _, o_train_rows, o_val_rows = load_cache_splits(other_cache, load_spikes=False)

    p_train_texts = [r["text"] for r in p_train_rows]
    p_val_texts = [r["text"] for r in p_val_rows]
    o_train_texts = [r["text"] for r in o_train_rows]
    o_val_texts = [r["text"] for r in o_val_rows]

    fwd = _direction_overlap_report("primary", "other", p_train_texts, p_val_texts, o_train_texts, g2p)
    rev = _direction_overlap_report("other", "primary", o_train_texts, o_val_texts, p_train_texts, g2p)

    return {
        "check": "t12_overlap",
        "split": "val",
        "primary": {
            "path": str(primary_cache),
            "dataset": p_ds,
            "n_train_trials": len(p_train_texts),
            "n_val_trials": len(p_val_texts),
        },
        "other": {
            "path": str(other_cache),
            "dataset": o_ds,
            "n_train_trials": len(o_train_texts),
            "n_val_trials": len(o_val_texts),
        },
        "primary_unseen_val_in_other_train": fwd,
        "other_unseen_val_in_primary_train": rev,
    }


# --------------------------------------------------------------------------- #
# Check 4: enc_rescore (Encoding-Model N-Best Likelihood Rescoring)
# --------------------------------------------------------------------------- #

def _normalize_fold(raw_fold: Any) -> str | None:
    """Normalize explicit fold tags (0/1, even/odd, A/B) to ``'even'`` or ``'odd'``."""
    if raw_fold is None:
        return None
    if isinstance(raw_fold, bool):
        raise ValueError(f"Unsupported boolean fold value: {raw_fold!r}")
    if isinstance(raw_fold, (int, np.integer)):
        iv = int(raw_fold)
        if iv == 0:
            return "even"
        if iv == 1:
            return "odd"
        raise ValueError(f"Unsupported numeric fold={raw_fold!r}; expected 0 or 1")
    if isinstance(raw_fold, str):
        s = raw_fold.strip().lower()
        if s in ("0", "even", "a", "fold_a", "val-a"):
            return "even"
        if s in ("1", "odd", "b", "fold_b", "val-b"):
            return "odd"
        raise ValueError(f"Unsupported fold={raw_fold!r}; expected 0/1, even/odd, or A/B")
    raise ValueError(f"Unsupported fold type {type(raw_fold).__name__}: {raw_fold!r}")


def assign_within_day_parity_folds(
    val_trials_by_id: Mapping[int, NeuralTrial],
) -> dict[int, str]:
    """Assign leak-free within-day parity folds: group by day, sort by trial_id, pos_in_day % 2."""
    by_day: dict[int, list[int]] = defaultdict(list)
    for tid, tr in val_trials_by_id.items():
        by_day[int(tr.day)].append(int(tid))
    fold_by_tid: dict[int, str] = {}
    for day in sorted(by_day):
        for pos_in_day, tid in enumerate(sorted(by_day[day])):
            fold_by_tid[tid] = "even" if pos_in_day % 2 == 0 else "odd"
    return fold_by_tid


def _parse_candidate(raw: Mapping[str, Any], rank_idx: int) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected candidate dict at rank {rank_idx}, got {type(raw).__name__}")
    text = str(raw.get("text", raw.get("hypothesis", raw.get("hyp", ""))))
    score_val = None
    for key in ("score", "neural", "logp", "logprob"):
        if key in raw and isinstance(raw[key], (int, float)) and not isinstance(raw[key], bool):
            score_val = float(raw[key])
            break
    score = float(score_val) if score_val is not None else float(-rank_idx)
    return {"text": text, "score": score}


def _normalize_trial_row(raw: Mapping[str, Any], fallback_idx: int) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected per-trial dict at row {fallback_idx}, got {type(raw).__name__}")
    tid_raw = next(
        (raw[k] for k in ("trial_id", "trial", "idx", "id") if k in raw and raw[k] is not None),
        fallback_idx,
    )
    tid = int(tid_raw)
    ref = next(
        (str(raw[k]) for k in ("reference", "ref", "sentence") if k in raw and raw[k] is not None),
        "",
    )
    raw_hyps = next(
        (raw[k] for k in ("hypotheses", "hyps", "nbest", "candidates") if k in raw),
        None,
    )
    if not isinstance(raw_hyps, list) or not raw_hyps:
        raise ValueError(
            f"Trial {tid} is missing a non-empty per-trial hypothesis list "
            f"('hypotheses'/'hyps'/'nbest'/'candidates')"
        )
    hyps = [_parse_candidate(h, j) for j, h in enumerate(raw_hyps)]
    fold = _normalize_fold(raw.get("fold")) if "fold" in raw and raw["fold"] is not None else None
    return {
        "trial_id": tid,
        "reference": ref,
        "fold": fold,
        "hypotheses": hyps,
    }


def _extract_trial_list_from_obj(obj: Any) -> list[dict[str, Any]]:
    if isinstance(obj, list):
        if not obj:
            raise ValueError("N-best JSON list is empty")
        return [_normalize_trial_row(r, i) for i, r in enumerate(obj)]
    if isinstance(obj, dict):
        for key in ("trials", "rows", "items", "examples"):
            if key in obj and isinstance(obj[key], list):
                if not obj[key]:
                    raise ValueError(f"N-best JSON key {key!r} is an empty list")
                return [_normalize_trial_row(r, i) for i, r in enumerate(obj[key])]
    raise ValueError(
        "enc_rescore requires a per-trial N-best file (e.g., trials.jsonl from "
        "eval_ood_rerank_ilme_mbr.py, chunk_<ms>_<policy>.jsonl from "
        "eval_causal_streaming.py --save-nbest, or a JSON file with "
        "{'trials': [{'trial_id', 'reference', 'hypotheses': [...]}]}). "
        "Aggregated summary.json files lacking per-trial hypothesis lists are not supported."
    )


def load_nbest_hypotheses(path: str | Path) -> list[dict[str, Any]]:
    """Load per-trial N-best hypotheses from JSONL or JSON.

    Supported formats:
      - ``trials.jsonl`` written by ``eval_ood_rerank_ilme_mbr.py``
        (``{"trial", "day", "fold", "ref", "nbest": [{"text", "neural", ...}]}``)
      - ``chunk_<ms>_<policy>.jsonl`` written by ``eval_causal_streaming.py --save-nbest``
        (``{"trial_id", "day", "ref", "nbest": [{"text", "score", ...}]}``)
      - Generic JSON / JSONL with ``trial_id``/``idx``, ``reference``/``ref``, optional ``fold``,
        and ``hypotheses``/``hyps``/``nbest``/``candidates`` (list of ``{"text", "score"/"logp"}``).

    Rejects aggregated ``summary.json`` files lacking per-trial hypothesis lists.
    """
    p = Path(path)
    raw_text = p.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise ValueError(f"Empty n-best file: {p}")
    try:
        obj = json.loads(raw_text)
    except json.JSONDecodeError:
        rows = [
            _normalize_trial_row(json.loads(line), i)
            for i, line in enumerate(raw_text.splitlines())
            if line.strip()
        ]
    else:
        rows = _extract_trial_list_from_obj(obj)

    seen_tids: set[int] = set()
    for r in rows:
        tid = int(r["trial_id"])
        if tid in seen_tids:
            raise ValueError(f"Duplicate trial_id={tid} in n-best file {p}")
        seen_tids.add(tid)
    rows.sort(key=lambda r: r["trial_id"])
    return rows


def _score_predictions_stratified(
    refs: Sequence[str],
    hyps: Sequence[str],
    train_word_counts: Mapping[str, int],
    word_stratum: Mapping[str, str],
    *,
    hidden_words: set[str],
    checkpoint_saw_hidden_words: bool = False,
) -> dict[str, Any]:
    """Compute exact overall and frequency-stratified WER (unseen/rare/seen/OOV sub-strata)."""
    hidden_key = "hidden_but_seen_by_checkpoint" if checkpoint_saw_hidden_words else "hidden"
    groups = ["overall", "unseen", "rare", "seen", "oov_seen_diphones", "oov_unseen_diphones"]
    if hidden_words:
        groups.append(hidden_key)
    acc: dict[str, dict[str, int]] = {
        g: {"words": 0, "sub": 0, "del": 0, "ins": 0} for g in groups
    }

    def _word_groups(w: str) -> list[str]:
        tc = int(train_word_counts.get(w, 0))
        out = ["overall"]
        if tc == 0:
            out.append("unseen")
            st = word_stratum.get(w)
            if st in ("oov_seen_diphones", "oov_unseen_diphones"):
                out.append(st)
        elif tc <= 4:
            out.append("rare")
        else:
            out.append("seen")
        if hidden_words and w in hidden_words:
            out.append(hidden_key)
        return out

    for ref, hyp in zip(refs, hyps, strict=True):
        r_toks = normalize_words(ref)
        h_toks = normalize_words(hyp)
        for i, j in aligned_indices(r_toks, h_toks):
            if i is None:
                assert j is not None
                for g in _word_groups(h_toks[j]):
                    acc[g]["ins"] += 1
            elif j is None:
                for g in _word_groups(r_toks[i]):
                    acc[g]["words"] += 1
                    acc[g]["del"] += 1
            else:
                op = "ok" if r_toks[i] == h_toks[j] else "sub"
                for g in _word_groups(r_toks[i]):
                    acc[g]["words"] += 1
                    if op == "sub":
                        acc[g]["sub"] += 1

    out_metrics: dict[str, Any] = {}
    for g, c in acc.items():
        edits = c["sub"] + c["del"] + c["ins"]
        n = c["words"]
        out_metrics[g] = {
            "words": n,
            "substitutions": c["sub"],
            "deletions": c["del"],
            "insertions": c["ins"],
            "word_edits": edits,
            "wer": edits / n if n > 0 else None,
            "ref_word_error_rate": (c["sub"] + c["del"]) / n if n > 0 else None,
        }
    return out_metrics


def _paired_bootstrap_wer_delta(
    refs: Sequence[str],
    base_hyps: Sequence[str],
    new_hyps: Sequence[str],
    train_word_counts: Mapping[str, int],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired trial-level bootstrap 95% CI for ``rescored_wer - baseline_wer`` (overall & unseen)."""
    n = len(refs)
    if n == 0:
        return {"n_trials": 0, "n_bootstrap": int(n_bootstrap), "overall": None, "unseen": None}

    ov_words = np.zeros(n, dtype=np.int64)
    ov_base_e = np.zeros(n, dtype=np.int64)
    ov_new_e = np.zeros(n, dtype=np.int64)
    un_words = np.zeros(n, dtype=np.int64)
    un_base_e = np.zeros(n, dtype=np.int64)
    un_new_e = np.zeros(n, dtype=np.int64)

    for idx, (ref, bh, nh) in enumerate(zip(refs, base_hyps, new_hyps, strict=True)):
        be, rw = word_errors(ref, bh)
        ne, _ = word_errors(ref, nh)
        ov_words[idx] = rw
        ov_base_e[idx] = be
        ov_new_e[idx] = ne

        r_toks = normalize_words(ref)
        for hyp_str, target_arr in ((bh, un_base_e), (nh, un_new_e)):
            h_toks = normalize_words(hyp_str)
            e_un = 0
            w_un = 0
            for i, j in aligned_indices(r_toks, h_toks):
                if i is None:
                    assert j is not None
                    if int(train_word_counts.get(h_toks[j], 0)) == 0:
                        e_un += 1
                else:
                    if int(train_word_counts.get(r_toks[i], 0)) == 0:
                        w_un += 1
                        if j is None or r_toks[i] != h_toks[j]:
                            e_un += 1
            un_words[idx] = w_un
            target_arr[idx] = e_un

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(int(n_bootstrap), n))

    def _ci(words_arr: np.ndarray, base_arr: np.ndarray, new_arr: np.ndarray) -> dict[str, Any] | None:
        tot_w = int(words_arr.sum())
        if tot_w == 0:
            return None
        w_b = words_arr[draws].sum(axis=1)
        valid = w_b > 0
        if not np.any(valid):
            return None
        deltas = (new_arr[draws].sum(axis=1)[valid] - base_arr[draws].sum(axis=1)[valid]) / w_b[valid]
        point = float((new_arr.sum() - base_arr.sum()) / tot_w)
        lo, hi = np.quantile(deltas, [0.025, 0.975])
        return {
            "delta_convention": "rescored_minus_baseline (negative is better)",
            "point_delta_wer": point,
            "point_delta_wer_pp": 100.0 * point,
            "ci95_low_wer": float(lo),
            "ci95_high_wer": float(hi),
            "ci95_low_pp": float(100.0 * lo),
            "ci95_high_pp": float(100.0 * hi),
            "p_not_improved": float(np.mean(deltas >= 0.0)),
        }

    return {
        "n_trials": n,
        "n_bootstrap": int(n_bootstrap),
        "delta_convention": "rescored_minus_baseline (negative is better)",
        "overall": _ci(ov_words, ov_base_e, ov_new_e),
        "unseen": _ci(un_words, un_base_e, un_new_e),
    }


def _build_fold_alpha_grid(
    tune_rows: Sequence[Mapping[str, Any]],
    base_grid: Sequence[float],
) -> list[float]:
    """Combine fixed grid with fold-local scale-matched alphas (zero leakage from held-out fold)."""
    base_spans: list[float] = []
    enc_spans: list[float] = []
    for row in tune_rows:
        bs = [c["score"] for c in row["scored_candidates"]]
        es = [c["enc_ll"] for c in row["scored_candidates"]]
        if len(bs) >= 2:
            b_rng = max(bs) - min(bs)
            e_rng = max(es) - min(es)
            if b_rng > 1e-12 and e_rng > 1e-12:
                base_spans.append(b_rng)
                enc_spans.append(e_rng)

    grid = set(float(a) for a in base_grid)
    grid.add(0.0)
    if base_spans and enc_spans:
        scale = float(np.median(base_spans) / np.median(enc_spans))
        for mult in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0):
            val = scale * mult
            if math.isfinite(val) and val >= 0.0:
                grid.add(float(val))
    return sorted(grid)


def _select_candidate_for_alpha(candidates: Sequence[Mapping[str, Any]], alpha: float) -> Mapping[str, Any]:
    return max(
        enumerate(candidates),
        key=lambda ic: (float(ic[1]["score"]) + float(alpha) * float(ic[1]["enc_ll"]), -ic[0]),
    )[1]


def run_enc_rescore(
    train_trials: Sequence[NeuralTrial],
    val_trials_by_id: Mapping[int, NeuralTrial],
    nbest_rows: Sequence[Mapping[str, Any]],
    *,
    g2p_word_fn: Callable[[str], Sequence[str]] | None = None,
    excluded_words: Iterable[str] | None = None,
    checkpoint_dir: str | Path | None = None,
    nbest_path: str | Path | None = None,
    allow_checkpoint_seen_hidden: bool = False,
    max_train_trials: int = 0,
    rotation_mode: str = "identity",
    dataset: str | None = None,
    length_norm: bool = True,
    alignment_mode: str = "proportional",
    alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Check 4 (``enc_rescore``): encoding-model N-best rescoring with within-day parity CV."""
    if not train_trials:
        raise ValueError("enc_rescore requires non-empty train_trials")
    if not nbest_rows:
        raise ValueError("enc_rescore requires non-empty nbest_rows")

    if max_train_trials > 0:
        train_trials = list(train_trials[: int(max_train_trials)])

    g2p = default_g2p_word_fn() if g2p_word_fn is None else g2p_word_fn
    hidden_list = sorted({tok for w in (excluded_words or ()) for tok in normalize_words(w)})
    hidden_set = set(hidden_list)

    provenance = check_checkpoint_excluded_words(
        hidden_list,
        checkpoint_dir=checkpoint_dir,
        nbest_path=nbest_path,
        allow_checkpoint_seen_hidden=allow_checkpoint_seen_hidden,
    )
    checkpoint_saw_hidden = bool(provenance["checkpoint_saw_hidden_words"])

    for tr in train_trials:
        if tr.split != "train":
            raise ValueError(f"Non-train trial passed to enc_rescore train_trials: split={tr.split!r}")

    kept_idx, excluded_idx = filter_hidden_trials([tr.text for tr in train_trials], hidden_set)
    train_kept_raw = [train_trials[i] for i in kept_idx]
    if not train_kept_raw:
        raise ValueError("All training trials were excluded by excluded_words")

    # Ensure every training trial has spans for DayCanonicalMap + CanonicalPhonemeSynth.
    train_kept: list[NeuralTrial] = []
    for tr in train_kept_raw:
        if tr.spans:
            train_kept.append(tr)
        else:
            phones = sentence_to_phones(tr.text, g2p, include_sil=True)
            spans = uniform_spans_for_phones(phones, len(tr.spikes))
            train_kept.append(
                NeuralTrial(spikes=tr.spikes, day=tr.day, text=tr.text, spans=tuple(spans), split="train")
            )

    eff_dataset = _resolve_canonical_dataset(dataset, train_kept[0].spikes.shape[1])
    canonical_map = DayCanonicalMap.fit(
        train_kept,
        dataset=eff_dataset,
        split="train",
        rotation_mode=rotation_mode,
    )
    synth = CanonicalPhonemeSynth.fit(
        train_kept,
        canonical_map,
        split="train",
        excluded_words=hidden_set if hidden_set else None,
    )
    available_days = set(canonical_map.days)
    within_day_fold_by_tid = assign_within_day_parity_folds(val_trials_by_id)

    ordered_rows = sorted(nbest_rows, key=lambda r: int(r["trial_id"]))
    scored_rows: list[dict[str, Any]] = []
    unseen_day_fallbacks = 0
    explicit_fold_count = 0
    within_day_fold_count = 0

    for row in ordered_rows:
        tid = int(row["trial_id"])
        if tid not in val_trials_by_id:
            raise KeyError(f"N-best trial_id={tid} not found in /val cache")
        val_tr = val_trials_by_id[tid]
        if val_tr.split != "val":
            raise ValueError(f"Expected split='val' for trial {tid}, got {val_tr.split!r}")

        # Strict reference verification prevents silent trial_id misalignment.
        row_ref_norm = normalize(str(row.get("reference", "")))
        val_ref_norm = normalize(val_tr.text)
        if row_ref_norm != val_ref_norm:
            raise ValueError(
                f"Reference mismatch at trial_id={tid}: n-best normalized ref {row_ref_norm!r} "
                f"!= /val cache normalized ref {val_ref_norm!r}"
            )
        ref = val_tr.text

        raw_fold = row.get("fold")
        if raw_fold is not None:
            fold_name = _normalize_fold(raw_fold)
            assert fold_name is not None
            explicit_fold_count += 1
        else:
            fold_name = within_day_fold_by_tid[tid]
            within_day_fold_count += 1

        target_day = val_tr.day if val_tr.day in available_days else canonical_map.ref_day
        if val_tr.day not in available_days:
            unseen_day_fallbacks += 1
        n_frames = len(val_tr.spikes)

        scored_cands: list[dict[str, Any]] = []
        for cand in row["hypotheses"]:
            text = str(cand["text"])
            phones = sentence_to_phones(text, g2p, include_sil=True)
            raw_ll = synth.score_trial_loglik(
                val_tr.spikes, target_day, phones, alignment=alignment_mode
            )
            norm_ll = raw_ll / max(n_frames, 1)
            enc_ll = norm_ll if length_norm else raw_ll
            scored_cands.append(
                {
                    "text": text,
                    "score": float(cand["score"]),
                    "raw_enc_ll": float(raw_ll),
                    "norm_enc_ll": float(norm_ll),
                    "enc_ll": float(enc_ll),
                }
            )
        scored_rows.append(
            {
                "trial_id": tid,
                "fold": fold_name,
                "day": int(val_tr.day),
                "reference": ref,
                "scored_candidates": scored_cands,
            }
        )

    if explicit_fold_count == len(scored_rows):
        fold_source = "explicit_nbest_fold"
    elif within_day_fold_count == len(scored_rows):
        fold_source = "within_day_parity"
    else:
        fold_source = "mixed_explicit_and_within_day_parity"

    folds = {
        "even": [r for r in scored_rows if r["fold"] == "even"],
        "odd": [r for r in scored_rows if r["fold"] == "odd"],
    }
    if not folds["even"] or not folds["odd"]:
        raise ValueError("Parity-fold CV requires at least 2 validation trials (1 even, 1 odd)")

    cv_folds: dict[str, Any] = {}
    oof_hyp_by_tid: dict[int, str] = {}
    for tune_name, eval_name in (("even", "odd"), ("odd", "even")):
        tune_rows = folds[tune_name]
        eval_rows = folds[eval_name]
        grid = _build_fold_alpha_grid(tune_rows, alpha_grid)

        best_alpha = 0.0
        best_tune_edits: int | None = None
        for alpha in grid:
            tune_edits = sum(
                word_errors(r["reference"], _select_candidate_for_alpha(r["scored_candidates"], alpha)["text"])[0]
                for r in tune_rows
            )
            if best_tune_edits is None or tune_edits < best_tune_edits:
                best_tune_edits = tune_edits
                best_alpha = float(alpha)

        eval_edits = 0
        eval_words = 0
        for r in eval_rows:
            chosen = _select_candidate_for_alpha(r["scored_candidates"], best_alpha)
            oof_hyp_by_tid[r["trial_id"]] = str(chosen["text"])
            e, w = word_errors(r["reference"], chosen["text"])
            eval_edits += e
            eval_words += w

        tune_words = sum(len(normalize_words(r["reference"])) for r in tune_rows)
        cv_folds[f"tune_{tune_name}_eval_{eval_name}"] = {
            "selected_alpha": best_alpha,
            "tune_trials": len(tune_rows),
            "tune_word_edits": int(best_tune_edits or 0),
            "tune_wer": (best_tune_edits / tune_words) if tune_words > 0 and best_tune_edits is not None else None,
            "eval_trials": len(eval_rows),
            "eval_word_edits": int(eval_edits),
            "eval_wer": eval_edits / eval_words if eval_words > 0 else None,
        }

    refs = [r["reference"] for r in scored_rows]
    base_hyps = [
        max(enumerate(r["scored_candidates"]), key=lambda ic: (ic[1]["score"], -ic[0]))[1]["text"]
        for r in scored_rows
    ]
    rescored_hyps = [oof_hyp_by_tid[r["trial_id"]] for r in scored_rows]
    oracle_hyps = [
        min(
            enumerate(r["scored_candidates"]),
            key=lambda ic: (word_errors(r["reference"], ic[1]["text"])[0], -ic[1]["score"], ic[0]),
        )[1]["text"]
        for r in scored_rows
    ]

    strata_train_texts = (
        [tr.text for tr in train_trials] if checkpoint_saw_hidden else [tr.text for tr in train_kept]
    )
    strata_info = partition_word_strata(
        strata_train_texts,
        refs,
        g2p,
        hidden_words=hidden_set if hidden_set else None,
        split="val",
    )
    train_counts = strata_info["train_word_counts"]
    word_stratum = strata_info["word_stratum"]

    baseline_metrics = _score_predictions_stratified(
        refs,
        base_hyps,
        train_counts,
        word_stratum,
        hidden_words=hidden_set,
        checkpoint_saw_hidden_words=checkpoint_saw_hidden,
    )
    rescored_metrics = _score_predictions_stratified(
        refs,
        rescored_hyps,
        train_counts,
        word_stratum,
        hidden_words=hidden_set,
        checkpoint_saw_hidden_words=checkpoint_saw_hidden,
    )
    oracle_metrics = _score_predictions_stratified(
        refs,
        oracle_hyps,
        train_counts,
        word_stratum,
        hidden_words=hidden_set,
        checkpoint_saw_hidden_words=checkpoint_saw_hidden,
    )

    bootstrap = _paired_bootstrap_wer_delta(
        refs, base_hyps, rescored_hyps, train_counts, n_bootstrap=n_bootstrap, seed=seed
    )

    def _edit_delta(group: str) -> dict[str, Any]:
        b = baseline_metrics[group]
        r = rescored_metrics[group]
        o = oracle_metrics[group]
        return {
            "baseline_edits": b["word_edits"],
            "rescored_edits": r["word_edits"],
            "oracle_edits": o["word_edits"],
            "edit_delta": r["word_edits"] - b["word_edits"],
            "delta_wer_pp": (
                100.0 * (r["wer"] - b["wer"])
                if r["wer"] is not None and b["wer"] is not None
                else None
            ),
        }

    deltas: dict[str, Any] = {
        "overall": _edit_delta("overall"),
        "unseen": _edit_delta("unseen"),
        "rare": _edit_delta("rare"),
        "seen": _edit_delta("seen"),
    }
    if hidden_set:
        hkey = "hidden_but_seen_by_checkpoint" if checkpoint_saw_hidden else "hidden"
        deltas[hkey] = _edit_delta(hkey)

    return {
        "check": "enc_rescore",
        "split": "val",
        "length_norm": bool(length_norm),
        "alignment_mode": alignment_mode,
        "rotation_mode": rotation_mode,
        "fold_source": fold_source,
        "fold_counts": {"even": len(folds["even"]), "odd": len(folds["odd"])},
        "n_train_trials_total": len(train_trials),
        "n_train_trials_kept": len(train_kept),
        "n_train_trials_excluded_hidden": len(excluded_idx),
        "n_val_trials": len(scored_rows),
        "n_unseen_day_fallbacks": unseen_day_fallbacks,
        "checkpoint_saw_hidden_words": checkpoint_saw_hidden,
        "excluded_words_sha256": provenance["excluded_words_sha256"],
        "checkpoint_excluded_words_sha256": provenance["checkpoint_excluded_words_sha256"],
        "noise_source": synth.noise_source,
        "n_repeat_pairs": synth.n_repeat_pairs,
        "parity_cv": cv_folds,
        "baseline_top1": baseline_metrics,
        "rescored_oof": rescored_metrics,
        "candidate_oracle": oracle_metrics,
        "deltas": deltas,
        "paired_bootstrap_95ci": bootstrap,
    }


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--val-only",
        action="store_true",
        default=True,
        help="Strict validation-only mode (always enforced; /test is locked).",
    )
    p.add_argument(
        "--split",
        type=str,
        default="val",
        help="Evaluation split (only 'val' is allowed; 'test' is strictly refused).",
    )
    p.add_argument(
        "--checks",
        type=str,
        required=True,
        help=f"Comma-separated subset of {','.join(ALL_CHECKS)}.",
    )
    p.add_argument("--cache", type=Path, required=True, help="Primary T15/T12 HDF5 cache.")
    p.add_argument("--out", type=Path, required=True, help="Output JSON path.")
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device (cpu/mps/cuda).",
    )
    p.add_argument("--checkpoint-dir", type=Path, default=None, help="Frozen CausalFettuccineWhisper directory.")
    p.add_argument("--audio-rehearsal-cache", type=Path, default=None, help="Packed 80-bin Whisper mel HDF5 cache.")
    p.add_argument("--other-cache", type=Path, default=None, help="Secondary T12/T15 HDF5 cache for t12_overlap.")
    p.add_argument(
        "--nbest-json",
        type=Path,
        default=None,
        help=(
            "Per-trial N-best file for enc_rescore: trials.jsonl from eval_ood_rerank_ilme_mbr.py, "
            "chunk_<ms>_<policy>.jsonl from eval_causal_streaming.py --save-nbest, or a JSON file "
            "with {'trials': [{'trial_id', 'reference', 'hypotheses': [...]}]}. "
            "Do NOT pass aggregated summary.json files lacking per-trial hypotheses."
        ),
    )
    p.add_argument("--alignments", type=Path, default=None, help="Optional verified historical alignment .npz/.json.")
    p.add_argument("--exclude-words-file", type=Path, default=None, help="Optional hidden/excluded words file.")
    p.add_argument(
        "--allow-checkpoint-seen-hidden",
        action="store_true",
        default=False,
        help=(
            "Explicitly acknowledge that --checkpoint-dir (or --nbest-json source) lacks a matching "
            "excluded_words_sha256 in run.json and likely trained on hidden words; stratifies against "
            "full /train texts and reports 'hidden_but_seen_by_checkpoint' instead of OOV."
        ),
    )
    p.add_argument("--max-trials", type=int, default=0, help="Optional cap on /val trials (0 = all).")
    p.add_argument("--max-train-trials", type=int, default=0, help="Optional cap on /train trials (0 = all).")
    p.add_argument(
        "--probe-max-frames",
        type=int,
        default=200000,
        help=(
            "Max training frames kept in float32 reservoir for non-streaming probes (logistic); "
            "ridge uses O(D^2) streaming normal equations without concatenating frames."
        ),
    )
    p.add_argument(
        "--max-audio-trials",
        type=int,
        default=None,
        help=(
            "Cap on audio rehearsal utterances loaded for stem_gap "
            "(default: matches --max-trials when > 0, else 500; pass 0 for all)."
        ),
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed.")

    # Check-specific tuning knobs
    p.add_argument("--batch-size", type=int, default=4, help="Inference batch size.")
    p.add_argument("--adapter-tap", choices=("raw", "post_gelu", "encoder"), default="raw")
    p.add_argument("--probe-type", choices=("ridge", "logistic"), default="ridge")
    p.add_argument("--ridge-alpha", type=float, default=10.0)
    p.add_argument("--eval-clean-renders", action="store_true", help="Also score clean compositional renders in adapter_ood.")
    p.add_argument(
        "--rotation-mode",
        choices=("identity", "shrunk_procrustes", "span_procrustes"),
        default="identity",
        help="DayCanonicalMap rotation mode for enc_rescore and adapter_ood --eval-clean-renders.",
    )
    p.add_argument("--length-norm", dest="length_norm", action="store_true", default=True)
    p.add_argument("--no-length-norm", dest="length_norm", action="store_false")
    p.add_argument("--enc-alignment", choices=("proportional", "uniform"), default="proportional")
    p.add_argument("--n-bootstrap", type=int, default=2000)
    return p


def _build_neural_trials(
    rows: Sequence[Mapping[str, Any]],
    word_intervals: Mapping[int, list[tuple[int, int]] | None] | None,
    g2p_word_fn: Callable[[str], Sequence[str]],
) -> list[NeuralTrial]:
    trials: list[NeuralTrial] = []
    for r in rows:
        tid = int(r["trial_id"])
        spikes = np.asarray(r["spikes"], dtype=np.float32)
        spans: tuple[PhonemeSpan, ...] = ()
        if word_intervals is not None and tid in word_intervals:
            spans = tuple(spans_from_word_intervals(r["text"], word_intervals[tid], len(spikes), g2p_word_fn))
        trials.append(
            NeuralTrial(
                spikes=spikes,
                day=int(r["day"]),
                text=str(r["text"]),
                spans=spans,
                split=str(r["split"]),
            )
        )
    return trials


def run_cli(
    args: argparse.Namespace,
    *,
    g2p_word_fn: Callable[[str], Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Execute the requested checks and write JSON summary to ``args.out``."""
    validate_val_only(args.split, allow_test=bool(getattr(args, "allow_test", False)))

    checks = [c.strip() for c in str(args.checks).split(",") if c.strip()]
    if not checks:
        raise ValueError("--checks must name at least one check")
    unknown = [c for c in checks if c not in ALL_CHECKS]
    if unknown:
        raise ValueError(f"Unknown check(s) {unknown}; valid checks are {ALL_CHECKS}")

    g2p = default_g2p_word_fn() if g2p_word_fn is None else g2p_word_fn
    excluded_words = load_excluded_words(args.exclude_words_file)
    max_val = int(args.max_trials) if args.max_trials and int(args.max_trials) > 0 else 0
    max_train = int(args.max_train_trials) if args.max_train_trials and int(args.max_train_trials) > 0 else 0
    if args.max_audio_trials is None:
        max_audio = max_val if max_val > 0 else 500
    else:
        max_audio = max(0, int(args.max_audio_trials))

    # Fail fast on checkpoint hidden-word provenance before loading heavy caches or weights.
    if excluded_words and any(c in ("adapter_ood", "enc_rescore") for c in checks):
        check_checkpoint_excluded_words(
            excluded_words,
            checkpoint_dir=args.checkpoint_dir,
            nbest_path=args.nbest_json if "enc_rescore" in checks else None,
            allow_checkpoint_seen_hidden=bool(args.allow_checkpoint_seen_hidden),
        )

    need_train_spikes = any(c in ("adapter_ood", "enc_rescore") for c in checks)
    need_val_spikes = any(c in ("stem_gap", "adapter_ood", "enc_rescore") for c in checks)
    dataset = None
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    if need_train_spikes or need_val_spikes:
        dataset, _, train_rows, val_rows = load_cache_splits(
            args.cache,
            max_train=max_train,
            max_val=max_val,
            load_train_spikes=need_train_spikes,
            load_val_spikes=need_val_spikes,
        )

    align_map = load_word_alignments_npz(args.alignments) if args.alignments is not None else {}

    model: cw.CausalFettuccineWhisper | None = None
    need_model = any(c in ("stem_gap", "adapter_ood") for c in checks)
    if need_model:
        if args.checkpoint_dir is None:
            raise ValueError("--checkpoint-dir is required for stem_gap / adapter_ood")
        model, _ = load_causal_checkpoint(
            args.checkpoint_dir,
            device=args.device,
            audio_rehearsal=("stem_gap" in checks),
        )

    results: dict[str, Any] = {
        "split": "val",
        "cache": str(args.cache),
        "checks": checks,
        "seed": int(args.seed),
        "n_excluded_words": len(excluded_words),
        "max_trials": max_val,
        "max_train_trials": max_train,
        "max_audio_trials": max_audio,
        "probe_max_frames": int(args.probe_max_frames),
        "results": {},
    }

    if "stem_gap" in checks:
        if args.audio_rehearsal_cache is None:
            raise ValueError("--audio-rehearsal-cache is required for stem_gap")
        assert model is not None
        mels, _ = load_audio_rehearsal_mels(args.audio_rehearsal_cache, max_utterances=max_audio)
        neural_tensors = [torch.from_numpy(r["spikes"]) for r in val_rows]
        neural_days = [int(r["day"]) for r in val_rows]
        results["results"]["stem_gap"] = run_stem_gap(
            model,
            neural_tensors,
            mels,
            neural_days=neural_days,
            batch_size=args.batch_size,
            seed=args.seed,
        )

    if "adapter_ood" in checks:
        assert model is not None
        tr_trials = _build_neural_trials(train_rows, align_map.get("train"), g2p)
        va_trials = _build_neural_trials(val_rows, align_map.get("val"), g2p)
        results["results"]["adapter_ood"] = run_adapter_ood(
            tr_trials,
            va_trials,
            model=model,
            g2p_word_fn=g2p,
            excluded_words=excluded_words,
            checkpoint_dir=args.checkpoint_dir,
            allow_checkpoint_seen_hidden=bool(args.allow_checkpoint_seen_hidden),
            adapter_tap=args.adapter_tap,
            probe_type=args.probe_type,
            ridge_alpha=args.ridge_alpha,
            probe_max_frames=int(args.probe_max_frames),
            eval_clean_renders=bool(args.eval_clean_renders),
            rotation_mode=args.rotation_mode,
            dataset=dataset,
            batch_size=args.batch_size,
            seed=args.seed,
        )

    if "t12_overlap" in checks:
        if args.other_cache is None:
            raise ValueError("--other-cache is required for t12_overlap")
        results["results"]["t12_overlap"] = run_t12_overlap(
            args.cache,
            args.other_cache,
            g2p_word_fn=g2p,
            split=args.split,
        )

    if "enc_rescore" in checks:
        if args.nbest_json is None:
            raise ValueError("--nbest-json is required for enc_rescore")
        tr_trials = _build_neural_trials(train_rows, align_map.get("train"), g2p)
        va_trials = _build_neural_trials(val_rows, align_map.get("val"), g2p)
        va_by_id = {int(r["trial_id"]): tr for r, tr in zip(val_rows, va_trials, strict=True)}
        nbest_rows = load_nbest_hypotheses(args.nbest_json)
        if max_val > 0:
            nbest_rows = [r for r in nbest_rows if int(r["trial_id"]) in va_by_id]
        results["results"]["enc_rescore"] = run_enc_rescore(
            tr_trials,
            va_by_id,
            nbest_rows,
            g2p_word_fn=g2p,
            excluded_words=excluded_words,
            checkpoint_dir=args.checkpoint_dir,
            nbest_path=args.nbest_json,
            allow_checkpoint_seen_hidden=bool(args.allow_checkpoint_seen_hidden),
            rotation_mode=args.rotation_mode,
            dataset=dataset,
            length_norm=bool(args.length_norm),
            alignment_mode=args.enc_alignment,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    return results


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_cli(args)


if __name__ == "__main__":
    main()
