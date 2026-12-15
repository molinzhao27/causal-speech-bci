"""Compositional neural synthesis, physical-array day alignment, and lexical stratification.

Train-only / ``--val-only`` safe library supporting:
1. Word holdout selection, strict trial exclusion, and disjoint lexical/phonetic stratification.
2. Physical-array block-diagonal SO(g) day-canonical alignment (``DayCanonicalMap``).
3. 50 Hz phoneme-span extraction, variance-preserving cross-fading, and diphone concatenative
   synthesis (``DiphoneSpliceBank``).
4. Contextual phoneme-phase ridge encoding model, same-word same-day repeat noise covariance
   with AR(1) temporal structure, hybrid donor-residual synthesis, and exact Woodbury Gaussian
   encoding log-likelihood scoring (``CanonicalPhonemeSynth``).
5. Label-domain orthogonal synthetic corpus construction (``splice``, ``generator``,
   ``generator_hybrid``, ``deranged``) and compressed ``.npz`` bank I/O.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve, det as scipy_det

from .phoneme_frames import BLANK, ctc_viterbi, segment_labels
from .synthetic_latents import filter_external_sentences
from .textmetrics import normalize

# --------------------------------------------------------------------------- #
# Safety helpers & core data structures
# --------------------------------------------------------------------------- #

DEFAULT_STOPWORDS: frozenset[str] = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "can't", "cannot", "could",
    "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down",
    "during", "each", "few", "for", "from", "further", "had", "hadn't", "has",
    "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her",
    "here", "here's", "hers", "herself", "him", "himself", "his", "how", "how's",
    "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it",
    "it's", "its", "itself", "just", "let's", "me", "more", "most", "mustn't",
    "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only",
    "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own",
    "same", "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't",
    "so", "some", "such", "than", "that", "that's", "the", "their", "theirs",
    "them", "themselves", "then", "there", "there's", "these", "they", "they'd",
    "they'll", "they're", "they've", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "wasn't", "we", "we'd", "we'll",
    "we're", "we've", "were", "weren't", "what", "what's", "when", "when's",
    "where", "where's", "which", "while", "who", "who's", "whom", "why", "why's",
    "will", "with", "won't", "would", "wouldn't", "you", "you'd", "you'll",
    "you're", "you've", "your", "yours", "yourself", "yourselves",
})

SYNTH_ARMS: tuple[str, ...] = ("splice", "generator", "generator_hybrid", "deranged")
VALID_ROTATION_MODES: tuple[str, ...] = ("identity", "shrunk_procrustes", "span_procrustes")
BOS_TOKEN: str = "<BOS>"
EOS_TOKEN: str = "<EOS>"


def _check_split(split: str, *, allowed: tuple[str, ...] = ("train",)) -> str:
    if not isinstance(split, str):
        raise ValueError(f"Expected string split name, got {type(split).__name__}")
    norm = split.strip().lower()
    if norm == "test":
        raise ValueError("Test split is strictly forbidden (--val-only / train-only lock)")
    if norm not in allowed:
        raise ValueError(f"Split {split!r} not permitted here; allowed={allowed}")
    return norm


@dataclass(frozen=True)
class PhonemeSpan:
    """Half-open 50 Hz bin interval ``[start, end)`` for a single phoneme token."""

    phone: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"Invalid PhonemeSpan [{self.start}, {self.end}) for {self.phone!r}")

    @property
    def duration(self) -> int:
        return self.end - self.start

    @property
    def midpoint(self) -> int:
        return (self.start + self.end) // 2


@dataclass(frozen=True)
class NeuralTrial:
    """Aligned single-trial neural recording at 50 Hz."""

    spikes: np.ndarray
    day: int
    text: str = ""
    spans: tuple[PhonemeSpan, ...] = ()
    split: str = "train"


@dataclass(frozen=True)
class SyntheticRecord:
    """One synthesized trial with full provenance."""

    spikes: np.ndarray
    day: int
    text: str
    spike_source_text: str
    phone_ids: np.ndarray
    phones: tuple[str, ...]
    domain: str
    spans: tuple[PhonemeSpan, ...]


def _unpack_trial(trial: NeuralTrial | Mapping[str, Any]) -> tuple[np.ndarray, int, str, list[PhonemeSpan], str]:
    """Normalize either a ``NeuralTrial`` or a dict/object trial into canonical fields."""
    if isinstance(trial, Mapping):
        spikes = np.asarray(trial["spikes"], dtype=np.float32)
        day = int(trial["day"])
        text = str(trial.get("text", trial.get("sentence", "")))
        raw_spans = trial.get("spans", ())
        split = str(trial.get("split", "train"))
    else:
        spikes = np.asarray(trial.spikes, dtype=np.float32)
        day = int(trial.day)
        text = str(getattr(trial, "text", getattr(trial, "sentence", "")))
        raw_spans = getattr(trial, "spans", ())
        split = str(getattr(trial, "split", "train"))
    spans = [
        s if isinstance(s, PhonemeSpan) else PhonemeSpan(str(s[0]), int(s[1]), int(s[2]))
        for s in raw_spans
    ]
    if spikes.ndim != 2 or len(spikes) == 0:
        raise ValueError(f"Expected 2D non-empty spikes [T, C], got shape {spikes.shape}")
    if not np.isfinite(spikes).all():
        raise ValueError("Non-finite spike values encountered")
    return spikes, day, text, spans, split


def _validate_spans(spans: Sequence[PhonemeSpan], n_bins: int) -> None:
    prev_end = 0
    for s in spans:
        if s.start < prev_end or s.end > n_bins:
            raise ValueError(
                f"Spans must be monotonic, non-overlapping, and within [0, {n_bins}); "
                f"got {s} after end={prev_end}"
            )
        prev_end = s.end


def _normalize_word_set(words: Iterable[str] | None) -> set[str]:
    if words is None:
        return set()
    return {tok for w in words for tok in normalize_words(w)}


def _check_no_excluded_words(text: str, excluded: set[str]) -> None:
    if not excluded:
        return
    overlap = set(normalize_words(text)) & excluded
    if overlap:
        raise ValueError(
            f"Leakage guard triggered: trial text contains excluded word(s) {sorted(overlap)}"
        )


def _hidden_words_sha256(words: Iterable[str] | None) -> str:
    norm = sorted(_normalize_word_set(words))
    payload = json.dumps(norm, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# --------------------------------------------------------------------------- #
# 1. Word Holdout, Decontamination & Lexical/Phonetic Stratification
# --------------------------------------------------------------------------- #

def normalize_words(text: str) -> list[str]:
    """Return consistent lowercase normalized word tokens using ``textmetrics.normalize``."""
    norm = normalize(text)
    return norm.split() if norm else []


def word_diphones_triphones(
    word: str,
    g2p_word_fn: Callable[[str], Sequence[str]],
    *,
    include_word_boundaries: bool = False,
    boundary_token: str = "SIL",
) -> tuple[list[tuple[str, str]], list[tuple[str, str, str]]]:
    """Extract within-word diphones ``(p_i, p_{i+1})`` and triphones ``(p_{i-1}, p_i, p_{i+1})``.

    When ``include_word_boundaries=True``, pads the word phoneme sequence with ``boundary_token``
    on both sides before extracting pairs and triples.
    """
    tokens = normalize_words(word)
    if not tokens:
        return [], []
    w = tokens[0] if len(tokens) == 1 else " ".join(tokens)
    raw = g2p_word_fn(w)
    phones = [str(p) for p in raw if p and str(p) != boundary_token]
    if not phones:
        return [], []
    seq = [boundary_token, *phones, boundary_token] if include_word_boundaries else phones
    diphones = [(seq[i], seq[i + 1]) for i in range(len(seq) - 1)]
    triphones = [(seq[i - 1], seq[i], seq[i + 1]) for i in range(1, len(seq) - 1)]
    return diphones, triphones


def _word_phone_tuple(
    word: str,
    g2p_word_fn: Callable[[str], Sequence[str]],
    *,
    boundary_token: str = "SIL",
) -> tuple[str, ...]:
    tokens = normalize_words(word)
    if not tokens:
        return ()
    w = tokens[0] if len(tokens) == 1 else " ".join(tokens)
    raw = g2p_word_fn(w)
    return tuple(str(p) for p in raw if p and str(p) != boundary_token)


def expand_homophones(
    words: Iterable[str],
    vocab_words: Iterable[str],
    g2p_word_fn: Callable[[str], Sequence[str]],
) -> list[str]:
    """Expand ``words`` with every word in ``vocab_words`` sharing an identical pronunciation."""
    target = _normalize_word_set(words)
    if not target:
        return []
    target_prons = {
        pron for w in target if (pron := _word_phone_tuple(w, g2p_word_fn))
    }
    expanded = set(target)
    for w in _normalize_word_set(vocab_words):
        pron = _word_phone_tuple(w, g2p_word_fn)
        if pron and pron in target_prons:
            expanded.add(w)
    return sorted(expanded)


def hidden_phone_string_leakage_report(
    hidden_words: Iterable[str],
    kept_train_texts: Sequence[str],
    g2p_word_fn: Callable[[str], Sequence[str]],
) -> dict[str, Any]:
    """Report whether any hidden word's exact phoneme string still appears in kept training words."""
    hidden = sorted(_normalize_word_set(hidden_words))
    kept_vocab: set[str] = set()
    for text in kept_train_texts:
        kept_vocab.update(normalize_words(text))

    kept_by_pron: dict[tuple[str, ...], list[str]] = defaultdict(list)
    kept_prons: dict[str, tuple[str, ...]] = {}
    for kw in sorted(kept_vocab):
        pron = _word_phone_tuple(kw, g2p_word_fn)
        if pron:
            kept_by_pron[pron].append(kw)
            kept_prons[kw] = pron

    leaked_exact_words: list[str] = []
    leaked_homophones: dict[str, list[str]] = {}
    leaked_subsequence_words: dict[str, list[str]] = {}

    for hw in hidden:
        if hw in kept_vocab:
            leaked_exact_words.append(hw)
        hpron = _word_phone_tuple(hw, g2p_word_fn)
        if not hpron:
            continue
        homos = [kw for kw in kept_by_pron.get(hpron, []) if kw != hw]
        if homos:
            leaked_homophones[hw] = homos
        hlen = len(hpron)
        subs: list[str] = []
        for kw, kpron in kept_prons.items():
            if kw == hw or len(kpron) <= hlen:
                continue
            for i in range(len(kpron) - hlen + 1):
                if kpron[i : i + hlen] == hpron:
                    subs.append(kw)
                    break
        if subs:
            leaked_subsequence_words[hw] = subs

    return {
        "n_hidden_words": len(hidden),
        "n_leaked_exact": len(leaked_exact_words),
        "n_leaked_homophone_hidden_words": len(leaked_homophones),
        "has_phone_string_leakage": bool(leaked_exact_words or leaked_homophones),
        "leaked_exact_words": leaked_exact_words,
        "leaked_homophones": leaked_homophones,
        "leaked_subsequence_words": leaked_subsequence_words,
    }


def select_hidden_words(
    train_texts: Sequence[str],
    val_texts: Sequence[str],
    *,
    min_train_count: int = 5,
    max_train_count: int = 40,
    min_val_count: int = 1,
    max_words: int = 96,
    seed: int = 42,
    stopwords: set[str] | frozenset[str] | None = None,
    g2p_word_fn: Callable[[str], Sequence[str]] | None = None,
    split: str = "val",
) -> list[str]:
    """Deterministically select mid-frequency content words present in both train and val.

    When ``g2p_word_fn`` is provided, excludes any candidate word whose pronunciation collides
    with another distinct word present in ``train_texts`` (e.g., homophones like ``write``/``right``).
    """
    _check_split(split, allowed=("val",))
    if min_train_count < 1 or max_train_count < min_train_count:
        raise ValueError("Invalid train count bounds")
    if min_val_count < 1 or max_words < 0:
        raise ValueError("Invalid val count bound or max_words")

    stop = DEFAULT_STOPWORDS if stopwords is None else _normalize_word_set(stopwords)
    train_counts: Counter[str] = Counter()
    for text in train_texts:
        train_counts.update(normalize_words(text))
    val_counts: Counter[str] = Counter()
    for text in val_texts:
        val_counts.update(normalize_words(text))

    homophone_excluded: set[str] = set()
    if g2p_word_fn is not None:
        pron_to_words: dict[tuple[str, ...], set[str]] = defaultdict(set)
        for w in train_counts:
            pron = _word_phone_tuple(w, g2p_word_fn)
            if not pron:
                homophone_excluded.add(w)
            else:
                pron_to_words[pron].add(w)
        for words_with_pron in pron_to_words.values():
            if len(words_with_pron) > 1:
                homophone_excluded.update(words_with_pron)

    eligible = sorted(
        w
        for w, tc in train_counts.items()
        if w not in stop
        and w not in homophone_excluded
        and len(w) >= 2
        and min_train_count <= tc <= max_train_count
        and val_counts.get(w, 0) >= min_val_count
    )
    if max_words == 0 or not eligible:
        return []
    if len(eligible) <= max_words:
        return eligible
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(eligible), size=max_words, replace=False)
    return sorted(eligible[int(i)] for i in idx)


def filter_hidden_trials(
    texts: Sequence[str],
    hidden_words: Iterable[str],
) -> tuple[list[int], list[int]]:
    """Split trial indices into ``(kept_indices, excluded_indices)``.

    Any trial containing any normalized word in ``hidden_words`` is strictly excluded.
    """
    hidden = _normalize_word_set(hidden_words)
    kept: list[int] = []
    excluded: list[int] = []
    for i, text in enumerate(texts):
        if hidden and (set(normalize_words(text)) & hidden):
            excluded.append(i)
        else:
            kept.append(i)
    return kept, excluded


def partition_word_strata(
    train_texts: Sequence[str],
    val_texts: Sequence[str],
    g2p_word_fn: Callable[[str], Sequence[str]],
    *,
    hidden_words: Iterable[str] | None = None,
    seen_min_count: int = 5,
    rare_max_count: int = 4,
    rare_diphone_thresh: int = 5,
    split: str = "val",
) -> dict[str, Any]:
    """Partition every normalized ``/val`` word occurrence into disjoint lexical/phonetic strata.

    Disjoint primary strata (sum exactly to ``total_val_tokens``):
    - ``seen``: ``train_count >= seen_min_count`` (default 5)
    - ``rare``: ``1 <= train_count <= rare_max_count`` (default 4)
    - ``oov_seen_diphones``: ``train_count == 0`` and every within-word diphone has
      ``train_diphone_count >= 1``
    - ``oov_unseen_diphones``: ``train_count == 0`` and at least one within-word diphone has
      ``train_diphone_count == 0``

    Secondary diagnostic breakdowns (also returned):
    - ``oov_rare_transitions`` (``train_count == 0`` and any diphone ``< rare_diphone_thresh``)
      vs ``oov_common_diphones`` (all diphones ``>= rare_diphone_thresh``)
    - ``oov_triphone_covered`` vs ``oov_triphone_unseen``
    - ``hidden`` (if ``hidden_words`` is supplied)
    - Pooled diphone and triphone coverage fractions across OOV and all val tokens.
    """
    _check_split(split, allowed=("val",))
    if rare_diphone_thresh < 1:
        raise ValueError("rare_diphone_thresh must be >= 1")
    if rare_max_count < 1 or seen_min_count != rare_max_count + 1:
        raise ValueError(
            f"Require rare_max_count >= 1 and seen_min_count == rare_max_count + 1 for a disjoint partition; "
            f"got seen_min_count={seen_min_count}, rare_max_count={rare_max_count}"
        )

    phone_cache: dict[str, tuple[list[tuple[str, str]], list[tuple[str, str, str]]]] = {}

    def _word_ngrams(w: str) -> tuple[list[tuple[str, str]], list[tuple[str, str, str]]]:
        res = phone_cache.get(w)
        if res is None:
            res = word_diphones_triphones(w, g2p_word_fn, include_word_boundaries=False)
            phone_cache[w] = res
        return res

    train_word_counts: Counter[str] = Counter()
    train_diphone_counts: Counter[tuple[str, str]] = Counter()
    train_triphone_counts: Counter[tuple[str, str, str]] = Counter()

    for text in train_texts:
        for w in normalize_words(text):
            train_word_counts[w] += 1
            diphones, triphones = _word_ngrams(w)
            train_diphone_counts.update(diphones)
            train_triphone_counts.update(triphones)

    hidden_set = _normalize_word_set(hidden_words)
    strata_counts: dict[str, int] = {
        "seen": 0,
        "rare": 0,
        "oov_seen_diphones": 0,
        "oov_unseen_diphones": 0,
    }
    oov_rare_transitions_tokens = 0
    oov_common_diphones_tokens = 0
    oov_triphone_covered_tokens = 0
    oov_triphone_unseen_tokens = 0
    hidden_tokens = 0

    total_val_tokens = 0
    total_oov_tokens = 0
    oov_diphones_total = 0
    oov_diphones_covered = 0
    oov_triphones_total = 0
    oov_triphones_covered = 0
    val_diphones_total = 0
    val_diphones_covered = 0
    val_triphones_total = 0
    val_triphones_covered = 0

    word_stratum: dict[str, str] = {}
    token_strata: list[list[str]] = []
    unique_val_words: set[str] = set()
    unique_oov_words: set[str] = set()
    unique_hidden_words: set[str] = set()

    for text in val_texts:
        row_strata: list[str] = []
        for w in normalize_words(text):
            total_val_tokens += 1
            unique_val_words.add(w)
            diphones, triphones = _word_ngrams(w)
            val_diphones_total += len(diphones)
            val_diphones_covered += sum(1 for dp in diphones if train_diphone_counts[dp] >= 1)
            val_triphones_total += len(triphones)
            val_triphones_covered += sum(1 for tp in triphones if train_triphone_counts[tp] >= 1)

            if w in hidden_set:
                hidden_tokens += 1
                unique_hidden_words.add(w)

            tc = train_word_counts[w]
            if tc >= seen_min_count:
                st = "seen"
            elif tc >= 1:
                st = "rare"
            else:
                total_oov_tokens += 1
                unique_oov_words.add(w)
                oov_diphones_total += len(diphones)
                oov_diphones_covered += sum(1 for dp in diphones if train_diphone_counts[dp] >= 1)
                oov_triphones_total += len(triphones)
                oov_triphones_covered += sum(1 for tp in triphones if train_triphone_counts[tp] >= 1)

                all_diphones_seen = all(train_diphone_counts[dp] >= 1 for dp in diphones)
                st = "oov_seen_diphones" if all_diphones_seen else "oov_unseen_diphones"

                if all(train_diphone_counts[dp] >= rare_diphone_thresh for dp in diphones):
                    oov_common_diphones_tokens += 1
                else:
                    oov_rare_transitions_tokens += 1

                if all(train_triphone_counts[tp] >= 1 for tp in triphones):
                    oov_triphone_covered_tokens += 1
                else:
                    oov_triphone_unseen_tokens += 1

            strata_counts[st] += 1
            word_stratum[w] = st
            row_strata.append(st)
        token_strata.append(row_strata)

    denom_val = max(total_val_tokens, 1)
    strata_fractions = {k: v / denom_val for k, v in strata_counts.items()}

    return {
        "seen_min_count": int(seen_min_count),
        "rare_max_count": int(rare_max_count),
        "total_val_tokens": total_val_tokens,
        "unique_val_words": len(unique_val_words),
        "strata_counts": strata_counts,
        "strata_fractions": strata_fractions,
        "total_oov_tokens": total_oov_tokens,
        "unique_oov_words": len(unique_oov_words),
        "oov_rare_transitions_tokens": oov_rare_transitions_tokens,
        "oov_common_diphones_tokens": oov_common_diphones_tokens,
        "oov_triphone_covered_tokens": oov_triphone_covered_tokens,
        "oov_triphone_unseen_tokens": oov_triphone_unseen_tokens,
        "hidden_tokens": hidden_tokens,
        "unique_hidden_words": len(unique_hidden_words),
        "pooled_oov_diphone_coverage": (
            oov_diphones_covered / oov_diphones_total if oov_diphones_total > 0 else 1.0
        ),
        "pooled_oov_triphone_coverage": (
            oov_triphones_covered / oov_triphones_total if oov_triphones_total > 0 else 1.0
        ),
        "pooled_val_diphone_coverage": (
            val_diphones_covered / val_diphones_total if val_diphones_total > 0 else 1.0
        ),
        "pooled_val_triphone_coverage": (
            val_triphones_covered / val_triphones_total if val_triphones_total > 0 else 1.0
        ),
        "word_stratum": word_stratum,
        "token_strata": token_strata,
        "train_word_counts": dict(train_word_counts),
        "train_diphone_counts": dict(train_diphone_counts),
        "train_triphone_counts": dict(train_triphone_counts),
    }


# --------------------------------------------------------------------------- #
# 2. Physical-Array Day-Canonical Alignment (DayCanonicalMap)
# --------------------------------------------------------------------------- #

def resolve_array_channel_groups(
    in_channels: int,
    *,
    dataset: str | None = None,
    groups: Sequence[Sequence[int]] | None = None,
) -> list[np.ndarray]:
    """Resolve physical Utah-array channel groups (TX + SBP paired per 64-electrode array).

    - T15 (``brandman_2024_text`` / 512 ch): 4 x 128 arrays via ``fettuccine_whisper.array_channel_groups``.
    - T12 (``willett_2023_text`` / 256 ch): 2 x 128 arrays (6v superior 32..95, inferior 0..31+96..127).
    - Small synthetic ``in_channels`` not divisible by 128: single-group fallback ``[0..C-1]``.
    """
    if in_channels <= 0:
        raise ValueError(f"in_channels must be positive, got {in_channels}")

    if groups is not None:
        parsed = [np.asarray(g, dtype=np.int64) for g in groups]
        if not parsed or any(g.ndim != 1 or len(g) == 0 for g in parsed):
            raise ValueError("Each channel group must be a non-empty 1D index sequence")
        flat = np.concatenate(parsed)
        if len(flat) != in_channels or not np.array_equal(np.sort(flat), np.arange(in_channels)):
            raise ValueError(f"Channel groups must partition 0..{in_channels - 1} exactly")
        return parsed

    ds = dataset.lower() if isinstance(dataset, str) else None
    if ds in ("t15", "brandman_2024_text"):
        if in_channels != 512:
            raise ValueError(f"T15 dataset expects 512 channels, got {in_channels}")
    elif ds in ("t12", "willett_2023_text"):
        if in_channels != 256:
            raise ValueError(f"T12 dataset expects 256 channels, got {in_channels}")
    elif ds is not None:
        raise ValueError(f"Unknown dataset {dataset!r}")

    if in_channels % 128 == 0:
        from .fettuccine_whisper import array_channel_groups

        tensor_groups = array_channel_groups(in_channels).cpu().numpy().astype(np.int64)
        return [tensor_groups[b].copy() for b in range(tensor_groups.shape[0])]

    return [np.arange(in_channels, dtype=np.int64)]


def _normalize_rotation_mode(rotation_mode: str) -> str:
    if not isinstance(rotation_mode, str):
        raise ValueError(f"Expected string rotation_mode, got {type(rotation_mode).__name__}")
    mode = rotation_mode.strip().lower()
    if mode == "procrustes":
        mode = "shrunk_procrustes"
    if mode not in VALID_ROTATION_MODES:
        raise ValueError(
            f"Unsupported rotation_mode={rotation_mode!r}; expected one of {VALID_ROTATION_MODES} (or 'procrustes')"
        )
    return mode


def _procrustes_so_shrunk(src: np.ndarray, tgt: np.ndarray, *, shrinkage: float = 0.25) -> np.ndarray:
    """Shrinkage-regularized orthogonal Procrustes in SO(g): shrinks cross-covariance toward I_g."""
    m = src.T @ tgt
    g = m.shape[0]
    reg_scale = float(shrinkage) * (max(float(np.trace(m)), 1e-6) / float(g))
    m_reg = m + reg_scale * np.eye(g, dtype=np.float64)
    u, _, vt = np.linalg.svd(m_reg, full_matrices=True)
    r = u @ vt
    if float(scipy_det(r)) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def _span_procrustes_so(src: np.ndarray, tgt: np.ndarray, *, rtol: float = 1e-6) -> np.ndarray:
    """Solve SO(k) Procrustes strictly on the active rank-k centroid span; I_{g-k} on complement."""
    g = src.shape[1]
    stacked = np.vstack([src, tgt])
    _, s, vt = np.linalg.svd(stacked, full_matrices=False)
    if len(s) == 0 or s[0] <= 0.0:
        return np.eye(g, dtype=np.float64)
    k = int(np.sum(s > (rtol * s[0])))
    if k <= 1:
        return np.eye(g, dtype=np.float64)
    q = vt[:k].T  # [g, k] orthonormal basis of active centroid subspace
    src_sub = src @ q
    tgt_sub = tgt @ q
    m_sub = src_sub.T @ tgt_sub
    m_scale = max(float(np.linalg.norm(m_sub, ord="fro")), 1e-6)
    m_sub_reg = m_sub + (1e-12 * m_scale / float(k)) * np.eye(k, dtype=np.float64)
    u, _, vt_m = np.linalg.svd(m_sub_reg, full_matrices=True)
    r_sub = u @ vt_m
    if float(scipy_det(r_sub)) < 0.0:
        u[:, -1] *= -1.0
        r_sub = u @ vt_m
    return np.eye(g, dtype=np.float64) + q @ (r_sub - np.eye(k, dtype=np.float64)) @ q.T


def _pca_basis_so(cov_src: np.ndarray, cov_tgt: np.ndarray) -> np.ndarray:
    """Align covariance eigenbases in SO(d) when shared phoneme centroids are unavailable."""
    _, q_src = np.linalg.eigh(cov_src)
    _, q_tgt = np.linalg.eigh(cov_tgt)
    # Sort descending by eigenvalue so the last column is the smallest-variance mode.
    q_src = q_src[:, ::-1]
    q_tgt = q_tgt[:, ::-1]
    dots = np.sum(q_src * q_tgt, axis=0)
    signs = np.where(dots >= 0.0, 1.0, -1.0)
    r = (q_src * signs[None, :]) @ q_tgt.T
    if float(scipy_det(r)) < 0.0:
        signs[-1] *= -1.0
        r = (q_src * signs[None, :]) @ q_tgt.T
    return r


class DayCanonicalMap:
    """Invertible per-day standardization + optional physical-array block-diagonal SO(g) alignment."""

    def __init__(
        self,
        in_channels: int,
        groups: Sequence[np.ndarray],
        ref_day: int,
        means: dict[int, np.ndarray],
        stds: dict[int, np.ndarray],
        rotations: dict[int, list[np.ndarray]],
        alignment_mode: dict[int, str] | None = None,
        rotation_mode: str = "identity",
        day_trial_counts: dict[int, int] | None = None,
    ) -> None:
        self.in_channels = int(in_channels)
        self.groups = [np.asarray(g, dtype=np.int64) for g in groups]
        self.ref_day = int(ref_day)
        self.means = {int(d): np.asarray(v, dtype=np.float64) for d, v in means.items()}
        self.stds = {int(d): np.asarray(v, dtype=np.float64) for d, v in stds.items()}
        self.rotations = {
            int(d): [np.asarray(b, dtype=np.float64) for b in blocks]
            for d, blocks in rotations.items()
        }
        self.alignment_mode = dict(alignment_mode or {})
        self.rotation_mode = _normalize_rotation_mode(rotation_mode)
        self.day_trial_counts = {int(d): int(c) for d, c in (day_trial_counts or {}).items()}

    @property
    def days(self) -> list[int]:
        return sorted(self.means.keys())

    @classmethod
    def fit(
        cls,
        trials: Sequence[NeuralTrial | Mapping[str, Any]],
        *,
        dataset: str | None = None,
        groups: Sequence[Sequence[int]] | None = None,
        split: str = "train",
        ref_day: int | str = "max_frames",
        min_std: float = 1e-4,
        rotation_mode: str = "identity",
        shrinkage: float = 0.25,
    ) -> DayCanonicalMap:
        """Fit per-day mean/std and optional physical-array block-diagonal SO(g) maps (streaming)."""
        _check_split(split, allowed=("train",))
        if min_std <= 0:
            raise ValueError("min_std must be > 0")
        if shrinkage < 0.0:
            raise ValueError("shrinkage must be >= 0")
        rot_mode = _normalize_rotation_mode(rotation_mode)
        if rot_mode != "identity" and not isinstance(trials, Sequence):
            trials = list(trials)
        if not trials:
            raise ValueError("Cannot fit DayCanonicalMap on empty trial sequence")

        # Pass 1 (streaming): per-day mean, std, frame counts, trial counts — never copy all trials.
        in_channels: int | None = None
        sum_by_day: dict[int, np.ndarray] = {}
        sq_by_day: dict[int, np.ndarray] = {}
        cnt_by_day: dict[int, int] = defaultdict(int)
        trial_cnt_by_day: dict[int, int] = defaultdict(int)

        for tr in trials:
            spikes, day, _, spans, tr_split = _unpack_trial(tr)
            _check_split(tr_split, allowed=("train",))
            if in_channels is None:
                in_channels = spikes.shape[1]
            elif spikes.shape[1] != in_channels:
                raise ValueError(f"Inconsistent channel count: {spikes.shape[1]} vs {in_channels}")
            if spans:
                _validate_spans(spans, len(spikes))

            x64 = spikes.astype(np.float64, copy=False)
            if day not in sum_by_day:
                sum_by_day[day] = np.zeros(in_channels, dtype=np.float64)
                sq_by_day[day] = np.zeros(in_channels, dtype=np.float64)
            sum_by_day[day] += x64.sum(axis=0)
            sq_by_day[day] += np.square(x64).sum(axis=0)
            cnt_by_day[day] += len(x64)
            trial_cnt_by_day[day] += 1

        if in_channels is None:
            raise ValueError("Cannot fit DayCanonicalMap on empty trial sequence")

        chan_groups = resolve_array_channel_groups(in_channels, dataset=dataset, groups=groups)

        means: dict[int, np.ndarray] = {}
        stds: dict[int, np.ndarray] = {}
        for day, n in cnt_by_day.items():
            mu = sum_by_day[day] / n
            var = np.maximum(sq_by_day[day] / n - mu * mu, 0.0)
            means[day] = mu
            stds[day] = np.maximum(np.sqrt(var), float(min_std))

        # Select reference day.
        if isinstance(ref_day, (int, np.integer)):
            chosen_ref = int(ref_day)
            if chosen_ref not in means:
                raise ValueError(f"Requested ref_day={chosen_ref} not present in training days")
            use_pooled = False
        elif ref_day == "max_frames":
            chosen_ref = min(cnt_by_day.keys(), key=lambda d: (-cnt_by_day[d], d))
            use_pooled = False
        elif ref_day == "pooled":
            chosen_ref = min(cnt_by_day.keys(), key=lambda d: (-cnt_by_day[d], d))
            use_pooled = True
        else:
            raise ValueError(f"Unsupported ref_day={ref_day!r}; use 'max_frames', 'pooled', or int")

        rotations: dict[int, list[np.ndarray]] = {}
        alignment_mode: dict[int, str] = {}

        if rot_mode == "identity":
            for day in sorted(means):
                rotations[day] = [np.eye(len(g), dtype=np.float64) for g in chan_groups]
                alignment_mode[day] = "reference" if (not use_pooled and day == chosen_ref) else "identity"
            return cls(
                in_channels=in_channels,
                groups=chan_groups,
                ref_day=chosen_ref,
                means=means,
                stds=stds,
                rotations=rotations,
                alignment_mode=alignment_mode,
                rotation_mode=rot_mode,
                day_trial_counts=dict(trial_cnt_by_day),
            )

        # Pass 2 (streaming): standardized per-day phoneme centroids and block covariances.
        phone_sum: dict[int, dict[str, np.ndarray]] = defaultdict(dict)
        phone_cnt: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        block_cov_sum: dict[int, list[np.ndarray]] = {
            d: [np.zeros((len(g), len(g)), dtype=np.float64) for g in chan_groups]
            for d in means
        }

        for tr in trials:
            spikes, day, _, spans, _ = _unpack_trial(tr)
            z = (spikes.astype(np.float64, copy=False) - means[day]) / stds[day]
            for b, idx in enumerate(chan_groups):
                zb = z[:, idx]
                block_cov_sum[day][b] += zb.T @ zb
            for sp in spans:
                seg = z[sp.start:sp.end]
                if sp.phone not in phone_sum[day]:
                    phone_sum[day][sp.phone] = seg.sum(axis=0)
                else:
                    phone_sum[day][sp.phone] += seg.sum(axis=0)
                phone_cnt[day][sp.phone] += len(seg)

        centroids: dict[int, dict[str, np.ndarray]] = {
            d: {p: phone_sum[d][p] / phone_cnt[d][p] for p in phone_sum[d] if phone_cnt[d][p] > 0}
            for d in means
        }
        block_covs: dict[int, list[np.ndarray]] = {
            d: [block_cov_sum[d][b] / max(cnt_by_day[d], 1) for b in range(len(chan_groups))]
            for d in means
        }

        if use_pooled:
            pooled_sum: dict[str, np.ndarray] = {}
            pooled_cnt: dict[str, int] = defaultdict(int)
            for d in means:
                for p, c in centroids[d].items():
                    pooled_sum[p] = pooled_sum[p] + c if p in pooled_sum else c.copy()
                    pooled_cnt[p] += 1
            ref_centroids = {p: pooled_sum[p] / pooled_cnt[p] for p in pooled_sum}
            ref_covs = [
                sum(block_covs[d][b] for d in means) / len(means)
                for b in range(len(chan_groups))
            ]
        else:
            ref_centroids = centroids[chosen_ref]
            ref_covs = block_covs[chosen_ref]

        for day in sorted(means):
            if not use_pooled and day == chosen_ref:
                rotations[day] = [np.eye(len(g), dtype=np.float64) for g in chan_groups]
                alignment_mode[day] = "reference"
                continue

            shared_phones = sorted(set(centroids[day].keys()) & set(ref_centroids.keys()))
            if len(shared_phones) >= 2:
                src_mat = np.stack([centroids[day][p] for p in shared_phones], axis=0)
                tgt_mat = np.stack([ref_centroids[p] for p in shared_phones], axis=0)
                # Center across shared phones to focus Procrustes on relative phonetic geometry.
                src_mat = src_mat - src_mat.mean(axis=0, keepdims=True)
                tgt_mat = tgt_mat - tgt_mat.mean(axis=0, keepdims=True)
                if rot_mode == "shrunk_procrustes":
                    day_blocks = [
                        _procrustes_so_shrunk(src_mat[:, idx], tgt_mat[:, idx], shrinkage=shrinkage)
                        for idx in chan_groups
                    ]
                else:
                    day_blocks = [
                        _span_procrustes_so(src_mat[:, idx], tgt_mat[:, idx])
                        for idx in chan_groups
                    ]
                rotations[day] = day_blocks
                alignment_mode[day] = rot_mode
            else:
                day_blocks = [
                    _pca_basis_so(block_covs[day][b], ref_covs[b])
                    for b in range(len(chan_groups))
                ]
                rotations[day] = day_blocks
                alignment_mode[day] = "pca_covariance"

        return cls(
            in_channels=in_channels,
            groups=chan_groups,
            ref_day=chosen_ref,
            means=means,
            stds=stds,
            rotations=rotations,
            alignment_mode=alignment_mode,
            rotation_mode=rot_mode,
            day_trial_counts=dict(trial_cnt_by_day),
        )

    def _require_day(self, day: int) -> int:
        d = int(day)
        if d not in self.means:
            raise KeyError(f"Day {d} not fitted in DayCanonicalMap (available: {self.days})")
        return d

    def to_canonical(self, x: np.ndarray, day: int) -> np.ndarray:
        """Map day-space spikes ``[..., C]`` into canonical standardized/rotated coordinates."""
        d = self._require_day(day)
        arr = np.asarray(x)
        if arr.shape[-1] != self.in_channels:
            raise ValueError(f"Expected last dim {self.in_channels}, got {arr.shape[-1]}")
        z = (arr.astype(np.float64, copy=False) - self.means[d]) / self.stds[d]
        out = np.empty_like(z)
        for idx, r_b in zip(self.groups, self.rotations[d], strict=True):
            out[..., idx] = z[..., idx] @ r_b
        return out.astype(arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float32, copy=False)

    def from_canonical(self, x_can: np.ndarray, day: int) -> np.ndarray:
        """Exact inverse mapping from canonical coordinates back to day ``day``."""
        d = self._require_day(day)
        arr = np.asarray(x_can)
        if arr.shape[-1] != self.in_channels:
            raise ValueError(f"Expected last dim {self.in_channels}, got {arr.shape[-1]}")
        xc = arr.astype(np.float64, copy=False)
        z = np.empty_like(xc)
        for idx, r_b in zip(self.groups, self.rotations[d], strict=True):
            z[..., idx] = xc[..., idx] @ r_b.T
        out = z * self.stds[d] + self.means[d]
        return out.astype(arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float32, copy=False)

    def block_rotations(self, day: int) -> list[np.ndarray]:
        d = self._require_day(day)
        return [r.copy() for r in self.rotations[d]]

    def full_rotation(self, day: int) -> np.ndarray:
        """Assemble the full ``[C, C]`` block-diagonal orthogonal matrix for ``day``."""
        d = self._require_day(day)
        mat = np.zeros((self.in_channels, self.in_channels), dtype=np.float64)
        for idx, r_b in zip(self.groups, self.rotations[d], strict=True):
            mat[np.ix_(idx, idx)] = r_b
        return mat

    def to_dict(self) -> dict[str, Any]:
        return {
            "in_channels": self.in_channels,
            "ref_day": self.ref_day,
            "rotation_mode": self.rotation_mode,
            "groups": [g.tolist() for g in self.groups],
            "days": self.days,
            "means": {str(d): self.means[d].copy() for d in self.days},
            "stds": {str(d): self.stds[d].copy() for d in self.days},
            "rotations": {str(d): [r.copy() for r in self.rotations[d]] for d in self.days},
            "alignment_mode": {str(d): self.alignment_mode.get(d, "unknown") for d in self.days},
            "day_trial_counts": {str(d): int(c) for d, c in self.day_trial_counts.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DayCanonicalMap:
        if "rotation_mode" not in data:
            raise ValueError("Missing required 'rotation_mode' in DayCanonicalMap metadata")
        rot_mode = _normalize_rotation_mode(str(data["rotation_mode"]))
        days = [int(d) for d in data["days"]]
        groups = [np.asarray(g, dtype=np.int64) for g in data["groups"]]
        means = {d: np.asarray(data["means"][str(d)], dtype=np.float64) for d in days}
        stds = {d: np.asarray(data["stds"][str(d)], dtype=np.float64) for d in days}
        rotations = {
            d: [np.asarray(r, dtype=np.float64) for r in data["rotations"][str(d)]]
            for d in days
        }
        modes = {int(k): str(v) for k, v in data.get("alignment_mode", {}).items()}
        trial_counts = {int(k): int(v) for k, v in data.get("day_trial_counts", {}).items()}
        return cls(
            in_channels=int(data["in_channels"]),
            groups=groups,
            ref_day=int(data["ref_day"]),
            means=means,
            stds=stds,
            rotations=rotations,
            alignment_mode=modes,
            rotation_mode=rot_mode,
            day_trial_counts=trial_counts,
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "in_channels": self.in_channels,
            "ref_day": self.ref_day,
            "rotation_mode": self.rotation_mode,
            "groups": [g.tolist() for g in self.groups],
            "days": self.days,
            "alignment_mode": {str(d): self.alignment_mode.get(d, "unknown") for d in self.days},
            "day_trial_counts": {str(d): int(c) for d, c in self.day_trial_counts.items()},
        }
        arrays: dict[str, Any] = {
            "meta_json": np.asarray(json.dumps(meta, sort_keys=True)),
        }
        for d in self.days:
            arrays[f"mean_{d}"] = self.means[d]
            arrays[f"std_{d}"] = self.stds[d]
            for b, r_b in enumerate(self.rotations[d]):
                arrays[f"rot_{d}_{b}"] = r_b
        np.savez_compressed(out, **arrays)
        return out

    @classmethod
    def load(cls, path: str | Path) -> DayCanonicalMap:
        with np.load(Path(path), allow_pickle=False) as z:
            meta = json.loads(str(z["meta_json"]))
            if "rotation_mode" not in meta:
                raise ValueError("Missing required 'rotation_mode' in DayCanonicalMap .npz metadata")
            rot_mode = _normalize_rotation_mode(str(meta["rotation_mode"]))
            days = [int(d) for d in meta["days"]]
            groups = [np.asarray(g, dtype=np.int64) for g in meta["groups"]]
            means = {d: z[f"mean_{d}"].astype(np.float64) for d in days}
            stds = {d: z[f"std_{d}"].astype(np.float64) for d in days}
            rotations = {
                d: [z[f"rot_{d}_{b}"].astype(np.float64) for b in range(len(groups))]
                for d in days
            }
            modes = {int(k): str(v) for k, v in meta.get("alignment_mode", {}).items()}
            trial_counts = {int(k): int(v) for k, v in meta.get("day_trial_counts", {}).items()}
        return cls(
            in_channels=int(meta["in_channels"]),
            groups=groups,
            ref_day=int(meta["ref_day"]),
            means=means,
            stds=stds,
            rotations=rotations,
            alignment_mode=modes,
            rotation_mode=rot_mode,
            day_trial_counts=trial_counts,
        )


# --------------------------------------------------------------------------- #
# 3. 50 Hz Phoneme-Span Extraction & Diphone Concatenative Unit Bank
# --------------------------------------------------------------------------- #

def _looks_like_ctc_states(states: np.ndarray, phone_ids: Sequence[int]) -> bool:
    n_l = len(phone_ids)
    if n_l == 0 or states.ndim != 1 or len(states) == 0:
        return False
    if not np.issubdtype(states.dtype, np.integer):
        return False
    s_min, s_max = int(states.min()), int(states.max())
    if s_min < 0 or s_max > 2 * n_l:
        return False
    if int(states[0]) > 1 or int(states[-1]) < 2 * n_l - 1:
        return False
    diffs = np.diff(states.astype(np.int64))
    if np.any((diffs < 0) | (diffs > 2)):
        return False
    present_odd = set(int(x) for x in states[states % 2 == 1])
    return all((2 * j + 1) in present_odd for j in range(n_l))


def _spans_from_token_positions(
    tokens: np.ndarray,
    phone_ids: Sequence[int],
    id_to_phone: Sequence[str] | Mapping[int, str],
    *,
    stride: int = 1,
    n_bins: int | None = None,
) -> list[PhonemeSpan]:
    spans: list[PhonemeSpan] = []
    max_bins = len(tokens) * stride if n_bins is None else int(n_bins)
    prev_end = 0
    for j, pid in enumerate(phone_ids):
        idx = np.flatnonzero(tokens == j)
        if len(idx) == 0:
            continue
        start = max(prev_end, int(idx[0]) * stride)
        end = min(max_bins, (int(idx[-1]) + 1) * stride)
        if end <= start:
            continue
        spans.append(PhonemeSpan(phone=str(id_to_phone[int(pid)]), start=start, end=end))
        prev_end = end
    return spans


def extract_phoneme_spans_from_ctc(
    frame_probs_or_states: np.ndarray | Sequence[int],
    phone_ids: Sequence[int] | None,
    id_to_phone: Sequence[str] | Mapping[int, str],
    *,
    blank_id: int = BLANK,
    stride: int = 1,
    n_bins: int | None = None,
    margin: int = 0,
    is_ctc_states: bool | None = None,
    fill_internal_blanks: bool = False,
) -> list[PhonemeSpan]:
    """Convert 1D frame-level phoneme IDs, CTC Viterbi states, or 2D frame probs to 50 Hz spans."""
    if stride < 1:
        raise ValueError("stride must be >= 1")
    arr = np.asarray(frame_probs_or_states)
    if arr.size == 0:
        return []

    if arr.ndim == 2:
        if phone_ids is not None and len(phone_ids) > 0:
            probs = arr.astype(np.float64, copy=False)
            # Detect probability distributions vs log-probabilities.
            if probs.min() >= 0.0 and probs.max() <= 1.0 + 1e-5 and np.allclose(probs.sum(axis=-1), 1.0, atol=1e-2):
                logp = np.log(np.clip(probs, 1e-30, 1.0))
            else:
                logp = probs
            states = ctc_viterbi(logp, [int(p) for p in phone_ids], blank=blank_id)
            if states is None:
                return []
            _, tokens = segment_labels(states, [int(p) for p in phone_ids], margin=margin)
            return _spans_from_token_positions(tokens, phone_ids, id_to_phone, stride=stride, n_bins=n_bins)
        # Greedy argmax fallback when phone_ids are omitted.
        arr = arr.argmax(axis=-1)

    if arr.ndim != 1:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}")

    if is_ctc_states is True or (
        is_ctc_states is None and phone_ids is not None and _looks_like_ctc_states(arr, phone_ids)
    ):
        if phone_ids is None or len(phone_ids) == 0:
            raise ValueError("phone_ids are required to decode extended CTC state paths")
        _, tokens = segment_labels(arr.astype(np.int64), [int(p) for p in phone_ids], margin=margin)
        return _spans_from_token_positions(tokens, phone_ids, id_to_phone, stride=stride, n_bins=n_bins)

    # 1D frame-level phoneme vocab IDs.
    ids_1d = arr.astype(np.int64, copy=False)
    runs: list[tuple[int, int, int]] = []  # (pid, start_frame, end_frame)
    t = 0
    n_t = len(ids_1d)
    while t < n_t:
        pid = int(ids_1d[t])
        if pid == blank_id or pid < 0:
            t += 1
            continue
        start = t
        while t < n_t and int(ids_1d[t]) == pid:
            t += 1
        runs.append((pid, start, t))

    if not runs:
        return []

    if fill_internal_blanks and len(runs) > 1:
        filled: list[list[int]] = [[p, s, e] for p, s, e in runs]
        for i in range(len(filled) - 1):
            gap = filled[i + 1][1] - filled[i][2]
            if gap > 0:
                cut = filled[i][2] + (gap + 1) // 2
                filled[i][2] = cut
                filled[i + 1][1] = cut
        runs = [(p, s, e) for p, s, e in filled]

    max_bins = n_t * stride if n_bins is None else int(n_bins)
    spans: list[PhonemeSpan] = []
    prev_end = 0
    for pid, s, e in runs:
        start = max(prev_end, s * stride)
        end = min(max_bins, e * stride)
        if end > start:
            spans.append(PhonemeSpan(phone=str(id_to_phone[pid]), start=start, end=end))
            prev_end = end
    return spans


def _broadcast_overlap_mean(
    mean: np.ndarray | None,
    seg: np.ndarray,
    k: int,
    *,
    is_tail: bool,
    estimate_mean: str,
) -> np.ndarray:
    c = seg.shape[1]
    if mean is not None:
        m = np.asarray(mean, dtype=np.float64)
        if m.ndim == 1:
            if m.shape[0] != c:
                raise ValueError(f"Expected mean shape ({c},), got {m.shape}")
            return np.broadcast_to(m[None, :], (k, c)).copy()
        if m.ndim == 2:
            if m.shape[1] != c:
                raise ValueError(f"Expected mean trailing dim {c}, got {m.shape[1]}")
            if m.shape[0] == k:
                return m.copy()
            if m.shape[0] == seg.shape[0]:
                return (m[-k:] if is_tail else m[:k]).copy()
        raise ValueError(f"Incompatible mean shape {m.shape} for segment {seg.shape} and fade_bins={k}")

    if estimate_mean == "zero":
        return np.zeros((k, c), dtype=np.float64)
    if estimate_mean == "non_overlap":
        ctx = seg[:-k] if is_tail else seg[k:]
        if len(ctx) == 0:
            ctx = seg
        mu = ctx.astype(np.float64, copy=False).mean(axis=0, keepdims=True)
        return np.broadcast_to(mu, (k, c)).copy()
    if estimate_mean == "window":
        ov = seg[-k:] if is_tail else seg[:k]
        mu = ov.astype(np.float64, copy=False).mean(axis=0, keepdims=True)
        return np.broadcast_to(mu, (k, c)).copy()
    raise ValueError(f"Unknown estimate_mean={estimate_mean!r}")


def variance_preserving_crossfade(
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    fade_bins: int,
    *,
    mean_a: np.ndarray | None = None,
    mean_b: np.ndarray | None = None,
    ramp: str = "cosine",
    estimate_mean: str = "non_overlap",
) -> np.ndarray:
    """Concatenate ``seg_a`` and ``seg_b`` with equal-power residual cross-fading over ``fade_bins``.

    For each overlap bin with weight ``alpha in (0, 1)``:
        ``X_tilde = alpha * mu_a + (1 - alpha) * mu_b
                    + (alpha * xi_a + (1 - alpha) * xi_b) / sqrt(alpha^2 + (1 - alpha)^2)``
    where ``xi_a = seg_a - mu_a`` and ``xi_b = seg_b - mu_b``.
    """
    a = np.asarray(seg_a)
    b = np.asarray(seg_b)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError(f"Expected 2D arrays with matching channels, got {a.shape} and {b.shape}")
    out_dtype = np.result_type(a.dtype, b.dtype)
    if not np.issubdtype(out_dtype, np.floating):
        out_dtype = np.float32
    if len(a) == 0:
        return b.astype(out_dtype, copy=True)
    if len(b) == 0:
        return a.astype(out_dtype, copy=True)

    k = min(int(fade_bins), len(a), len(b))
    if k <= 0:
        return np.concatenate([a, b], axis=0).astype(out_dtype, copy=False)

    u = np.arange(1, k + 1, dtype=np.float64) / float(k + 1)
    if ramp == "cosine":
        alpha = 0.5 * (1.0 + np.cos(math.pi * u))
    elif ramp == "linear":
        alpha = 1.0 - u
    else:
        raise ValueError(f"Unsupported ramp={ramp!r}; expected 'cosine' or 'linear'")
    alpha_col = alpha[:, None]
    beta_col = 1.0 - alpha_col
    denom = np.sqrt(alpha_col * alpha_col + beta_col * beta_col)

    ov_a = a[-k:].astype(np.float64, copy=False)
    ov_b = b[:k].astype(np.float64, copy=False)
    mu_a = _broadcast_overlap_mean(mean_a, a, k, is_tail=True, estimate_mean=estimate_mean)
    mu_b = _broadcast_overlap_mean(mean_b, b, k, is_tail=False, estimate_mean=estimate_mean)

    xi_a = ov_a - mu_a
    xi_b = ov_b - mu_b
    blended = (alpha_col * mu_a + beta_col * mu_b) + (alpha_col * xi_a + beta_col * xi_b) / denom

    parts = []
    if len(a) > k:
        parts.append(a[:-k].astype(np.float64, copy=False))
    parts.append(blended)
    if len(b) > k:
        parts.append(b[k:].astype(np.float64, copy=False))
    return np.concatenate(parts, axis=0).astype(out_dtype, copy=False)


def _linear_crossfade_means(mean_a: np.ndarray, mean_b: np.ndarray, fade_bins: int, ramp: str = "cosine") -> np.ndarray:
    k = min(int(fade_bins), len(mean_a), len(mean_b))
    if k <= 0:
        return np.concatenate([mean_a, mean_b], axis=0)
    u = np.arange(1, k + 1, dtype=np.float64) / float(k + 1)
    alpha = (0.5 * (1.0 + np.cos(math.pi * u)) if ramp == "cosine" else 1.0 - u)[:, None]
    blended = alpha * mean_a[-k:] + (1.0 - alpha) * mean_b[:k]
    parts = []
    if len(mean_a) > k:
        parts.append(mean_a[:-k])
    parts.append(blended)
    if len(mean_b) > k:
        parts.append(mean_b[k:])
    return np.concatenate(parts, axis=0)


@dataclass(frozen=True)
class DiphoneUnit:
    """Single canonical diphone (or boundary half-phone / monophone) donor unit."""

    key: tuple[str, str]
    spikes: np.ndarray       # [L, C] float32 in day-canonical space
    local_mean: np.ndarray   # [L, C] float32 population phoneme mean trajectory
    duration: int
    split_offset: int        # bin offset within unit where p_a ends / p_b begins
    day: int
    start_pc: np.ndarray     # [pca_dim] float32
    end_pc: np.ndarray       # [pca_dim] float32


def _reservoir_insert(
    buckets: dict[Any, list[Any]],
    seen_counts: dict[Any, int],
    key: Any,
    max_size: int,
    rng: np.random.Generator,
    make_item: Callable[[], Any],
) -> None:
    """Deterministic Algorithm-R reservoir sampling into ``buckets[key]`` capped at ``max_size``."""
    seen = seen_counts.get(key, 0) + 1
    seen_counts[key] = seen
    bucket = buckets[key]
    if len(bucket) < max_size:
        bucket.append(make_item())
    else:
        j = int(rng.integers(seen))
        if j < max_size:
            bucket[j] = make_item()


def _sample_subset(items: Sequence[Any], max_n: int, rng: np.random.Generator) -> list[Any]:
    if len(items) > max_n:
        idx = rng.choice(len(items), size=max_n, replace=False)
        return [items[int(i)] for i in idx]
    return list(items)


class DiphoneSpliceBank:
    """Concatenative diphone unit bank in day-canonical space with join-cost Viterbi selection."""

    def __init__(
        self,
        canonical_map: DayCanonicalMap,
        diphones: dict[tuple[str, str], list[DiphoneUnit]],
        monophones: dict[str, list[DiphoneUnit]],
        phone_means: dict[str, np.ndarray],
        pca_mean: np.ndarray,
        pca_basis: np.ndarray,
        day_trial_counts: dict[int, int] | None = None,
    ) -> None:
        self.canonical_map = canonical_map
        self.diphones = diphones
        self.monophones = monophones
        self.phone_means = phone_means
        self.pca_mean = pca_mean
        self.pca_basis = pca_basis
        self.day_trial_counts = {int(d): int(c) for d, c in (day_trial_counts or {}).items()}

    def _project_boundary(self, seg: np.ndarray, *, head: bool) -> np.ndarray:
        n = min(2, len(seg))
        vec = seg[:n].mean(axis=0) if head else seg[-n:].mean(axis=0)
        return ((vec.astype(np.float64) - self.pca_mean) @ self.pca_basis).astype(np.float32)

    @classmethod
    def fit(
        cls,
        trials: Sequence[NeuralTrial | Mapping[str, Any]],
        canonical_map: DayCanonicalMap,
        *,
        split: str = "train",
        excluded_words: Iterable[str] | None = None,
        pca_dim: int = 32,
        min_span_bins: int = 2,
        max_units_per_key: int = 64,
        seed: int = 42,
    ) -> DiphoneSpliceBank:
        """Build a diphone + boundary half-phone + monophone unit bank from train trials only."""
        _check_split(split, allowed=("train",))
        if min_span_bins < 1:
            raise ValueError("min_span_bins must be >= 1")
        if pca_dim < 1:
            raise ValueError("pca_dim must be >= 1")
        if max_units_per_key < 1:
            raise ValueError("max_units_per_key must be >= 1")
        if not trials:
            raise ValueError("Cannot fit DiphoneSpliceBank on empty trial sequence")

        excluded = _normalize_word_set(excluded_words)
        phone_sums: dict[str, np.ndarray] = {}
        phone_cnts: dict[str, int] = defaultdict(int)
        frame_sum = np.zeros(canonical_map.in_channels, dtype=np.float64)
        frame_cov = np.zeros((canonical_map.in_channels, canonical_map.in_channels), dtype=np.float64)
        total_frames = 0
        n_aligned_trials = 0
        day_trial_counts: dict[int, int] = defaultdict(int)

        # Pass 1 (streaming): validate trials and accumulate phone means + PCA covariance without copying corpus.
        for tr in trials:
            spikes, day, text, spans, tr_split = _unpack_trial(tr)
            _check_split(tr_split, allowed=("train",))
            _check_no_excluded_words(text, excluded)
            if not spans:
                continue
            _validate_spans(spans, len(spikes))
            x_can = canonical_map.to_canonical(spikes, day).astype(np.float32, copy=False)
            n_aligned_trials += 1
            day_trial_counts[day] += 1

            x64 = x_can.astype(np.float64, copy=False)
            frame_sum += x64.sum(axis=0)
            frame_cov += x64.T @ x64
            total_frames += len(x64)
            for sp in spans:
                seg = x64[sp.start:sp.end]
                phone_sums[sp.phone] = (
                    phone_sums[sp.phone] + seg.sum(axis=0) if sp.phone in phone_sums else seg.sum(axis=0)
                )
                phone_cnts[sp.phone] += len(seg)

        if n_aligned_trials == 0 or total_frames == 0:
            raise ValueError("No aligned spans found in training trials")

        phone_means = {
            p: (phone_sums[p] / phone_cnts[p]).astype(np.float32)
            for p in phone_sums
            if phone_cnts[p] > 0
        }
        pca_mean = frame_sum / total_frames
        cov = frame_cov / total_frames - np.outer(pca_mean, pca_mean)
        cov = 0.5 * (cov + cov.T)
        _, eigvecs = np.linalg.eigh(cov)
        eff_dim = min(int(pca_dim), canonical_map.in_channels)
        pca_basis = eigvecs[:, -eff_dim:][:, ::-1].astype(np.float64)

        def _proj(seg: np.ndarray, head: bool) -> np.ndarray:
            n = min(2, len(seg))
            vec = seg[:n].mean(axis=0) if head else seg[-n:].mean(axis=0)
            return ((vec.astype(np.float64) - pca_mean) @ pca_basis).astype(np.float32)

        diphones: dict[tuple[str, str], list[DiphoneUnit]] = defaultdict(list)
        monophones: dict[str, list[DiphoneUnit]] = defaultdict(list)
        diphone_seen: dict[tuple[str, str], int] = {}
        mono_seen: dict[str, int] = {}
        rng = np.random.default_rng(seed)

        # Pass 2 (streaming): extract bounded float32 unit slices via deterministic reservoir sampling.
        for tr in trials:
            spikes, day, _, spans, _ = _unpack_trial(tr)
            if not spans:
                continue
            x_can = canonical_map.to_canonical(spikes, day).astype(np.float32, copy=False)

            # Monophone spans.
            for sp in spans:
                if sp.duration < min_span_bins:
                    continue

                def _make_mono(
                    _xc: np.ndarray = x_can,
                    _sp: PhonemeSpan = sp,
                    _day: int = day,
                ) -> DiphoneUnit:
                    seg = _xc[_sp.start:_sp.end].astype(np.float32, copy=True)
                    mu = np.broadcast_to(phone_means[_sp.phone][None, :], seg.shape).astype(np.float32, copy=True)
                    return DiphoneUnit(
                        key=(_sp.phone, _sp.phone),
                        spikes=seg,
                        local_mean=mu,
                        duration=len(seg),
                        split_offset=len(seg) // 2,
                        day=_day,
                        start_pc=_proj(seg, True),
                        end_pc=_proj(seg, False),
                    )

                _reservoir_insert(monophones, mono_seen, sp.phone, max_units_per_key, rng, _make_mono)

            # Adjacent center-to-center diphones (including true internal ("SIL", p) / (p, "SIL")).
            for i in range(len(spans) - 1):
                sa, sb = spans[i], spans[i + 1]
                if sa.duration < min_span_bins or sb.duration < min_span_bins:
                    continue
                mid_a = sa.midpoint
                mid_b = sb.midpoint
                if mid_b <= mid_a:
                    continue
                key = (sa.phone, sb.phone)

                def _make_diphone(
                    _xc: np.ndarray = x_can,
                    _sa: PhonemeSpan = sa,
                    _sb: PhonemeSpan = sb,
                    _mid_a: int = mid_a,
                    _mid_b: int = mid_b,
                    _key: tuple[str, str] = key,
                    _day: int = day,
                ) -> DiphoneUnit:
                    seg = _xc[_mid_a:_mid_b].astype(np.float32, copy=True)
                    split_off = max(1, min(len(seg) - 1, _sa.end - _mid_a)) if len(seg) > 1 else 0
                    mu = np.empty_like(seg)
                    mu[:split_off] = phone_means[_sa.phone]
                    mu[split_off:] = phone_means[_sb.phone]
                    return DiphoneUnit(
                        key=_key,
                        spikes=seg,
                        local_mean=mu,
                        duration=len(seg),
                        split_offset=split_off,
                        day=_day,
                        start_pc=_proj(seg, True),
                        end_pc=_proj(seg, False),
                    )

                _reservoir_insert(diphones, diphone_seen, key, max_units_per_key, rng, _make_diphone)

            # Trial-initial ("<BOS>", p_0) and trial-final (p_{-1}, "<EOS>") half-phones,
            # strictly isolated from internal word-boundary ("SIL", p) / (p, "SIL") buckets.
            first = spans[0]
            if first.duration >= min_span_bins:
                cut = max(first.start + 1, first.midpoint)
                key = (BOS_TOKEN, first.phone)

                def _make_bos(
                    _xc: np.ndarray = x_can,
                    _first: PhonemeSpan = first,
                    _cut: int = cut,
                    _key: tuple[str, str] = key,
                    _day: int = day,
                ) -> DiphoneUnit:
                    seg = _xc[_first.start:_cut].astype(np.float32, copy=True)
                    mu = np.broadcast_to(phone_means[_first.phone][None, :], seg.shape).astype(np.float32, copy=True)
                    return DiphoneUnit(
                        key=_key,
                        spikes=seg,
                        local_mean=mu,
                        duration=len(seg),
                        split_offset=0,
                        day=_day,
                        start_pc=_proj(seg, True),
                        end_pc=_proj(seg, False),
                    )

                _reservoir_insert(diphones, diphone_seen, key, max_units_per_key, rng, _make_bos)

            last = spans[-1]
            if last.duration >= min_span_bins:
                cut = min(last.end - 1, last.midpoint)
                key = (last.phone, EOS_TOKEN)

                def _make_eos(
                    _xc: np.ndarray = x_can,
                    _last: PhonemeSpan = last,
                    _cut: int = cut,
                    _key: tuple[str, str] = key,
                    _day: int = day,
                ) -> DiphoneUnit:
                    seg = _xc[_cut:_last.end].astype(np.float32, copy=True)
                    mu = np.broadcast_to(phone_means[_last.phone][None, :], seg.shape).astype(np.float32, copy=True)
                    return DiphoneUnit(
                        key=_key,
                        spikes=seg,
                        local_mean=mu,
                        duration=len(seg),
                        split_offset=len(seg),
                        day=_day,
                        start_pc=_proj(seg, True),
                        end_pc=_proj(seg, False),
                    )

                _reservoir_insert(diphones, diphone_seen, key, max_units_per_key, rng, _make_eos)

        return cls(
            canonical_map=canonical_map,
            diphones=dict(diphones),
            monophones=dict(monophones),
            phone_means=phone_means,
            pca_mean=pca_mean,
            pca_basis=pca_basis,
            day_trial_counts=dict(day_trial_counts),
        )

    def _candidates_for(
        self,
        key: tuple[str, str],
        *,
        target_day: int,
        same_day_only: bool,
        rng: np.random.Generator,
        max_candidates: int,
    ) -> list[DiphoneUnit]:
        raw = self.diphones.get(key, [])
        if same_day_only:
            raw = [u for u in raw if u.day == target_day]
        if raw:
            return _sample_subset(raw, max_candidates, rng)

        # Fallback: construct unit from randomly sampled monophone halves (never favoring early days).
        pa, pb = key
        if pa == BOS_TOKEN and pb in self.monophones:
            monos = [u for u in self.monophones[pb] if not same_day_only or u.day == target_day]
            out = []
            for u in _sample_subset(monos, max_candidates, rng):
                cut = max(1, u.duration // 2)
                seg = u.spikes[:cut]
                out.append(
                    DiphoneUnit(
                        key=key,
                        spikes=seg,
                        local_mean=u.local_mean[:cut],
                        duration=len(seg),
                        split_offset=0,
                        day=u.day,
                        start_pc=self._project_boundary(seg, head=True),
                        end_pc=self._project_boundary(seg, head=False),
                    )
                )
            if out:
                return out

        if pb == EOS_TOKEN and pa in self.monophones:
            monos = [u for u in self.monophones[pa] if not same_day_only or u.day == target_day]
            out = []
            for u in _sample_subset(monos, max_candidates, rng):
                cut = min(u.duration - 1, u.duration // 2)
                seg = u.spikes[cut:]
                out.append(
                    DiphoneUnit(
                        key=key,
                        spikes=seg,
                        local_mean=u.local_mean[cut:],
                        duration=len(seg),
                        split_offset=len(seg),
                        day=u.day,
                        start_pc=self._project_boundary(seg, head=True),
                        end_pc=self._project_boundary(seg, head=False),
                    )
                )
            if out:
                return out

        monos_a = [u for u in self.monophones.get(pa, []) if not same_day_only or u.day == target_day]
        monos_b = [u for u in self.monophones.get(pb, []) if not same_day_only or u.day == target_day]
        if monos_a and monos_b:
            n_pairs = min(max_candidates, max(len(monos_a), len(monos_b)))
            out = []
            for _ in range(n_pairs):
                ua = monos_a[int(rng.integers(len(monos_a)))]
                ub = monos_b[int(rng.integers(len(monos_b)))]
                half_a = ua.spikes[min(ua.duration - 1, ua.duration // 2):]
                half_b = ub.spikes[:max(1, ub.duration // 2)]
                mean_a = ua.local_mean[min(ua.duration - 1, ua.duration // 2):]
                mean_b = ub.local_mean[:max(1, ub.duration // 2)]
                seg = np.concatenate([half_a, half_b], axis=0)
                mu = np.concatenate([mean_a, mean_b], axis=0)
                out.append(
                    DiphoneUnit(
                        key=key,
                        spikes=seg,
                        local_mean=mu,
                        duration=len(seg),
                        split_offset=len(half_a),
                        day=ua.day,
                        start_pc=self._project_boundary(seg, head=True),
                        end_pc=self._project_boundary(seg, head=False),
                    )
                )
            return out

        # Graceful fallback if internal "SIL" has no monophones in the training bank.
        if pa == "SIL" and monos_b:
            out = []
            for u in _sample_subset(monos_b, max_candidates, rng):
                cut = max(1, u.duration // 2)
                seg = u.spikes[:cut]
                out.append(
                    DiphoneUnit(
                        key=key,
                        spikes=seg,
                        local_mean=u.local_mean[:cut],
                        duration=len(seg),
                        split_offset=0,
                        day=u.day,
                        start_pc=self._project_boundary(seg, head=True),
                        end_pc=self._project_boundary(seg, head=False),
                    )
                )
            return out
        if pb == "SIL" and monos_a:
            out = []
            for u in _sample_subset(monos_a, max_candidates, rng):
                cut = min(u.duration - 1, u.duration // 2)
                seg = u.spikes[cut:]
                out.append(
                    DiphoneUnit(
                        key=key,
                        spikes=seg,
                        local_mean=u.local_mean[cut:],
                        duration=len(seg),
                        split_offset=len(seg),
                        day=u.day,
                        start_pc=self._project_boundary(seg, head=True),
                        end_pc=self._project_boundary(seg, head=False),
                    )
                )
            return out

        day_msg = f" on day {target_day}" if same_day_only else ""
        raise KeyError(f"No diphone or monophone donors available for {key}{day_msg}")

    def synthesize(
        self,
        phones: Sequence[str],
        target_day: int,
        rng: np.random.Generator,
        *,
        same_day_only: bool = False,
        fade_bins: int = 3,
        target_durations: Sequence[int] | None = None,
        join_weight: float = 1.0,
        dur_weight: float = 0.2,
        max_candidates: int = 32,
    ) -> tuple[np.ndarray, list[PhonemeSpan]]:
        """Synthesize a phoneme sequence via Viterbi join/duration selection and equal-power splicing."""
        seq = [str(p) for p in phones]
        if not seq:
            raise ValueError("phones sequence must be non-empty")
        if target_durations is not None and len(target_durations) != len(seq):
            raise ValueError("target_durations must have the same length as phones")
        if max_candidates < 1:
            raise ValueError("max_candidates must be >= 1")

        # Always bracket utterance with dedicated <BOS>/<EOS> half-phones so internal "SIL"
        # transitions exclusively query true internal ("SIL", p) / (p, "SIL") diphones.
        chain_keys: list[tuple[str, str]] = [(BOS_TOKEN, seq[0])]
        chain_target_durs: list[float | None] = [
            0.5 * target_durations[0] if target_durations is not None else None
        ]
        for i in range(len(seq) - 1):
            chain_keys.append((seq[i], seq[i + 1]))
            if target_durations is not None:
                chain_target_durs.append(0.5 * (target_durations[i] + target_durations[i + 1]))
            else:
                chain_target_durs.append(None)
        chain_keys.append((seq[-1], EOS_TOKEN))
        chain_target_durs.append(
            0.5 * target_durations[-1] if target_durations is not None else None
        )

        cand_lists = [
            self._candidates_for(
                k,
                target_day=target_day,
                same_day_only=same_day_only,
                rng=rng,
                max_candidates=max_candidates,
            )
            for k in chain_keys
        ]

        # Exact Viterbi DP over candidate sequences minimizing join + duration cost.
        # Tiny deterministic noise breaks exact ties via rng without affecting non-tied costs.
        n_steps = len(cand_lists)
        dp_cost: list[np.ndarray] = []
        backptr: list[np.ndarray] = []

        for step in range(n_steps):
            cands = cand_lists[step]
            td = chain_target_durs[step]
            unary = np.array(
                [dur_weight * abs(u.duration - td) if td is not None else 0.0 for u in cands],
                dtype=np.float64,
            )
            unary += rng.uniform(0.0, 1e-9, size=len(cands))
            if step == 0:
                dp_cost.append(unary)
                backptr.append(np.full(len(cands), -1, dtype=np.int64))
            else:
                prev_cands = cand_lists[step - 1]
                prev_end = np.stack([u.end_pc for u in prev_cands], axis=0).astype(np.float64)
                cur_start = np.stack([u.start_pc for u in cands], axis=0).astype(np.float64)
                # Pairwise L2 join distances [M_prev, M_cur]
                diff = prev_end[:, None, :] - cur_start[None, :, :]
                join_mat = np.linalg.norm(diff, axis=-1) * float(join_weight)
                total = dp_cost[-1][:, None] + join_mat + unary[None, :]
                best_prev = total.argmin(axis=0)
                dp_cost.append(total[best_prev, np.arange(len(cands))])
                backptr.append(best_prev)

        chosen_idx = [0] * n_steps
        chosen_idx[-1] = int(np.argmin(dp_cost[-1]))
        for step in range(n_steps - 1, 0, -1):
            chosen_idx[step - 1] = int(backptr[step][chosen_idx[step]])
        selected = [cand_lists[step][chosen_idx[step]] for step in range(n_steps)]

        # Stitch selected units with variance-preserving cross-fading.
        acc_spikes = selected[0].spikes.astype(np.float64, copy=True)
        acc_mean = selected[0].local_mean.astype(np.float64, copy=True)
        unit_offsets = [0]
        for u in selected[1:]:
            k = min(int(fade_bins), len(acc_spikes), len(u.spikes))
            unit_offsets.append(len(acc_spikes) - k)
            acc_spikes = variance_preserving_crossfade(
                acc_spikes,
                u.spikes,
                fade_bins=k,
                mean_a=acc_mean,
                mean_b=u.local_mean,
            ).astype(np.float64, copy=False)
            acc_mean = _linear_crossfade_means(acc_mean, u.local_mean.astype(np.float64, copy=False), fade_bins=k)

        total_len = len(acc_spikes)
        # Reconstruct monotonic non-overlapping PhonemeSpans aligned to `seq`.
        # Internal transitions occur at `unit_offsets[1 + i] + selected[1 + i].split_offset`.
        raw_cuts = [0]
        for i in range(len(seq) - 1):
            u_idx = 1 + i
            cut = unit_offsets[u_idx] + selected[u_idx].split_offset
            raw_cuts.append(cut)
        raw_cuts.append(total_len)

        out_spans = _monotonic_spans_from_cuts(seq, raw_cuts, total_len)
        spikes_day = self.canonical_map.from_canonical(acc_spikes, target_day).astype(np.float32, copy=False)
        return spikes_day, out_spans


def _monotonic_spans_from_cuts(phones: Sequence[str], cuts: Sequence[int], total_len: int) -> list[PhonemeSpan]:
    """Clamp raw transition cut points into valid monotonic non-overlapping spans."""
    n = len(phones)
    if total_len < n:
        # Degenerate short output: emit as many 1-bin spans as fit.
        return [PhonemeSpan(phones[i], i, i + 1) for i in range(min(n, total_len))]
    pts = [0]
    for i in range(1, n):
        lo = pts[-1] + 1
        hi = total_len - (n - i)
        pts.append(int(min(max(cuts[i], lo), hi)))
    pts.append(total_len)
    return [PhonemeSpan(phones[i], pts[i], pts[i + 1]) for i in range(n)]


# --------------------------------------------------------------------------- #
# 4. Contextual Phoneme-Phase Generator + Repeat Noise & Encoding Likelihood
# --------------------------------------------------------------------------- #

def _resample_linear(x: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample a 2D trajectory ``[L, C]`` along time to ``[target_len, C]``."""
    src_len, c = x.shape
    if src_len == target_len:
        return x.astype(np.float64, copy=True)
    if target_len <= 0:
        return np.zeros((0, c), dtype=np.float64)
    if src_len == 1:
        return np.repeat(x.astype(np.float64, copy=False), target_len, axis=0)
    pos = np.linspace(0.0, float(src_len - 1), target_len)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, src_len - 1)
    w = (pos - lo)[:, None]
    return (1.0 - w) * x[lo] + w * x[hi]


def _fit_length_crop_or_reflect(x: np.ndarray, target_len: int, rng: np.random.Generator) -> np.ndarray:
    """Adjust a 2D residual trajectory ``[L, C]`` to ``target_len`` without linear interpolation."""
    src_len, c = x.shape
    if target_len <= 0:
        return np.zeros((0, c), dtype=np.float64)
    arr = x.astype(np.float64, copy=False)
    if src_len == target_len:
        return arr.copy()
    if src_len > target_len:
        start = int(rng.integers(src_len - target_len + 1))
        return arr[start : start + target_len].copy()
    if src_len == 1:
        return np.repeat(arr, target_len, axis=0)
    # Seamless boundary-preserving reflection cycle (preserves exact lag-1 spectrum & variance).
    mirror = arr[-2:0:-1] if src_len > 2 else np.empty((0, c), dtype=np.float64)
    cycle = np.concatenate([arr, mirror], axis=0)
    reps = (target_len + len(cycle) - 1) // len(cycle)
    return np.tile(cycle, (reps, 1))[:target_len].copy()


def _extract_word_groups(spans: Sequence[PhonemeSpan], text: str) -> list[tuple[str, int, int]]:
    """Group non-SIL spans into word intervals ``(word_key, start_bin, end_bin)``."""
    groups: list[list[PhonemeSpan]] = []
    cur: list[PhonemeSpan] = []
    for sp in spans:
        if sp.phone == "SIL":
            if cur:
                groups.append(cur)
                cur = []
        else:
            cur.append(sp)
    if cur:
        groups.append(cur)

    words = normalize_words(text)
    use_text = len(words) == len(groups) and len(words) > 0
    out: list[tuple[str, int, int]] = []
    for idx, grp in enumerate(groups):
        phone_sig = " ".join(s.phone for s in grp)
        key = f"{words[idx]}|{phone_sig}" if use_text else f"|{phone_sig}"
        out.append((key, grp[0].start, grp[-1].end))
    return out


class CanonicalPhonemeSynth:
    """Contextual phoneme-phase ridge generator with repeat-based noise covariance and scoring."""

    def __init__(
        self,
        canonical_map: DayCanonicalMap,
        phone_to_idx: dict[str, int],
        n_phase_bins: int,
        ridge_alpha: float,
        weights: np.ndarray,
        durations: dict[str, np.ndarray],
        global_durations: np.ndarray,
        noise_factor: np.ndarray,
        noise_diag: np.ndarray,
        ar_rho: float,
        noise_source: str,
        n_repeat_pairs: int,
        donor_residuals: dict[tuple[str, str], list[np.ndarray]],
        mono_residuals: dict[str, list[np.ndarray]],
        repeat_frames_used: int = 0,
        noise_frames_used: int = 0,
        min_repeat_frames: int = 64,
        day_trial_counts: dict[int, int] | None = None,
    ) -> None:
        self.canonical_map = canonical_map
        self.phone_to_idx = dict(phone_to_idx)
        self.idx_to_phone = [p for p, _ in sorted(phone_to_idx.items(), key=lambda kv: kv[1])]
        self.n_phase_bins = int(n_phase_bins)
        self.ridge_alpha = float(ridge_alpha)
        self.weights = weights.astype(np.float64, copy=False)  # [D, C]
        self.durations = {p: np.asarray(v, dtype=np.int64) for p, v in durations.items()}
        self.global_durations = np.asarray(global_durations, dtype=np.int64)
        self.median_durations = {p: float(np.median(v)) for p, v in self.durations.items()}
        self.global_median_duration = float(np.median(self.global_durations)) if len(self.global_durations) else 4.0

        self.noise_factor = noise_factor.astype(np.float64, copy=False)  # [C, r]
        self.noise_diag = noise_diag.astype(np.float64, copy=False)      # [C]
        self.ar_rho = float(np.clip(ar_rho, 0.0, 0.95))
        self.ar_coef = np.full(self.canonical_map.in_channels, self.ar_rho, dtype=np.float64)
        self.noise_source = str(noise_source)
        self.n_repeat_pairs = int(n_repeat_pairs)
        self.repeat_frames_used = int(repeat_frames_used)
        self.noise_frames_used = int(noise_frames_used)
        self.min_repeat_frames = int(min_repeat_frames)
        self.donor_residuals = donor_residuals
        self.mono_residuals = mono_residuals
        self.day_trial_counts = {int(d): int(c) for d, c in (day_trial_counts or {}).items()}

        # Precompute silence/background frame mean for uncovered leading/trailing frames.
        bg_phi, _ = self._build_features_for_spans([PhonemeSpan("SIL", 0, 1)])
        self._bg_mean = (bg_phi @ self.weights)[0]  # [C]

        # Precompute Woodbury / matrix-determinant quantities for O(T * C * r) log-likelihood.
        self._d_inv = 1.0 / self.noise_diag
        c_dim, rank = self.noise_factor.shape
        if rank > 0:
            self._d_inv_l = self._d_inv[:, None] * self.noise_factor  # [C, r]
            cap_m = np.eye(rank, dtype=np.float64) + self.noise_factor.T @ self._d_inv_l
            self._m_chol = cho_factor(cap_m, lower=True)
            log_det_m = 2.0 * float(np.sum(np.log(np.diag(self._m_chol[0]))))
        else:
            self._d_inv_l = np.zeros((c_dim, 0), dtype=np.float64)
            self._m_chol = None
            log_det_m = 0.0
        self._log_det_cov = float(np.sum(np.log(self.noise_diag))) + log_det_m
        self._const_term = c_dim * math.log(2.0 * math.pi) + self._log_det_cov

    @property
    def feature_dim(self) -> int:
        p = len(self.phone_to_idx)
        # current_phone*phase_bins + unk_phase(n_phase_bins) + left(p+2) + right(p+2) + word_bounds(2) + bias(1)
        return (p + 1) * self.n_phase_bins + 2 * (p + 2) + 3

    def _build_features_for_spans(
        self,
        spans: Sequence[PhonemeSpan],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build design matrix ``Phi [N_covered, D]`` and frame indices ``frame_idx [N_covered]``."""
        p = len(self.phone_to_idx)
        unk_cur = p
        bos_id = p
        eos_id = p
        unk_ctx = p + 1

        off_left = (p + 1) * self.n_phase_bins
        off_right = off_left + (p + 2)
        off_wb = off_right + (p + 2)
        off_bias = off_wb + 2
        d_feat = self.feature_dim

        total = sum(sp.duration for sp in spans)
        phi = np.zeros((total, d_feat), dtype=np.float64)
        frame_idx = np.empty(total, dtype=np.int64)
        row = 0
        n_spans = len(spans)
        for i, sp in enumerate(spans):
            dur = sp.duration
            cur_id = self.phone_to_idx.get(sp.phone, unk_cur)
            if i == 0:
                left_id = bos_id
                is_word_init = sp.phone != "SIL"
            else:
                prev_phone = spans[i - 1].phone
                left_id = self.phone_to_idx.get(prev_phone, unk_ctx)
                is_word_init = sp.phone != "SIL" and prev_phone == "SIL"

            if i == n_spans - 1:
                right_id = eos_id
                is_word_final = sp.phone != "SIL"
            else:
                next_phone = spans[i + 1].phone
                right_id = self.phone_to_idx.get(next_phone, unk_ctx)
                is_word_final = sp.phone != "SIL" and next_phone == "SIL"

            sl = slice(row, row + dur)
            frame_idx[sl] = np.arange(sp.start, sp.end, dtype=np.int64)
            phases = np.minimum(
                self.n_phase_bins - 1,
                (np.arange(dur, dtype=np.int64) * self.n_phase_bins) // dur,
            )
            phi[np.arange(row, row + dur), cur_id * self.n_phase_bins + phases] = 1.0
            phi[sl, off_left + left_id] = 1.0
            phi[sl, off_right + right_id] = 1.0
            if is_word_init:
                phi[sl, off_wb] = 1.0
            if is_word_final:
                phi[sl, off_wb + 1] = 1.0
            phi[sl, off_bias] = 1.0
            row += dur

        return phi, frame_idx

    def _build_fractional_features(
        self,
        phones: Sequence[str],
        win_len: int,
        *,
        uniform: bool = False,
    ) -> np.ndarray:
        """Build frame-averaged design matrix ``[win_len, D]`` when ``win_len < len(phones)``.

        Never drops trailing phones: every phone contributes in proportion to its overlap
        with each frame's normalized interval ``[t / win_len, (t + 1) / win_len]``.
        """
        seq = [str(p) for p in phones]
        n = len(seq)
        p = len(self.phone_to_idx)
        unk_cur = p
        bos_id = p
        eos_id = p
        unk_ctx = p + 1

        off_left = (p + 1) * self.n_phase_bins
        off_right = off_left + (p + 2)
        off_wb = off_right + (p + 2)
        off_bias = off_wb + 2
        d_feat = self.feature_dim

        if uniform:
            weights = np.ones(n, dtype=np.float64)
        else:
            weights = np.array(
                [self.median_durations.get(ph, self.global_median_duration) for ph in seq],
                dtype=np.float64,
            )
        weights = np.maximum(weights, 1e-6)
        cum = np.concatenate([[0.0], np.cumsum(weights) / float(weights.sum())])

        # Per-phone phase-averaged feature vector [n, D].
        phone_feats = np.zeros((n, d_feat), dtype=np.float64)
        phase_w = 1.0 / float(self.n_phase_bins)
        for i, ph in enumerate(seq):
            cur_id = self.phone_to_idx.get(ph, unk_cur)
            if i == 0:
                left_id = bos_id
                is_word_init = ph != "SIL"
            else:
                prev_phone = seq[i - 1]
                left_id = self.phone_to_idx.get(prev_phone, unk_ctx)
                is_word_init = ph != "SIL" and prev_phone == "SIL"
            if i == n - 1:
                right_id = eos_id
                is_word_final = ph != "SIL"
            else:
                next_phone = seq[i + 1]
                right_id = self.phone_to_idx.get(next_phone, unk_ctx)
                is_word_final = ph != "SIL" and next_phone == "SIL"

            base = cur_id * self.n_phase_bins
            phone_feats[i, base : base + self.n_phase_bins] = phase_w
            phone_feats[i, off_left + left_id] = 1.0
            phone_feats[i, off_right + right_id] = 1.0
            if is_word_init:
                phone_feats[i, off_wb] = 1.0
            if is_word_final:
                phone_feats[i, off_wb + 1] = 1.0
            phone_feats[i, off_bias] = 1.0

        phi = np.zeros((win_len, d_feat), dtype=np.float64)
        inv_l = 1.0 / float(win_len)
        for t in range(win_len):
            t0 = t * inv_l
            t1 = (t + 1) * inv_l
            ov = np.maximum(0.0, np.minimum(cum[1:], t1) - np.maximum(cum[:-1], t0))
            ov_sum = float(ov.sum())
            if ov_sum > 0.0:
                phi[t] = (ov / ov_sum) @ phone_feats
        return phi

    @classmethod
    def fit(
        cls,
        trials: Sequence[NeuralTrial | Mapping[str, Any]],
        canonical_map: DayCanonicalMap,
        *,
        split: str = "train",
        excluded_words: Iterable[str] | None = None,
        ridge_alpha: float = 10.0,
        n_phase_bins: int = 3,
        noise_rank: int = 16,
        ar_order: int = 1,
        min_repeat_frames: int | None = None,
        store_donor_residuals: bool = False,
        max_donor_residuals_per_key: int = 16,
        seed: int = 42,
    ) -> CanonicalPhonemeSynth:
        """Fit contextual phoneme-phase ridge weights and repeat noise model (fully streaming)."""
        _check_split(split, allowed=("train",))
        if ridge_alpha < 0.0:
            raise ValueError("ridge_alpha must be >= 0")
        if n_phase_bins < 1:
            raise ValueError("n_phase_bins must be >= 1")
        if noise_rank < 0:
            raise ValueError("noise_rank must be >= 0")
        if ar_order not in (0, 1):
            raise ValueError("ar_order must be 0 or 1")
        if max_donor_residuals_per_key < 1:
            raise ValueError("max_donor_residuals_per_key must be >= 1")
        if not trials:
            raise ValueError("Cannot fit CanonicalPhonemeSynth on empty trial sequence")

        c_dim = canonical_map.in_channels
        eff_min_repeat = max(64, 4 * c_dim) if min_repeat_frames is None else int(min_repeat_frames)
        if eff_min_repeat < 2:
            raise ValueError("min_repeat_frames must be >= 2")

        excluded = _normalize_word_set(excluded_words)
        phones_seen: set[str] = set()
        dur_lists: dict[str, list[int]] = defaultdict(list)
        day_trial_counts: dict[int, int] = defaultdict(int)
        n_aligned_trials = 0

        # Pass 1 (streaming): validate trials and discover phoneme vocabulary & durations (zero spike copies).
        for tr in trials:
            spikes, day, text, spans, tr_split = _unpack_trial(tr)
            _check_split(tr_split, allowed=("train",))
            _check_no_excluded_words(text, excluded)
            if not spans:
                continue
            _validate_spans(spans, len(spikes))
            n_aligned_trials += 1
            day_trial_counts[day] += 1
            for sp in spans:
                phones_seen.add(sp.phone)
                dur_lists[sp.phone].append(sp.duration)

        if n_aligned_trials == 0 or not phones_seen:
            raise ValueError("No aligned spans found in training trials")

        phone_to_idx = {p: i for i, p in enumerate(sorted(phones_seen))}
        p_cnt = len(phone_to_idx)
        d_feat = (p_cnt + 1) * n_phase_bins + 2 * (p_cnt + 2) + 3
        temp = cls.__new__(cls)
        temp.phone_to_idx = phone_to_idx
        temp.n_phase_bins = n_phase_bins

        # Pass 2 (streaming): accumulate normal equations XtX [F, F] and XtY [F, C] trial-by-trial.
        xtx = np.zeros((d_feat, d_feat), dtype=np.float64)
        xty = np.zeros((d_feat, c_dim), dtype=np.float64)
        for tr in trials:
            spikes, day, _, spans, _ = _unpack_trial(tr)
            if not spans:
                continue
            x_can = canonical_map.to_canonical(spikes, day).astype(np.float32, copy=False)
            phi, fidx = temp._build_features_for_spans(spans)
            y = x_can[fidx].astype(np.float64, copy=False)
            xtx += phi.T @ phi
            xty += phi.T @ y

        reg = np.full(d_feat, float(ridge_alpha), dtype=np.float64)
        reg[-1] = 1e-6  # minimal jitter on intercept only
        xtx[np.diag_indices(d_feat)] += reg
        weights = np.linalg.solve(xtx, xty)

        # Pass 3 (streaming): pending-slot pairing for unresampled repeat noise Cov(n) & scalar AR(1) rho,
        # plus optional bounded float32 reservoir sampling of donor residuals.
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        pending_word: dict[tuple[int, str], np.ndarray] = {}
        pending_phone_resid: dict[tuple[int, str], np.ndarray] = {}

        repeat_cov_sum = np.zeros((c_dim, c_dim), dtype=np.float64)
        repeat_n_frames = 0
        repeat_ar_num = 0.0
        repeat_ar_den = 0.0
        n_repeat_pairs = 0

        phone_cov_sum = np.zeros((c_dim, c_dim), dtype=np.float64)
        phone_n_frames = 0
        phone_ar_num = 0.0
        phone_ar_den = 0.0

        resid_cov_sum = np.zeros((c_dim, c_dim), dtype=np.float64)
        resid_n_frames = 0
        resid_ar_num = 0.0
        resid_ar_den = 0.0

        donor_residuals: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
        mono_residuals: dict[str, list[np.ndarray]] = defaultdict(list)
        donor_seen: dict[tuple[str, str], int] = {}
        mono_seen: dict[str, int] = {}
        rng = np.random.default_rng(seed)

        for tr in trials:
            spikes, day, text, spans, _ = _unpack_trial(tr)
            if not spans:
                continue
            x_can_f32 = canonical_map.to_canonical(spikes, day).astype(np.float32, copy=False)
            phi, fidx = temp._build_features_for_spans(spans)
            mu_cov = phi @ weights
            resid_trial = np.zeros((len(x_can_f32), c_dim), dtype=np.float32)
            r_cov = x_can_f32[fidx].astype(np.float64, copy=False) - mu_cov
            resid_trial[fidx] = r_cov.astype(np.float32, copy=False)

            # Accumulate full within-trial unresampled residual stats (ultimate fallback).
            resid_cov_sum += r_cov.T @ r_cov
            resid_n_frames += len(r_cov)
            if len(fidx) >= 2:
                adj = np.flatnonzero(np.diff(fidx) == 1)
                if len(adj) > 0:
                    resid_ar_num += float(np.sum(r_cov[adj] * r_cov[adj + 1]))
                    resid_ar_den += float(np.sum(r_cov[adj] * r_cov[adj]))

            # Streaming disjoint pairing of same-word same-day occurrences (unresampled cropping!).
            for word_key, w_start, w_end in _extract_word_groups(spans, text):
                if w_end <= w_start:
                    continue
                seg_w = x_can_f32[w_start:w_end]
                bkey = (day, word_key)
                prev_w = pending_word.pop(bkey, None)
                if prev_w is None:
                    pending_word[bkey] = seg_w.copy()
                else:
                    t_len = min(len(prev_w), len(seg_w))
                    if t_len >= 1:
                        diff = (prev_w[:t_len].astype(np.float64) - seg_w[:t_len].astype(np.float64)) * inv_sqrt2
                        repeat_cov_sum += diff.T @ diff
                        repeat_n_frames += t_len
                        if t_len >= 2:
                            repeat_ar_num += float(np.sum(diff[:-1] * diff[1:]))
                            repeat_ar_den += float(np.sum(diff[:-1] * diff[:-1]))
                        n_repeat_pairs += 1

            # Streaming disjoint pairing of same-phone same-day residuals (unresampled cropping!).
            for sp in spans:
                seg_r = resid_trial[sp.start:sp.end]
                pkey = (day, sp.phone)
                prev_r = pending_phone_resid.pop(pkey, None)
                if prev_r is None:
                    pending_phone_resid[pkey] = seg_r.copy()
                else:
                    t_len = min(len(prev_r), len(seg_r))
                    if t_len >= 1:
                        diff_r = (prev_r[:t_len].astype(np.float64) - seg_r[:t_len].astype(np.float64)) * inv_sqrt2
                        phone_cov_sum += diff_r.T @ diff_r
                        phone_n_frames += t_len
                        if t_len >= 2:
                            phone_ar_num += float(np.sum(diff_r[:-1] * diff_r[1:]))
                            phone_ar_den += float(np.sum(diff_r[:-1] * diff_r[:-1]))

                if store_donor_residuals:
                    _reservoir_insert(
                        mono_residuals,
                        mono_seen,
                        sp.phone,
                        max_donor_residuals_per_key,
                        rng,
                        lambda _s=seg_r: _s.astype(np.float32, copy=True),
                    )

            if store_donor_residuals:
                for i in range(len(spans) - 1):
                    sa, sb = spans[i], spans[i + 1]
                    mid_a, mid_b = sa.midpoint, sb.midpoint
                    if mid_b > mid_a:
                        seg_dp = resid_trial[mid_a:mid_b]
                        _reservoir_insert(
                            donor_residuals,
                            donor_seen,
                            (sa.phone, sb.phone),
                            max_donor_residuals_per_key,
                            rng,
                            lambda _s=seg_dp: _s.astype(np.float32, copy=True),
                        )
                first = spans[0]
                cut_f = max(first.start + 1, first.midpoint)
                seg_bos = resid_trial[first.start:cut_f]
                _reservoir_insert(
                    donor_residuals,
                    donor_seen,
                    (BOS_TOKEN, first.phone),
                    max_donor_residuals_per_key,
                    rng,
                    lambda _s=seg_bos: _s.astype(np.float32, copy=True),
                )
                last = spans[-1]
                cut_l = min(last.end - 1, last.midpoint)
                seg_eos = resid_trial[cut_l:last.end]
                _reservoir_insert(
                    donor_residuals,
                    donor_seen,
                    (last.phone, EOS_TOKEN),
                    max_donor_residuals_per_key,
                    rng,
                    lambda _s=seg_eos: _s.astype(np.float32, copy=True),
                )

        # Free pending buffers immediately.
        pending_word.clear()
        pending_phone_resid.clear()

        # Choose noise covariance / AR source subject to min_repeat_frames guard.
        if repeat_n_frames >= eff_min_repeat:
            cov_sum = repeat_cov_sum
            n_noise = repeat_n_frames
            ar_num = repeat_ar_num
            ar_den = repeat_ar_den
            noise_source = "same_word_same_day_repeats"
            repeat_frames_used = repeat_n_frames
        elif phone_n_frames >= 2:
            cov_sum = phone_cov_sum
            n_noise = phone_n_frames
            ar_num = phone_ar_num
            ar_den = phone_ar_den
            noise_source = "fallback_within_phone_insufficient_repeats"
            repeat_frames_used = repeat_n_frames
        else:
            cov_sum = resid_cov_sum
            n_noise = resid_n_frames
            ar_num = resid_ar_num
            ar_den = resid_ar_den
            noise_source = "fallback_within_phone_insufficient_repeats"
            repeat_frames_used = repeat_n_frames

        cov_n = cov_sum / max(n_noise, 1)
        cov_n = 0.5 * (cov_n + cov_n.T)
        diag_var = np.maximum(np.diag(cov_n), 1e-4)

        # Low-rank factor + strictly positive diagonal: Sigma_n = L L^T + diag(d).
        eff_rank = min(int(noise_rank), max(c_dim - 1, 0), max(n_noise - 1, 0))
        if eff_rank > 0:
            eigvals, eigvecs = np.linalg.eigh(cov_n)
            top_vals = eigvals[-eff_rank:][::-1]
            top_vecs = eigvecs[:, -eff_rank:][:, ::-1]
            # Reserve a small diagonal floor so Cov remains well-conditioned and matches marginal variances.
            diag_floor = max(1e-4, 0.05 * float(np.median(diag_var)))
            factor_vals = np.maximum(top_vals - diag_floor, 0.0)
            keep = factor_vals > 1e-12
            if np.any(keep):
                noise_factor = top_vecs[:, keep] * np.sqrt(factor_vals[keep])[None, :]
            else:
                noise_factor = np.zeros((c_dim, 0), dtype=np.float64)
            noise_diag = np.maximum(diag_var - np.sum(noise_factor * noise_factor, axis=1), 1e-4)
        else:
            noise_factor = np.zeros((c_dim, 0), dtype=np.float64)
            noise_diag = diag_var.copy()

        # Single scalar lag-1 AR coefficient clipped to [0, 0.95] so stationary cross-channel
        # covariance Sigma_n = L L^T + diag(d) is preserved identically on all (i, j) pairs.
        if ar_order >= 1 and ar_den > 1e-8:
            ar_rho = float(np.clip(ar_num / ar_den, 0.0, 0.95))
        else:
            ar_rho = 0.0

        durations = {p: np.asarray(v, dtype=np.int64) for p, v in dur_lists.items()}
        global_durations = np.concatenate(list(durations.values())) if durations else np.array([4], dtype=np.int64)

        return cls(
            canonical_map=canonical_map,
            phone_to_idx=phone_to_idx,
            n_phase_bins=n_phase_bins,
            ridge_alpha=ridge_alpha,
            weights=weights,
            durations=durations,
            global_durations=global_durations,
            noise_factor=noise_factor,
            noise_diag=noise_diag,
            ar_rho=ar_rho,
            noise_source=noise_source,
            n_repeat_pairs=n_repeat_pairs,
            donor_residuals=dict(donor_residuals),
            mono_residuals=dict(mono_residuals),
            repeat_frames_used=repeat_frames_used,
            noise_frames_used=n_noise,
            min_repeat_frames=eff_min_repeat,
            day_trial_counts=dict(day_trial_counts),
        )

    def predict_mean(self, spans: Sequence[PhonemeSpan], n_bins: int | None = None) -> np.ndarray:
        """Predict canonical mean trajectory ``[T, C]``; uncovered frames use the silence background mean."""
        if not spans:
            raise ValueError("spans must be non-empty")
        t_len = max(sp.end for sp in spans) if n_bins is None else int(n_bins)
        _validate_spans(spans, t_len)
        phi, fidx = self._build_features_for_spans(spans)
        out = np.broadcast_to(self._bg_mean[None, :], (t_len, self.canonical_map.in_channels)).copy()
        out[fidx] = phi @ self.weights
        return out

    def sample_durations(self, phones: Sequence[str], rng: np.random.Generator) -> list[int]:
        out: list[int] = []
        for p in phones:
            table = self.durations.get(str(p), self.global_durations)
            out.append(int(table[int(rng.integers(len(table)))]))
        return out

    def _sample_repeat_ar_noise(self, n_bins: int, rng: np.random.Generator) -> np.ndarray:
        c_dim, rank = self.noise_factor.shape
        sqrt_d = np.sqrt(self.noise_diag)
        eps = rng.standard_normal((n_bins, c_dim)) * sqrt_d[None, :]
        if rank > 0:
            z = rng.standard_normal((n_bins, rank))
            eps += z @ self.noise_factor.T

        rho = float(self.ar_rho)
        if rho <= 0.0 or n_bins <= 1:
            return eps
        innov_scale = math.sqrt(max(1.0 - rho * rho, 1e-8))
        out = np.empty_like(eps)
        out[0] = eps[0]
        for t in range(1, n_bins):
            out[t] = rho * out[t - 1] + innov_scale * eps[t]
        return out

    def _sample_matched_donor_residual(
        self,
        phones: Sequence[str],
        target_len: int,
        rng: np.random.Generator,
        fade_bins: int,
    ) -> np.ndarray:
        seq = [str(p) for p in phones]
        keys: list[tuple[str, str]] = [(BOS_TOKEN, seq[0])]
        for i in range(len(seq) - 1):
            keys.append((seq[i], seq[i + 1]))
        keys.append((seq[-1], EOS_TOKEN))

        pieces: list[np.ndarray] = []
        for key in keys:
            cands = self.donor_residuals.get(key)
            if cands:
                pieces.append(cands[int(rng.integers(len(cands)))].astype(np.float64, copy=False))
                continue
            pa, pb = key
            lookup_phone = pb if pa == BOS_TOKEN else pa
            chosen = self.mono_residuals.get(lookup_phone)
            if chosen:
                pieces.append(chosen[int(rng.integers(len(chosen)))].astype(np.float64, copy=False))
            else:
                pieces.append(self._sample_repeat_ar_noise(4, rng))

        acc = pieces[0]
        for seg in pieces[1:]:
            acc = variance_preserving_crossfade(
                acc, seg, fade_bins=fade_bins, estimate_mean="zero"
            ).astype(np.float64, copy=False)
        return _fit_length_crop_or_reflect(acc, target_len, rng)

    def synthesize(
        self,
        phones: Sequence[str],
        target_day: int,
        rng: np.random.Generator,
        *,
        noise_mode: str = "repeat_ar",
        noise_scale: float = 1.0,
        durations: Sequence[int] | None = None,
        fade_bins: int = 3,
    ) -> tuple[np.ndarray, list[PhonemeSpan]]:
        """Synthesize a trial for ``phones`` mapped to ``target_day``."""
        seq = [str(p) for p in phones]
        if not seq:
            raise ValueError("phones sequence must be non-empty")
        if noise_mode not in ("repeat_ar", "matched_donor", "mean_only"):
            raise ValueError(f"Unsupported noise_mode={noise_mode!r}")

        if durations is None:
            durs = self.sample_durations(seq, rng)
        else:
            if len(durations) != len(seq) or any(int(d) < 1 for d in durations):
                raise ValueError("durations must match phones length and be >= 1")
            durs = [int(d) for d in durations]

        spans: list[PhonemeSpan] = []
        cur = 0
        for p, d in zip(seq, durs, strict=True):
            spans.append(PhonemeSpan(p, cur, cur + d))
            cur += d

        mu = self.predict_mean(spans, n_bins=cur)
        if noise_mode == "mean_only" or noise_scale == 0.0:
            x_can = mu
        elif noise_mode == "repeat_ar":
            x_can = mu + float(noise_scale) * self._sample_repeat_ar_noise(cur, rng)
        else:
            res = self._sample_matched_donor_residual(seq, cur, rng, fade_bins=fade_bins)
            x_can = mu + float(noise_scale) * res

        spikes_day = self.canonical_map.from_canonical(x_can, target_day).astype(np.float32, copy=False)
        return spikes_day, spans

    def _allocate_spans(
        self,
        phones: Sequence[str],
        n_bins: int,
        alignment: str,
        *,
        offset: int = 0,
    ) -> list[PhonemeSpan]:
        seq = [str(p) for p in phones]
        n = len(seq)
        if n == 0:
            raise ValueError("phones must be non-empty")
        if n_bins < n:
            raise ValueError(f"_allocate_spans requires n_bins ({n_bins}) >= len(phones) ({n})")
        if alignment == "proportional":
            weights = np.array(
                [self.median_durations.get(p, self.global_median_duration) for p in seq],
                dtype=np.float64,
            )
        elif alignment == "uniform":
            weights = np.ones(n, dtype=np.float64)
        else:
            raise ValueError(f"Unsupported alignment={alignment!r}; expected 'proportional' or 'uniform'")

        extra = n_bins - n
        quotas = weights * (extra / np.maximum(weights.sum(), 1e-12))
        floors = np.floor(quotas).astype(np.int64)
        rem = int(extra - floors.sum())
        if rem > 0:
            order = np.argsort(-(quotas - floors), kind="stable")
            floors[order[:rem]] += 1
        durs = floors + 1
        spans: list[PhonemeSpan] = []
        pos = int(offset)
        for p, d in zip(seq, durs.tolist(), strict=True):
            spans.append(PhonemeSpan(p, pos, pos + d))
            pos += d
        return spans

    def _predict_mean_window(
        self,
        phones: Sequence[str],
        n_bins: int,
        start: int,
        end: int,
        *,
        uniform: bool = False,
    ) -> np.ndarray:
        """Predict full ``[n_bins, C]`` mean with ``phones`` mapped onto ``[start, end)`` and SIL outside."""
        c_dim = self.canonical_map.in_channels
        mu = np.broadcast_to(self._bg_mean[None, :], (n_bins, c_dim)).copy()
        win_len = end - start
        if win_len <= 0:
            return mu
        if win_len >= len(phones):
            win_spans = self._allocate_spans(
                phones,
                win_len,
                alignment="uniform" if uniform else "proportional",
                offset=start,
            )
            phi, fidx = self._build_features_for_spans(win_spans)
            mu[fidx] = phi @ self.weights
        else:
            phi_short = self._build_fractional_features(phones, win_len, uniform=uniform)
            mu[start:end] = phi_short @ self.weights
        return mu

    def _score_mean_trajectory(
        self,
        x_can: np.ndarray,
        mu: np.ndarray,
        *,
        whiten_ar: bool,
    ) -> float:
        """Score full ``[T, C]`` trajectory under exact i.i.d. or AR(1)-whitened Woodbury Gaussian density."""
        resid = x_can - mu  # [T, C]
        t_len, c_dim = resid.shape
        rho = float(self.ar_rho)
        if whiten_ar and rho > 0.0 and t_len > 1:
            one_minus_rho2 = max(1.0 - rho * rho, 1e-12)
            inv_scale = 1.0 / math.sqrt(one_minus_rho2)
            innov = np.empty_like(resid)
            innov[0] = resid[0]
            innov[1:] = (resid[1:] - rho * resid[:-1]) * inv_scale
            ar_logdet_term = (t_len - 1) * c_dim * math.log(one_minus_rho2)
        else:
            innov = resid
            ar_logdet_term = 0.0

        # Woodbury quadratic form: e^T (D + L L^T)^{-1} e = e^T D^{-1} e - (L^T D^{-1} e)^T M^{-1} (L^T D^{-1} e)
        quad = np.sum((innov * innov) * self._d_inv[None, :], axis=1)
        if self._m_chol is not None:
            proj = innov @ self._d_inv_l  # [T, r]
            solved = cho_solve(self._m_chol, proj.T, check_finite=False).T  # [T, r]
            quad = quad - np.sum(proj * solved, axis=1)

        return float(-0.5 * (t_len * self._const_term + ar_logdet_term + float(np.sum(quad))))

    def score_trial_loglik(
        self,
        spikes_day: np.ndarray,
        day: int,
        phones: Sequence[str],
        *,
        spans: Sequence[PhonemeSpan] | None = None,
        align_mode: str = "proportional",
        alignment: str | None = None,
        whiten_ar: bool = True,
    ) -> float:
        """Exact Gaussian encoding log-likelihood ``log p(X_{0:T-1} | phones, day)`` via Woodbury identity.

        Always scores all ``T`` frames ``0..T-1`` (filling uncovered frames with the silence background
        mean), never drops trailing phones when ``T < len(phones)``, and whitens AR(1) innovations
        when ``whiten_ar=True`` so log-likelihoods match the true joint AR(1) Gaussian density.
        """
        x_can = self.canonical_map.to_canonical(spikes_day, day).astype(np.float64, copy=False)
        if x_can.ndim != 2 or len(x_can) == 0:
            raise ValueError(f"Expected 2D non-empty spikes, got shape {x_can.shape}")
        t_len = len(x_can)

        if spans is not None:
            use_spans = list(spans)
            if use_spans:
                mu = self.predict_mean(use_spans, n_bins=t_len)
            else:
                mu = np.broadcast_to(self._bg_mean[None, :], (t_len, self.canonical_map.in_channels)).copy()
            return self._score_mean_trajectory(x_can, mu, whiten_ar=whiten_ar)

        seq = [str(p) for p in phones]
        if not seq:
            raise ValueError("phones must be non-empty")

        mode = alignment if alignment is not None else align_mode
        if mode in ("proportional", "uniform"):
            mu = self._predict_mean_window(seq, t_len, 0, t_len, uniform=(mode == "uniform"))
            return self._score_mean_trajectory(x_can, mu, whiten_ar=whiten_ar)
        if mode == "rate_search":
            exp_dur = sum(self.median_durations.get(p, self.global_median_duration) for p in seq)
            windows: set[tuple[int, int]] = {(0, t_len)}
            for rate in (0.7, 0.85, 1.0, 1.15, 1.3):
                win_len = max(1, min(t_len, int(round(rate * exp_dur))))
                windows.add((0, win_len))
                windows.add((t_len - win_len, t_len))
                mid = (t_len - win_len) // 2
                windows.add((mid, mid + win_len))
            best_ll = -math.inf
            for s, e in sorted(windows):
                mu = self._predict_mean_window(seq, t_len, s, e, uniform=False)
                ll = self._score_mean_trajectory(x_can, mu, whiten_ar=whiten_ar)
                if ll > best_ll:
                    best_ll = ll
            return float(best_ll)
        raise ValueError(
            f"Unsupported align_mode={mode!r}; expected 'proportional', 'rate_search', or 'uniform'"
        )


# --------------------------------------------------------------------------- #
# 5. Balanced Synthetic Corpus Builder & Bank I/O
# --------------------------------------------------------------------------- #

def _match_total_durations(
    lengths: np.ndarray,
    target: int,
    *,
    allow_clamp: bool = True,
) -> tuple[list[int], bool]:
    """Scale positive per-phone durations to sum to ``target``; returns ``(durs, clamped)``."""
    n = len(lengths)
    if n == 0:
        raise ValueError("lengths must be non-empty")
    if target < 1:
        raise ValueError(f"target duration must be >= 1, got {target}")
    if int(lengths.sum()) == target:
        return [int(v) for v in lengths], False
    if target < n:
        if not allow_clamp:
            raise ValueError(
                f"Cannot match target total duration ({target}) < number of phones ({n}) with >= 1 bin/phone"
            )
        return [1] * n, True
    if target == n:
        return [1] * n, False
    extra = target - n
    weights = np.maximum(lengths - 1, 0).astype(np.float64)
    if not np.any(weights > 0):
        weights = np.ones(n, dtype=np.float64)
    quotas = weights * (extra / weights.sum())
    floors = np.floor(quotas).astype(np.int64)
    rem = int(extra - floors.sum())
    if rem > 0:
        order = np.argsort(-(quotas - floors), kind="stable")
        floors[order[:rem]] += 1
    return [int(v) for v in (floors + 1)], False


def _assign_deranged_donors(
    texts: Sequence[str],
    lengths: Sequence[int],
    rng: np.random.Generator,
) -> list[int]:
    """Assign each index a duration-matched donor with strictly different normalized text."""
    n = len(texts)
    norms = [normalize(t) for t in texts]
    if len(set(norms)) < 2:
        raise ValueError("Deranged control requires at least two distinct normalized prompts")

    tie = rng.random(n)
    order = sorted(range(n), key=lambda i: (lengths[i], tie[i]))
    donors = [-1] * n

    pos = 0
    while pos < n:
        size = 3 if (n - pos) == 3 else 2
        grp = order[pos:pos + size]
        pos += size
        for j, idx in enumerate(grp):
            donors[idx] = grp[(j + 1) % size]

    # Repair any pair that collided on identical normalized text by picking nearest distinct prompt.
    for idx in range(n):
        if norms[donors[idx]] != norms[idx]:
            continue
        candidates = [j for j in range(n) if norms[j] != norms[idx]]
        best = min(candidates, key=lambda j: (abs(lengths[j] - lengths[idx]), tie[j]))
        donors[idx] = best

    for idx in range(n):
        if norms[donors[idx]] == norms[idx]:
            raise RuntimeError("Failed to construct strict derangement with distinct texts")
    return donors


def _count_trials_by_day(
    trials: Sequence[NeuralTrial | Mapping[str, Any]],
) -> dict[int, int]:
    counts: dict[int, int] = defaultdict(int)
    for tr in trials:
        if isinstance(tr, Mapping):
            counts[int(tr["day"])] += 1
        else:
            counts[int(tr.day)] += 1
    return dict(counts)


class SyntheticCorpusBuilder:
    """Build label-domain orthogonal synthetic corpora across all 4 experimental arms."""

    def __init__(
        self,
        arm: str,
        g2p_fn: Callable[[str], Sequence[str]],
        *,
        splice_bank: DiphoneSpliceBank | None = None,
        generator: CanonicalPhonemeSynth | None = None,
        seen_fraction: float = 0.5,
        seed: int = 42,
        phone_vocab: Sequence[str] | None = None,
        deranged_source: str = "auto",
        day_weights: Mapping[int, float] | None = None,
        train_trials: Sequence[NeuralTrial | Mapping[str, Any]] | None = None,
    ) -> None:
        if arm not in SYNTH_ARMS:
            raise ValueError(f"Unsupported arm={arm!r}; expected one of {SYNTH_ARMS}")
        if not (0.0 <= seen_fraction <= 1.0):
            raise ValueError("seen_fraction must be in [0.0, 1.0]")
        if arm == "splice" and splice_bank is None:
            raise ValueError("arm='splice' requires splice_bank")
        if arm in ("generator", "generator_hybrid") and generator is None:
            raise ValueError(f"arm={arm!r} requires generator")
        if arm == "deranged":
            if deranged_source == "auto":
                deranged_source = "generator" if generator is not None else "splice"
            if deranged_source == "generator" and generator is None:
                raise ValueError("deranged_source='generator' requires generator")
            if deranged_source == "splice" and splice_bank is None:
                raise ValueError("deranged_source='splice' requires splice_bank")
            if deranged_source not in ("generator", "splice"):
                raise ValueError(f"Unsupported deranged_source={deranged_source!r}")

        self.arm = arm
        self.g2p_fn = g2p_fn
        self.splice_bank = splice_bank
        self.generator = generator
        self.seen_fraction = float(seen_fraction)
        self.seed = int(seed)
        self.deranged_source = deranged_source
        self._base_vocab = list(phone_vocab) if phone_vocab is not None else None
        self._default_day_weights: dict[int, float] | None = (
            {int(d): float(w) for d, w in day_weights.items()} if day_weights is not None else None
        )
        self._init_trial_day_counts: dict[int, int] | None = (
            _count_trials_by_day(train_trials) if train_trials is not None else None
        )

    def _resolve_day_probs(
        self,
        days: Sequence[int],
        *,
        day_weights: Mapping[int, float] | None,
        train_trials: Sequence[NeuralTrial | Mapping[str, Any]] | None,
    ) -> tuple[np.ndarray, str]:
        days_int = [int(d) for d in days]
        raw_weights: Mapping[int, float | int] | None = None
        source = "uniform_fallback"

        if day_weights is not None:
            raw_weights = {int(d): float(w) for d, w in day_weights.items()}
            source = "explicit_day_weights"
        elif train_trials is not None:
            raw_weights = _count_trials_by_day(train_trials)
            source = "train_trials_histogram"
        elif self._default_day_weights is not None:
            raw_weights = self._default_day_weights
            source = "init_day_weights"
        elif self._init_trial_day_counts is not None:
            raw_weights = self._init_trial_day_counts
            source = "init_train_trials_histogram"
        else:
            for obj, label in (
                (self.generator, "generator_day_trial_counts"),
                (self.splice_bank, "splice_bank_day_trial_counts"),
                (self.generator.canonical_map if self.generator is not None else None, "canonical_map_day_trial_counts"),
                (self.splice_bank.canonical_map if self.splice_bank is not None else None, "canonical_map_day_trial_counts"),
            ):
                if obj is not None and getattr(obj, "day_trial_counts", None):
                    raw_weights = obj.day_trial_counts
                    source = label
                    break

        if raw_weights is not None:
            w = np.array([float(raw_weights.get(d, 0.0)) for d in days_int], dtype=np.float64)
            if not np.all(np.isfinite(w)) or np.any(w < 0.0):
                raise ValueError(f"Day weights must be finite and non-negative, got {w.tolist()}")
            total = float(w.sum())
            if total > 0.0:
                return w / total, source
            if day_weights is not None:
                raise ValueError("Explicit day_weights has zero total weight across requested days")

        return np.full(len(days_int), 1.0 / float(len(days_int)), dtype=np.float64), "uniform_fallback"

    def _synthesize_one(
        self,
        phones: Sequence[str],
        day: int,
        rng: np.random.Generator,
        *,
        fade_bins: int,
        noise_scale: float,
        same_day_only: bool,
        durations: Sequence[int] | None = None,
    ) -> tuple[np.ndarray, list[PhonemeSpan]]:
        use_arm = self.deranged_source if self.arm == "deranged" else self.arm
        if use_arm == "splice":
            assert self.splice_bank is not None
            return self.splice_bank.synthesize(
                phones,
                day,
                rng,
                same_day_only=same_day_only,
                fade_bins=fade_bins,
                target_durations=durations,
            )
        assert self.generator is not None
        noise_mode = "matched_donor" if use_arm == "generator_hybrid" else "repeat_ar"
        return self.generator.synthesize(
            phones,
            day,
            rng,
            noise_mode=noise_mode,
            noise_scale=noise_scale,
            durations=durations,
            fade_bins=fade_bins,
        )

    def build(
        self,
        seen_texts: Sequence[str],
        target_texts: Sequence[str],
        *,
        forbidden_eval_texts: Sequence[str],
        days: Sequence[int],
        n_total: int | None = None,
        hidden_words: Iterable[str] | None = None,
        split: str = "train",
        fade_bins: int = 3,
        noise_scale: float = 1.0,
        same_day_only: bool = False,
        day_weights: Mapping[int, float] | None = None,
        train_trials: Sequence[NeuralTrial | Mapping[str, Any]] | None = None,
    ) -> tuple[list[SyntheticRecord], dict[str, Any]]:
        """Synthesize a balanced corpus mixing ``seen_fraction`` seen + target prompts."""
        _check_split(split, allowed=("train",))
        if not days:
            raise ValueError("days must be non-empty")

        clean_targets = filter_external_sentences(target_texts, forbidden_eval_texts)
        seen_pool = [s for s in seen_texts if normalize(s)]

        if n_total is None:
            if self.seen_fraction == 0.0:
                n_total = len(clean_targets)
            elif self.seen_fraction == 1.0:
                n_total = len(seen_pool)
            else:
                max_by_seen = int(len(seen_pool) / self.seen_fraction)
                max_by_tgt = int(len(clean_targets) / (1.0 - self.seen_fraction))
                n_total = max(2, min(max_by_seen, max_by_tgt))
        if n_total < 1:
            raise ValueError("n_total must be >= 1")

        n_seen = int(round(n_total * self.seen_fraction))
        n_target = n_total - n_seen
        if n_seen > 0 and not seen_pool:
            raise ValueError("seen_texts is empty while seen_fraction > 0")
        if n_target > 0 and not clean_targets:
            raise ValueError("No eligible target_texts remained after decontamination")

        rng = np.random.default_rng(self.seed)

        def _sample_pool(pool: Sequence[str], count: int) -> list[str]:
            if count == 0:
                return []
            replace = count > len(pool)
            idx = rng.choice(len(pool), size=count, replace=replace)
            return [pool[int(i)] for i in idx]

        chosen_seen = _sample_pool(seen_pool, n_seen)
        chosen_target = _sample_pool(clean_targets, n_target)

        plan: list[tuple[str, str]] = [("seen", t) for t in chosen_seen] + [("target", t) for t in chosen_target]
        perm = rng.permutation(len(plan))
        plan = [plan[int(i)] for i in perm]

        days_int = [int(d) for d in days]
        day_probs, day_sampling_source = self._resolve_day_probs(
            days_int,
            day_weights=day_weights,
            train_trials=train_trials,
        )
        day_idx = rng.choice(len(days_int), size=len(plan), replace=True, p=day_probs)
        assigned_days = [days_int[int(i)] for i in day_idx]
        phone_seqs: list[tuple[str, ...]] = []
        for _, text in plan:
            phones = tuple(str(p) for p in self.g2p_fn(text) if p)
            if not phones:
                raise ValueError(f"g2p_fn returned empty phoneme sequence for {text!r}")
            phone_seqs.append(phones)

        # Build phoneme vocab deterministically.
        if self._base_vocab is not None:
            vocab = list(self._base_vocab)
            seen_v = set(vocab)
        else:
            vocab = ["BLANK"]
            seen_v = {"BLANK"}
        for seq in phone_seqs:
            for p in seq:
                if p not in seen_v:
                    vocab.append(p)
                    seen_v.add(p)
        phone_to_id = {p: i for i, p in enumerate(vocab)}

        deranged_is_permutation: bool | None = None
        deranged_n_clamped: int = 0

        # Synthesize all items through the exact same pipeline.
        if self.arm == "deranged":
            # Synthesize source spikes per item, then pair with duration-matched distinct-text donor.
            synth_items: list[tuple[np.ndarray, list[PhonemeSpan]]] = []
            if self.deranged_source == "generator":
                assert self.generator is not None
                raw_durs = [np.asarray(self.generator.sample_durations(seq, rng), dtype=np.int64) for seq in phone_seqs]
                est_lens = [int(d.sum()) for d in raw_durs]
                donors = _assign_deranged_donors([t for _, t in plan], est_lens, rng)
                deranged_is_permutation = len(set(donors)) == len(donors)
                # Match each donor's synthesized length to its recipient's estimated duration.
                for idx, (seq, day) in enumerate(zip(phone_seqs, assigned_days, strict=True)):
                    donor_idx = donors[idx]
                    donor_seq = phone_seqs[donor_idx]
                    matched_durs, clamped = _match_total_durations(raw_durs[donor_idx], est_lens[idx], allow_clamp=True)
                    if clamped:
                        deranged_n_clamped += 1
                    spikes, spans = self._synthesize_one(
                        donor_seq,
                        day,
                        rng,
                        fade_bins=fade_bins,
                        noise_scale=noise_scale,
                        same_day_only=same_day_only,
                        durations=matched_durs,
                    )
                    synth_items.append((spikes, spans))
                records = [
                    SyntheticRecord(
                        spikes=synth_items[i][0],
                        day=assigned_days[i],
                        text=plan[i][1],
                        spike_source_text=plan[donors[i]][1],
                        phone_ids=np.asarray([phone_to_id[p] for p in phone_seqs[i]], dtype=np.int32),
                        phones=phone_seqs[i],
                        domain=plan[i][0],
                        spans=tuple(synth_items[i][1]),
                    )
                    for i in range(len(plan))
                ]
            else:
                for seq, day in zip(phone_seqs, assigned_days, strict=True):
                    synth_items.append(
                        self._synthesize_one(
                            seq,
                            day,
                            rng,
                            fade_bins=fade_bins,
                            noise_scale=noise_scale,
                            same_day_only=same_day_only,
                        )
                    )
                est_lens = [len(sp) for sp, _ in synth_items]
                donors = _assign_deranged_donors([t for _, t in plan], est_lens, rng)
                deranged_is_permutation = len(set(donors)) == len(donors)
                records = []
                for i in range(len(plan)):
                    donor_idx = donors[i]
                    target_day = assigned_days[i]
                    # C5 fix: Always render donor spikes on the recipient's assigned day so
                    # splice-deranged trials have zero day-coordinate mismatch at lead-in or day_input.
                    if assigned_days[donor_idx] == target_day:
                        donor_spikes, donor_spans = synth_items[donor_idx][0].copy(), synth_items[donor_idx][1]
                    else:
                        donor_spikes, donor_spans = self._synthesize_one(
                            phone_seqs[donor_idx],
                            target_day,
                            rng,
                            fade_bins=fade_bins,
                            noise_scale=noise_scale,
                            same_day_only=same_day_only,
                        )
                    records.append(
                        SyntheticRecord(
                            spikes=donor_spikes,
                            day=target_day,
                            text=plan[i][1],
                            spike_source_text=plan[donor_idx][1],
                            phone_ids=np.asarray([phone_to_id[p] for p in phone_seqs[i]], dtype=np.int32),
                            phones=phone_seqs[i],
                            domain=plan[i][0],
                            spans=tuple(donor_spans),
                        )
                    )
        else:
            records = []
            for (domain, text), seq, day in zip(plan, phone_seqs, assigned_days, strict=True):
                spikes, spans = self._synthesize_one(
                    seq,
                    day,
                    rng,
                    fade_bins=fade_bins,
                    noise_scale=noise_scale,
                    same_day_only=same_day_only,
                )
                records.append(
                    SyntheticRecord(
                        spikes=spikes,
                        day=day,
                        text=text,
                        spike_source_text=text,
                        phone_ids=np.asarray([phone_to_id[p] for p in seq], dtype=np.int32),
                        phones=seq,
                        domain=domain,
                        spans=tuple(spans),
                    )
                )

        metadata: dict[str, Any] = {
            "arm": self.arm,
            "seed": self.seed,
            "split": "train",
            "seen_fraction": self.seen_fraction,
            "actual_seen_fraction": n_seen / max(len(records), 1),
            "n_total": len(records),
            "n_seen": n_seen,
            "n_target": n_target,
            "n_target_input": len(target_texts),
            "n_target_after_decontam": len(clean_targets),
            "hidden_words_sha256": _hidden_words_sha256(hidden_words),
            "n_hidden_words": len(_normalize_word_set(hidden_words)),
            "phone_vocab": vocab,
            "fade_bins": int(fade_bins),
            "noise_scale": float(noise_scale),
            "same_day_only": bool(same_day_only),
            "day_sampling_source": day_sampling_source,
            "day_sampling_probs": {str(d): float(p) for d, p in zip(days_int, day_probs.tolist(), strict=True)},
        }
        if deranged_is_permutation is not None:
            metadata["deranged_is_permutation"] = bool(deranged_is_permutation)
            metadata["deranged_n_clamped_lengths"] = int(deranged_n_clamped)
            metadata["deranged_actual_lengths"] = [len(r.spikes) for r in records]
        if self.generator is not None and self.arm in ("generator", "generator_hybrid", "deranged"):
            metadata["noise_source"] = self.generator.noise_source
            metadata["n_repeat_pairs"] = self.generator.n_repeat_pairs
            metadata["repeat_frames_used"] = self.generator.repeat_frames_used
        return records, metadata


def save_synthetic_bank(
    path: str | Path,
    records: Sequence[SyntheticRecord],
    metadata: Mapping[str, Any],
) -> Path:
    """Save packed synthetic trials and JSON provenance into a compressed ``.npz`` archive."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if str(metadata.get("split", "train")).lower() == "test":
        raise ValueError("Refusing to save synthetic bank tagged with test split")

    n = len(records)
    offsets = np.zeros(n + 1, dtype=np.int64)
    phone_offsets = np.zeros(n + 1, dtype=np.int64)
    span_offsets = np.zeros(n + 1, dtype=np.int64)
    days = np.zeros(n, dtype=np.int64)

    vocab: list[str] = list(metadata.get("phone_vocab", []))
    phone_to_id = {p: i for i, p in enumerate(vocab)}
    for rec in records:
        for p in rec.phones:
            if p not in phone_to_id:
                phone_to_id[p] = len(vocab)
                vocab.append(p)
        for sp in rec.spans:
            if sp.phone not in phone_to_id:
                phone_to_id[sp.phone] = len(vocab)
                vocab.append(sp.phone)

    spike_chunks: list[np.ndarray] = []
    phone_chunks: list[np.ndarray] = []
    span_starts_list: list[np.ndarray] = []
    span_ends_list: list[np.ndarray] = []
    span_pids_list: list[np.ndarray] = []
    texts: list[str] = []
    source_texts: list[str] = []
    domains: list[str] = []

    for i, rec in enumerate(records):
        sp_arr = np.asarray(rec.spikes, dtype=np.float32)
        if sp_arr.ndim != 2:
            raise ValueError(f"Record {i} spikes must be 2D, got {sp_arr.shape}")
        spike_chunks.append(sp_arr)
        offsets[i + 1] = offsets[i] + len(sp_arr)
        days[i] = int(rec.day)

        pids = np.asarray(rec.phone_ids, dtype=np.int32)
        phone_chunks.append(pids)
        phone_offsets[i + 1] = phone_offsets[i] + len(pids)

        span_starts_list.append(np.asarray([s.start for s in rec.spans], dtype=np.int32))
        span_ends_list.append(np.asarray([s.end for s in rec.spans], dtype=np.int32))
        span_pids_list.append(np.asarray([phone_to_id[s.phone] for s in rec.spans], dtype=np.int32))
        span_offsets[i + 1] = span_offsets[i] + len(rec.spans)

        texts.append(rec.text)
        source_texts.append(rec.spike_source_text)
        domains.append(rec.domain)

    packed_spikes = np.concatenate(spike_chunks, axis=0) if spike_chunks else np.zeros((0, 0), dtype=np.float32)
    packed_phones = np.concatenate(phone_chunks, axis=0) if phone_chunks else np.zeros((0,), dtype=np.int32)
    packed_span_starts = np.concatenate(span_starts_list, axis=0) if span_starts_list else np.zeros((0,), dtype=np.int32)
    packed_span_ends = np.concatenate(span_ends_list, axis=0) if span_ends_list else np.zeros((0,), dtype=np.int32)
    packed_span_pids = np.concatenate(span_pids_list, axis=0) if span_pids_list else np.zeros((0,), dtype=np.int32)

    meta_out = dict(metadata)
    meta_out["phone_vocab"] = vocab
    text_payload = {
        "texts": texts,
        "spike_source_texts": source_texts,
        "domains": domains,
    }

    np.savez_compressed(
        out,
        spikes=packed_spikes,
        offsets=offsets,
        days=days,
        phone_ids=packed_phones,
        phone_offsets=phone_offsets,
        span_starts=packed_span_starts,
        span_ends=packed_span_ends,
        span_phone_ids=packed_span_pids,
        span_offsets=span_offsets,
        texts_json=np.asarray(json.dumps(text_payload)),
        metadata_json=np.asarray(json.dumps(meta_out, sort_keys=True)),
    )
    return out


def load_synthetic_bank(path: str | Path) -> tuple[list[SyntheticRecord], dict[str, Any]]:
    """Load synthetic trials and provenance metadata saved by ``save_synthetic_bank``."""
    with np.load(Path(path), allow_pickle=False) as z:
        metadata: dict[str, Any] = json.loads(str(z["metadata_json"]))
        text_payload = json.loads(str(z["texts_json"]))
        vocab: list[str] = list(metadata["phone_vocab"])

        spikes = z["spikes"]
        offsets = z["offsets"]
        days = z["days"]
        phone_ids = z["phone_ids"]
        phone_offsets = z["phone_offsets"]
        span_starts = z["span_starts"]
        span_ends = z["span_ends"]
        span_pids = z["span_phone_ids"]
        span_offsets = z["span_offsets"]

        texts = text_payload["texts"]
        source_texts = text_payload["spike_source_texts"]
        domains = text_payload["domains"]

        records: list[SyntheticRecord] = []
        for i in range(len(days)):
            s0, s1 = int(offsets[i]), int(offsets[i + 1])
            p0, p1 = int(phone_offsets[i]), int(phone_offsets[i + 1])
            u0, u1 = int(span_offsets[i]), int(span_offsets[i + 1])
            pids_i = phone_ids[p0:p1].copy()
            phones_i = tuple(vocab[int(pid)] for pid in pids_i.tolist())
            spans_i = tuple(
                PhonemeSpan(vocab[int(span_pids[k])], int(span_starts[k]), int(span_ends[k]))
                for k in range(u0, u1)
            )
            records.append(
                SyntheticRecord(
                    spikes=spikes[s0:s1].copy(),
                    day=int(days[i]),
                    text=str(texts[i]),
                    spike_source_text=str(source_texts[i]),
                    phone_ids=pids_i,
                    phones=phones_i,
                    domain=str(domains[i]),
                    spans=spans_i,
                )
            )
    return records, metadata


__all__ = [
    "DEFAULT_STOPWORDS",
    "SYNTH_ARMS",
    "VALID_ROTATION_MODES",
    "BOS_TOKEN",
    "EOS_TOKEN",
    "PhonemeSpan",
    "NeuralTrial",
    "SyntheticRecord",
    "normalize_words",
    "word_diphones_triphones",
    "expand_homophones",
    "hidden_phone_string_leakage_report",
    "select_hidden_words",
    "filter_hidden_trials",
    "partition_word_strata",
    "resolve_array_channel_groups",
    "DayCanonicalMap",
    "extract_phoneme_spans_from_ctc",
    "variance_preserving_crossfade",
    "DiphoneUnit",
    "DiphoneSpliceBank",
    "CanonicalPhonemeSynth",
    "SyntheticCorpusBuilder",
    "save_synthetic_bank",
    "load_synthetic_bank",
]
