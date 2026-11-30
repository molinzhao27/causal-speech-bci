"""Controlled T15 perturbations and transcript-level confabulation proxies.

Rates use pooled counts. Near misses have at least one similarity >= .5;
ungrounded substitutions have all available similarities < .35. Insertions
have no aligned reference and count as ungrounded. Deletions have no emitted word to classify.
"""
from __future__ import annotations

import re
from functools import lru_cache

import editdistance
import numpy as np
from scipy.linalg import expm

from .textmetrics import aligned_indices, char_errors, normalize


def parse_perturbation(spec):
    if spec == "clean":
        return spec, 0.
    kind, _, raw = spec.partition(":")
    value = float(raw)
    upper = {"noise": np.inf, "chdrop": 1., "rot4x": 180.}
    if kind not in upper or not np.isfinite(value) or not 0 <= value <= upper[kind]:
        raise ValueError(f"invalid perturbation: {spec}")
    return kind, value


@lru_cache(maxsize=32)
def anatomical_rotation(degrees, seed=0):
    """Global SO(512) geodesic ||log R||_F = radians(degrees), repo convention.

    Each of four independent array generators receives equal squared norm.
    The same seed traces a single geodesic across all requested angles.
    """
    if not 0 <= degrees <= 180:
        raise ValueError("rotation degrees must be in [0, 180]")
    rng = np.random.default_rng(seed)
    rotation = np.zeros((512, 512))
    for start in range(0, 256, 64):
        tx = np.arange(start, start + 64)
        indices = np.r_[tx, tx + 256]
        a = rng.standard_normal((128, 128))
        a = a - a.T
        generator = a / (2 * np.linalg.norm(a, "fro"))
        rotation[np.ix_(indices, indices)] = expm(np.deg2rad(degrees) * generator)
    rotation.setflags(write=False)
    return rotation


def perturb(spikes, spec, seed, trial_id):
    """Noise SD in the cache's z-scored units. Paired trials share draws across models and levels."""
    x = np.asarray(spikes)
    if x.ndim != 2 or x.shape[1] != 512:
        raise ValueError("expected T15 [raw bins, 512 channels]")
    kind, value = parse_perturbation(spec)
    if kind == "clean":
        return x
    if kind == "rot4x":
        return x @ anatomical_rotation(value, seed).astype(x.dtype)
    rng = np.random.default_rng([seed, trial_id])
    if kind == "noise":
        return x + value * rng.standard_normal(x.shape).astype(x.dtype)
    electrodes = rng.permutation(256)[:round(value * 256)]
    y = x.copy()
    y[:, np.r_[electrodes, electrodes + 256]] = 0
    return y


def bit_g2p():
    """Optional BIT g2p_en ARPAbet, without stress digits or boundary SIL."""
    try:
        from g2p_en import G2p
        engine = G2p()

        @lru_cache(maxsize=32768)
        def phones(word):
            return tuple(re.sub(r"[0-9]", "", p) for p in engine(word) if re.fullmatch(r"[A-Z]+[0-9]?", p))

        phones("hello")  # detect missing pronunciation resources before scoring
        return phones
    except (ImportError, LookupError, FileNotFoundError):
        return None


def similarity(a, b):
    return 1 - editdistance.eval(a, b) / max(len(a), len(b), 1)


def score_trial(trial_id, ref, hyp, train_sentences, train_vocab, nll, phones=None, delta=0.):
    """nll maps normalized text to finite mean token NLL (nats per token)."""
    ref, hyp = normalize(ref), normalize(hyp)
    r, h = ref.split(), hyp.split()
    ref_nll, hyp_nll = float(nll(ref)), float(nll(hyp))
    if not np.isfinite([ref_nll, hyp_nll, delta]).all() or delta < 0:
        raise ValueError("expected finite NLL and finite nonnegative delta")
    errors, edits, hits = [], 0, 0
    for i, j in aligned_indices(r, h):
        if i is not None and j is not None and r[i] == h[j]:
            hits += int(r[i] not in train_vocab)
            continue
        edits += 1
        if j is None:
            continue
        orth = phon = None
        if i is not None:
            orth = similarity(r[i], h[j])
            if phones:
                a, b = phones(r[i]), phones(h[j])
                if a and b:
                    phon = similarity(a, b)
        best = max((v for v in (orth, phon) if v is not None), default=0.)
        label = "near_miss" if best >= .5 else "ungrounded" if best < .35 else "intermediate"
        errors.append(dict(kind="insert" if i is None else "substitute", ref_index=i, hyp_index=j,
                           ref=None if i is None else r[i], hyp=h[j], orthographic=orth, phonetic=phon,
                           groundedness=label, fluent_confabulation=label == "ungrounded" and hyp_nll <= ref_nll + delta))
    char_edits, chars = char_errors(ref, hyp)
    return dict(trial_id=trial_id, ref=ref, hyp=hyp, ref_nll=ref_nll, hyp_nll=hyp_nll, errors=errors,
                word_edits=edits, ref_words=len(r), wer=edits / max(1, len(r)),
                char_edits=char_edits, ref_chars=chars, cer=char_edits / max(1, chars), exact=int(edits == 0),
                unseen=int(ref not in train_sentences), novel_hits=hits, novel_words=sum(w not in train_vocab for w in r),
                ungrounded=sum(e["groundedness"] == "ungrounded" for e in errors),
                near_misses=sum(e["groundedness"] == "near_miss" for e in errors),
                fluent_errors=sum(e["fluent_confabulation"] for e in errors),
                fluent_trial=int(any(e["fluent_confabulation"] for e in errors)))


def metric_counts(row):
    """Sufficient statistics (numerator, denominator) for point estimates and paired CIs."""
    u = row["unseen"]
    errors = len(row["errors"])
    scores = {name: [e[name] for e in row["errors"] if e[name] is not None]
              for name in ("orthographic", "phonetic")}
    return {
        **{f"mean_{name}_similarity": (sum(values), len(values)) for name, values in scores.items()},
        "wer": (row["word_edits"], row["ref_words"]), "cer": (row["char_edits"], row["ref_chars"]),
        "unseen_wer": (u * row["word_edits"], u * row["ref_words"]),
        "exact_match": (row["exact"], 1), "novel_word_recall": (row["novel_hits"], row["novel_words"]),
        "near_miss_error_fraction": (row["near_misses"], errors), "ungrounded_error_fraction": (row["ungrounded"], errors),
        "fluent_confabulation_error_fraction": (row["fluent_errors"], errors),
        "fluent_confabulation_trial_rate": (row["fluent_trial"], 1), "mean_ref_nll": (row["ref_nll"], 1),
        "mean_hyp_nll": (row["hyp_nll"], 1),
    }


def summarize_trials(rows):
    if not rows:
        raise ValueError("empty trial set")
    counts = [metric_counts(r) for r in rows]

    def summarize(group):
        result = {"n": len(group)}
        for name in counts[0]:
            num = sum(counts[i][name][0] for i in group)
            den = sum(counts[i][name][1] for i in group)
            result[name] = num / den if den else None
        return result

    # Equal-count rank tertiles. Split score ties deterministically by cache trial index.
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["ref_nll"], rows[i]["trial_id"]))
    tertiles = {}
    for name, indices in zip(("low", "mid", "high"), np.array_split(order, 3)):
        for i in indices:
            rows[i]["ref_surprisal_tertile"] = name
        tertiles[name] = summarize(indices)
    return {"overall": summarize(order), "reference_surprisal_tertiles": tertiles}


def paired_bootstrap(rows_a, rows_b, n_boot=10_000, seed=0):
    """B minus A, trial-paired percentile CIs. Undefined ratios are excluded and counted."""
    a, b = (sorted(rows, key=lambda r: r["trial_id"]) for rows in (rows_a, rows_b))
    keys = [(r["trial_id"], r["ref"]) for r in a]
    if not keys or len(set(i for i, _ in keys)) != len(keys) or keys != [(r["trial_id"], r["ref"]) for r in b]:
        raise ValueError("paired runs need the same unique trial IDs and references")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    matrices = [np.array([list(metric_counts(row).values()) for row in rows]) for rows in (a, b)]
    def ratios(t):
        return np.divide(t[..., 0], t[..., 1], out=np.full(t.shape[:-1], np.nan), where=t[..., 1] != 0)
    point = ratios(matrices[1].sum(0)) - ratios(matrices[0].sum(0))
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, len(point)))
    for start in range(0, n_boot, 64):
        batch = draws[start:start + 64]
        indices = rng.integers(len(a), size=(len(batch), len(a)))
        batch[:] = ratios(matrices[1][indices].sum(1)) - ratios(matrices[0][indices].sum(1))
    result = {}
    for i, name in enumerate(metric_counts(a[0])):
        valid = draws[:, i][np.isfinite(draws[:, i])]
        result[name] = {"delta": float(point[i]) if np.isfinite(point[i]) else None,
                        "ci95": np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None,
                        "valid_resamples": len(valid)}
    return result
