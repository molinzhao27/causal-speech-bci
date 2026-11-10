"""Temporal smoothing of the INPUT neural features (docs/TEMPORAL_SMOOTHING.md): a low-pass at a target window, then
decimation to one sample per window, applied to the binned T15 features (20 ms bins) before the encoder sees them.
Selected with `train_stage2.py --temporal-smoothing NAME` (an entry of configs/temporal_smoothing.yaml). Without the
flag nothing changes, not even run.json's keys.

Why the input and not the encoder output: a trainable encoder could pack the timing inside a window into its
channels, so smoothing its output would remove nothing. Smoothing the input bounds what any encoder can recover: every
later value is a function of the window samples alone.

Per trial of T bins, window W = window_ms / bin_ms bins and phase o in [0, W):
- **Windows:** window j covers bins [j·W − o, (j+1)·W − o) ∩ [0, T), so there are J = ceil((T + o) / W) of them
  (the first and the last may be partial).
- **Low-pass + decimation:**
  - `boxcar` (default): sample j is the mean of window j's bins. It is the boxcar low-pass of width W read out once per
    window, and it is invariant to any reordering of bins inside a window: timing and order below W are gone exactly.
  - `gaussian`: a Gaussian with full width at half maximum W (σ = W / 2.355, truncated at 4σ, renormalized at the
    trial edges) read out at each window's centre. Smoother spectrum, but it leaks across neighbouring windows.
- **Hold:** each sample is repeated `hold` times. hold = patch_size (5, the default) makes one window exactly one NDT
  patch token, so the encoder's tokens are windows instead of 100 ms patches and the patch shapes stay valid (the
  repeated bins are identical). hold = 1 packs patch_size windows into each token instead (also valid; not proposed).
- **Phase:** `random` (default) draws o per trial from sha256(seed, the trial's identity: day, block, length,
  sentence), so it is seeded by the run's --seed, independent of the dataset's order, and fixed: every epoch and every
  evaluation sees the same input (no augmentation). An integer fixes o for every trial.
- **Sequence length:** a trial gets J·hold samples, i.e. J encoder tokens with hold = 5, instead of ceil(T / 5): 3×
  fewer at 300 ms, 10× at 1 s, 20× at 2 s. The LLM's neural tokens shrink the same way.

Everything downstream is BIT's and unchanged: SmoothAndNoise (its 2-bin Gaussian and training noise) runs on the
held sequence, then patching, RoPE on the sample index (5 per token, as before), the projector and the LLM. The
null controls of stage2.generate see the smoothed input too (another trial's smoothed input; noise of its shape).

Computed in float64 with numpy, stored as float32 (BIT's dtype): the same bytes on any machine. Python 3.10-compatible.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "configs" / "temporal_smoothing.yaml"
BIN_MS = 20          # T15 bins (external/bit/data/brandman_2024_text/prepare_data.py)
PATCH = 5            # NDT patch_size (Stage 2 config, model.encoder.encoder.embedder.patch_size)
FILTERS = ("boxcar", "gaussian")
GAUSS_TRUNCATE = 4.0
FWHM = 2 * math.sqrt(2 * math.log(2))
DEFAULTS = {"bin_ms": BIN_MS, "filter": "boxcar", "phase": "random", "hold": PATCH}
KEYS = {"tag", "window_ms", "note", *DEFAULTS}

# The four 300 ms runs and their baselines (docs/TEMPORAL_SMOOTHING.md §3): (arm, decoder) -> baseline run.
BASELINES = {
    ("B", "AR"): "B_ssl_s42",
    ("B", "diffusion"): "B_ssl_aero-1-audio-diffusion_s42",
    ("C", "AR"): "C_ssl_l14_b1024_s42",
    ("C", "diffusion"): "C_ssl_aero-1-audio-diffusion_s42",
}


# ---------------------------------------------------------------- registry

def entry(name: str, registry: Path = REGISTRY) -> dict:
    entries = yaml.safe_load(Path(registry).read_text()) or {}
    if name not in entries:
        raise KeyError(f"{name!r} not in {registry} (have: {', '.join(entries)})")
    e = DEFAULTS | dict(entries[name]) | {"name": name}
    validate(e)
    return e


def validate(e: dict) -> None:
    unknown = set(e) - KEYS - {"name"}
    if unknown:
        raise ValueError(f"{e.get('name')}: unknown keys {sorted(unknown)}")
    if e["filter"] not in FILTERS:
        raise ValueError(f"{e.get('name')}: filter {e['filter']!r} not in {FILTERS}")
    w = e["window_ms"] / e["bin_ms"]
    if w != int(w) or w < 1:
        raise ValueError(f"{e.get('name')}: window_ms {e['window_ms']} is not a whole number of {e['bin_ms']} ms bins")
    if not isinstance(e["hold"], int) or e["hold"] < 1:
        raise ValueError(f"{e.get('name')}: hold must be a positive integer")
    if e["phase"] != "random" and not (isinstance(e["phase"], int) and 0 <= e["phase"] < w):
        raise ValueError(f"{e.get('name')}: phase must be 'random' or an integer in [0, {int(w)})")


def window_bins(e: dict) -> int:
    return int(e["window_ms"] // e["bin_ms"])


def smoothed_name(baseline: str, tag: str) -> str:
    """B_ssl_s42 -> B_ssl_<tag>_s42: the tag goes before the trailing seed."""
    head, sep, seed = baseline.rpartition("_s")
    if not sep or not seed.isdigit():
        raise ValueError(f"{baseline}: expected a name ending in _s<seed>")
    return f"{head}_{tag}_s{seed}"


# ---------------------------------------------------------------- the transform

def trial_key(rec: dict) -> str:
    """A trial's identity, independent of the dataset's order: day, block, length, sentence."""
    block = rec.get("block")
    return json.dumps([str(rec.get("day")), None if block is None else int(block), int(len(rec["spikes"])),
                       rec.get("sentence")])


def phase_of(e: dict, seed: int, key: str) -> int:
    w = window_bins(e)
    if e["phase"] != "random":
        return int(e["phase"])
    h = hashlib.sha256(f"temporal_smoothing|{int(seed)}|{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") % w


def n_windows(n_bins: int, w: int, phase: int) -> int:
    return -(-(int(n_bins) + int(phase)) // int(w))


def window_edges(n_bins: int, w: int, phase: int) -> np.ndarray:
    """Bin edges [J + 1]: window j is bins [edges[j], edges[j + 1]). Strictly increasing (phase < w)."""
    if not 0 <= phase < w:
        raise ValueError(f"phase {phase} not in [0, {w})")
    j = n_windows(n_bins, w, phase)
    return np.clip(np.arange(j + 1) * w - phase, 0, n_bins)


def lowpass_matrix(n_bins: int, w: int, phase: int, filt: str = "boxcar") -> np.ndarray:
    """[J, n_bins] float64, rows summing to 1: sample j = row j @ x."""
    edges = window_edges(n_bins, w, phase)
    m = np.zeros((len(edges) - 1, n_bins))
    if filt == "boxcar":
        for j, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            m[j, a:b] = 1.0 / (b - a)
        return m
    if filt != "gaussian":
        raise ValueError(filt)
    sigma = w / FWHM
    bins = np.arange(n_bins)
    for j in range(len(edges) - 1):
        c = j * w - phase + (w - 1) / 2
        d = (bins - c) / sigma
        row = np.where(np.abs(d) <= GAUSS_TRUNCATE, np.exp(-0.5 * d * d), 0.0)
        if row.sum() == 0:  # a centre beyond the truncation of every bin cannot happen for phase < w; guard anyway
            row[int(np.clip(round(c), 0, n_bins - 1))] = 1.0
        m[j] = row / row.sum()
    return m


def smooth(x: np.ndarray, w: int, phase: int = 0, filt: str = "boxcar", hold: int = 1) -> np.ndarray:
    """x [T, C] -> [J · hold, C] float32: the low-passed samples, one per window, each repeated `hold` times."""
    x64 = np.asarray(x, dtype=np.float64)
    if x64.ndim != 2 or len(x64) == 0:
        raise ValueError(f"expected [T > 0, C] features, got {x64.shape}")
    if filt == "boxcar":
        edges = window_edges(len(x64), w, phase)
        y = np.add.reduceat(x64, edges[:-1], axis=0) / np.diff(edges)[:, None]
    else:
        y = lowpass_matrix(len(x64), w, phase, filt) @ x64
    y = y.astype(np.float32)
    return np.ascontiguousarray(np.repeat(y, hold, axis=0) if hold > 1 else y)


def transform_trial(rec: dict, e: dict, seed: int) -> tuple[np.ndarray, int]:
    """(the trial's smoothed features as the encoder gets them, its phase)."""
    o = phase_of(e, seed, trial_key(rec))
    return smooth(rec["spikes"], window_bins(e), o, e["filter"], e["hold"]), o


def _stats(v) -> dict:
    v = np.asarray(v, dtype=np.float64)
    return {"mean": float(v.mean()), "median": float(np.median(v)), "min": int(v.min()), "max": int(v.max())} \
        if len(v) else {}


def plan_digest(phases: list[int], lengths: list[int]) -> str:
    return hashlib.sha256(json.dumps([list(map(int, phases)), list(map(int, lengths))]).encode()).hexdigest()


def apply_to_dataset(dataset: dict, name: str, seed: int, patch_size: int | None = PATCH,
                     registry: Path = REGISTRY) -> dict:
    """Smooth every split's `spikes` (dataset[split] = list of BIT records), replacing each split's list with new
    record dicts (other keys shared). Returns the report for run.json: the entry, and per split the lengths before
    and after, the encoder tokens, and a digest of the phases and lengths (the probe recomputes it)."""
    e = entry(name, registry)
    w = window_bins(e)
    if patch_size and e["hold"] != 1 and e["hold"] % patch_size:
        raise ValueError(f"{name}: hold {e['hold']} is neither 1 nor a multiple of patch_size {patch_size}")
    rep = {"name": name, "entry": e, "window_bins": w, "seed": int(seed), "patch_size": patch_size,
           "windows_per_token": (patch_size / e["hold"]) if patch_size else None, "splits": {}}
    for split, recs in dataset.items():
        out, phases, before, after = [], [], [], []
        for rec in recs:
            x, o = transform_trial(rec, e, seed)
            out.append(dict(rec, spikes=x))
            phases.append(o)
            before.append(len(rec["spikes"]))
            after.append(len(x))
        dataset[split] = out
        tokens = [-(-n // patch_size) for n in after] if patch_size else after
        base_tokens = [-(-n // patch_size) for n in before] if patch_size else before
        rep["splits"][split] = {"n_trials": len(out), "bins_before": _stats(before), "samples_after": _stats(after),
                                "encoder_tokens_before": _stats(base_tokens), "encoder_tokens_after": _stats(tokens),
                                "digest": plan_digest(phases, before)}
    return rep


def split_digest(recs: list[dict], e: dict, seed: int) -> str:
    """The digest apply_to_dataset reports for these (unsmoothed) records."""
    return plan_digest([phase_of(e, seed, trial_key(r)) for r in recs], [len(r["spikes"]) for r in recs])
