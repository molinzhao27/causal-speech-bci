"""Past-turn normalization of raw neural features, in 20 ms bins."""

from collections import deque

import numpy as np


def _frames(raw, channels):
    x = np.asarray(raw, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != channels or not np.isfinite(x).all():
        raise ValueError("Expected finite raw frames with the configured channel count")
    return x


class TurnGatedFixedMixScaler:
    """Keep class moments from finalized turns. transform() only reads the frozen fit.

    T15 state indices are pre, word, mid-pause and post. T12 uses word, other.
    A cold-start prior is a pair of per-channel mean and variance vectors.
    """

    def __init__(
        self,
        n_channels,
        max_turns: int = 10,
        state_weights: tuple[float, ...] = (0.21, 0.37, 0.29, 0.13),
        cap_pre_bins: int = 180,
        cap_post_bins: int = 110,
        min_class_bins: int = 250,
        sigma_floor: float = 1e-3,
        clip_val: float = 10.0,
        prior=None,
    ):
        self.weights = np.asarray(state_weights, dtype=np.float64)
        if (
            n_channels < 1
            or max_turns < 1
            or min_class_bins < 1
            or min(cap_pre_bins, cap_post_bins) < 0
            or len(self.weights) not in (2, 4)
            or np.any(self.weights <= 0)
            or not np.isclose(self.weights.sum(), 1)
            or min(sigma_floor, clip_val) <= 0
        ):
            raise ValueError("Invalid scaler configuration")
        self.n_channels, self.cap_pre_bins, self.cap_post_bins = n_channels, cap_pre_bins, cap_post_bins
        self.min_class_bins, self.sigma_floor, self.clip_val = min_class_bins, sigma_floor, clip_val
        self.history = deque(maxlen=max_turns)
        self.n_completed = 0
        self.class_bins = np.zeros(len(self.weights), dtype=np.int64)
        mu, var = (np.zeros(n_channels), np.ones(n_channels)) if prior is None else prior
        mu, var = _frames([mu, var], n_channels)
        if (var < 0).any():
            raise ValueError("Prior variance must be nonnegative")
        self.mu_star, self.sigma_star = mu.copy(), np.maximum(np.sqrt(var), sigma_floor)
        self.prior = None if prior is None else (mu.copy(), self.sigma_star.copy())
        self.class_mean = np.tile(mu, (len(self.weights), 1))
        self.class_var = np.tile(var, (len(self.weights), 1))

    def transform(self, chunk):
        z = (_frames(chunk, self.n_channels) - self.mu_star) / self.sigma_star
        return np.clip(z, -self.clip_val, self.clip_val).astype(np.float32)

    def finalize_turn(self, raw_turn_frames, state_labels):
        x = _frames(raw_turn_frames, self.n_channels)
        labels = np.asarray(state_labels)
        if (
            not len(x)
            or labels.shape != (len(x),)
            or not np.issubdtype(labels.dtype, np.integer)
            or labels.min() < 0
            or labels.max() >= len(self.weights)
        ):
            raise ValueError("Expected one valid detector state per raw turn frame")
        if len(self.weights) == 2:
            # Keep T12's two estimated classes while bounding its two edge intervals.
            word = np.flatnonzero(labels == 0)
            first = int(word[0]) if len(word) else len(labels)
            stop = min(len(labels), int(word[-1]) + 1 + self.cap_post_bins) if len(word) else first
            start = max(0, first - self.cap_pre_bins)
            x, labels = x[start:stop], labels[start:stop]
        stats = []
        for k in range(len(self.weights)):
            group = x[labels == k]
            if len(self.weights) == 4 and k == 0:
                group = group[len(group) - min(len(group), self.cap_pre_bins) :]
            if len(self.weights) == 4 and k == 3:
                group = group[: self.cap_post_bins]
            stats.append((len(group), group.sum(axis=0), np.square(group).sum(axis=0)))
        self.class_bins += [n for n, _, _ in stats]
        self.history.append(stats)
        self.n_completed += 1
        for k, groups in enumerate(zip(*self.history)):
            counts, sums, squares = zip(*groups)
            n = sum(counts)
            if n >= self.min_class_bins:
                self.class_mean[k] = np.sum(sums, axis=0) / n
                self.class_var[k] = np.maximum(0, np.sum(squares, axis=0) / n - self.class_mean[k] ** 2)
        mu = self.weights @ self.class_mean
        var = self.weights @ (self.class_var + (self.class_mean - mu) ** 2)
        sigma = np.sqrt(var)
        fraction = len(self.history) / self.history.maxlen
        if self.prior is not None and fraction < 1:
            mu = (1 - fraction) * self.prior[0] + fraction * mu
            sigma = (1 - fraction) * self.prior[1] + fraction * sigma
        self.mu_star, self.sigma_star = mu, np.maximum(sigma, self.sigma_floor)


class AllFrameEMAScaler:
    """Stress control. Each frame updates the moments used for the next frame."""

    def __init__(self, n_channels, prior=None, tau_sec=10.0, sigma_floor=1e-3, clip_val=10.0):
        if min(tau_sec, sigma_floor, clip_val) <= 0:
            raise ValueError("Expected positive time constant, floor and clipping limit")
        mu, var = (np.zeros(n_channels), np.ones(n_channels)) if prior is None else prior
        self.mu, var = _frames([mu, var], n_channels)
        if np.any(var < 0):
            raise ValueError("Invalid prior variance")
        self.var = var.copy()
        self.frames_seen = 0
        self.alpha = -np.expm1(-0.02 / tau_sec)
        self.floor, self.clip_val = sigma_floor, clip_val

    def transform(self, chunk):
        x = _frames(chunk, len(self.mu))
        out = np.empty(x.shape, np.float32)
        for i, frame in enumerate(x):
            delta = frame - self.mu
            out[i] = np.clip(delta / np.maximum(self.floor, np.sqrt(self.var)), -self.clip_val, self.clip_val)
            self.mu += self.alpha * delta
            self.var = (1 - self.alpha) * (self.var + self.alpha * delta**2)
        self.frames_seen += len(x)
        return out


def detector_states(active, n_classes):
    """Partition a completed turn using only its saved online activity decisions."""
    active = np.asarray(active, bool)
    if n_classes == 2:
        return (~active).astype(np.int8)
    labels = np.full(len(active), 2, dtype=np.int8)
    hits = np.flatnonzero(active)
    if len(hits):
        labels[: hits[0]], labels[hits[-1] + 1 :], labels[hits] = 0, 3, 1
    else:
        labels.fill(0)
    return labels
