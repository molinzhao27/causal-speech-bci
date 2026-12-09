"""Pooled ordering estimates and paired session inference for continuous replay."""

from collections import Counter, defaultdict

import numpy as np


RATIOS = {
    "stream_wer": ("stream_edits", "reference_words", 1),
    "live_stream_wer": ("live_stream_edits", "reference_words", 1),
    "delivered_turn_wer": ("delivered_turn_edits", "reference_words", 1),
    "live_delivered_turn_wer": ("live_delivered_turn_edits", "reference_words", 1),
    "gap_gate_fire_rate": ("gap_gate_above", "gap_gate_samples", 1),
    "listening_live_arrival_fwpm": ("gap_live_words_by_arrival", "gap_bins", 3000),
    "listening_fwpm": ("gap_live_words", "gap_bins", 3000),
    "revised_listening_fwpm": ("gap_final_words", "gap_bins", 3000),
    "listening_false_wakes_per_min": ("gap_wakes", "gap_bins", 3000),
}
COUNTS = ("expected_turns", "delivered_turns", "missed_turns", "extra_turns", "gap_spanning_turns_count", "rollover_count")


def sign_flip(session_deltas):
    """Exact two-sided test on paired integer event totals in recorded order."""
    dist = Counter({0: 1})
    for d in session_deltas:
        nxt = Counter()
        for value, count in dist.items():
            nxt[value + int(d)] += count
            nxt[value - int(d)] += count
        dist = nxt
    observed = abs(sum(session_deltas))
    return sum(n for z, n in dist.items() if abs(z) >= observed) / sum(dist.values())


def estimate(num, den, draws, scale):
    # Matrices have one row per ordering and one column per independent session.
    if not den.sum():
        return None
    by_seed = scale * num.sum(axis=1) / den.sum(axis=1)
    x, y = num[0, draws].sum(axis=1), den[0, draws].sum(axis=1)
    sensitivity = by_seed[1:]
    valid = y > 0
    return dict(
        mean=float(by_seed[0]), ordering_mean=float(sensitivity.mean()),
        session_bootstrap_ci95=np.percentile(scale * x[valid] / y[valid], [2.5, 97.5]).tolist(),
        ordering_sd=float(sensitivity.std(ddof=1)) if len(sensitivity) > 1 else None,
        ordering_min=float(sensitivity.min()),
        ordering_max=float(sensitivity.max()),
    )


def multi_seed_summary(rows):
    groups = defaultdict(dict)
    for r in rows:
        key = r["suite"], r["wake_mode"], r["arm"]
        index = r["ordering_seed"], r["day"]
        if index in groups[key]:
            raise ValueError("Duplicate ordering and session")
        groups[key][index] = r
    estimates, contrasts = [], []
    for (suite, mode, arm), group in groups.items():
        seeds = ["recorded", *sorted({s for s, _ in group if s != "recorded"})]
        days = sorted({d for _, d in group})
        draws = np.random.default_rng(20261203).integers(len(days), size=(10000, len(days)))

        def matrix(data, key):
            return np.array([[data[s, d][key] for d in days] for s in seeds], dtype=np.int64)

        base = dict(
            suite=suite, wake_mode=mode, primary_order="recorded", order_key=next(iter(group.values()))["order_key"],
            ordering_seeds=seeds[1:], sessions=len(days), resamples=len(draws)
        )
        item = dict(**base, arm=arm, per_ordering={})
        for s in seeds:
            item["per_ordering"][s] = {k: sum(group[s, d][k] for d in days) for k in COUNTS}
        for label, (n, d, factor) in RATIOS.items():
            num, den = matrix(group, n), matrix(group, d)
            item[label] = estimate(num, den, draws, factor)
            for i, s in enumerate(seeds):
                item["per_ordering"][s][label] = (
                    float(factor * num[i].sum() / den[i].sum()) if den[i].sum() else None
                )
        estimates.append(item)
        comparisons = []
        if arm in ("B_kunz_rest", "C_kunz_listening"):
            other, label = {
                "B_kunz_rest": ("A_same_session_silence", "seam_effect"),
                "C_kunz_listening": ("B_kunz_rest", "listening_effect"),
            }[arm]
            comparisons.append((label, groups[suite, mode, other], False))
        if suite == "full_seq" and ("full_seq_released", mode, arm) in groups:
            comparisons.append(("adaptive_minus_released", groups["full_seq_released", mode, arm], False))
        comparisons.append(("revised_minus_live", group, True))
        for contrast, other_group, live in comparisons:
            if group.keys() != other_group.keys() or any(
                group[idx][k] != other_group[idx][k]
                for idx in group
                for k in ("trial_ids", "gap_spans", "boundaries")
            ):
                raise ValueError("Paired contrasts require identical trial order, boundaries and gaps")
            item = dict(**base, arm=arm, contrast=contrast)
            for metric, (n, d, factor) in RATIOS.items():
                if live and metric not in ("stream_wer", "delivered_turn_wer"):
                    continue
                den = matrix(group, d)
                if not np.array_equal(den, matrix(other_group, d)):
                    raise ValueError("Paired contrasts require identical sessions, orderings and exposures")
                diff = matrix(group, n) - matrix(other_group, "live_" + n if live else n)
                result = estimate(diff, den, draws, factor)
                if result is not None:
                    result["session_sign_flip_p"] = sign_flip(diff[0])
                item[metric] = result
            contrasts.append(item)
    return dict(
        estimates=estimates,
        paired_contrasts=contrasts,
        population="Historical validation sessions conditional on checkpoint and recorded gap sources.",
    )
