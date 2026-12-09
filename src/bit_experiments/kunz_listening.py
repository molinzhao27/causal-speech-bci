"""Block-continuous T15 isolated verbal behaviors on 2024.04.07."""

from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat


BLOCKS = {"listening": (6, 15), "attempted": (12, 19), "mouthed": (9, 17), "reading": (3, 13)}
SCALERS = (
    "past_block12",
    "ref_attempted",
    "listening_only_rolling",
    "ref_attempted_b2t_windows",
    "rolling_contiguous_segments",
)


@dataclass(frozen=True)
class Trial:
    block_id: int
    delay_bin: int
    go_bin: int
    end_bin: int
    cue_word: str

    @property
    def is_do_nothing(self):
        return not self.cue_word


@dataclass
class Block:
    block_id: int
    behavior: str
    raw: np.ndarray
    trials: list[Trial]

    def clip(self, trial):
        start = max(0, trial.go_bin - 50) if self.behavior in ("attempted", "mouthed") else trial.delay_bin
        return self.raw[start : trial.end_bin + 4]

    def spans(self):
        starts = [t.delay_bin for t in self.trials]
        return zip([0] + starts[1:], starts[1:] + [len(self.raw)], strict=True)


def _strings(cells):
    return [str(np.asarray(cell).item()).strip() for cell in cells.ravel()]


def load_blocks(path, behavior):
    path = Path(path)
    if behavior not in BLOCKS or path.name != f"t15.2024.04.07_{behavior}_raw.mat":
        raise ValueError("Expected the T15 2024.04.07 isolated file for the requested behavior")
    m = loadmat(
        path,
        variable_names=[
            "binnedTX",
            "spikePow",
            "binSize",
            "blockNum",
            "chanSetNames",
            "chanSets",
            "goTrialEpochs",
            "delayTrialEpochs",
            "trialCues",
            "cueList",
        ],
    )
    tx, sbp, ids = m["binnedTX"], m["spikePow"], m["blockNum"].ravel()
    if tx.shape != (len(ids), 256) or tx.shape != sbp.shape or m["binSize"].item() != 10:
        raise ValueError("Expected 256 TX plus 256 SBP channels at 10 ms")
    arrays = dict(zip(_strings(m["chanSetNames"]), m["chanSets"].ravel(), strict=True))
    if set(arrays) != {"i6v", "M1", "55b", "s6v"}:
        raise ValueError("Missing or unexpected T15 channel sets")
    for k, name in enumerate(("i6v", "M1", "55b", "s6v")):
        if not np.array_equal(arrays[name].ravel(), np.arange(1, 65) + 64 * k):
            raise ValueError("Unexpected channel order")
    delay = m["delayTrialEpochs"].astype(int)[:, 0] - 1
    go, end = (m["goTrialEpochs"].astype(int) - [1, 0]).T
    names = _strings(m["cueList"])
    cue_ids = m["trialCues"].ravel().astype(int)
    if (
        len(delay) != len(go)
        or len(go) != len(cue_ids)
        or np.any(np.diff(delay) <= 0)
        or np.any(delay < 0)
        or np.any(delay > go)
        or np.any(go >= end)
        or np.any(end > len(ids))
        or np.any(cue_ids < 1)
        or np.any(cue_ids > len(names))
    ):
        raise ValueError("Invalid trial epochs or cue IDs")
    blocks = {}
    edges = np.r_[0, np.flatnonzero(np.diff(ids)) + 1, len(ids)]
    for lo, hi in zip(edges[:-1], edges[1:]):
        bid = int(ids[lo])
        if bid in blocks or bid not in BLOCKS[behavior]:
            raise ValueError("Unexpected or disjoint block")
        size = (hi - lo) // 2
        cut = lo + 2 * size
        raw = np.concatenate(
            (
                tx[lo:cut:2].astype(np.float64) + tx[lo + 1 : cut : 2],
                (sbp[lo:cut:2].astype(np.float64) + sbp[lo + 1 : cut : 2]) * 0.5,
            ),
            axis=1,
        )
        trials = []
        for i in np.flatnonzero((go >= lo) & (go < hi)):
            if delay[i] < lo or end[i] > hi:
                raise ValueError("Trial crosses block boundary")
            cue = names[cue_ids[i] - 1].lower()
            trials.append(
                Trial(
                    bid,
                    int((delay[i] - lo) // 2),
                    int((go[i] - lo) // 2),
                    int((end[i] - lo) // 2),
                    "" if cue in ("do_nothing", "donothing") else cue,
                )
            )
        if not trials:
            raise ValueError("Missing trial epochs")
        blocks[bid] = Block(bid, behavior, raw, trials)
    if set(blocks) != set(BLOCKS[behavior]):
        raise ValueError(f"Missing expected {behavior} block")
    return blocks


def attempted_stats(attempted, mode):
    ids = {"past_block12": (12,), "ref_attempted": (12, 19), "ref_attempted_b2t_windows": (12, 19)}[mode]
    # The released listening ref clips use the converter's delay_go window for the reference file too.
    clips = (
        attempted[i].raw[t.delay_bin : t.end_bin + 4] if mode == "ref_attempted" else attempted[i].clip(t)
        for i in ids
        for t in attempted[i].trials
    )
    samples = np.concatenate(list(clips))
    return samples.mean(axis=0), samples.std(axis=0)


def standardize(raw, stats):
    mu, sd = stats
    z = np.divide(raw - mu, sd, out=np.zeros_like(raw, dtype=np.float64), where=sd > 0)
    return np.clip(z, -10, 10).astype(np.float32)


def normalized_blocks(blocks, attempted, mode):
    """Apply the clip-pool rule also to the inter-trial bins of each trial."""
    fixed = (
        None
        if mode in ("listening_only_rolling", "rolling_contiguous_segments")
        else attempted_stats(attempted, mode)
    )
    history = deque(maxlen=10)
    result = {}
    for bid, block in sorted(blocks.items()):
        if fixed is None:
            z = np.empty(block.raw.shape, np.float32)
            for t, (lo, hi) in zip(block.trials, block.spans(), strict=True):
                history.append(block.raw[lo:hi] if mode == "rolling_contiguous_segments" else block.clip(t))
                pool = np.concatenate(history)
                z[lo:hi] = standardize(block.raw[lo:hi], (pool.mean(axis=0), pool.std(axis=0)))
        else:
            z = standardize(block.raw, fixed)
        sources = [] if fixed is None else [12] if mode == "past_block12" else [12, 19]
        result[bid] = (
            z,
            dict(
                norm=mode,
                stats_blocks=sources,
                uses_later_block_stats=any(b > bid for b in sources),
                stats_behavior=block.behavior if fixed is None else "attempted",
                current_inclusive=fixed is None,
                uses_same_block_stats=fixed is None or bid in sources,
                past_only_reference=bool(sources and max(sources) < bid),
            ),
        )
    return result


class SegmentPool:
    """Shuffle distinct contiguous pieces without replacement before recycling."""

    def __init__(self, segments, rng):
        self.segments = [(key, value) for key, value in segments if len(value)]
        if not self.segments:
            raise ValueError("Empty segment pool")
        self.rng, self.order, self.counts = rng, [], Counter()
        self.offset = 0

    def take(self, bins):
        parts, uses = [], []
        while bins:
            if not self.order:
                self.order = self.rng.permutation(len(self.segments)).tolist()
            key, x = self.segments[self.order[-1]]
            if self.offset == 0:
                self.counts[key] += 1
            n = min(bins, len(x) - self.offset)
            parts.append(x[self.offset : self.offset + n])
            uses.append((key, self.offset, self.offset + n))
            self.offset += n
            bins -= n
            if self.offset == len(x):
                self.order.pop()
                self.offset = 0
        return np.concatenate(parts), uses


def quantum_segments(source, start, stop, signal):
    """Partition an eligible range into distinct 0.32 s pieces on its own grid."""
    for pos in range(start, stop - 15, 16):
        yield f"{source}/{pos}-{pos + 16}", signal[pos:pos + 16]


def splice_segments(blocks, signals, arm, gap_bins=None):
    """Use ITIs for rest. The DO_NOTHING audio content is undocumented."""
    for bid, block in sorted(blocks.items()):
        if arm in ("B_kunz_rest", "C_kunz_listening") and bid != 15:
            continue
        if arm == "C_kunz_listening" and gap_bins:
            # Keep native timing, including the ITI between consecutive heard cues.
            # Windows start on a heard cue, never cross a DO_NOTHING trial, and do not overlap.
            available = 0
            for i, t in enumerate(block.trials):
                if t.is_do_nothing or t.delay_bin < available:
                    continue
                stop = t.delay_bin + gap_bins
                if stop > len(block.raw) or any(
                    u.is_do_nothing and u.delay_bin < stop for u in block.trials[i + 1:]
                ):
                    continue
                yield f"{bid}/{i}/{t.delay_bin}-{stop}", signals[bid][t.delay_bin:stop]
                available = stop
            continue
        for i, (t, (_, hi)) in enumerate(zip(block.trials, block.spans(), strict=True)):
            if arm == "B_kunz_rest":
                start, stop = t.end_bin, hi
            elif t.is_do_nothing:
                continue
            elif arm == "C_kunz_listening":
                start, stop = t.delay_bin, t.go_bin
            elif arm == "D_kunz_attempted":
                start, stop = t.go_bin, t.end_bin
            else:
                raise ValueError("Unknown splice arm")
            if arm == "D_kunz_attempted":
                yield from quantum_segments(f"{bid}/{i}", start, stop, signals[bid])
            elif stop > start:
                yield f"{bid}/{i}/{start}-{stop}", signals[bid][start:stop]
