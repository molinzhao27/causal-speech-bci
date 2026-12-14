#!/usr/bin/env python3
"""Build the iPhone studio's local T15 validation pack (no model or decoded text).

From the project root, with the standard cache, historical GRU alignments and MATs::

    python scripts/export_demo_conversation_pack.py --val-only

For a worktree, point --data-root at the original checkout's data directory and
--alignments at its mobile/iphone_causal_bci/.inputs/t15_past33_gru_align.npz.
To refresh the listening and attempted controls explicitly, add::

    --listening-mat data/raw/isolatedVerbalBehaviors/t15.2024.04.07_listening_raw.mat \
    --attempted-mat data/raw/isolatedVerbalBehaviors/t15.2024.04.07_attempted_raw.mat

Without the cache the historical Spikes/ files are sufficient. Without both MATs
the pack contains no partner clips. A missing optional alignment archive limits
the donor pool to the selected trials' own pre-onset frames. No zeros or model
outputs are substituted. Keep the participant recordings local like Spikes/.

For one-tap playback, optionally stage the existing trained export locally
before regenerating the Xcode project. In bash or zsh, from the repo root::

    kit=mobile/iphone_causal_bci
    src=results/paper1/coreml_v2g_small_convft_w8
    mkdir -p "$kit/.inputs/CausalV2d"
    cp -R "$src"/{CausalV2dEncoder.mlpackage,WhisperV2dDecoder.mlpackage,bundle_manifest.json,tokenizer_meta.json,day_affines.bin,sink_states.npz} "$kit/.inputs/CausalV2d/"
    (cd "$kit" && xcodegen generate)

Without an embedded model, use Choose model to open a trained export folder
on the phone. Regenerate with xcodegen after adding or removing local inputs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bit_experiments import kunz_listening as kunz  # noqa: E402

KIT = ROOT / "mobile/iphone_causal_bci"
RESOURCES = KIT / "Resources"
DATE = "2024.04.07"
LIMIT = 15_000_000
ALL_VAL_LIMIT = 900_000_000
# Curated validation examples. Trial 530 supplies a continuous 15 s pre-onset control.
SHOWCASE = (303, 430, 33, 537, 9, 4, 530)
BINARY = "conversation_pack.bin"
MANIFEST = "conversation_pack.json"


def norm_words(sentence: str) -> list[str]:
    return [w for w in re.sub(r"[^a-z0-9'\s]", " ", sentence.lower()).split() if w]


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val-only", required=True, action="store_true")
    p.add_argument("--all-val", action="store_true",
                   help="Export all 713 T15 validation trials across all 41 sessions (requires cache + all-45 alignments)")
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--cache", type=Path)
    p.add_argument("--resources", type=Path, default=RESOURCES, help="Historical phone corpus and Spikes/")
    p.add_argument("--alignments", type=Path, help="Verified historical GRU .npz (optional)")
    p.add_argument("--listening-mat", type=Path)
    p.add_argument("--attempted-mat", type=Path)
    p.add_argument("--out", type=Path, default=RESOURCES / "Conversation")
    return p


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def segment(trial, block, start, bins):
    return dict(trial=int(trial), block=int(block), start_bin=int(start), bins=int(bins))


def word(text, start, end):
    return dict(text=text, start_bin=int(start), end_bin=int(end))


class Pack:
    def __init__(self, signature, *, limit=LIMIT):
        self.limit = limit
        self.payload = bytearray()
        self.clips = []
        self._seen_ids = set()
        self._silence_days = set()
        self.index = dict(schema_version=1, split="val", participant="T15", val_index_sha256=signature,
                          dtype="<f2", channels=512, bin_ms=20, chunk_bins=16, file=BINARY, clips=self.clips)

    def add(self, key, kind, day, recorded, matrix, segments, words=()):
        x = np.ascontiguousarray(matrix, dtype="<f2")
        if (not len(x) or x.shape != (len(x), 512) or not np.isfinite(x).all()
                or np.any((x == -100).all(axis=1)) or not x.any()):
            raise ValueError(f"Invalid neural recording for {key}")
        if key in self._seen_ids or sum(s["bins"] for s in segments) != len(x):
            raise ValueError(f"Duplicate ID or bad source range for {key}")
        if (bool(words) != (kind != "silence") or
                any(not w["text"] or not 0 <= w["start_bin"] < w["end_bin"] <= len(x) for w in words)
                or any(a["end_bin"] > b["start_bin"] for a, b in zip(words, words[1:]))):
            raise ValueError(f"Invalid cue timing for {key}")
        self._seen_ids.add(key)
        if kind == "silence":
            self._silence_days.add(int(day))
        self.clips.append(dict(id=key, kind=kind, day=int(day), date=recorded,
                               normalization="past_block12" if day == -1 else "released_t15",
                               offset_bins=len(self.payload) // 1024, bins=len(x),
                               segments=segments, words=list(words)))
        self.payload.extend(x.tobytes())

    def write(self, folder):
        self.index.update(sha256=hashlib.sha256(self.payload).hexdigest())
        encoded = (json.dumps(self.index, indent=2, allow_nan=False) + "\n").encode()
        if len(encoded) + len(self.payload) >= self.limit:
            raise ValueError(f"Conversation pack exceeds the {self.limit // 1_000_000} MB budget")
        folder.mkdir(exist_ok=True, parents=True)
        # Publish the index last. Swift checks its digest before any inference.
        with tempfile.TemporaryDirectory(dir=folder) as td:
            tmp = Path(td)
            (tmp / BINARY).write_bytes(self.payload)
            (tmp / MANIFEST).write_bytes(encoded)
            for name in (BINARY, MANIFEST):
                (tmp / name).replace(folder / name)
        return self.index


def corpus(resources):
    data = json.loads((resources / "iphone_benchmark_bundle.json").read_text())
    signature = data.get("val_index_sha256", "")
    if (data.get("split") != "val" or data.get("schema_version") != 2 or data.get("max_day") != 33
            or data.get("bin_ms") != 20 or data.get("chunk_bins") != 16 or data.get("dtype", "fp16") != "fp16"
            or len(signature) != 64 or any(c not in "0123456789abcdef" for c in signature)):
        raise ValueError("Expected the historical T15 validation bundle")
    trials = {}
    for t in data["trials"]:
        i = t["trial_id"]
        if (t.get("split", "val") != "val" or type(i) is not int or i < 0 or i in trials
                or not 0 <= t["day"] <= 33 or t["bins"] <= 0 or t["spikes_file"] != f"Spikes/trial_{i}.bin"):
            raise ValueError("Invalid historical validation trial")
        trials[i] = t
    selected = [trials[i] for i in SHOWCASE if i in trials]
    if not selected:
        raise ValueError("Missing historical validation showcases")
    return signature, selected


def validated_alignments(path, signature, group, *, allow_all_days=False):
    """Read only the val member of the scratch GRU alignment archive."""
    meta = json.loads(path.with_suffix(".json").read_text())
    m = meta["manifest"]
    max_day = meta.get("pretrain_max_day")
    allowed_days = (33, 44) if allow_all_days else (33,)
    if (meta.get("scope") != "past_only_from_scratch" or meta.get("init") != "none"
            or meta.get("backbone") != "gru_phoneme_ctc" or max_day not in allowed_days
            or m.get("val_index_sha256") != signature or m.get("past") != list(range(max_day + 1))
            or sha(path) != meta.get("npz_sha256")):
        raise ValueError("Expected verified T15 validation alignments")
    offsets, days, blocks = (group[k][:] for k in ("offsets", "day_idx", "block"))
    leads = {}
    intervals = {}
    with np.load(path, allow_pickle=False) as z:
        ids, recorded, sizes, valid, iv, starts = (z["val/" + key] for key in (
            "trial_ids", "days", "n_bins", "word_intervals_valid", "word_intervals_ms", "word_intervals_offsets"))
        if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
                or not np.array_equal(np.sort(ids), np.flatnonzero(days <= max_day))
                or not np.array_equal(days[ids], recorded) or not np.array_equal(np.diff(offsets)[ids], sizes)
                or valid.shape != ids.shape or iv.ndim != 2 or iv.shape[1] != 2
                or starts.shape != (len(ids) + 1,) or not np.issubdtype(starts.dtype, np.integer)
                or starts[0] != 0 or starts[-1] != len(iv) or np.any(starts[1:] < starts[:-1])):
            raise ValueError("Validation alignments and recording index differ")
        for j, i in enumerate(ids):
            if valid[j] and starts[j] < starts[j + 1]:
                span = iv[starts[j]:starts[j + 1]]
                intervals[int(i)] = span.tolist()
                # Same 200 ms guard as conversational_streaming.silence_donor_ranges.
                n = int(span[0, 0]) // 20 - 10
                if 16 <= n < sizes[j]:
                    leads.setdefault(int(days[i]), []).append(segment(i, blocks[i], 0, n))
    return leads, intervals


def build_words(tokens, raw_intervals_ms, n_bins):
    words = []
    prev = 0
    count = len(tokens)
    for idx, (text, (a_ms, b_ms)) in enumerate(zip(tokens, raw_intervals_ms, strict=True)):
        remaining = count - idx - 1
        max_end = n_bins - remaining
        s = max(prev, min(int(a_ms) // 20, max_end - 1))
        e = max(s + 1, min(int(b_ms) // 20, max_end))
        words.append(word(text, s, e))
        prev = e
    return words


def historical(pack, trials, resources, cache=None, alignments=None, *, all_val=False):
    group = None
    leads = {}
    intervals = {}
    if cache is not None:
        if cache.attrs.get("dataset") != "brandman_2024_text" or cache.attrs.get("split", "val") != "val":
            raise ValueError("Expected a T15 cache with a validation split")
        if not isinstance(cache.get("val", getlink=True), h5py.HardLink):
            raise ValueError("Expected the native validation group")
        group = cache["val"]
        signature = hashlib.sha256()
        for name in ("day_idx", "block", "offsets"):
            signature.update(group[name][:].astype("<i8").tobytes())
        if (group.attrs.get("split", "val") != "val" or signature.hexdigest() != pack.index["val_index_sha256"]
                or group["spikes"].shape[1:] != (512,) or group["offsets"][-1] != len(group["spikes"])):
            raise ValueError("T15 validation index or channel count differs from the phone bundle")
        if alignments:
            leads, intervals = validated_alignments(alignments, signature.hexdigest(), group, allow_all_days=all_val)
            pack.index["alignment_sha256"] = sha(alignments)
    elif all_val:
        raise ValueError("--all-val requires a validation cache")
    pack.index["speech_source"] = "val_cache" if group is not None else "bundled_spikes"
    if all_val:
        if not intervals:
            raise ValueError("--all-val requires verified all-45 validation alignments")
        offsets = group["offsets"][:]
        days_arr = group["day_idx"][:]
        blocks_arr = group["block"][:]
        day_strs = group["day"].asstr()[:]
        sents = group["sentence"].asstr()[:]
        spikes_ds = group["spikes"]
        n_total = len(days_arr)
        order = [i for i in SHOWCASE if 0 <= i < n_total] + [i for i in range(n_total) if i not in SHOWCASE]
        for i in order:
            lo, hi = int(offsets[i]), int(offsets[i + 1])
            n = hi - lo
            d = int(days_arr[i])
            block = int(blocks_arr[i])
            recorded = date(*map(int, json.loads(day_strs[i]))).strftime("%Y.%m.%d")
            x = spikes_ds[lo:hi]
            tokens = norm_words(sents[i])
            words = build_words(tokens, intervals[i], n)
            pack.add(f"val-{i}", "speech", d, recorded, x, [segment(i, block, 0, n)], words)
            if d in pack._silence_days:
                continue
            donors = sorted(leads.get(d, []), key=lambda s: -s["bins"])
            if not donors and words[0]["start_bin"] >= 26:
                donors = [segment(i, block, 0, words[0]["start_bin"] - 10)]
            if not donors:
                continue
            remaining = 750 if donors[0]["bins"] >= 750 else 500
            spans, pieces = [], []
            for donor in donors:
                count = min(remaining, donor["bins"])
                if count < 1:
                    break
                j = donor["trial"]
                d_lo = int(offsets[j])
                pieces.append(spikes_ds[d_lo:d_lo + count])
                spans.append(dict(donor, bins=count))
                remaining -= count
            if pieces:
                pack.add(f"pause-{d}", "silence", d, recorded, np.concatenate(pieces), spans)
        return
    for t in trials:
        i, d, n = t["trial_id"], t["day"], t["bins"]
        recorded, block = None, -1
        if group is not None:
            lo, hi = group["offsets"][i:i + 2]
            if (group["day_idx"][i] != d or hi - lo != n
                    or group["sentence"].asstr()[i].strip() != t["ref"].strip()):
                raise ValueError(f"Validation trial {i} does not match its metadata")
            block = int(group["block"][i])
            recorded = date(*map(int, json.loads(group["day"].asstr()[i]))).strftime("%Y.%m.%d")
            x = group["spikes"][lo:hi]
        else:
            raw = resources / t["spikes_file"]
            if raw.stat().st_size != n * 1024:
                raise ValueError(f"Invalid validation recording length for {i}")
            x = np.fromfile(raw, dtype="<f2").reshape(n, 512)
        words = [word(text, a // 20, b // 20) for text, (a, b) in
                 zip(t["ref"].split(), t["word_intervals_ms"], strict=True)]
        pack.add(f"val-{i}", "speech", d, recorded, x, [segment(i, block, 0, n)], words)
        if d in pack._silence_days:
            continue
        donors = sorted(leads.get(d, []), key=lambda s: -s["bins"])
        if not donors:
            donors = [segment(i, block, 0, words[0]["start_bin"] - 10)]
        remaining = 750 if donors[0]["bins"] >= 750 else 500
        spans, pieces = [], []
        for donor in donors:
            count = min(remaining, donor["bins"])
            if count < 1:
                break
            j = donor["trial"]
            if group is not None:
                lo = int(group["offsets"][j])
                pieces.append(group["spikes"][lo:lo + count])
            else:
                pieces.append(x[:count])
            spans.append(dict(donor, bins=count))
            remaining -= count
        if pieces:
            pack.add(f"pause-{d}", "silence", d, recorded, np.concatenate(pieces), spans)


def isolated(pack, listening_mat, attempted_mat):
    listening = kunz.load_blocks(listening_mat, "listening")[15]
    attempted = kunz.load_blocks(attempted_mat, "attempted")
    speech = attempted[19]
    stats = kunz.attempted_stats(attempted, "past_block12")
    pack.index["isolated"] = dict(date=DATE, stats_behavior="attempted", stats_blocks=[12],
                                  listening_sha256=sha(listening_mat), attempted_sha256=sha(attempted_mat))
    # Native consecutive trials retain their inter-trial interval. Never label a
    # DO_NOTHING trial as either heard speech or quiet.
    spans = list(listening.spans())
    heard = {}
    for i, t in enumerate(listening.trials):
        if t.cue_word:
            heard.setdefault(t.cue_word, i)

    def heard_clip(ids):
        lo, hi = spans[ids[0]][0], spans[ids[-1]][1]
        segments = [segment(i, 15, spans[i][0], spans[i][1] - spans[i][0]) for i in ids]
        words = [word(t.cue_word, t.delay_bin - lo, t.go_bin - lo) for t in (listening.trials[i] for i in ids)]
        pack.add(f"heard-{ids[0]}-{ids[-1]}", "listening", -1, DATE,
                 kunz.standardize(listening.raw[lo:hi], stats), segments, words)

    for i in heard.values():
        heard_clip([i])
    for i in (0, 5):
        if i + 1 < len(spans) and all(t.cue_word for t in listening.trials[i:i + 2]):
            heard_clip([i, i + 1])
    seen = set()
    for i, t in enumerate(speech.trials):
        if t.cue_word not in heard or t.cue_word in seen:
            continue
        seen.add(t.cue_word)
        lo = max(0, t.go_bin - 50)
        x = speech.clip(t)
        pack.add(f"attempt-{i}", "speech", -1, DATE, kunz.standardize(x, stats),
                 [segment(i, 19, lo, len(x))], [word(t.cue_word, t.go_bin - lo, t.end_bin - lo)])
    if not seen:
        raise ValueError("No matched heard and attempted words")
    # B_kunz_rest uses only the inter-trial bins after the go epoch.
    pieces, segments, remaining = [], [], 500
    for i, (t, (_, hi)) in enumerate(zip(listening.trials, spans, strict=True)):
        if not t.cue_word:
            continue
        n = min(remaining, hi - t.end_bin)
        if n > 0:
            pieces.append(listening.raw[t.end_bin:t.end_bin + n])
            segments.append(segment(i, 15, t.end_bin, n))
            remaining -= n
        if remaining == 0:
            break
    if pieces:
        pack.add("pause-isolated", "silence", -1, DATE, kunz.standardize(np.concatenate(pieces), stats), segments)


def export(args):
    if not args.val_only or getattr(args, "split", "val") != "val":
        raise ValueError("Only --val-only is supported")
    all_val = bool(getattr(args, "all_val", False))
    signature, trials = corpus(args.resources)
    cache = args.cache or next((p / "t15_b2t25_cache.h5" for p in (args.data_root, args.data_root / "processed")
                                if (p / "t15_b2t25_cache.h5").is_file()), None)
    pack = Pack(signature, limit=ALL_VAL_LIMIT if all_val else LIMIT)
    if cache:
        default_name = "t15_all45_gru_align.npz" if all_val else "t15_past33_gru_align.npz"
        default = args.resources.parent / ".inputs" / default_name
        with h5py.File(cache, "r") as f:
            historical(pack, trials, args.resources, f,
                       args.alignments or (default if default.is_file() else None),
                       all_val=all_val)
    else:
        if args.alignments:
            raise ValueError("--alignments requires a validation cache")
        historical(pack, trials, args.resources, all_val=all_val)
    if bool(args.listening_mat) != bool(args.attempted_mat):
        raise ValueError("Pass both --listening-mat and --attempted-mat")
    folder = args.data_root / "raw/isolatedVerbalBehaviors"
    listening = args.listening_mat or folder / f"t15.{DATE}_listening_raw.mat"
    attempted = args.attempted_mat or folder / f"t15.{DATE}_attempted_raw.mat"
    if args.listening_mat or (listening.is_file() and attempted.is_file()):
        isolated(pack, listening, attempted)
    else:
        print("No paired April 7 MATs. Exporting speech and same-day pauses only.", file=sys.stderr)
    return pack.write(args.out)


if __name__ == "__main__":
    args = parser().parse_args()
    index = export(args)
    print(json.dumps(dict(counts=Counter(c["kind"] for c in index["clips"]),
                          speech_source=index["speech_source"], sha256=index["sha256"],
                          bytes=sum((args.out / name).stat().st_size for name in (BINARY, MANIFEST)))))
