#!/usr/bin/env python3
"""Measure standalone silence & passive-listening hallucinations in offline FETTUCCINE Base."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments import fettuccine_data as fd
from bit_experiments.textmetrics import normalize as normalize_text


def load_offline_fettuccine(ckpt_dir: Path, device: torch.device):
    info = fd.read_run_info(ckpt_dir)
    ckpt, digest = fd.load_checkpoint(ckpt_dir / "BEST.pt")
    backbone = WhisperForConditionalGeneration.from_pretrained(ckpt_dir / "backbone", local_files_only=True)
    tokenizer = WhisperTokenizerFast.from_pretrained(ckpt_dir / "backbone", local_files_only=True)
    model = fd.teacher_from_metadata(backbone, info)
    fd.restore(model, ckpt["model"])
    model.configure("zero_shot", "off")
    model.to(device).eval()
    return model, tokenizer, digest


@torch.no_grad()
def decode_clips(model, tokenizer, clips: list[np.ndarray], device: torch.device, batch_size: int = 16, max_tokens: int = 64):
    texts = []
    for i in range(0, len(clips), batch_size):
        batch = [torch.from_numpy(np.ascontiguousarray(c, dtype=np.float32)).to(device) for c in clips[i : i + batch_size]]
        res = model.greedy(batch, tokenizer.prefix_tokens, max_tokens)
        for r in res:
            texts.append(tokenizer.decode(r.tokens, skip_special_tokens=True).strip())
    return texts


def summarize_nonspeech(name: str, clips: list[np.ndarray], texts: list[str], extra_meta: list[str] | None = None):
    total_s = sum(len(c) * 0.02 for c in clips)
    norm_words = [normalize_text(t).split() for t in texts]
    n_nonempty = sum(1 for w in norm_words if len(w) > 0)
    total_words = sum(len(w) for w in norm_words)
    fwpm = total_words / (total_s / 60.0) if total_s > 0 else 0.0
    examples = []
    for idx, (c, raw, w) in enumerate(zip(clips, texts, norm_words)):
        if w and len(examples) < 10:
            ex = {"idx": idx, "dur_s": round(len(c) * 0.02, 2), "hyp": raw, "n_words": len(w)}
            if extra_meta is not None:
                ex["cue"] = extra_meta[idx]
            examples.append(ex)
    return {
        "cohort": name,
        "n_clips": len(clips),
        "total_duration_s": round(total_s, 2),
        "nonempty_clips": n_nonempty,
        "nonempty_rate": round(n_nonempty / max(1, len(clips)), 4),
        "total_hallucinated_words": total_words,
        "words_per_clip": round(total_words / max(1, len(clips)), 3),
        "fwpm": round(fwpm, 2),
        "examples": examples,
    }


def load_kunz_npz(path: Path):
    d = np.load(path, allow_pickle=True)
    feats = d["features"]
    offs = d["offsets"]
    cues = d["label_cue_name"].tolist()
    clips = [feats[offs[i] : offs[i + 1]] for i in range(len(cues))]
    return clips, cues, json.loads(str(d["info"].item()))


def build_pure_silence_clips(cache_path: Path, max_day: int = 33, n_clips: int = 60, target_bins: int = 250):
    """Build standalone 5.0s pure-silence clips from real T15 val pre-speech silence (first 0.5s of val trials)."""
    with h5py.File(cache_path, "r") as f:
        val = fd.CacheSplit(f, "val", allow_test=False)
        segments = []
        for i in range(len(val.days)):
            if int(val.days[i]) <= max_day:
                x = val.spikes(i).numpy()
                if len(x) >= 60:
                    segments.append(x[:25])  # first 0.5s (pre-speech silence before articulation)
    rng = np.random.default_rng(42)
    clips = []
    for _ in range(n_clips):
        parts = []
        bins = 0
        while bins < target_bins:
            seg = segments[int(rng.integers(0, len(segments)))]
            parts.append(seg)
            bins += len(seg)
        clips.append(np.concatenate(parts, axis=0)[:target_bins])
    return clips


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--ckpt-dir", default=str(ROOT / "checkpoints" / "fettuccine-base-s42"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "paper1" / "offline_fettuccine_silence_listening"))
    args = ap.parse_args()
    device = torch.device(args.device)
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading offline FETTUCCINE from {ckpt_dir} on {device}...", flush=True)
    model, tokenizer, digest = load_offline_fettuccine(ckpt_dir, device)

    results = {"checkpoint": str(ckpt_dir), "checkpoint_sha256": digest, "device": str(device), "cohorts": {}}

    # 1. Standalone Passive Listening + DO_NOTHING (ref = attempted stats, b2t = within-block rolling)
    for norm in ("ref", "b2t"):
        npz_path = ROOT / "data" / "processed" / "kunz_b2t" / norm / "t15.2024.04.07_listening_raw_b2t.npz"
        clips, cues, _ = load_kunz_npz(npz_path)
        listen_clips = [c for c, q in zip(clips, cues) if q != "DO_NOTHING"]
        listen_cues = [q for q in cues if q != "DO_NOTHING"]
        rest_clips = [c for c, q in zip(clips, cues) if q == "DO_NOTHING"]

        listen_txts = decode_clips(model, tokenizer, listen_clips, device)
        rest_txts = decode_clips(model, tokenizer, rest_clips, device)
        results["cohorts"][f"passive_listening_{norm}"] = summarize_nonspeech(
            f"passive_listening_{norm}", listen_clips, listen_txts, listen_cues
        )
        results["cohorts"][f"do_nothing_listening_block_{norm}"] = summarize_nonspeech(
            f"do_nothing_listening_block_{norm}", rest_clips, rest_txts
        )

    # 2. Same-session Positive Control: Attempted Speech + Attempted-block DO_NOTHING
    att_path = ROOT / "data" / "processed" / "kunz_b2t" / "b2t" / "t15.2024.04.07_attempted_raw_b2t.npz"
    att_clips, att_cues, _ = load_kunz_npz(att_path)
    att_speech_clips = [c for c, q in zip(att_clips, att_cues) if q != "DO_NOTHING"]
    att_speech_cues = [q for q in att_cues if q != "DO_NOTHING"]
    att_rest_clips = [c for c, q in zip(att_clips, att_cues) if q == "DO_NOTHING"]

    att_speech_txts = decode_clips(model, tokenizer, att_speech_clips, device)
    att_rest_txts = decode_clips(model, tokenizer, att_rest_clips, device)

    exact_hits = sum(
        1 for q, t in zip(att_speech_cues, att_speech_txts) if normalize_text(q) in normalize_text(t).split()
    )
    results["cohorts"]["attempted_speech_positive_control"] = {
        "n_clips": len(att_speech_clips),
        "target_word_hit_rate": round(exact_hits / max(1, len(att_speech_clips)), 4),
        "exact_hits": exact_hits,
        "examples": [
            {"cue": q, "hyp": t} for q, t in list(zip(att_speech_cues, att_speech_txts))[:10]
        ],
    }
    results["cohorts"]["do_nothing_attempted_block_b2t"] = summarize_nonspeech(
        "do_nothing_attempted_block_b2t", att_rest_clips, att_rest_txts
    )

    # 3. Standalone T15 Pure Pre-Speech Silence (60 x 5.0s clips = 5.0 min)
    sil_clips = build_pure_silence_clips(ROOT / "data" / "processed" / "t15_b2t25_cache.h5")
    sil_txts = decode_clips(model, tokenizer, sil_clips, device)
    results["cohorts"]["pure_prespeech_silence_5s"] = summarize_nonspeech(
        "pure_prespeech_silence_5s", sil_clips, sil_txts
    )

    out_path = out_dir / "summary.json"
    fd.write_json(out_path, results)
    print("\n=== OFFLINE FETTUCCINE BASE STANDALONE SILENCE / LISTENING SUMMARY ===")
    for k, v in results["cohorts"].items():
        if "fwpm" in v:
            print(
                f"  {k}: {v['nonempty_clips']}/{v['n_clips']} ({v['nonempty_rate']*100:.1f}%) non-empty | "
                f"{v['total_hallucinated_words']} words in {v['total_duration_s']}s -> {v['fwpm']:.1f} FWPM"
            )
            for ex in v["examples"][:3]:
                print(f"    ex: {ex}")
        else:
            print(f"  {k}: hit_rate={v['target_word_hit_rate']*100:.1f}% ({v['exact_hits']}/{v['n_clips']}) ex={v['examples'][:4]}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
