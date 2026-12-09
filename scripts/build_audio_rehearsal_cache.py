#!/usr/bin/env python
"""Pack local clean speech into native-length Whisper mel frames for SIRLOIN training."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from transformers import WhisperFeatureExtractor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bit_experiments.textmetrics import normalize


def read_sources(manifest, librispeech):
    if manifest is not None:
        data = manifest.read_bytes()
        if data.lstrip().startswith(b"["):
            rows = json.loads(data)
        else:
            rows = [json.loads(line) for line in data.splitlines() if line.strip()]
        sources = []
        for row in rows:
            if not isinstance(row["text"], str) or not normalize(row["text"]):
                raise ValueError(f"Missing transcript for {row['audio']}")
            sources.append((manifest.parent / row["audio"], normalize(row["text"])))
        return sources, hashlib.sha256(data).hexdigest()

    sources, digest = [], hashlib.sha256()
    for transcript in sorted(librispeech.rglob("*.trans.txt")):
        data = transcript.read_bytes()
        digest.update(str(transcript.relative_to(librispeech)).encode() + b"\0" + data + b"\0")
        for line in data.decode("utf-8").splitlines():
            if line.strip():
                utterance, words = line.split(maxsplit=1)
                norm = normalize(words)
                if norm:
                    sources.append((transcript.with_name(utterance + ".flac"), norm))
    return sources, digest.hexdigest()


def read_waveform_bytes(raw_bytes):
    """Decode in-memory audio bytes (FLAC/WAV) to mono float32 at 16 kHz."""
    import io
    try:
        import soundfile as sf
    except (ImportError, OSError):
        sf = None
    if sf is not None:
        signal, rate = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
        signal = signal.mean(axis=1)
        if rate != 16000:
            from scipy.signal import resample_poly
            factor = math.gcd(rate, 16000)
            signal = resample_poly(signal, 16000 // factor, rate // factor)
        return signal
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Install soundfile or ffmpeg to decode audio bytes")
    decoded = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000",
         "-f", "f32le", "pipe:1"], input=raw_bytes, check=True, stdout=subprocess.PIPE,
    )
    return np.frombuffer(decoded.stdout, dtype="<f4").copy()


def iter_hf_librispeech(num_shards):
    """Stream clean LibriSpeech train.100 parquet shards directly from HuggingFace CDN."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    digest = hashlib.sha256()
    shard_paths = []
    for i in range(num_shards):
        rel = f"clean/train.100/{i:04d}.parquet"
        p = hf_hub_download("openslr/librispeech_asr", rel, repo_type="dataset")
        digest.update(f"{rel}:{Path(p).stat().st_size}\0".encode())
        shard_paths.append(p)
    def gen():
        for p in shard_paths:
            table = pq.read_table(p, columns=["audio", "text"])
            audios = table["audio"].to_pylist()
            texts = table["text"].to_pylist()
            for audio_obj, text in zip(audios, texts, strict=True):
                norm = normalize(text)
                if not norm:
                    continue
                raw = audio_obj.get("bytes") if isinstance(audio_obj, dict) else None
                if raw is None:
                    continue
                yield raw, norm
    return gen(), digest.hexdigest()


def read_waveform(path):
    """Read mono float32 at 16 kHz using libsndfile, with an ffmpeg fallback."""
    try:
        import soundfile as sf
    except (ImportError, OSError):
        sf = None
    if sf is not None:
        signal, rate = sf.read(path, dtype="float32", always_2d=True)
        signal = signal.mean(axis=1)
        if rate != 16000:
            from scipy.signal import resample_poly
            factor = math.gcd(rate, 16000)
            signal = resample_poly(signal, 16000 // factor, rate // factor)
        return signal
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Install soundfile or ffmpeg to decode audio rehearsal WAV/FLAC files")
    decoded = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000",
         "-f", "f32le", "pipe:1"], check=True, stdout=subprocess.PIPE,
    )
    return np.frombuffer(decoded.stdout, dtype="<f4").copy()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sources = p.add_mutually_exclusive_group(required=True)
    sources.add_argument("--librispeech", type=Path, help="Local LibriSpeech training subset directory")
    sources.add_argument("--manifest", type=Path, help="JSONL (or JSON array) with audio and text fields")
    sources.add_argument("--hf-librispeech-shards", type=int, default=0,
                         help="Download N clean/train.100 parquet shards directly from openslr/librispeech_asr")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-seconds", type=float, default=1.0)
    p.add_argument("--max-seconds", type=float, default=15.0)
    p.add_argument("--max-utterances", type=int, default=15000)
    p.add_argument("--exclude-cache", type=Path, help="Skip exact normalized matches to /val/sentence")
    p.add_argument("--val-only", action="store_true", help="Validation is the only supported exclusion split")
    return p


def run(args):
    if not 0 <= args.min_seconds <= args.max_seconds < math.inf or args.max_utterances < 1:
        raise ValueError("Invalid duration range or utterance cap")
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.exclude_cache and not args.val_only:
        raise ValueError("--exclude-cache requires --val-only")
    is_hf = getattr(args, "hf_librispeech_shards", 0) > 0
    if is_hf:
        sources, digest = iter_hf_librispeech(args.hf_librispeech_shards)
        source_label = f"hf:openslr/librispeech_asr:clean/train.100[:{args.hf_librispeech_shards}]"
    else:
        sources, digest = read_sources(args.manifest, args.librispeech)
        source_label = str(args.manifest or args.librispeech)
    excluded, val_exclude_sha, excluded_count = set(), "", 0
    if args.exclude_cache:
        with h5py.File(args.exclude_cache, "r") as cache:
            val_sents = [normalize(text) for text in cache["val/sentence"].asstr()[:]]
            excluded = set(val_sents)
            val_exclude_sha = hashlib.sha256("\n".join(val_sents).encode("utf-8")).hexdigest()

    extractor = WhisperFeatureExtractor(feature_size=80, sampling_rate=16000)
    offsets, sentences = [0], []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        path = Path(tmp) / "audio.h5"
        with h5py.File(path, "w") as cache:
            mels = cache.create_dataset("log_mel", (0, 80), dtype="<f2", maxshape=(None, 80), chunks=(1024, 80))
            for audio, text in sources:
                if normalize(text) in excluded:
                    excluded_count += 1
                    continue
                waveform = read_waveform_bytes(audio) if is_hf else read_waveform(audio)
                if not args.min_seconds * 16000 <= len(waveform) <= args.max_seconds * 16000:
                    continue
                if len(waveform) <= extractor.n_fft // 2 or not np.isfinite(waveform).all():
                    raise ValueError(f"Too few samples or non-finite audio in {audio if not is_hf else 'hf_shard'}")
                # Native-length Whisper STFT, dynamic range and log normalization (no 30 s padding).
                mel = extractor(waveform, sampling_rate=16000, padding=False, truncation=False,
                                return_tensors="np").input_features[0].T.astype("<f2")
                offsets.append(offsets[-1] + len(mel))
                mels.resize(offsets[-1], axis=0)
                mels[offsets[-2]:offsets[-1]] = mel
                sentences.append(text)
                if len(sentences) == args.max_utterances:
                    break
            if not sentences:
                raise ValueError("No utterances survived the source and duration filters")
            cache.create_dataset("offsets", data=offsets, dtype="<i8")
            cache.create_dataset("sentence", data=sentences, dtype=h5py.string_dtype("utf-8"))
            cache.attrs.update(sample_rate=16000, n_mels=80, source=source_label,
                               manifest_sha256=digest, val_exclude_sha256=val_exclude_sha,
                               excluded_val_count=excluded_count)
        os.link(path, args.out)  # Publish a complete cache without replacing another builder's output.
    return dict(utterances=len(sentences), frames=offsets[-1], manifest_sha256=digest,
                val_exclude_sha256=val_exclude_sha, excluded_val_count=excluded_count)


if __name__ == "__main__":
    print(json.dumps(run(parser().parse_args()), indent=2))
