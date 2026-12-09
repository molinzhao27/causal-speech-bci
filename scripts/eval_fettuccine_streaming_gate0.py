#!/usr/bin/env python
"""Gate 0b (v2 audited): Zero-training prefix-streaming diagnostic on FETTUCCINE-Whisper (val-only).

Runs unmodified FettuccineWhisper (e.g., fettuccine-base-s42/BEST.pt) on incrementally
arriving neural prefixes (1280 / 640 / 320 ms) with NO artificial token budget across
strictly prefix-locked streaming policies (unconstrained, append_only, LocalAgreement-2/3,
bounded tail-word editing W=2/4, confidence-gated commit, AlignAtt-600ms on Whisper's
canonical alignment heads with pre-softmax pad masking).

Supports:
- Default mode: exact FettuccineWhisper greedy decoding from t=0.
- --allow-empty-start: unmasks <EOS> (50256) and <|nocaptions|> (50361) at step=0 to
  isolate hard-coded begin_suppress_tokens from neural/GroupNorm silence confabulation.
- --start-at-speech-onset: Oracle-VAD control skipping pre-speech chunks strictly before
  the first aligned word onset.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bit_experiments import fettuccine_data as fd  # noqa: E402
from bit_experiments import mechinterp, phoneme_frames  # noqa: E402
from bit_experiments.fettuccine_streaming import (  # noqa: E402
    NEURAL_TO_MIC_OFFSET_ALL_MS,
    NEURAL_TO_MIC_OFFSET_FINAL_MS,
    NEURAL_TO_MIC_OFFSET_NONFINAL_MS,
    aggregate_scores,
    default_policies,
    greedy_from_encoder,
    score_trial,
)
from bit_experiments.textmetrics import normalize  # noqa: E402


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float | None:
    """Exact rank-based AUROC (probability a positive scores higher than a negative)."""
    if not pos_scores or not neg_scores:
        return None
    scores = np.concatenate([np.asarray(pos_scores, dtype=np.float64), np.asarray(neg_scores, dtype=np.float64)])
    labels = np.concatenate([np.ones(len(pos_scores), dtype=np.int8), np.zeros(len(neg_scores), dtype=np.int8)])
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    # Average ranks for ties
    s_sorted = scores[order]
    n = len(s_sorted)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    sum_pos_ranks = float(ranks[labels == 1].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def load_val_word_intervals(phoneme_frames_dir: Path, split_name: str, val_split: fd.CacheSplit, indices: list[int]):
    labels, meta = phoneme_frames.load_labels(phoneme_frames_dir)
    pf = labels[split_name]
    intervals: dict[int, list[tuple[int, int]] | None] = {}
    matched_count = 0
    exact_word_count = 0
    for idx in indices:
        ref_norm = normalize(val_split.reference(idx))
        pf_sent = normalize(str(pf["sentences"][idx]))
        if ref_norm != pf_sent:
            raise ValueError(f"Trial {idx}: sentence mismatch cache={ref_norm!r} vs phoneme_frames={pf_sent!r}")
        n_bins = int(val_split.offsets[idx + 1] - val_split.offsets[idx])
        if len(pf["labels"][idx]) != -(-n_bins // phoneme_frames.PATCH):
            raise ValueError(f"Trial {idx}: frame count mismatch")
        matched_count += 1
        ph = np.asarray(pf["phonemes"][idx])
        tok = np.asarray(pf["tokens"][idx])
        wf = mechinterp.word_frames(tok, ph) if len(ph) else []
        ref_words = ref_norm.split()
        if len(wf) == len(ref_words) and all(len(f) > 0 for f in wf):
            intervals[idx] = [(int(f.min()) * 100, (int(f.max()) + 1) * 100) for f in wf]
            exact_word_count += 1
        else:
            intervals[idx] = None
    return intervals, dict(
        phoneme_frames_sha256=meta.get("sha256"),
        verified_trials=matched_count,
        exact_word_interval_trials=exact_word_count,
        neural_to_mic_offset_all_ms=NEURAL_TO_MIC_OFFSET_ALL_MS,
        neural_to_mic_offset_nonfinal_ms=NEURAL_TO_MIC_OFFSET_NONFINAL_MS,
        neural_to_mic_offset_final_ms=NEURAL_TO_MIC_OFFSET_FINAL_MS,
    )


def spoken_words_by_time(word_intervals_ms: list[tuple[int, int]] | None, time_ms: int) -> int | None:
    if word_intervals_ms is None:
        return None
    return sum(1 for _, off in word_intervals_ms if off <= time_ms)


def evaluate_chunk_size(
    model,
    tokenizer,
    val_split: fd.CacheSplit,
    indices: list[int],
    intervals: dict[int, list[tuple[int, int]] | None],
    chunk_ms: int,
    *,
    batch_size: int,
    max_tokens: int,
    device: torch.device,
    allow_empty_start: bool = False,
    start_at_speech_onset: bool = False,
):
    bins_per_chunk = chunk_ms // 20
    prompt = tokenizer.prefix_tokens
    enc_capacity = int(model.whisper.model.encoder.embed_positions.num_embeddings)
    ordered = sorted(indices, key=lambda i: int(val_split.offsets[i + 1] - val_split.offsets[i]))

    policy_names = list(default_policies().keys())
    all_states: dict[int, dict] = {}
    encode_time_s = 0.0
    decode_time_s = 0.0
    total_chunk_calls = 0
    total_decoder_calls = 0
    ns_pre_speech: list[float] = []
    ns_in_speech: list[float] = []
    t0_wall = time.perf_counter()

    for b_start in range(0, len(ordered), batch_size):
        batch_ids = ordered[b_start : b_start + batch_size]
        raws = [val_split.spikes(i).to(device) for i in batch_ids]
        lengths = [int(r.shape[0]) for r in raws]
        onset_bins = []
        for tid, n in zip(batch_ids, lengths, strict=True):
            if start_at_speech_onset and intervals[tid]:
                onset_bins.append(min(n, max(0, intervals[tid][0][0] // 20)))
            else:
                onset_bins.append(0)
        states = {i: default_policies() for i in batch_ids}
        max_steps = max(-(-n // bins_per_chunk) for n in lengths)

        for step in range(1, max_steps + 1):
            active_pos = [
                pos
                for pos, n in enumerate(lengths)
                if (step - 1) * bins_per_chunk < n
                and (min(step * bins_per_chunk, n) > onset_bins[pos] or min(step * bins_per_chunk, n) == n)
            ]
            if not active_pos:
                # Never break early: in Oracle-VAD mode all trials in a batch can still be in pre-speech silence.
                continue
            active_ids = [batch_ids[pos] for pos in active_pos]
            ends = [min(step * bins_per_chunk, lengths[pos]) for pos in active_pos]
            finals = [end == lengths[pos] for pos, end in zip(active_pos, ends, strict=True)]
            prefixes = [raws[pos][:end] for pos, end in zip(active_pos, ends, strict=True)]
            # Scale valid encoder frames for >30s (>1500-bin) trials compressed by adaptive_avg_pool1d.
            valid_frames_scaled = [min(enc_capacity, end) for end in ends]

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_enc = time.perf_counter()
            with fd.autocast(device), torch.no_grad():
                enc_out = model.encode(prefixes)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            encode_time_s += time.perf_counter() - t_enc
            total_chunk_calls += len(active_ids)

            t_dec = time.perf_counter()
            decode_cache: dict[tuple[tuple[tuple[int, ...], ...], bool], tuple] = {}
            for pname in policy_names:
                need_attn = pname.startswith("alignatt")
                comm_key = tuple(states[tid][pname].committed_ids for tid in active_ids)
                cache_key = (comm_key, need_attn)
                if cache_key not in decode_cache:
                    with fd.autocast(device), torch.no_grad():
                        res = greedy_from_encoder(
                            model,
                            enc_out,
                            prompt,
                            comm_key,
                            max_tokens,
                            allow_empty_start=allow_empty_start,
                            return_attn_peaks=need_attn,
                            valid_frames_scaled=valid_frames_scaled,
                        )
                    decode_cache[cache_key] = res
                    total_decoder_calls += len(active_ids)
                toks_b, lps_b, ended_b, ns_b, peaks_b, mass_b = decode_cache[cache_key]
                for local_i, (tid, end_bins, is_final) in enumerate(zip(active_ids, ends, finals, strict=True)):
                    t_ms = end_bins * 20
                    spoken = spoken_words_by_time(intervals[tid], t_ms)
                    if pname == "unconstrained" and not is_final and intervals[tid]:
                        first_on = intervals[tid][0][0]
                        if t_ms <= first_on:
                            ns_pre_speech.append(float(ns_b[local_i]))
                        else:
                            ns_in_speech.append(float(ns_b[local_i]))
                    # Scale prefix edge into encoder frame coordinates for >30s trials.
                    prefix_scaled = float(min(enc_capacity, end_bins))
                    states[tid][pname].step(
                        tokenizer,
                        toks_b[local_i],
                        lps_b[local_i],
                        t_ms,
                        is_final,
                        ended=ended_b[local_i],
                        attn_peaks_bins=peaks_b[local_i] if peaks_b is not None else None,
                        attn_valid_mass=mass_b[local_i] if mass_b is not None else None,
                        prefix_bins_scaled=prefix_scaled,
                        spoken_words_so_far=spoken,
                        no_speech_prob=ns_b[local_i],
                    )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            decode_time_s += time.perf_counter() - t_dec

        for tid in batch_ids:
            all_states[tid] = states[tid]

        done = min(b_start + batch_size, len(ordered))
        if done % 80 < batch_size or done == len(ordered):
            elapsed = time.perf_counter() - t0_wall
            print(
                f"[chunk={chunk_ms}ms] {done}/{len(ordered)} trials ({elapsed:.1f}s | "
                f"enc={1000*encode_time_s/max(1,total_chunk_calls):.2f}ms/chunk)",
                flush=True,
            )

    per_policy_rows: dict[str, list[dict]] = {p: [] for p in policy_names}
    for tid in indices:
        ref = val_split.reference(tid)
        day = int(val_split.days[tid])
        dur_ms = int(val_split.offsets[tid + 1] - val_split.offsets[tid]) * 20
        append_text = all_states[tid]["append_only"].events[-1]["display_text"]
        for pname in policy_names:
            per_policy_rows[pname].append(
                score_trial(tid, day, ref, dur_ms, intervals[tid], all_states[tid][pname], append_text)
            )

    summary = {pname: aggregate_scores(rows) for pname, rows in per_policy_rows.items()}
    timing = dict(
        wall_s=time.perf_counter() - t0_wall,
        encode_s=encode_time_s,
        decode_s=decode_time_s,
        total_chunk_calls=total_chunk_calls,
        total_decoder_calls=total_decoder_calls,
        mean_encode_ms_per_chunk=1000.0 * encode_time_s / max(1, total_chunk_calls),
        mean_decode_ms_per_call=1000.0 * decode_time_s / max(1, total_decoder_calls),
        no_speech_prob_pre_speech_mean=float(np.mean(ns_pre_speech)) if ns_pre_speech else None,
        no_speech_prob_in_speech_mean=float(np.mean(ns_in_speech)) if ns_in_speech else None,
        no_speech_prob_auroc=compute_auroc(ns_pre_speech, ns_in_speech),
        n_pre_speech_chunks=len(ns_pre_speech),
        n_in_speech_chunks=len(ns_in_speech),
    )

    ranked = sorted(per_policy_rows["unconstrained"], key=lambda r: (-r["n_edit_events"], r["trial_id"]))[:15]
    examples = []
    for row in ranked:
        tid = row["trial_id"]
        examples.append(
            dict(
                trial_id=tid,
                day=row["day"],
                ref=row["ref"],
                word_intervals_ms=intervals[tid],
                unconstrained_edits=all_states[tid]["unconstrained"].traj.edit_events,
                finals={p: all_states[tid][p].events[-1]["display_text"] for p in policy_names},
            )
        )
    return summary, timing, per_policy_rows, examples


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    fd.split_arguments(p)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--phoneme-frames", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk-ms", default="1280,640,320")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--allow-empty-start", action="store_true", help="Unmask <EOS>/<|nocaptions|> at step=0")
    p.add_argument("--start-at-speech-onset", action="store_true", help="Oracle-VAD control: skip pre-speech chunks")
    p.add_argument("--max-trials", type=int, default=0, help="Optional cap for quick smoke tests (0 = all)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    chunks = [int(x) for x in args.chunk_ms.split(",")]
    if any(c < 20 or c % 20 for c in chunks):
        p.error("--chunk-ms values must be positive multiples of 20")

    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    run_info = fd.read_run_info(args.checkpoint_dir)
    model, tokenizer = fd.load_model(args.checkpoint_dir)
    ckpt, ckpt_sha = fd.load_checkpoint(args.checkpoint_dir / "BEST.pt")
    fd.restore(model, ckpt["model"])
    model.configure("zero_shot", adapt_augment="off")
    model.to(device).eval()

    with h5py.File(args.cache, "r") as cache:
        train_split = fd.CacheSplit(cache, "train", allow_test=args.allow_test)
        val_split = fd.CacheSplit(cache, args.split, allow_test=args.allow_test)
        split_manifest = ckpt.get("manifest") or run_info.get("manifest")
        if split_manifest is not None:
            fd.verify_manifest(train_split, val_split, split_manifest)
            past_days = split_manifest["past"]
        else:
            past_days = sorted(val_split.dates)
        val_split.preload()

        indices = val_split.indices(past_days)
        if args.max_trials > 0:
            indices = indices[: args.max_trials]

        intervals, align_meta = load_val_word_intervals(args.phoneme_frames, args.split, val_split, indices)
        print(
            f"Loaded {len(indices)} {args.split} trials (days {min(past_days)}..{max(past_days)}); "
            f"exact word intervals: {align_meta['exact_word_interval_trials']}/{len(indices)} | "
            f"allow_empty_start={args.allow_empty_start} oracle_vad={args.start_at_speech_onset}",
            flush=True,
        )

        t_off = time.perf_counter()
        off_rows = fd.predictions(model, tokenizer, val_split, indices, args.batch_size, device, args.max_tokens)
        off_metrics = fd.metrics(off_rows)
        off_metrics["wall_s"] = time.perf_counter() - t_off
        print(
            f"Offline sanity check: WER={100*off_metrics['wer']:.2f}% CER={100*off_metrics['cer']:.2f}% "
            f"({off_metrics['trials']} trials in {off_metrics['wall_s']:.1f}s)",
            flush=True,
        )

        report = dict(
            gate="gate0b_v2_audited_fettuccine_streaming",
            split=args.split,
            allow_empty_start=bool(args.allow_empty_start),
            start_at_speech_onset=bool(args.start_at_speech_onset),
            max_tokens=int(args.max_tokens),
            checkpoint_dir=str(args.checkpoint_dir),
            checkpoint_best_sha256=ckpt_sha,
            n_trials=len(indices),
            days=past_days,
            alignment=align_meta,
            offline=off_metrics,
            chunks={},
        )

        for ms in chunks:
            summary, timing, per_policy_rows, examples = evaluate_chunk_size(
                model,
                tokenizer,
                val_split,
                indices,
                intervals,
                ms,
                batch_size=args.batch_size,
                max_tokens=args.max_tokens,
                device=device,
                allow_empty_start=args.allow_empty_start,
                start_at_speech_onset=args.start_at_speech_onset,
            )
            report["chunks"][str(ms)] = dict(timing=timing, policies=summary)
            for pname, rows in per_policy_rows.items():
                path = args.out / f"chunk_{ms}_{pname}.jsonl"
                with path.open("w", encoding="utf-8") as f:
                    for r in rows:
                        f.write(json.dumps(r, allow_nan=False) + "\n")
            fd.write_json(args.out / f"examples_chunk_{ms}.json", examples)
            fd.write_json(args.out / "summary.json", report)

    print("GATE0B_V2_DONE", flush=True)


if __name__ == "__main__":
    main()
