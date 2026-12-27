#!/usr/bin/env python
"""Train standalone non-Whisper All-45 41-phoneme CTC models (GRU & RoPE-Conformer) strictly under --val-only.

Features:
  - Physical-array `shift_scale_ortho` day input alignment (`DayInputAlignment`).
  - Table-11 neural augmentations (`FettuccineTable11Augment`) + optional aligned word augmentations
    (`t15_all45_gru_align.npz`).
  - Exact 41-phoneme vocab (`BLANK=0`, 39 ARPAbet phonemes, inter-word & utterance-final `SIL=40`).
  - Shared `stride=4` frame grid across GRU and Conformer so frame log-posteriors ensemble directly.
  - EMA tracking, InterCTC supervision, cosine LR with warmup, preemption-safe `--resume`, and
    stratified BIT-val PER logging (`days 0-33`, `34-38`, `39-44`, `Day 13/21`, `bins > 1500`, `seen/unseen`).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bit_experiments import fettuccine_data as fd  # noqa: E402
from bit_experiments import word_augmentations as wa  # noqa: E402
from bit_experiments.phoneme_ctc_decoder import (  # noqa: E402
    VOCAB_TYPES,
    StandalonePhonemeCTC,
    build_ctc_encoder,
    compute_ctc_loss,
    greedy_decode_phonemes,
    load_phoneme_ctc_checkpoint,
    save_phoneme_ctc_checkpoint,
)
from bit_experiments.phoneme_frames import edit_distance  # noqa: E402
from bit_experiments.subword_ctc import char_errors  # noqa: E402
from bit_experiments.textmetrics import normalize, word_errors  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / "data/processed/t15_b2t25_cache.h5")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tmp-out", type=Path, default=None,
                   help="Optional fast local scratch dir ($TMPDIR); keeps --out untouched until finish/trap")
    p.add_argument("--arch", choices=("gru", "conformer"), required=True)
    p.add_argument("--vocab-type", choices=VOCAB_TYPES, default="phoneme41",
                   help="CTC output vocabulary: phoneme41 (default), char28, or train-only bpe129")
    p.add_argument("--causal", action="store_true", default=False,
                   help="Strictly causal model (left-only half-Gaussian/delay jitter, unidirectional GRU, causal Conformer)")
    p.add_argument("--val-only", action="store_true", default=True,
                   help="Strictly validate on BIT-val only (BIT-test is permanently locked)")
    p.add_argument("--all-days", action="store_true", default=True,
                   help="Train on /train and validate on /val across all 45 T15 days")
    p.add_argument("--dataset-preset", choices=("t15", "t12"), default="t15")
    p.add_argument("--day-input-mode", choices=("none", "ortho", "shift_scale_ortho"), default="shift_scale_ortho")
    p.add_argument("--day-identity-dropout", type=float, default=0.05)

    # Backbone hyperparameters
    p.add_argument("--hidden-size", type=int, default=768, help="GRU hidden size per direction (bidir out = 2*hidden)")
    p.add_argument("--d-model", type=int, default=512, help="Conformer d_model")
    p.add_argument("--num-layers", type=int, default=0, help="0 = arch default (5 for GRU, 10 for Conformer)")
    p.add_argument("--num-heads", type=int, default=8, help="Conformer attention heads")
    p.add_argument("--ffn-mult", type=int, default=3, help="Conformer FFN expansion factor")
    p.add_argument("--conv-kernel", "--kernel-size", dest="conv_kernel", type=int, default=15,
                   help="Conformer depthwise conv kernel size (odd)")
    p.add_argument("--dropout", type=float, default=-1.0, help="<0 = arch default (0.4 GRU, 0.25 Conformer)")
    p.add_argument("--input-dropout", type=float, default=0.3, help="GRU stem dropout")
    p.add_argument("--drop-path", type=float, default=0.1, help="Conformer stochastic depth rate")
    p.add_argument("--inter-layer", type=int, default=-1, help="<0 = arch default (3 GRU, 5 Conformer), 0 = off")
    p.add_argument("--inter-ctc-weight", type=float, default=0.3)

    # Aligned word augmentations
    p.add_argument("--alignments", type=Path, default=None, help="Verified All-45 alignment .npz/.json")
    p.add_argument("--word-warp-prob", type=float, default=0.85)
    p.add_argument("--word-gain-sd", type=float, default=0.5)
    p.add_argument("--word-crop-prob", type=float, default=0.35)
    p.add_argument("--word-splice-prob", type=float, default=0.25)

    # Optimization
    p.add_argument("--epochs", type=int, default=350)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1, help="Micro-batch gradient accumulation steps")
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.0, help="0 = arch default (1e-3 GRU, 6e-4 Conformer)")
    p.add_argument("--lr-day", type=float, default=0.0, help="DayInputAlignment LR (0 = same as --lr)")
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--warmup-epochs", type=int, default=12)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ema-decay", type=float, default=0.996)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume", action="store_true", help="Resume from LAST.pt if present")
    p.add_argument("--limit", type=int, default=0, help="Smoke-test cap on train/val trials (0 = full)")
    p.add_argument("--rclone-dest", type=str, default=None, help="Optional remote:bci-storage/... destination for BEST.pt + logs")
    p.add_argument("--rclone-bin", type=str, default="rclone")
    return p.parse_args(argv)


def _load_verified_train_alignments(
    align_path: Path,
    expected_manifest: dict,
    train_split: fd.CacheSplit,
) -> tuple[dict[int, list[tuple[int, int]] | None], str]:
    """Verify SHA-256 + manifest + cache parity and return train-only word intervals (ms)."""
    npz_path = align_path.with_suffix(".npz") if align_path.suffix == ".json" else align_path
    json_path = npz_path.with_suffix(".json")
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    meta_manifest = meta.get("manifest") or {}
    for key in ("train_index_sha256", "val_index_sha256", "dates", "past"):
        if meta_manifest.get(key) != expected_manifest.get(key):
            raise ValueError(f"Alignment manifest mismatch on {key!r}")
    h = hashlib.sha256()
    with npz_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual_sha = h.hexdigest()
    if meta.get("npz_sha256") != actual_sha:
        raise ValueError(f"Alignment npz SHA-256 mismatch: disk={actual_sha} != meta={meta.get('npz_sha256')}")

    train_map: dict[int, list[tuple[int, int]] | None] = {}
    with np.load(npz_path, allow_pickle=False) as z:
        trial_ids = z["train/trial_ids"].tolist()
        days = z["train/days"].tolist()
        n_bins_arr = z["train/n_bins"].tolist()
        flat_iv = z["train/word_intervals_ms"]
        iv_offs = z["train/word_intervals_offsets"]
        iv_valid = z["train/word_intervals_valid"]
        sentences = z["train/sentences"].tolist()
        if sorted(trial_ids) != train_split.indices(expected_manifest["past"]) or days != train_split.days[trial_ids].tolist():
            raise ValueError("Alignment train trial IDs or recording days differ from cache")
        for pos, tid in enumerate(trial_ids):
            tid_i = int(tid)
            if normalize(str(sentences[pos])) != normalize(train_split.reference(tid_i)):
                raise ValueError(f"Alignment sentence mismatch at train[{tid_i}]")
            cache_bins = int(train_split.offsets[tid_i + 1] - train_split.offsets[tid_i])
            if int(n_bins_arr[pos]) != cache_bins:
                raise ValueError(f"Alignment bin count mismatch at train[{tid_i}]")
            if bool(iv_valid[pos]):
                lo, hi = int(iv_offs[pos]), int(iv_offs[pos + 1])
                train_map[tid_i] = [(int(a), int(b)) for a, b in flat_iv[lo:hi].tolist()]
            else:
                train_map[tid_i] = None
    return train_map, actual_sha


def _update_ema(ema_state: dict[str, torch.Tensor], model: torch.nn.Module, decay: float) -> None:
    if decay <= 0.0:
        return
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if not v.is_floating_point():
                ema_state[k].copy_(v)
            else:
                ema_state[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)


def _sync_compact_outputs(
    work_dir: Path,
    final_out: Path | None,
    rclone_dest: str | None,
    rclone_bin: str,
    *,
    include_logprobs: bool = False,
) -> None:
    """Sync compact artifacts (NEVER LAST.pt!) from scratch work_dir to final_out and/or Google Drive."""
    files = ["BEST.pt", "log.jsonl", "summary.json", "run.json"]
    if include_logprobs:
        files.append("val_logprobs.npz")
    if final_out is not None and final_out.resolve() != work_dir.resolve():
        final_out.mkdir(parents=True, exist_ok=True)
        for fname in files:
            src = work_dir / fname
            if src.exists():
                tmp_dst = final_out / f".{fname}.tmp"
                shutil.copy2(src, tmp_dst)
                tmp_dst.replace(final_out / fname)
    if rclone_dest:
        for fname in ("BEST.pt", "summary.json", "log.jsonl"):
            fp = work_dir / fname
            if fp.exists():
                try:
                    subprocess.run([rclone_bin, "copy", str(fp), rclone_dest], check=False, timeout=300)
                except Exception as exc:
                    print(f"[warn] rclone sync failed for {fname}: {exc}", flush=True)


def _compute_stratified_per(
    hyps: list[list[int]],
    refs: list[list[int]],
    days: np.ndarray,
    bins: np.ndarray,
    seen_mask: np.ndarray,
    *,
    encoder=None,
    val_texts: list[str] | None = None,
) -> dict:
    edits = np.array([edit_distance(h, r) for h, r in zip(hyps, refs, strict=True)], dtype=np.int64)
    lens = np.array([len(r) for r in refs], dtype=np.int64)

    def summarize(mask: np.ndarray) -> dict:
        if not bool(mask.any()):
            return {"trials": 0, "edits": 0, "phonemes": 0, "per": float("nan")}
        e = int(edits[mask].sum())
        n = int(lens[mask].sum())
        return {"trials": int(mask.sum()), "edits": e, "phonemes": n, "per": float(e / max(n, 1))}

    strata = {
        "all": np.ones(len(refs), dtype=bool),
        "days_0_33": days <= 33,
        "days_34_38": (days >= 34) & (days <= 38),
        "days_39_44": days >= 39,
        "day_13": days == 13,
        "day_21": days == 21,
        "days_13_21": (days == 13) | (days == 21),
        "bins_gt_1500": bins > 1500,
        "seen_in_train": seen_mask,
        "unseen_sentences": ~seen_mask,
    }
    out = {name: summarize(mask) for name, mask in strata.items()}
    if encoder is not None and val_texts is not None and getattr(encoder, "vocab_type", "phoneme41") != "phoneme41":
        dec_hyps = [encoder.decode_ids(h) for h in hyps]
        c_e = sum(char_errors(r, h)[0] for r, h in zip(val_texts, dec_hyps, strict=True))
        c_n = sum(char_errors(r, h)[1] for r, h in zip(val_texts, dec_hyps, strict=True))
        w_e = sum(word_errors(r, h)[0] for r, h in zip(val_texts, dec_hyps, strict=True))
        w_n = sum(word_errors(r, h)[1] for r, h in zip(val_texts, dec_hyps, strict=True))
        out["all"]["cer"] = float(c_e / max(c_n, 1))
        out["all"]["wer"] = float(w_e / max(w_n, 1))
    return out


@torch.no_grad()
def evaluate_val(
    model: StandalonePhonemeCTC,
    val_split: fd.CacheSplit,
    val_ids: list[int],
    val_refs: list[list[int]],
    seen_mask: np.ndarray,
    batch_size: int,
    *,
    encoder=None,
    val_texts: list[str] | None = None,
    return_logprobs: bool = False,
) -> tuple[dict, list[np.ndarray] | None]:
    model.eval()
    hyps: list[list[int]] = []
    all_lp: list[np.ndarray] | None = [] if return_logprobs else None
    days = np.array([int(val_split.days[i]) for i in val_ids], dtype=np.int64)
    bins = np.array([int(val_split.offsets[i + 1] - val_split.offsets[i]) for i in val_ids], dtype=np.int64)

    for lo in range(0, len(val_ids), batch_size):
        batch = val_ids[lo : lo + batch_size]
        trials = [val_split.spikes(i) for i in batch]
        day_ids = [int(val_split.days[i]) for i in batch]
        lp_list = model.predict_log_probs(trials, day_ids=day_ids)
        for lp in lp_list:
            hyps.append(greedy_decode_phonemes(lp)[0])
            if all_lp is not None:
                all_lp.append(lp)

    stats = _compute_stratified_per(hyps, val_refs, days, bins, seen_mask, encoder=encoder, val_texts=val_texts)
    return stats, all_lp


def save_packed_logprobs(
    path: Path,
    lp_list: list[np.ndarray],
    val_ids: list[int],
    days: list[int],
    *,
    vocab_size: int = 41,
) -> None:
    offsets = np.zeros(len(lp_list) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([lp.shape[0] for lp in lp_list])
    flat = np.concatenate([lp.astype(np.float16) for lp in lp_list], axis=0) if lp_list else np.zeros((0, vocab_size), np.float16)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, logprobs=flat, offsets=offsets, val_ids=np.asarray(val_ids, dtype=np.int64), days=np.asarray(days, dtype=np.int64))
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.val_only:
        raise ValueError("BIT-test is strictly locked; --val-only must remain True")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    device = torch.device(args.device)
    final_out = args.out if args.out.is_absolute() else ROOT / args.out
    if args.tmp_out is not None:
        out = args.tmp_out if args.tmp_out.is_absolute() else ROOT / args.tmp_out
    else:
        out = final_out
    out.mkdir(parents=True, exist_ok=True)
    if args.tmp_out is None:
        final_out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    num_layers = args.num_layers if args.num_layers > 0 else (5 if args.arch == "gru" else 10)
    dropout = args.dropout if args.dropout >= 0.0 else (0.4 if args.arch == "gru" else 0.25)
    inter_layer = args.inter_layer if args.inter_layer >= 0 else (3 if args.arch == "gru" else num_layers // 2)
    peak_lr = args.lr if args.lr > 0.0 else (1e-3 if args.arch == "gru" else 6e-4)
    day_lr = args.lr_day if args.lr_day > 0.0 else peak_lr
    grad_accum = max(1, int(args.grad_accum))

    if args.arch == "gru":
        backbone_kwargs = {
            "hidden_size": args.hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
            "input_dropout": args.input_dropout,
            "stride": 4,
            "bidirectional": not args.causal,
            "inter_layer": inter_layer,
            "causal": bool(args.causal),
        }
    else:
        backbone_kwargs = {
            "d_model": args.d_model,
            "num_layers": num_layers,
            "num_heads": args.num_heads,
            "ffn_mult": args.ffn_mult,
            "conv_kernel": args.conv_kernel,
            "dropout": dropout,
            "drop_path": args.drop_path,
            "stride": 4,
            "inter_layer": inter_layer,
            "causal": bool(args.causal),
        }

    # Preemption-safe SIGTERM handler: sync compact BEST.pt + logs out of scratch before exit
    def _handle_sigterm(signum, _frame):
        print(f"[signal] Caught signal {signum}; syncing compact outputs before exit...", flush=True)
        _sync_compact_outputs(out, final_out if args.tmp_out is not None else None, args.rclone_dest, args.rclone_bin)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    with h5py.File(args.cache, "r") as cache:
        train_split = fd.CacheSplit(cache, "train")
        val_split = fd.CacheSplit(cache, "val")
        train_split.preload()
        val_split.preload()
        split_manifest = fd.manifest(train_split, val_split, all_days=args.all_days)
        train_ids = train_split.indices(split_manifest["past"])
        val_ids = val_split.indices(split_manifest["past"])
        if args.limit > 0:
            train_ids = train_ids[: args.limit]
            val_ids = val_ids[: args.limit]

        # Build / restore CTC tokenizer strictly from /train sentences ONLY (ZERO BIT-val/test access!)
        train_texts = {i: train_split.reference(i) for i in train_ids}
        last_ckpt = out / "LAST.pt"
        saved_resume = None
        saved_tok_dict = None
        if args.resume and last_ckpt.exists():
            saved_resume = torch.load(last_ckpt, map_location="cpu", weights_only=True)
            saved_tok_dict = saved_resume.get("tokenizer_dict")

        encoder = build_ctc_encoder(
            args.vocab_type,
            train_sentences=[train_texts[i] for i in train_ids] if args.vocab_type == "bpe129" else None,
            tokenizer_dict=saved_tok_dict,
        )
        tokenizer_dict = encoder.to_dict()
        backbone_kwargs["vocab_size"] = encoder.vocab_size

        train_targets = {i: encoder.encode_text(txt) for i, txt in train_texts.items()}
        val_texts = [val_split.reference(i) for i in val_ids]
        val_refs = [encoder.encode_text(txt) for txt in val_texts]

        train_norm_set = {normalize(txt) for txt in train_texts.values()}
        seen_mask = np.array([normalize(txt) in train_norm_set for txt in val_texts], dtype=bool)

        # Optional verified aligned word augmentations
        word_intervals = None
        splice_pool = None
        align_sha = None
        use_word_aug = (
            args.alignments is not None
            and any(x > 0 for x in (args.word_warp_prob, args.word_gain_sd, args.word_crop_prob, args.word_splice_prob))
        )
        if use_word_aug:
            word_intervals, align_sha = _load_verified_train_alignments(args.alignments, split_manifest, train_split)
            if args.word_splice_prob > 0.0:
                splice_pool = wa.SameDaySplicePool(train_split, train_ids, word_intervals)
            print(f"[align] Loaded verified train word intervals ({len(word_intervals)} trials, sha={align_sha[:12]})", flush=True)

        model = StandalonePhonemeCTC(
            arch=args.arch,
            in_channels=train_split.in_channels,
            day_ids=split_manifest["past"],
            day_input_mode=args.day_input_mode,
            day_identity_dropout=args.day_identity_dropout,
            dataset_preset=args.dataset_preset,
            backbone_kwargs=backbone_kwargs,
            causal=bool(args.causal),
            vocab_type=args.vocab_type,
            tokenizer_dict=tokenizer_dict if args.vocab_type != "phoneme41" else None,
        ).to(device)

        n_params = sum(p.numel() for p in model.parameters())
        n_day = sum(p.numel() for p in model.day_input.parameters()) if model.day_input is not None else 0
        print(
            f"[model] arch={args.arch} vocab={args.vocab_type}({encoder.vocab_size}) causal={args.causal} "
            f"params={n_params/1e6:.2f}M (day_input={n_day/1e6:.2f}M) "
            f"train={len(train_ids)} val={len(val_ids)} bs={args.batch_size}x{grad_accum} device={device}",
            flush=True,
        )

        # Optimizer parameter groups (no weight decay on biases, LayerNorm, GroupNorm, or DayInput identity deviations? Wait: keep tiny WD on day_input to pull toward identity!)
        day_params = list(model.day_input.parameters()) if model.day_input is not None else []
        day_ids_set = {id(p) for p in day_params}
        decay_params, nodecay_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in day_ids_set:
                continue
            if p.ndim < 2 or name.endswith(".bias") or "norm" in name.lower():
                nodecay_params.append(p)
            else:
                decay_params.append(p)
        param_groups = [
            {"params": decay_params, "lr": peak_lr, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "lr": peak_lr, "weight_decay": 0.0},
        ]
        if day_params:
            param_groups.append({"params": day_params, "lr": day_lr, "weight_decay": 1e-2})

        fused = device.type == "cuda"
        try:
            optimizer = torch.optim.AdamW(param_groups, fused=fused)
        except TypeError:
            optimizer = torch.optim.AdamW(param_groups)

        ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()} if args.ema_decay > 0.0 else None
        start_epoch = 1
        best_per = float("inf")
        best_epoch = 0
        best_stats: dict | None = None
        history: list[dict] = []

        if saved_resume is not None:
            model.load_state_dict(saved_resume["model"])
            optimizer.load_state_dict(saved_resume["optimizer"])
            if ema_state is not None and saved_resume.get("ema") is not None:
                for k, v in saved_resume["ema"].items():
                    ema_state[k].copy_(v.to(device))
            start_epoch = int(saved_resume["epoch"]) + 1
            best_per = float(saved_resume.get("best_per", float("inf")))
            best_epoch = int(saved_resume.get("best_epoch", 0))
            best_stats = saved_resume.get("best_stats")
            history = list(saved_resume.get("history", []))
            print(f"[resume] Resumed from epoch {start_epoch - 1} (best_per={best_per*100:.2f}% @ ep {best_epoch})", flush=True)

        run_meta = {
            "arch": args.arch,
            "vocab_type": args.vocab_type,
            "vocab_size": encoder.vocab_size,
            "causal": bool(args.causal),
            "val_only": True,
            "all_days": bool(args.all_days),
            "dataset": train_split.dataset,
            "in_channels": train_split.in_channels,
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": grad_accum,
            "lr": peak_lr,
            "lr_day": day_lr,
            "weight_decay": args.weight_decay,
            "ema_decay": args.ema_decay,
            "inter_ctc_weight": args.inter_ctc_weight,
            "use_word_aug": use_word_aug,
            "align_sha256": align_sha,
            "n_params": n_params,
            "manifest": split_manifest,
            "config": model.config_dict(),
        }
        (out / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n")

        micro_steps_per_epoch = max(1, math.ceil(len(train_ids) / args.batch_size))
        steps_per_epoch = max(1, math.ceil(micro_steps_per_epoch / grad_accum))
        total_steps = max(1, args.epochs * steps_per_epoch)
        warmup_steps = min(total_steps // 4, args.warmup_epochs * steps_per_epoch)
        global_step = (start_epoch - 1) * steps_per_epoch

        def set_lr(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                scale = (step + 1) / warmup_steps
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                prog = min(max(prog, 0.0), 1.0)
                cos = 0.5 * (1.0 + math.cos(math.pi * prog))
                min_ratio = args.lr_min / max(peak_lr, 1e-12)
                scale = min_ratio + (1.0 - min_ratio) * cos
            optimizer.param_groups[0]["lr"] = peak_lr * scale
            optimizer.param_groups[1]["lr"] = peak_lr * scale
            if len(optimizer.param_groups) > 2:
                optimizer.param_groups[2]["lr"] = day_lr * scale
            return peak_lr * scale

        for epoch in range(start_epoch, args.epochs + 1):
            ep_t0 = time.time()
            rng = np.random.default_rng([args.seed, epoch])
            perm = rng.permutation(len(train_ids))
            ordered_ids = [train_ids[int(j)] for j in perm]
            bucket_rng = np.random.default_rng([args.seed, epoch, 997])

            def _batch_producer():
                for batch_idx in fd.iter_length_bucketed_batches(
                    ordered_ids,
                    args.batch_size,
                    8,
                    bucket_rng,
                    key_fn=lambda tid: int(train_split.offsets[tid + 1] - train_split.offsets[tid]),
                ):
                    trials = []
                    targets = []
                    batch_days = []
                    for tid in batch_idx:
                        sp = train_split.spikes(tid)
                        day = int(train_split.days[tid])
                        txt = train_texts[tid]
                        if use_word_aug and word_intervals is not None:
                            bins_iv = wa.ms_to_bins(word_intervals.get(tid))
                            sp_aug, txt_aug, _ = wa.augment_words(
                                sp,
                                txt,
                                bins_iv,
                                rng=rng,
                                word_warp_prob=args.word_warp_prob,
                                word_gain_sd=args.word_gain_sd,
                                word_crop_prob=args.word_crop_prob,
                                word_splice_prob=args.word_splice_prob,
                                splice_pool=splice_pool,
                                split="train",
                                day_idx=day,
                                trial_id=tid,
                            )
                            trials.append(sp_aug)
                            targets.append(train_targets[tid] if txt_aug == txt else encoder.encode_text(txt_aug))
                        else:
                            trials.append(sp)
                            targets.append(train_targets[tid])
                        batch_days.append(day)
                    yield trials, targets, batch_days

            model.train()
            ep_loss_sum = 0.0
            ep_tokens = 0
            cur_lr = peak_lr
            accum_count = 0
            optimizer.zero_grad(set_to_none=True)

            with fd.prefetch_iter(_batch_producer, maxsize=2) as batch_stream:
                for trials, targets, batch_days in batch_stream:
                    if accum_count == 0:
                        cur_lr = set_lr(global_step)
                    log_probs, out_lengths, inter_lp = model(trials, day_ids=batch_days)
                    loss, n_tok = compute_ctc_loss(
                        log_probs,
                        out_lengths,
                        targets,
                        inter_log_probs=inter_lp,
                        inter_weight=args.inter_ctc_weight,
                    )
                    if n_tok == 0:
                        continue
                    (loss / grad_accum).backward()
                    accum_count += 1
                    ep_loss_sum += float(loss.detach().item()) * n_tok
                    ep_tokens += n_tok
                    if accum_count >= grad_accum:
                        if args.grad_clip > 0:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        if ema_state is not None:
                            _update_ema(ema_state, model, args.ema_decay)
                        global_step += 1
                        accum_count = 0

            if accum_count > 0:
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if ema_state is not None:
                    _update_ema(ema_state, model, args.ema_decay)
                global_step += 1

            ep_sec = time.time() - ep_t0
            train_loss = ep_loss_sum / max(1, ep_tokens)
            do_eval = (epoch == 1) or (epoch % args.eval_every == 0) or (epoch == args.epochs)
            if do_eval:
                # Evaluate EMA weights when enabled (swap temporarily)
                orig_state = None
                if ema_state is not None:
                    orig_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    model.load_state_dict(ema_state, strict=True)
                val_stats, _ = evaluate_val(
                    model,
                    val_split,
                    val_ids,
                    val_refs,
                    seen_mask,
                    args.eval_batch_size,
                    encoder=encoder,
                    val_texts=val_texts,
                )
                if orig_state is not None:
                    model.load_state_dict(orig_state, strict=True)

                val_per = float(val_stats["all"]["per"])
                eta_min = ep_sec * max(0, args.epochs - epoch) / 60.0
                rec = {
                    "epoch": epoch,
                    "step": global_step,
                    "lr": round(cur_lr, 7),
                    "train_ctc_loss": round(train_loss, 4),
                    "val_per": round(val_per, 5),
                    "val_per_0_33": round(val_stats["days_0_33"]["per"], 5),
                    "val_per_34_38": round(val_stats["days_34_38"]["per"], 5),
                    "val_per_39_44": round(val_stats["days_39_44"]["per"], 5),
                    "val_per_day13": round(val_stats["day_13"]["per"], 5),
                    "val_per_day21": round(val_stats["day_21"]["per"], 5),
                    "val_per_unseen": round(val_stats["unseen_sentences"]["per"], 5),
                    "sec_per_ep": round(ep_sec, 2),
                    "eta_min": round(eta_min, 1),
                    "minutes": round((time.time() - t0) / 60.0, 2),
                }
                if "cer" in val_stats["all"]:
                    rec["val_cer"] = round(float(val_stats["all"]["cer"]), 5)
                    rec["val_wer"] = round(float(val_stats["all"]["wer"]), 5)
                history.append(rec)
                (out / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in history))
                metric_lbl = "PER" if args.vocab_type == "phoneme41" else ("CER" if args.vocab_type == "char28" else "TER")
                extra_txt = (
                    f" wer:{val_stats['all']['wer']*100:5.2f}%"
                    if "wer" in val_stats["all"]
                    else ""
                )
                print(
                    f"ep {epoch:3d}/{args.epochs} | loss {train_loss:.3f} | "
                    f"val {metric_lbl} {val_per*100:5.2f}%{extra_txt} (0-33:{val_stats['days_0_33']['per']*100:4.2f}% "
                    f"34-38:{val_stats['days_34_38']['per']*100:4.2f}% "
                    f"39-44:{val_stats['days_39_44']['per']*100:4.2f}% "
                    f"d13:{val_stats['day_13']['per']*100:4.2f}% d21:{val_stats['day_21']['per']*100:4.2f}%) "
                    f"| {ep_sec:.1f}s/ep ETA {eta_min:.0f}m | {rec['minutes']:.1f}m",
                    flush=True,
                )
                if val_per < best_per:
                    best_per = val_per
                    best_epoch = epoch
                    best_stats = copy.deepcopy(val_stats)
                    best_weights = {
                        k: v.detach().cpu().clone()
                        for k, v in (ema_state if ema_state is not None else model.state_dict()).items()
                    }
                    save_phoneme_ctc_checkpoint(
                        out / "BEST.pt",
                        model,
                        meta={"epoch": epoch, "step": global_step, "val_stats": val_stats, "run": run_meta},
                        ema_state=best_weights,
                    )

            if (epoch % args.save_every == 0) or (epoch == args.epochs):
                tmp_last = out / "LAST.pt.tmp"
                torch.save(
                    {
                        "epoch": epoch,
                        "step": global_step,
                        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "ema": {k: v.detach().cpu() for k, v in ema_state.items()} if ema_state is not None else None,
                        "optimizer": optimizer.state_dict(),
                        "tokenizer_dict": tokenizer_dict,
                        "best_per": best_per,
                        "best_epoch": best_epoch,
                        "best_stats": best_stats,
                        "history": history,
                    },
                    tmp_last,
                )
                tmp_last.replace(last_ckpt)

        # Final export of BEST val log-posteriors for fast ensembling & Wave-4 scoring
        best_model, best_meta = load_phoneme_ctc_checkpoint(out / "BEST.pt", device=device)
        final_stats, val_lp = evaluate_val(
            best_model,
            val_split,
            val_ids,
            val_refs,
            seen_mask,
            args.eval_batch_size,
            encoder=encoder,
            val_texts=val_texts,
            return_logprobs=True,
        )
        assert val_lp is not None
        save_packed_logprobs(
            out / "val_logprobs.npz",
            val_lp,
            val_ids=val_ids,
            days=[int(val_split.days[i]) for i in val_ids],
            vocab_size=encoder.vocab_size,
        )

        summary = {
            "arch": args.arch,
            "vocab_type": args.vocab_type,
            "vocab_size": encoder.vocab_size,
            "causal": bool(args.causal),
            "seed": args.seed,
            "val_only": True,
            "best_epoch": best_epoch,
            "best_val_per": float(final_stats["all"]["per"]),
            "strata": final_stats,
            "minutes": round((time.time() - t0) / 60.0, 2),
            "n_params": n_params,
            "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0,
            "val_logprobs_path": str(out / "val_logprobs.npz"),
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({"best_epoch": best_epoch, "best_val_per": summary["best_val_per"], "minutes": summary["minutes"]}), flush=True)
        _sync_compact_outputs(
            out,
            final_out if args.tmp_out is not None else None,
            args.rclone_dest,
            args.rclone_bin,
            include_logprobs=False,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
