#!/usr/bin/env python
"""Perturbed on-policy MWER + SimPO post-training of a zero-lookahead SIRLOIN.

Rollouts see aligned word warp/gain and causal Table 11 perturbations. All hypotheses
of a trial are rescored against the same clean encoder output. BEST is selected by
EMA greedy WER on BIT-val. Frequency-specific error rates charge substitutions and
deletions to reference words; insertions enter the overall, day and fold WERs.
Beam search forces EOS at the token limit. active_uncapped_confusion_frac counts
only trials with an error from a proposal that finished before that limit.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch
from torch.nn import functional as F
from transformers import GenerationConfig, GenerationMixin
from transformers.modeling_outputs import BaseModelOutput

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import build_historical_t15_alignments as align
import train_causal_fettuccine as causal
from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import fettuccine_data as fd
from bit_experiments import word_augmentations as wa
from bit_experiments.fettuccine_streaming import token_word_boundaries
from bit_experiments.fettuccine_sync import DriveCheckpoints, run_id
from bit_experiments.textmetrics import align_ref_words_full, char_errors, normalize, word_errors


BEAM_LENGTH_PENALTY = .2
SCOPES = ("lora_and_ln", "decoder_cross_only", "adapter_and_lora", "full_lora_expanded")


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("cache", "alignments", "init-from-ckpt", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--val-only", required=True, action="store_true")
    days = p.add_mutually_exclusive_group()
    days.add_argument("--all-days", action="store_true")
    days.add_argument("--pretrain-max-day", type=int)
    p.add_argument("--teacher-ckpt", type=Path, help="Frozen offline or causal teacher for output-only KL")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--rclone-bin", default="rclone")
    p.add_argument("--rclone-dest")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", "--max-epochs", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--train-scope", choices=SCOPES, default="lora_and_ln")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--lr-day", type=float, default=0., help="Day-map LR; zero freezes every day map")
    p.add_argument("--ema-decay", type=float, default=.99)
    p.add_argument("--num-beams", type=int, default=4)
    p.add_argument("--rollout-sampling-temp", type=float, default=0., help="Zero for deterministic beam search")
    p.add_argument("--rollout-top-p", type=float, default=.95)
    p.add_argument("--rollout-noise-sd", type=float, default=.65)
    p.add_argument("--rollout-time-masks", type=int, default=8, help="Time mask draws per trial, each with p=0.5")
    p.add_argument("--rollout-channel-masks", type=int, default=8, help="Channel mask draws per trial, each with p=0.5")
    p.add_argument("--rollout-dropout-mode", choices=("train", "eval"), default="train")
    p.add_argument("--encoder-dropout", type=float, default=.15)
    p.add_argument("--day-identity-dropout", type=float, default=.15)
    p.add_argument("--word-warp-prob", type=float, default=.9)
    p.add_argument("--word-warp-range", default="0.60,1.45")
    p.add_argument("--word-gain-sd", type=float, default=.75)
    p.add_argument("--mwer-weight", type=float, default=1.)
    p.add_argument("--mwer-temperature", type=float, default=1.)
    p.add_argument("--simpo-weight", type=float, default=.25)
    p.add_argument("--simpo-beta", type=float, default=2.)
    p.add_argument("--simpo-gamma", type=float, default=.5)
    p.add_argument("--ce-weight", type=float, default=.25)
    p.add_argument("--rare-word-boost", type=float, default=0., help="Additional CE weight on BPEs of <5-count words")
    p.add_argument("--kd-logit-weight", type=float, help="Defaults to 0.25 with a teacher, otherwise zero")
    p.add_argument("--kd-temp", type=float, default=2.)
    p.add_argument("--ctc-weight", type=float, default=.15)
    p.add_argument("--ilme-reg-weight", type=float, default=0.,
                   help="Weight on KL to a uniform lexical prior given pooled pre-onset encoder states")
    p.add_argument("--score-view", choices=("clean", "perturbed", "noisy_train"), default="clean",
                   help="Encoder input view used to score candidate pools (noisy_train applies Table 11 noise/masks/dropout to prevent clean-train saturation)")
    p.add_argument("--max-steps", type=int, default=0,
                   help="Optional cap on optimizer steps per epoch (0 = full epoch) for timed smoke runs")
    p.add_argument("--skip-beam3-eval", action="store_true",
                   help="Skip beam-3 validation decoding during training epochs (keep greedy BEST selection)")
    return p


def validate(args):
    if not args.val_only:
        raise ValueError("--val-only is required")
    if args.kd_logit_weight is None:
        args.kd_logit_weight = .25 if args.teacher_ckpt else 0.
    if args.kd_logit_weight and not args.teacher_ckpt:
        raise ValueError("Positive --kd-logit-weight requires --teacher-ckpt")
    weights = (args.mwer_weight, args.simpo_weight, args.ce_weight, args.ctc_weight,
               args.ilme_reg_weight, args.kd_logit_weight)
    if not any(weights) or not all(0 <= x < math.inf for x in weights):
        raise ValueError("Expected finite nonnegative loss weights with at least one positive weight")
    if (min(args.epochs, args.eval_every, args.batch_size) < 1
            or args.num_beams < 2 or args.max_tokens < 2 or args.seed < 0 or args.max_steps < 0):
        raise ValueError("Invalid epoch, batch, beam, token or seed settings")
    if not all(0 < x < math.inf for x in (args.lr, args.simpo_beta, args.mwer_temperature, args.kd_temp)):
        raise ValueError("Learning rate, temperatures and beta must be positive")
    if not all(0 <= x < math.inf for x in (args.lr_day, args.simpo_gamma, args.rollout_sampling_temp,
                                            args.word_gain_sd, args.rollout_noise_sd, args.rare_word_boost)):
        raise ValueError("Invalid day LR, margin, sampling, augmentation or rare-word setting")
    if (not 0 <= args.ema_decay < 1 or not 0 <= args.encoder_dropout < 1 or
            not 0 <= args.day_identity_dropout <= 1 or not 0 < args.rollout_top_p <= 1 or
            not 0 <= args.word_warp_prob <= 1 or min(args.rollout_time_masks, args.rollout_channel_masks) < 0):
        raise ValueError("Invalid EMA, dropout or perturbation setting")
    wa.parse_warp_range(args.word_warp_range)


@torch.no_grad()
def generate_candidates(model, enc, prompt, beams, max_tokens, temperature=0., top_p=.95):
    """HF text generation from neural states. Keep the incoming encoder object unexpanded."""
    cfg, gen = model.whisper.config, model.whisper.generation_config
    eos = cfg.eos_token_id
    hidden = enc.last_hidden_state
    disallowed = set(range(eos + 1, cfg.vocab_size)) | set(gen.suppress_tokens or ())
    disallowed.discard(eos)
    sampling = dict(do_sample=True, temperature=temperature, top_p=top_p, top_k=0) if temperature else {}
    opts = GenerationConfig(
        num_beams=beams, num_return_sequences=beams, return_dict_in_generate=False, use_cache=True,
        length_penalty=BEAM_LENGTH_PENALTY, early_stopping=True,
        eos_token_id=eos, forced_eos_token_id=eos, pad_token_id=cfg.pad_token_id,
        decoder_start_token_id=prompt[0], forced_decoder_ids=None,
        suppress_tokens=sorted(disallowed), begin_suppress_tokens=sorted(set(gen.begin_suppress_tokens or ()) - {eos}),
        max_new_tokens=min(max_tokens, cfg.max_target_positions - len(prompt) + 1), **sampling,
    )
    # Whisper's acoustic generate() inserts another prompt and may segment the input.
    # The generic HF entry point preserves our supplied prompt and uses cached batched beams.
    mask = enc.encoder_attention_mask
    with model._inject_encoder_attention_mask(mask.repeat_interleave(beams, dim=0)):
        seqs = GenerationMixin.generate(
            model.whisper, generation_config=opts, encoder_outputs=BaseModelOutput(last_hidden_state=hidden),
            attention_mask=mask[:, 0, 0].eq(0).long(),
            decoder_input_ids=torch.tensor(prompt, device=hidden.device).expand(len(hidden), -1),
        )
    grouped = seqs[:, len(prompt):].reshape(len(hidden), beams, -1).tolist()
    return [[row[:row.index(eos) + 1] for row in trial] for trial in grouped]


@dataclass
class Pool:
    tokens: list[list[int]]
    edits: list[int]
    ref_words: int


def candidate_pool(tokenizer, reference, target, rollouts):
    # Same text with a different tokenization is a distinct path in the posterior.
    paths = list(dict.fromkeys(tuple(ids) for ids in [target, *rollouts]))
    texts = tokenizer.batch_decode(paths, skip_special_tokens=True)
    errors = [word_errors(reference, text)[0] for text in texts]
    if errors[0] != 0:
        raise ValueError(f"Reference failed its tokenizer round trip: {reference!r} vs {texts[0]!r}")
    return Pool([list(ids) for ids in paths], errors, len(normalize(reference).split()))


def discriminative_loss(scores, pools, temperature, beta, gamma, *, return_diagnostics=False):
    """Risk and hardest-negative margin, averaged over trials (inactive trials contribute zero)."""
    mwer = simpo = scores.sum() * 0.
    active = 0
    ref_probs, margins = [], []
    for s, pool in zip(scores.split([len(p.tokens) for p in pools]), pools, strict=True):
        wrong = [i for i, edits in enumerate(pool.edits) if edits > 0]
        if not wrong:
            continue
        active += 1
        edits = s.new_tensor(pool.edits)
        risk = (edits - edits.mean()) / max(1, pool.ref_words)
        probs = (s / temperature).softmax(0)
        mwer = mwer + (probs * risk).sum()
        norm = s / s.new_tensor([len(y) for y in pool.tokens])
        margin = norm[0] - norm[wrong].max()
        simpo = simpo - F.logsigmoid(beta * margin - gamma)
        ref_probs.append(float(probs[0].detach()))
        margins.append(float(margin.detach()))
    out = (mwer / len(pools), simpo / len(pools), active / len(pools))
    if return_diagnostics:
        mean_ref_prob = sum(ref_probs) / len(ref_probs) if ref_probs else 1.0
        mean_margin = sum(margins) / len(margins) if margins else 0.0
        return (*out, mean_ref_prob, mean_margin)
    return out


def score_pools(model, enc, prompt, pools, need_ref_logits):
    """Teacher force all paths in one decoder batch. Score lexical tokens and EOS, never prompt/pad."""
    hidden = enc.last_hidden_state
    repeats = torch.tensor([len(p.tokens) for p in pools], device=hidden.device)
    targets = [tokens for p in pools for tokens in p.tokens]
    repeated = BaseModelOutput(last_hidden_state=hidden.repeat_interleave(repeats, dim=0, output_size=len(targets)))
    repeated.encoder_attention_mask = enc.encoder_attention_mask.repeat_interleave(
        repeats, dim=0, output_size=len(targets))
    logits, labels, _, _ = causal._teacher_forced_sparse(model, repeated, targets, prompt)
    token_nll = F.cross_entropy(logits.float(), labels, reduction="none")
    per_path = token_nll.split([len(y) for y in targets])
    scores = -torch.stack([row.sum() for row in per_path])
    first = np.cumsum([0] + [len(p.tokens) for p in pools[:-1]]).tolist()
    reference_nll = torch.cat([per_path[i] for i in first])
    ref_logits = None
    if need_ref_logits:
        per_path_logits = logits.split([len(y) for y in targets])
        ref_logits = torch.cat([per_path_logits[i] for i in first])
    return scores, reference_nll, ref_logits


def background_prior_loss(model, enc, targets, prompt, onsets):
    """KL(p || uniform) on lexical logits using only observed, aligned pre-speech bins."""
    hidden = enc.last_hidden_state
    sink = model.prefix_sink_bins
    present = [i for i, n in enumerate(onsets) if n > 0]
    if not present:
        return hidden.sum() * 0.
    pooled = torch.stack([hidden[i, sink:sink + onsets[i]].mean(0) for i in present])
    logits, *_ = causal._teacher_forced_sparse(model, BaseModelOutput(last_hidden_state=pooled[:, None]),
                                              [targets[i] for i in present], prompt)
    # Whisper English lexical IDs are below EOS. Control tokens do not enter this prior.
    lexical = logits[:, :model.whisper.config.eos_token_id].float().log_softmax(-1)
    return (lexical.exp() * (lexical + math.log(lexical.size(-1)))).sum(-1).mean()


def ce_token_weights(tokenizer, tokens, counts, boost):
    weights = [1.] * len(tokens)
    if boost:
        for lo, hi, word in token_word_boundaries(tokenizer, tokens[:-1]):
            if counts[word] < 5:
                weights[lo:hi] = [1. + boost] * (hi - lo)
    return weights


@dataclass
class Example:
    text: str
    target: list[int]
    ce_weights: list[float]
    ctc: list[int]


def make_examples(split, ids, tokenizer, counts, boost):
    texts = [split.reference(i) for i in ids]
    targets = fd.tokenize(texts, tokenizer)
    return {i: Example(text, y, ce_token_weights(tokenizer, y, counts, boost), cw.encode_ctc_text(text))
            for i, text, y in zip(ids, texts, targets, strict=True)}


def train_batch(model, tokenizer, teacher, split, ids, intervals, examples, rng, flush, args):
    device = next(model.parameters()).device
    capacity = model.neural_capacity or model.max_source_positions
    days = split.days[ids].tolist()
    batch = [examples[i] for i in ids]
    refs = [ex.target for ex in batch]
    clean, perturbed, teacher_inputs, onsets = [], [], [], []
    causal_teacher = isinstance(teacher, cw.CausalFettuccineWhisper)
    warp_range = wa.parse_warp_range(args.word_warp_range)
    for i, ex in zip(ids, batch, strict=True):
        raw, iv = split.spikes(i), intervals[i]
        x, mapped, _ = causal.prepare_full_view(raw, iv, capacity=capacity, preonset_cap=0, flush_bins=flush)
        clean.append(x.to(device))
        onsets.append(min(len(x), max(0, mapped[0][0] // 20)) if mapped else 0)
        if teacher is not None and not causal_teacher:
            # Offline teacher uses its native unflushed recording and handles its own capacity.
            teacher_inputs.append(raw.to(device))
        wx, _, wiv = wa.augment_words(raw, ex.text, wa.ms_to_bins(iv), rng=rng, max_bins=capacity,
                                      word_warp_prob=args.word_warp_prob, word_warp_range=warp_range,
                                      word_gain_sd=args.word_gain_sd, word_crop_prob=0.)
        wx, _, _ = causal.prepare_full_view(wx, wa.bins_to_ms(wiv), capacity=capacity, preonset_cap=0, flush_bins=flush)
        perturbed.append(wx.to(device))

    prompt = tokenizer.prefix_tokens
    with torch.no_grad(), fd.autocast(device):
        model.train()  # vectorized Table 11 applies even on a singleton last batch
        if args.rollout_dropout_mode == "eval":
            model.whisper.eval()
            model.adapter.eval()
            if model.day_input is not None:
                model.day_input.eval()
        rollout = model.encode(perturbed, day_ids=days, apply_jitter=False)
        candidates = generate_candidates(model, rollout, prompt, args.num_beams, args.max_tokens,
                                          args.rollout_sampling_temp, args.rollout_top_p)
        del rollout
    pools = [candidate_pool(tokenizer, ex.text, ex.target, ys) for ex, ys in zip(batch, candidates, strict=True)]
    score_view = getattr(args, "score_view", "clean")
    score_inputs = clean if score_view == "clean" else perturbed
    if score_view == "noisy_train":
        # Apply Table 11 noise/masks + day/encoder dropout on the neural encoder to prevent
        # clean-train saturation, while keeping the decoder deterministic across candidate paths
        # (lower variance in s_ref - s_wrong and avoids saving 12x repeated cross-attn dropout masks).
        model.train()
        model.whisper.model.decoder.eval()
    else:
        model.eval()  # deterministic differentiable scoring; one student encode for all objectives
    with fd.autocast(device):
        enc = model.encode(score_inputs, day_ids=days, apply_jitter=False)
        scores, nll, ref_logits = score_pools(model, enc, prompt, pools, teacher is not None)
        mwer, simpo, active, mean_ref_prob, mean_simpo_margin = discriminative_loss(
            scores, pools, args.mwer_temperature, args.simpo_beta, args.simpo_gamma, return_diagnostics=True)
        weights = nll.new_tensor([w for ex in batch for w in ex.ce_weights])
        ce = (nll * weights).sum() / weights.sum()
        zero = scores.new_zeros(())
        ctc = model.ctc_loss_from_encoder(enc, [ex.ctc for ex in batch]) if args.ctc_weight else zero
        ilme = background_prior_loss(model, enc, refs, prompt, onsets) if args.ilme_reg_weight else zero
        kd = zero
        if teacher is not None:
            with torch.no_grad():
                teacher_enc = teacher.encode(clean if causal_teacher else teacher_inputs,
                                             **fd.day_options(teacher, days))
                t_logits, *_ = causal._teacher_forced_sparse(teacher, teacher_enc, refs, prompt)
            temp = args.kd_temp
            kd = F.kl_div((ref_logits.float() / temp).log_softmax(-1), (t_logits.float() / temp).softmax(-1),
                          reduction="batchmean") * temp ** 2
        loss = (args.mwer_weight * mwer + args.simpo_weight * simpo + args.ce_weight * ce +
                args.kd_logit_weight * kd + args.ctc_weight * ctc + args.ilme_reg_weight * ilme)
    stats = dict(loss=loss, mwer_loss=mwer, simpo_loss=simpo, ce_loss=ce, kd_logit_loss=kd,
                 ctc_loss=ctc, ilme_loss=ilme)
    limit = min(args.max_tokens, model.whisper.config.max_target_positions - len(prompt) + 1)
    uncapped = sum(any(e and len(y) < limit for e, y in zip(p.edits, p.tokens, strict=True)) for p in pools)
    capped = sum(len(y) == limit for trial in candidates for y in trial)
    metrics = dict(zip(stats, torch.stack(list(stats.values())).detach().tolist(), strict=True))
    metrics.update(active_confusion_frac=active, active_uncapped_confusion_frac=uncapped / len(pools),
                   rollout_at_token_limit_frac=capped / (len(pools) * args.num_beams),
                   candidates_per_trial=sum(len(p.tokens) for p in pools) / len(pools),
                   mean_ref_prob=mean_ref_prob, mean_simpo_margin=mean_simpo_margin)
    return loss, metrics


def summarize_decodes(rows, counts):
    """Alternate cache-order trials within each recording day for disjoint A/B folds."""
    totals = {key: Counter() for key in ("overall", "val-A", "val-B", "day_41", "rare_lt5", "unseen_0")}
    ordinal = Counter()
    for row in sorted(rows, key=lambda r: r["trial_id"]):
        ref, hyp, day = row["ref"], row["hyp"], row["day"]
        fold = "val-B" if ordinal[day] % 2 else "val-A"
        ordinal[day] += 1
        edits, words = word_errors(ref, hyp)
        ch_edits, chars = char_errors(ref, hyp)
        for group in ["overall", fold] + (["day_41"] if day == 41 else []):
            totals[group].update(trials=1, edits=edits, words=words, char_edits=ch_edits, chars=chars)
        for word, op, _ in align_ref_words_full(ref, hyp)[0]:
            for name, cutoff in (("unseen_0", 1), ("rare_lt5", 5)):
                if counts[word] < cutoff:
                    totals[name].update(words=1, edits=int(op != "ok"))
    report = {}
    for name, sums in totals.items():
        report[name] = dict(words=sums["words"], edits=sums["edits"],
                            wer=sums["edits"] / sums["words"] if sums["words"] else None)
        if name not in ("unseen_0", "rare_lt5"):
            report[name].update(trials=sums["trials"], chars=sums["chars"], char_edits=sums["char_edits"],
                                cer=sums["char_edits"] / sums["chars"] if sums["chars"] else None)
    return report


@torch.no_grad()
def evaluate(model, tokenizer, split, ids, counts, flush, args):
    model.eval()
    device = next(model.parameters()).device
    capacity = model.neural_capacity or model.max_source_positions
    skip_b3 = getattr(args, "skip_beam3_eval", False)
    rows = {1: []} if skip_b3 else {1: [], 3: []}
    nll_sum, n_tokens = 0., 0
    order = sorted(ids, key=lambda i: split.offsets[i + 1] - split.offsets[i])
    prompt = tokenizer.prefix_tokens
    for start in range(0, len(order), args.batch_size):
        batch = order[start:start + args.batch_size]
        xs = [F.pad(split.spikes(i)[:capacity], (0, 0, 0, flush))[:capacity].to(device) for i in batch]
        days = split.days[batch].tolist()
        texts = [split.reference(i) for i in batch]
        targets = fd.tokenize(texts, tokenizer)
        with fd.autocast(device):
            enc = model.encode(xs, day_ids=days, apply_jitter=False)
            logits, labels, *_ = causal._teacher_forced_sparse(model, enc, targets, prompt)
            nll_sum += float(F.cross_entropy(logits.float(), labels, reduction="sum"))
            n_tokens += labels.numel()
            committed = [[] for _ in batch]
            greedy = model.streaming_greedy(enc, prompt, committed, args.max_tokens)
            beam = None if skip_b3 else model.streaming_beam(
                enc, prompt, committed, args.max_tokens, beam_size=3, length_penalty=BEAM_LENGTH_PENALTY)
        decoded = ((1, greedy),) if skip_b3 else ((1, greedy), (3, beam))
        for width, result in decoded:
            hyps = tokenizer.batch_decode(result.tokens, skip_special_tokens=True)
            rows[width].extend(dict(trial_id=i, ref=ref, hyp=hyp, day=day)
                               for i, ref, hyp, day in zip(batch, texts, hyps, days, strict=True))
    metrics = {f"beam_{k}": summarize_decodes(v, counts) for k, v in rows.items()}
    metrics.update(teacher_forced_nll=nll_sum / n_tokens, target_tokens=n_tokens)
    return metrics, sorted(rows[1], key=lambda r: r["trial_id"])


def checkpoint_info(path, split, train):
    info = json.loads((path.parent / "run.json").read_text())
    state, digest = fd.load_checkpoint(path)
    fd.verify_training_days(state.get("manifest", {}), split)
    if (info.get("manifest") != state["manifest"] or info["dataset"] != train.dataset or
            info["in_channels"] != train.in_channels or state.get("config") != info.get("config")):
        raise ValueError("Parent checkpoint metadata disagrees with run.json or cache")
    if (info.get("model_kind") != "causal_fettuccine_whisper" or info.get("lookahead_bins") != 0
            or not info.get("causal_unet")):
        raise ValueError("Expected a causal zero-lookahead SIRLOIN parent checkpoint")
    return info, state["model"], digest


def output_info(parent, args, split, digest, teacher_digest, meta):
    if parent.get("alignments_sha256", meta["npz_sha256"]) != meta["npz_sha256"]:
        raise ValueError("Alignment SHA-256 differs from parent")
    source = {**parent.get("settings", {}), **parent, **parent.get("config", {})}
    config = cw.architecture_options(source)
    if config["unet_causal_mode"] not in cw.FRAME_CAUSAL_MODES:
        raise ValueError("Expected a frame-causal zero-lookahead parent frontend")
    widths = source.get("adapter_widths", source.get("widths", cw.WIDTHS))
    config["adapter_widths"] = list(causal.parse_widths(widths))
    if args.train_scope in ("lora_and_ln", "full_lora_expanded"):
        config["unfreeze_encoder_ln"] = True
    targets = config["lora_targets"]
    if args.train_scope == "full_lora_expanded":
        config["lora_targets"] = "attn_ffn_cross_all"
    if args.train_scope == "decoder_cross_only" and "cross" not in targets:
        config["lora_targets"] = "attn_ffn_cross_all" if targets == "attn_ffn" else "attn_cross_kv"
    config.update(encoder_dropout=args.encoder_dropout, day_identity_dropout=args.day_identity_dropout,
                  ctc_weight=args.ctc_weight, kd_logit_mode="full_vocab", kd_logit_weight=args.kd_logit_weight)
    excluded = {"cache", "alignments", "init_from_ckpt", "teacher_ckpt", "out", "resume", "rclone_dest",
                "rclone_bin", "device", "epochs", "max_steps", "skip_beam3_eval"}
    settings = {k: v for k, v in vars(args).items() if k not in excluded}
    settings["beam_length_penalty"] = BEAM_LENGTH_PENALTY
    settings["final_flush_pad_ms"] = parent.get("settings", {}).get("final_flush_pad_ms", 0.)
    return dict(
        **{k: parent[k] for k in ("model_kind", "dataset", "in_channels", "lookahead_bins", "chunk_bins",
                                   "stop_mode", "wait_token_id", "max_source_positions", "causal_unet", "extra_day_ids")
           if k in parent},
        trainer="sirloin_mwer", config=config, settings=settings, manifest=split,
        init_from_ckpt_sha256=digest, teacher_sha256=teacher_digest, alignments_sha256=meta["npz_sha256"],
        alignments_scope=meta["scope"], selection="minimum EMA beam_1 overall val WER",
    )


def configure_optimizer(model, args):
    model.configure("fettuccine_finetune", "on")
    model.requires_grad_(False)
    main, day = [], []
    for name, param in cw.learned_parameters(model):
        lora = name.endswith((".a.weight", ".b.weight"))
        ln = name.startswith("whisper.model.encoder.") and "_norm." in name
        active = {
            "lora_and_ln": lora or ln,
            "decoder_cross_only": lora and ".decoder." in name and ".encoder_attn." in name,
            "adapter_and_lora": lora or name.startswith("adapter."),
            "full_lora_expanded": lora or ln,
        }[args.train_scope]
        if active:
            main.append(param.requires_grad_())
        elif args.lr_day and name.startswith("day_input."):
            day.append(param.requires_grad_())
    if not main or (args.lr_day and not day):
        raise ValueError("Requested trainable scope is absent from checkpoint")
    groups = [dict(params=main, lr=args.lr)]
    if day:
        groups.append(dict(params=day, lr=args.lr_day))
    return torch.optim.AdamW(groups, weight_decay=0.)


def backbone_source(directory, info):
    local = directory / "backbone"
    if local.is_dir():
        return local
    hf_model = info["settings"]["hf_model"]
    if Path(hf_model).is_dir():
        return Path(hf_model)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(hf_model, local_files_only=True))


def load_kd_teacher(path, backbone, split, device, train, tokenizer):
    meta = fd.read_run_info(path.parent)
    source = path.parent / "backbone"
    if not source.is_dir():
        source = backbone_source(path.parent, meta) if meta.get("settings", {}).get("hf_model") else backbone
    other = fd.load_tokenizer(source)
    if (tokenizer.get_vocab() != other.get_vocab() or tokenizer.prefix_tokens != other.prefix_tokens
            or tokenizer.eos_token_id != other.eos_token_id):
        raise ValueError("Output-only KD needs matching token vocabularies, prompt and EOS")
    if meta.get("model_kind") == "causal_fettuccine_whisper":
        _, weights, digest = checkpoint_info(path, split, train)
        teacher, _ = cw.load_causal_model(path.parent)
        cw.restore(teacher, weights)
        teacher = teacher.to(device).eval().requires_grad_(False)
    else:
        teacher, digest = causal.load_teacher(path, source, split, device, train.in_channels)
    return teacher, digest


def setup_output(out, info, source, resume, drive):
    def check_info(saved):
        if run_id(saved) != run_id(info):
            raise ValueError("Resume run identity mismatch (parent, teacher, data, or settings changed)")

    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        if not resume:
            raise ValueError("Output directory is occupied. Use --resume or a new directory.")
        if (out / "run.json").is_file():
            check_info(fd.read_run_info(out))
        else:
            raise ValueError("Occupied output directory is missing run.json")
    if drive:
        drive.restore(out, resume=resume, check_info=check_info)
    fd.write_json(out / "run.json", info)
    if not (out / "backbone").exists():
        with TemporaryDirectory(dir=out) as tmp:
            staged = Path(tmp) / "backbone"
            shutil.copytree(source, staged)  # dereference HF cache symlinks for a portable output
            staged.replace(out / "backbone")


def publish_reports(out, info, history, best, n_trainable, drive, *, export_best):
    """Regenerate derived files from committed LAST, including after an interrupted upload."""
    best_epoch = best["epoch"] if best else None
    summary = dict(epochs=len(history), best_epoch=best_epoch, best_val_wer=best["wer"] if best else None,
                   selection=info["selection"], val=history[best_epoch]["val"] if best else None,
                   active_confusion_frac=history[-1]["active_confusion_frac"], trainable_params=n_trainable,
                   init_from_ckpt_sha256=info["init_from_ckpt_sha256"], teacher_sha256=info["teacher_sha256"])
    if export_best and best:
        causal.export_best(out, best, info["manifest"], info["config"])
    causal.write_log(out, history)
    fd.write_json(out / "summary.json", summary)
    if drive:
        drive.publish(out, history, best, publish_best=export_best, verify_remote=True)
        drive.command("copyto", str(out / "summary.json"), drive.remote("summary.json"), "--checksum")
    return summary


def run(args):
    validate(args)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    with h5py.File(args.cache, "r") as cache:
        train, val = fd.CacheSplit(cache, "train"), fd.CacheSplit(cache, "val")
        split = align.build_manifest(train, val, pretrain_max_day=args.pretrain_max_day, all_days=args.all_days)
        intervals, meta = align.load_and_verify_alignments(args.alignments, split, split_objs={"train": train, "val": val})
        parent, weights, digest = checkpoint_info(args.init_from_ckpt, split, train)
        source = backbone_source(args.init_from_ckpt.parent, parent)
        tokenizer = fd.load_tokenizer(source)
        teacher, teacher_digest = None, None
        if args.kd_logit_weight:
            teacher, teacher_digest = load_kd_teacher(args.teacher_ckpt, source, split, device, train, tokenizer)
        elif args.teacher_ckpt:
            teacher_digest = align.file_sha256(args.teacher_ckpt)
        info = output_info(parent, args, split, digest, teacher_digest, meta)
        out = args.out
        if any(out.resolve() == p.parent.resolve() for p in (args.init_from_ckpt, args.teacher_ckpt) if p):
            raise ValueError("Output must be separate from the input checkpoints")
        if out.resolve().is_relative_to(source.resolve()):
            raise ValueError("Output must be outside the frozen backbone directory")
        drive = DriveCheckpoints(args.rclone_dest, args.rclone_bin) if args.rclone_dest else None
        setup_output(out, info, source, args.resume, drive)
        model, tokenizer = cw.load_causal_model(out)
        # New scopes may add zero-delta LoRA branches or thaw pretrained encoder norms.
        # Validate the source first so expansion cannot conceal missing parent weights.
        old_arch = cw.architecture_options({**parent.get("settings", {}), **parent, **parent.get("config", {})})
        if any(info["config"][k] != old_arch[k] for k in ("lora_targets", "unfreeze_encoder_ln")):
            original, _ = cw.load_causal_model(args.init_from_ckpt.parent)
            cw.restore(original, weights)
            del original
            weights = {**cw.learned_state(model), **weights}
        cw.restore(model, weights)
        del weights
        model.to(device)
        if teacher is not None and teacher.whisper.config.vocab_size != model.whisper.config.vocab_size:
            raise ValueError("Output-only KD needs identical vocabulary dimensions")
        optimizer = configure_optimizer(model, args)
        model.augment.white_noise_sd = args.rollout_noise_sd
        model.augment.mask_time_prob = model.augment.mask_channel_prob = .5
        model.augment.max_time_masks = args.rollout_time_masks
        model.augment.max_channel_masks = args.rollout_channel_masks
        ema = dict(decay=args.ema_decay, weights={n: p.detach().clone() for n, p in cw.learned_parameters(model)})
        history, best, summary = [], None, None
        if args.resume and (out / "LAST.pt").is_file():
            state = causal.read_last(out / "LAST.pt")
            if state["run_id"] != run_id(info):
                raise ValueError("LAST.pt run identity mismatch")
            cw.restore(model, state["ema_state"])
            ema["weights"] = {n: p.detach().clone() for n, p in cw.learned_parameters(model)}
            cw.restore(model, state["model"])
            optimizer.load_state_dict(state["optimizer"])
            history, best = state["history"], state["best"]
            del state
        elif args.resume and any((out / name).exists() for name in ("BEST.pt", "log.jsonl", "summary.json")):
            raise ValueError("Missing resumable LAST.pt")
        if drive:
            drive.publish_setup(out)
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if history:
            summary = publish_reports(out, info, history, best, n_trainable, drive, export_best=True)
            if len(history) >= args.epochs:
                return summary
        train_ids, val_ids = train.indices(split["past"]), val.indices(split["past"])
        counts = Counter(word for i in train_ids for word in normalize(train.reference(i)).split())
        examples = make_examples(train, train_ids, tokenizer, counts, args.rare_word_boost)
        flush = round(info["settings"]["final_flush_pad_ms"] / 20)
        lengths = np.diff(train.offsets)
        for epoch in range(len(history), args.epochs):
            # Seeding each epoch makes restart independent of model construction and validation RNG.
            torch.manual_seed(args.seed + epoch)
            rng = np.random.default_rng([args.seed, epoch])
            order = rng.permutation(train_ids).tolist()
            batches = fd.iter_length_bucketed_batches(order, args.batch_size, 8, rng, key_fn=lengths.__getitem__)
            totals, steps, seen_trials = Counter(), 0, 0
            for ids in batches:
                optimizer.zero_grad(set_to_none=True)
                loss, stats = train_batch(model, tokenizer, teacher, train, ids, intervals["train"],
                                          examples, rng, flush, args)
                if not all(math.isfinite(x) for x in stats.values()):
                    raise FloatingPointError("Nonfinite training objective")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                causal.update_ema(model, ema)
                totals.update({k: v * len(ids) for k, v in stats.items()})
                steps += 1
                seen_trials += len(ids)
                if args.max_steps and steps >= args.max_steps:
                    break
            record = dict(epoch=epoch, steps=steps, trials=seen_trials,
                          **{k: v / max(1, seen_trials) for k, v in totals.items()})
            improved = False
            if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
                with causal.validation_weights(model, ema):
                    record["val"], rows = evaluate(model, tokenizer, val, val_ids, counts, flush, args)
                    wer = record["val"]["beam_1"]["overall"]["wer"]
                    if best is None or wer < best["wer"]:
                        best = dict(epoch=epoch, wer=wer, model=cw.learned_state(model), rows=rows)
                        improved = True
            history.append(record)
            fd.save_checkpoint(out / "LAST.pt", dict(
                epoch=epoch, run_id=run_id(info), config=info["config"], manifest=split,
                model=cw.learned_state(model), ema_state={n: p.cpu() for n, p in ema["weights"].items()},
                optimizer=optimizer.state_dict(), history=history, best=best,
            ))
            summary = publish_reports(out, info, history, best, n_trainable, drive, export_best=improved)
            print(json.dumps(record, allow_nan=False), flush=True)
        return summary


if __name__ == "__main__":
    run(parser().parse_args())
