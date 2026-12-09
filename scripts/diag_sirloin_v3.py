#!/usr/bin/env python3
"""Eval-only SIRLOIN diagnostics on all-days BIT-val.

Example:
  python scripts/diag_sirloin_v3.py --val-only --cache CACHE.h5 \
    --checkpoint-dir SMALL_CONVFT --teacher-ckpt SMALL_TEACHER/BEST.pt \
    --alignments ALL45_ALIGN.npz --out diagnostics --device cuda

Error rates are fractions. These are cued, unconstrained final decodes. The archived
6.10% used streaming commits. The baseline here is measured on the same inputs
as each intervention. G2P uses the training vocabulary, including SIL.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path
from unittest.mock import patch

import editdistance
import h5py
import numpy as np
import torch
from scipy.stats import binomtest
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import build_historical_t15_alignments as align
from eval_causal_streaming import _select_encoder_rows
from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import fettuccine_data as fd
from bit_experiments.textmetrics import align_ref_words_full, char_errors, normalize, word_errors

SUITES = ("d1_decode", "d2_bidir_day41", "d3_phase_stretch")
FAST_DAYS = {36, 39, 41, 43}
GOOD_DAYS = {37, 38, 40}
GRAFT_DAYS = {39, 41, 43}
PERIOD = 16
FLUSH_BINS = 24
POSITIONS = 2560
DAY_GROUPS = {
    "days_0_33": range(34),
    "days_34_38": range(34, 39),
    "days_39_44": range(39, 45),
    "short_word_days": FAST_DAYS,
    "good_days": GOOD_DAYS,
    **{f"day_{day}": {day} for day in range(36, 45)},
}


def causal_running_center(x, n0):
    """Center real [time, channel] samples against a zero-mean prior of n0 bins."""
    if x.ndim != 2 or n0 <= 0:
        raise ValueError("Expected a [time, channel] recording and positive prior")
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    count = torch.arange(1, len(x) + 1, device=x.device, dtype=dtype)
    return (x - x.cumsum(0, dtype=dtype) / (count[:, None] + n0)).to(x.dtype)


def copy_fresh_phase(composite, shifted, shift):
    """Copy frames t from the unpadded output of shift s where (t+s)%16 == 0."""
    if composite.shape != shifted.shape or shifted.ndim != 3 or not 0 <= shift < PERIOD:
        raise ValueError("Expected matching [batch, time, feature] phase tensors")
    phase = (-shift) % PERIOD
    composite[:, phase::PERIOD] = shifted[:, phase::PERIOD]


class _CTCForward:
    """Exact prefix-hit and terminal probabilities with a bounded prefix-state trie.

    Extending a label only needs its parent's two time series (blank, nonblank).
    Within a constant-label run, logaddexp.accumulate sums every possible entry
    time in compiled NumPy code. A zero-probability frame resets that run.
    """

    def __init__(self, frames):
        lp = frames.detach().cpu().double().numpy().T
        if lp.ndim != 2 or not lp.shape[1]:
            raise ValueError("Expected nonempty CTC log-probabilities [time, vocab]")
        # Precompute the cumulative emission cost within each finite run.
        runs = []
        for label in lp:
            bounds = np.diff(np.r_[False, np.isfinite(label), False].astype(np.int8))
            runs.append([(slice(a, b), label[a:b].cumsum())
                         for a, b in zip(np.flatnonzero(bounds == 1), np.flatnonzero(bounds == -1), strict=True)])

        def dwell(enter, label_id):
            out = np.full_like(enter, -np.inf)
            for sl, cost in runs[label_id]:
                # Cost from entry i through exit j inclusive is cost[j]-cost[i-1].
                out[sl] = cost + np.logaddexp.accumulate(enter[sl] - (cost - lp[label_id, sl]))
            return out

        @lru_cache(maxsize=512)
        def forward(labels):
            if not labels:
                return np.cumsum(lp[0]), np.full_like(lp[0], -np.inf), 0.0
            parent, c = labels[:-1], labels[-1]
            blank, emitting, _ = forward(parent)
            previous = blank if parent and c == parent[-1] else np.logaddexp(blank, emitting)
            enter = np.r_[(-np.inf if parent else 0.0), previous[:-1]]
            emitting = dwell(enter, c)
            blank = dwell(np.r_[-np.inf, emitting[:-1]], 0)
            prefix = np.logaddexp.reduce(enter + lp[c])
            return blank, emitting, float(min(0.0, prefix))

        self._forward = forward

    def score(self, labels):
        blank, emitting, prefix = self._forward(tuple(labels))
        return prefix, float(min(0.0, np.logaddexp(blank[-1], emitting[-1])))


class UnnormPrefixBeamScorer:
    """Total character CTC log scores for live and EOS-finished BPE hypotheses."""

    def __init__(self, tokenizer, log_probs, ctc_weight=1.0, *, legacy=False):
        if not 0 <= ctc_weight < math.inf:
            raise ValueError("CTC weight must be finite and nonnegative")
        self.weight = ctc_weight
        if not self.weight:
            return
        if legacy:
            # Use the production compression and forced blanks for the control.
            frames = cw.PrefixBeamScorer(tokenizer, log_probs, 1., None, 0.).frames
        else:
            frames = log_probs.float().clamp_min(-30.)
        self.forward = _CTCForward(frames)

        @lru_cache(maxsize=16384)
        def scores(path):
            text = tokenizer.decode(list(path), skip_special_tokens=True)
            labels = cw.encode_ctc_text(text)
            length = max(1, len(labels)) if legacy else 1
            return tuple(v / length for v in self.forward.score(labels))

        self._scores = scores

    def score(self, paths, *, terminal):
        if not self.weight:
            return [0.] * len(paths)
        return [self.weight * self._scores(tuple(p))[int(terminal)] for p in paths]


@dataclass(frozen=True)
class Setting:
    beam: int
    penalty: float
    weight: float
    scorer: str

    @property
    def key(self):
        return f"b{self.beam}_lp{self.penalty:g}_ctc{self.weight:g}_{self.scorer}"

    def rank(self, ar, ctc, length):
        scale = length ** self.penalty
        if not self.weight:
            return ar / scale
        if self.scorer == "legacy":
            return ar / scale + self.weight * ctc
        return (ar + self.weight * ctc) / scale


GRID = tuple(Setting(*v) for v in product((1, 3, 5, 8), (0., .2, .6),
                                         (0., .1, .2, .35), ("legacy", "unnorm")))
BASE = Setting(3, .2, 0., "legacy")


class DecoderShortlist:
    """Share AR scores by token prefix across all sweep settings on one trial.

    Project the fixed encoder keys/values once. SDPA broadcasts that single
    cache across beams. Each call batches unseen, equal-length prefixes.
    Keep only EOS and the lexical shortlist on CPU, never the full vocabulary.
    """
    def __init__(self, model, tokenizer, hidden, max_beam):
        self.model = model
        self.prompt = list(tokenizer.prefix_tokens)
        self.hidden = hidden  # [1, valid time including sinks, d_model]
        self.scores = {}
        self.eos = int(model.whisper.config.eos_token_id)
        gen = model.whisper.generation_config
        self.suppress = [i for i in (gen.suppress_tokens or []) if 0 <= i < self.eos]
        self.begin = [i for i in (gen.begin_suppress_tokens or []) if 0 <= i < self.eos]
        self.shortlist = min(4 * max_beam, self.eos)
        self.kv = []
        self.cross = DynamicCache()
        self.broadcast = model.whisper.config._attn_implementation == "sdpa"
        for i, layer in enumerate(model.whisper.model.decoder.layers):
            attn = layer.encoder_attn
            shape = (1, hidden.shape[1], attn.num_heads, attn.head_dim)
            k = attn.k_proj(hidden).view(shape).transpose(1, 2).contiguous()
            v = attn.v_proj(hidden).view(shape).transpose(1, 2).contiguous()
            if self.broadcast:
                self.cross.update(k, v, i)
            else:
                self.kv.append((k, v))

    def __call__(self, paths):
        missing = list(dict.fromkeys(p for p in paths if p not in self.scores))
        for start in range(0, len(missing), 16):
            batch = missing[start:start + 16]
            n = len(batch)
            cross = self.cross
            if not self.broadcast:
                cross = DynamicCache()
                for i, (k, v) in enumerate(self.kv):
                    cross.update(k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1), i)
            cache = EncoderDecoderCache(DynamicCache(), cross)
            ids = torch.tensor([self.prompt + list(p) for p in batch], device=self.hidden.device)
            decoder = self.model.whisper.model.decoder
            out = decoder(input_ids=ids, encoder_hidden_states=self.hidden.expand(n, -1, -1),
                          past_key_values=cache, use_cache=True)
            lp = self.model.whisper.proj_out(out.last_hidden_state[:, -1]).float().log_softmax(-1)
            eos = lp[:, self.eos].tolist()
            lexical = lp[:, :self.eos]
            lexical[:, self.suppress] = -torch.inf
            if not batch[0]:
                lexical[:, self.begin] = -torch.inf
            vals, tokens = lexical.topk(self.shortlist, dim=1)
            for path, stop, vs, ts in zip(batch, eos, vals.tolist(), tokens.tolist(), strict=True):
                self.scores[path] = (stop, [(t, v) for t, v in zip(ts, vs, strict=True) if math.isfinite(v)])
        return [self.scores[p] for p in paths]


@dataclass(frozen=True)
class Candidate:
    path: tuple
    ar: float
    rank: float


def beam_search(shortlist, setting, scorer, limit):
    """Production final-flush scoring, retaining the best EOS paths separately.

    At the token cap production may select a live path. Only EOS paths enter the
    oracle. An optimistic bound uses AR alone since all CTC bonuses are <= 0.
    """
    keep = 8 if setting.beam == 8 else 1
    live = [((), 0.)]
    finished = []
    for step in range(1, limit + 1):
        paths = [p for p, _ in live]
        stops = scorer.score(paths, terminal=True) if scorer else [0.] * len(live)
        children = []
        width = setting.beam * (4 if scorer else 1)
        for (p, ar), (eos, extensions), bonus in zip(live, shortlist(paths), stops, strict=True):
            total = ar + eos
            rank = setting.rank(total, bonus, step)
            if math.isfinite(rank):
                finished.append(Candidate(p, total, rank))
            children.extend((p + (tok,), ar + lp) for tok, lp in extensions[:width])
        finished.sort(key=lambda c: c.rank, reverse=True)
        del finished[keep:]
        bonuses = scorer.score([p for p, _ in children], terminal=False) if scorer else [0.] * len(children)
        ranked = sorted(zip(children, bonuses), key=lambda v: setting.rank(v[0][1], v[1], step), reverse=True)
        live = [child for child, _ in ranked[:setting.beam]]
        if not live or (len(finished) == keep and
                        max(ar for _, ar in live) / limit ** setting.penalty <= finished[-1].rank):
            return finished[0], finished
    best = finished[0]
    bonuses = scorer.score([p for p, _ in live], terminal=True) if scorer else [0.] * len(live)
    for (path, ar), bonus in zip(live, bonuses, strict=True):
        rank = setting.rank(ar, bonus, len(path))
        if rank > best.rank:
            best = Candidate(path, ar, rank)
    return best, finished


def greedy_ctc(frames):
    """Greedy CTC collapse: merge repeats before dropping blanks."""
    ids = frames.argmax(-1).unique_consecutive().tolist()
    return [i for i in ids if i]


def ratio(n, d):
    return n / d if d else None


def evidence(model, tokenizer, enc, refs, phones):
    targets = fd.tokenize(refs, tokenizer)
    prompt = list(tokenizer.prefix_tokens)
    device = enc.last_hidden_state.device
    dec = [torch.tensor(prompt + seq[:-1]) for seq in targets]
    ids = torch.nn.utils.rnn.pad_sequence(dec, batch_first=True, padding_value=tokenizer.pad_token_id).to(device)
    hidden = cw.forward_whisper_decoder_hidden(model, enc, ids)
    char_lp, lengths = model.ctc_log_probs(enc)
    phone_lp = model.phoneme_ctc_head(enc.adapter_out).float().log_softmax(-1)
    rows = []
    for i, (ref, seq, length) in enumerate(zip(refs, targets, lengths.tolist(), strict=True)):
        logits = model.whisper.proj_out(hidden[i, len(prompt)-1:len(prompt)-1+len(seq)]).float()
        nll = F.cross_entropy(logits, torch.tensor(seq, device=device), reduction="sum").item()
        char_ref, phone_ref = cw.encode_ctc_text(ref), phones(ref) if ref.strip() else []
        char_frames, phone_frames = char_lp[i, :length], phone_lp[i, :length]
        rows.append((dict(nll_sum=nll, target_tokens=len(seq),
                          char_ctc_edits=editdistance.eval(char_ref, greedy_ctc(char_frames)),
                          char_ctc_units=len(char_ref),
                          phoneme_ctc_edits=editdistance.eval(phone_ref, greedy_ctc(phone_frames)),
                          phoneme_ctc_units=len(phone_ref)), char_frames, phone_frames))
    return rows


def native_decodes(model, tokenizer, enc, limit):
    prompt = tokenizer.prefix_tokens
    committed = [[] for _ in range(enc.last_hidden_state.shape[0])]
    greedy = model.streaming_greedy(enc, prompt, committed, limit)
    beam = model.streaming_beam(enc, prompt, committed, limit, beam_size=3, length_penalty=.2)
    return {b: [normalize(tokenizer.decode(ids, skip_special_tokens=True)) for ids in result.tokens]
            for b, result in ((1, greedy), (3, beam))}


def decode_grid(model, tokenizer, hidden, chars, phonemes, phones, greedy, ref, args):
    short = DecoderShortlist(model, tokenizer, hidden, max(g.beam for g in GRID))
    limit = min(args.max_tokens, model.whisper.config.max_target_positions - len(short.prompt) + 1)
    scorers = {name: UnnormPrefixBeamScorer(tokenizer, chars, legacy=name == "legacy")
               for name in ("legacy", "unnorm")}
    phone_forward = _CTCForward(phonemes) if args.phoneme_ctc_weight else None
    rescore = bool(args.nbest_char_ctc_weight or phone_forward)

    @lru_cache(maxsize=8192)
    def transcript(p):
        return normalize(tokenizer.decode(list(p), skip_special_tokens=True))

    @lru_cache(maxsize=1024)
    def terminal_bonus(path):
        bonus = 0.
        if args.nbest_char_ctc_weight:
            bonus += args.nbest_char_ctc_weight * scorers["unnorm"].score([path], terminal=True)[0]
        if phone_forward is not None:
            hyp = transcript(path)
            bonus += args.phoneme_ctc_weight * phone_forward.score(phones(hyp) if hyp else [])[1]
        return bonus

    results = {}
    for setting in GRID:
        if setting.beam == 1 and setting.weight == 0:
            results[setting.key] = dict(hyp=greedy)
            continue
        if setting.weight == 0 and setting.scorer == "unnorm":
            other = Setting(setting.beam, setting.penalty, 0., "legacy").key
            results[setting.key] = results[other]
            if other + "_rescore" in results:
                results[setting.key + "_rescore"] = results[other + "_rescore"]
            continue
        best, finished = beam_search(short, setting, scorers[setting.scorer] if setting.weight else None, limit)
        record = dict(hyp=transcript(best.path))
        if setting.beam == 8:
            texts = [transcript(c.path) for c in finished]
            record.update(nbest=texts, oracle_edits=min(word_errors(ref, h)[0] for h in texts),
                          eos_finished=any(c.path == best.path and c.rank == best.rank for c in finished))
            if rescore:
                winner = max(finished, key=lambda c: (c.ar + terminal_bonus(c.path)) /
                             (len(c.path) + 1) ** setting.penalty)
                results[setting.key + "_rescore"] = dict(hyp=transcript(winner.path))
        results[setting.key] = record
    return results


def graft_day_maps(model, state, days=None):
    """Share immutable backbone modules and give the graft its own day maps."""
    if model.day_input is None:
        raise ValueError("Teacher map graft requires a student day_input module")
    graft = copy.copy(model)
    graft._modules = model._modules.copy()
    graft.day_input = copy.deepcopy(model.day_input)
    selected = set(graft.day_input.day_ids) if days is None else set(days)
    if not selected.issubset(graft.day_input.day_ids):
        raise ValueError("Requested graft day missing from student")
    weights = graft.day_input.state_dict()
    expected = set()
    for name, parameter in graft.day_input.named_parameters():
        if int(name.split(".")[1]) in selected:
            key = "day_input." + name
            if key not in state or state[key].shape != parameter.shape:
                raise ValueError(f"Incompatible or missing teacher map {key}")
            weights[name] = state[key]
            expected.add(key)
    prefixes = tuple(f"day_input.maps.{day}." for day in selected)
    if expected != {key for key in state if key.startswith(prefixes)}:
        raise ValueError("Teacher and student day maps have different parameters")
    graft.day_input.load_state_dict(weights, strict=True)
    return graft


def vector_encode(model, xs, days, *, bidirectional=False):
    # The singleton incremental kernel bypasses adapter.forward. Use the same
    # batched encoder path for every arm, even the final singleton batch.
    singleton = len(xs) == 1
    enc = model.encode(xs + [xs[0][:1]] if singleton else xs, apply_jitter=False,
                       day_ids=days + [days[0]] if singleton else days, bidirectional=bidirectional)
    return _select_encoder_rows(enc, [0], xs[0].device) if singleton else enc


def flush(xs, capacity):
    return [F.pad(x, (0, 0, 0, FLUSH_BINS))[:capacity] for x in xs]


def stretch(x, factor):
    size = max(1, round(len(x) * factor))
    return F.interpolate(x.T[None], size=size, mode="linear", align_corners=False)[0].T


def within_day_folds(split):
    """Alternate in original validation-cache order, restarting at A each day."""
    counts = Counter()
    folds = []
    for day in split.days:
        folds.append("B" if counts[int(day)] % 2 else "A")
        counts[int(day)] += 1
    return folds


def evaluate_batch(model, tokenizer, phones, trials, raw, grafts, args):
    refs = [r["ref"] for r in trials]
    days = [r["day"] for r in trials]
    xs = flush(raw, model.neural_capacity)
    base = vector_encode(model, xs, days)

    def measure(arm, encoder, subset):
        rows = [trials[i] for i in subset]
        items = evidence(model, tokenizer, encoder, [row["ref"] for row in rows], phones)
        hyps = native_decodes(model, tokenizer, encoder, args.max_tokens)
        for j, (row, (metrics, _, _)) in enumerate(zip(rows, items, strict=True)):
            row["arms"][arm] = dict(**metrics, b1=hyps[1][j], b3=hyps[3][j])
        return items

    all_rows = list(range(len(trials)))
    items = measure("baseline_causal", base, all_rows)
    if SUITES[0] in args.suites:
        for i, (_, chars, ph) in enumerate(items):
            hidden = base.last_hidden_state[i:i+1, :base.valid_lengths_cpu[i]]
            trials[i]["decode"] = decode_grid(model, tokenizer, hidden, chars, ph, phones,
                                              trials[i]["arms"]["baseline_causal"]["b1"], refs[i], args)
    if SUITES[1] in args.suites:
        measure("same_weights_bidir", vector_encode(model, xs, days, bidirectional=True), all_rows)
        for name, graft in grafts.items():
            measure(name, vector_encode(graft, xs, days), all_rows)
        for prior in (32, 64, 128):
            centered = flush([causal_running_center(x, prior) for x in raw], model.neural_capacity)
            measure(f"causal_running_center_{prior}", vector_encode(model, centered, days), all_rows)
    if SUITES[2] not in args.suites:
        return

    composite = torch.empty_like(base.adapter_out)
    copy_fresh_phase(composite, base.adapter_out, 0)
    adapter = model.adapter.forward
    for shift in range(1, PERIOD):
        def shifted(inputs, *, lengths):
            padded = F.pad(inputs, (0, 0, shift, 0))
            return adapter(padded, lengths=lengths + shift)[:, shift:]
        with patch.object(model.adapter, "forward", shifted):
            enc = vector_encode(model, xs, days)
        copy_fresh_phase(composite, enc.adapter_out, shift)
        measure(f"phase_{shift}", enc, all_rows)

    # Every real frame has now been written exactly once. Reuse the composite
    # directly at the adapter/Whisper boundary without another adapter pass.
    def fresh(inputs, *, lengths):
        return composite.expand(inputs.shape[0], -1, -1)
    with patch.object(model.adapter, "forward", fresh):
        measure("fresh_composite", vector_encode(model, xs, days), all_rows)
    for factor, cohort in ((1.25, FAST_DAYS), (1.50, FAST_DAYS), (.67, GOOD_DAYS)):
        subset = [i for i, day in enumerate(days) if day in cohort]
        if subset:
            warped = [stretch(raw[i], factor) for i in subset]
            for i, warped_x in zip(subset, warped, strict=True):
                trials[i].setdefault("warped_bins", {})[str(factor)] = len(warped_x)
            enc = vector_encode(model, flush(warped, model.neural_capacity), [days[i] for i in subset])
            measure(f"stretch_{factor:g}", enc, subset)


@lru_cache(maxsize=32768)
def word_alignment(ref, hyp):
    aligned, ins = align_ref_words_full(ref, hyp)
    return tuple(tag == "ok" for _, tag, _ in aligned), ins


def aggregate(rows, hyp_for, base_for, arm="baseline_causal"):
    totals = Counter()
    for row in rows:
        ref, hyp, baseline = row["ref"], hyp_for(row), base_for(row)
        ok, ins = word_alignment(ref, hyp)
        prev, base_ins = word_alignment(ref, baseline)
        edits, chars = char_errors(ref, hyp)
        for k in ("nll_sum", "target_tokens", "char_ctc_edits", "char_ctc_units",
                  "phoneme_ctc_edits", "phoneme_ctc_units"):
            totals[k] += row["arms"][arm][k]
        totals.update(words=len(ok), word_edits=len(ok)-sum(ok)+ins, char_edits=edits, chars=chars,
                      baseline_word_edits=len(prev)-sum(prev)+base_ins,
                      insertions=ins, baseline_insertions=base_ins,
                      helped=sum(a and not b for a, b in zip(ok, prev, strict=True)),
                      hurt=sum(b and not a for a, b in zip(ok, prev, strict=True)))
    helped, hurt = totals["helped"], totals["hurt"]
    return dict(trials=len(rows), words=totals["words"], word_edits=totals["word_edits"],
                baseline_word_edits=totals["baseline_word_edits"],
                baseline_wer=ratio(totals["baseline_word_edits"], totals["words"]),
                wer=ratio(totals["word_edits"], totals["words"]), cer=ratio(totals["char_edits"], totals["chars"]),
                target_tokens=totals["target_tokens"], teacher_forced_nll=ratio(totals["nll_sum"], totals["target_tokens"]),
                char_ctc_cer=ratio(totals["char_ctc_edits"], totals["char_ctc_units"]),
                phoneme_ctc_per=ratio(totals["phoneme_ctc_edits"], totals["phoneme_ctc_units"]),
                mcnemar=dict(baseline_wrong_arm_right=helped, baseline_right_arm_wrong=hurt,
                             exact_p=(binomtest(helped, helped+hurt).pvalue if helped+hurt else
                                      (1. if totals["words"] else None)),
                             baseline_insertions=totals["baseline_insertions"], arm_insertions=totals["insertions"]))


def groups(rows):
    return {"val": rows, "val-A": [r for r in rows if r["fold"] == "A"],
            "val-B": [r for r in rows if r["fold"] == "B"]}


def decode_report(rows):
    cohorts = groups(rows)
    configs = {}
    baseline = lambda r: r["decode"][BASE.key]["hyp"]
    for key in rows[0]["decode"]:
        hyp = lambda r: r["decode"][key]["hyp"]
        config = {name: aggregate(subset, hyp, baseline) for name, subset in cohorts.items()}
        if "nbest" in rows[0]["decode"][key]:
            for name, subset in cohorts.items():
                oracle = sum(r["decode"][key]["oracle_edits"] for r in subset)
                config[name].update(top8_oracle_edits=oracle, top8_oracle_wer=ratio(oracle, config[name]["words"]),
                                    finished_hypotheses=sum(len(r["decode"][key]["nbest"]) for r in subset))
        configs[key] = config
    cv = {}
    selections = {}
    for train, test in (("val-A", "val-B"), ("val-B", "val-A")):
        if not configs[BASE.key][train]["words"] or not configs[BASE.key][test]["words"]:
            raise ValueError("Cross-validation requires reference words on both day-parity folds")
        # Predeclared tie break: baseline, then grid order. No held-out values used.
        pick = min(configs, key=lambda k: (configs[k][train]["word_edits"], k != BASE.key))
        selections[test[-1]] = pick
        cv[f"{train}_to_{test}"] = dict(setting=pick, selection=configs[pick][train], held_out=configs[pick][test])
    cv["pooled_held_out"] = aggregate(rows, lambda r: r["decode"][selections[r["fold"]]]["hyp"], baseline)
    oracle_key = Setting(8, .2, 0., "legacy").key
    return dict(baseline=BASE.key, settings=configs, cross_validation=cv,
                baseline_disagreements_with_native_beam3=sum(
                    baseline(r) != r["arms"]["baseline_causal"]["b3"] for r in rows),
                top8_oracle=dict(setting=oracle_key, edits=configs[oracle_key]["val"]["top8_oracle_edits"],
                                 wer=configs[oracle_key]["val"]["top8_oracle_wer"]))


def arm_groups(rows):
    cohorts = groups(rows)
    for tag, days in DAY_GROUPS.items():
        cohorts[tag] = [r for r in rows if r["day"] in days]
    return cohorts


def arm_report(rows, arm):
    cohorts = arm_groups([r for r in rows if arm in r["arms"]])
    return {b: {name: aggregate(subset, lambda r: r["arms"][arm][b],
                                lambda r: r["arms"]["baseline_causal"][b], arm)
                for name, subset in cohorts.items()} for b in ("b1", "b3")}


def phase_report(rows):
    arms = ["baseline_causal"] + [f"phase_{s}" for s in range(1, PERIOD)]
    report = {}
    for cohort, subset in arm_groups(rows).items():
        by_beam = {}
        for b in ("b1", "b3"):
            changed, words, variance, nll_trials = 0, 0, 0., 0
            for row in subset:
                phases = [row["arms"][arm] for arm in arms]
                masks = [word_alignment(row["ref"], phase[b])[0] for phase in phases]
                changed += sum(any(col) and not all(col) for col in zip(*masks, strict=True))
                words += len(masks[0])
                variance += float(np.var([p["nll_sum"] / p["target_tokens"] for p in phases]))
                nll_trials += 1
            by_beam[b] = dict(ref_words_ever_changed_correctness=changed, words=words,
                              word_flip_rate=ratio(changed, words), mean_within_trial_nll_variance=ratio(variance, nll_trials))
        report[cohort] = by_beam
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val-only", action="store_true", required=True)
    p.add_argument("--split", choices=["val"], default="val")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--teacher-ckpt", type=Path, help="Offline teacher BEST.pt, required for D2")
    p.add_argument("--alignments", type=Path, required=True, help="Verified all-days .npz/.json pair")
    p.add_argument("--out", type=Path, required=True, help="Directory for summary.json and per-trial JSONL")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--suites", default=",".join(SUITES), help=f"Comma-separated subset of {', '.join(SUITES)}")
    p.add_argument("--phoneme-ctc-weight", type=float, default=0., help="Top-8 finished-hypothesis rescoring")
    p.add_argument("--nbest-char-ctc-weight", type=float, default=0., help="Top-8 finished-hypothesis rescoring")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=48, help="Final decode token cap, as in eval_causal_streaming")
    return p


@torch.inference_mode()
def run(args):
    if not args.val_only or args.split != "val" or getattr(args, "allow_test", False):
        raise ValueError("This diagnostic requires --val-only")
    args = copy.copy(args)
    args.suites = tuple(s.strip() for s in args.suites.split(","))
    if set(args.suites) - set(SUITES) or len(args.suites) != len(set(args.suites)):
        raise ValueError(f"Expected distinct suites from {SUITES}")
    if args.batch_size < 1 or args.max_tokens < 1:
        raise ValueError("Batch size and token limit must be positive")
    if any(not 0 <= w < math.inf for w in (args.phoneme_ctc_weight, args.nbest_char_ctc_weight)):
        raise ValueError("Expected finite nonnegative rescore weights")
    if SUITES[1] in args.suites and args.teacher_ckpt is None:
        raise ValueError("D2 requires --teacher-ckpt")
    device = torch.device(args.device)
    info = fd.read_run_info(args.checkpoint_dir)
    checkpoint, sha = fd.load_checkpoint(args.checkpoint_dir / "BEST.pt")
    manifest = info["manifest"]
    if (manifest.get("future") != [] or manifest != checkpoint.get("manifest")
            or info.get("config") != checkpoint.get("config") or info.get("lookahead_bins") != 0):
        raise ValueError("Expected matching all-days, zero-lookahead run.json and BEST.pt")
    model, tokenizer = cw.load_causal_model(args.checkpoint_dir, max_source_positions=POSITIONS)
    cw.restore(model, checkpoint["model"])
    del checkpoint
    model.configure("zero_shot", adapt_augment="off")
    model.to(device).eval()
    if (not model.causal_unet or model.unet_causal_mode != "frame_ln" or model.phoneme_ctc_head is None
            or model.neural_capacity is None or model.lookahead_bins != 0):
        raise ValueError("Expected the frame-causal student with a phoneme CTC head and bounded context")
    grafts = {}
    teacher_sha = None
    if SUITES[1] in args.suites:
        teacher, teacher_sha = fd.load_checkpoint(args.teacher_ckpt)
        fd.verify_training_days(teacher["manifest"], manifest)
        if info["config"].get("teacher_sha256", teacher_sha) != teacher_sha:
            raise ValueError("Teacher checkpoint differs from the student's recorded teacher SHA-256")
        state = {fd.clean_param_name(k): v for k, v in teacher["model"].items()}
        grafts = {"teacher_day_input_graft_all": graft_day_maps(model, state),
                  "teacher_day_input_graft_39_41_43": graft_day_maps(model, state, GRAFT_DAYS)}
        del state, teacher
    phones = fd.phoneme_ctc_encoder()
    rows = []
    with h5py.File(args.cache, "r") as f:
        train, val = fd.CacheSplit(f, "train"), fd.CacheSplit(f, "val")
        if (val.dataset, val.in_channels) != (info["dataset"], info["in_channels"]):
            raise ValueError("Checkpoint dataset/channels differ from cache")
        fd.verify_manifest(train, val, manifest)
        _, meta = align.load_and_verify_alignments(args.alignments, manifest, split_objs={"train": train, "val": val})
        if info.get("alignments_sha256", meta["npz_sha256"]) != meta["npz_sha256"]:
            raise ValueError("Alignment checksum differs from training")
        folds = within_day_folds(val)
        ordered = sorted(val.indices(manifest["past"]), key=lambda i: val.offsets[i+1]-val.offsets[i])
        for start in range(0, len(ordered), args.batch_size):
            indices = ordered[start:start+args.batch_size]
            raw = [val.spikes(i).to(device) for i in indices]
            trials = [dict(trial=i, day=int(val.days[i]), fold=folds[i], ref=val.reference(i),
                           raw_bins=len(x), arms={}) for i, x in zip(indices, raw, strict=True)]
            with fd.autocast(device):
                evaluate_batch(model, tokenizer, phones, trials, raw, grafts, args)
            rows.extend(trials)
            print(f"Scored {len(rows)}/{len(ordered)} validation trials", flush=True)

    rows.sort(key=lambda r: r["trial"])
    result = dict(split="val", trials=len(rows), fold_counts=dict(Counter(r["fold"] for r in rows)),
                  checkpoint_sha256=sha, teacher_sha256=teacher_sha, alignments_sha256=meta["npz_sha256"],
                  val_index_sha256=manifest["val_index_sha256"], max_source_positions=POSITIONS,
                  neural_capacity=model.neural_capacity, lookahead_bins=0, final_flush_pad_ms=480,
                  max_tokens=args.max_tokens, device=str(device), phoneme_ctc_weight=args.phoneme_ctc_weight,
                  nbest_char_ctc_weight=args.nbest_char_ctc_weight,
                  protocol="Final cued decode with empty committed prefix. 6.10% is the historical streaming-policy WER.",
                  folds="Even within-day ordinals go to A, odd to B, starting at zero in validation cache order.",
                  pairing="Exact two-sided McNemar on aligned reference-word correctness. Insertions reported separately.",
                  nll="Unsmoothed nats per target token including EOS, excluding prompt.",
                  beam="Width 1 without fusion is native greedy. Positive CTC weights use width-1 beam search.",
                  ranking="Legacy adds length-averaged CTC after AR length penalty. Unnorm applies penalty to the joint score.",
                  rescore="Top-8 EOS paths reranked by (AR including EOS + terminal weighted CTC) / length penalty.",
                  ctc="Greedy collapse on valid neural frames including flush, excluding sinks and batch padding.",
                  centering="Center each trial's real samples before preprocessing, then append a zero flush.")
    if SUITES[0] in args.suites:
        result[SUITES[0]] = decode_report(rows)
    if SUITES[1] in args.suites:
        result[SUITES[1]] = {name: arm_report(rows, name) for name in rows[0]["arms"]
                              if not name.startswith(("phase_", "stretch_", "fresh_"))}
    if SUITES[2] in args.suites:
        arms = ["baseline_causal", *(f"phase_{s}" for s in range(1, PERIOD)), "fresh_composite",
                "stretch_1.25", "stretch_1.5", "stretch_0.67"]
        result[SUITES[2]] = dict(phase_0="baseline_causal", short_word_days=sorted(FAST_DAYS),
                                 good_days=sorted(GOOD_DAYS), arms={a: arm_report(rows, a) for a in arms},
                                 across_16_shifts=phase_report(rows))
    args.out.mkdir(parents=True, exist_ok=True)
    tmp = args.out / "trials.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    tmp.replace(args.out / "trials.jsonl")
    fd.write_json(args.out / "summary.json", result)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
