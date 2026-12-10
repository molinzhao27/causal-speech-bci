#!/usr/bin/env python3
r"""Zero-training, validation-only endpoint decoding for all-days SIRLOIN Small.

  python scripts/eval_ood_rerank_ilme_mbr.py --val-only \
    --checkpoint-dir checkpoints/pilot2_causal_l0_v2g_rc5_all45_small_convft_s42 \
    --cache data/processed/t15_b2t25_cache.h5 --out results/paper1/ood_rerank --device cuda

summary.json reports both directions of within-day parity cross-validation.
trials.jsonl retains exact token paths, EOS-inclusive scores, hypotheses and
held-out selections. WER is a fraction. All four interventions reuse the frozen
checkpoint. The phase and echo predictions are cued, endpoint-only decisions.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
from unittest.mock import patch

import editdistance
import h5py
import numpy as np
import torch
from scipy.special import logsumexp
from scipy.stats import binomtest
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache, EncoderDecoderCache
from transformers.modeling_outputs import BaseModelOutput

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import fettuccine_data as fd
from bit_experiments.textmetrics import aligned_indices, normalize, word_errors
from diag_sirloin_v3 import FLUSH_BINS, flush, vector_encode, within_day_folds

LAMBDAS = (0., .05, .10, .15, .20, .30, .45)
BONUSES = (0., .2, .5)
TEMPS = (.5, .8, 1., 1.5, 2.5)
CONTRAST_ALPHA = .05
CONTRAST = ((5, 0.),) + tuple(product((5, 8), (.1, .2, .3)))
PHASES = (0, 4, 8, 12)
ECHO_BEAMS = (1, 3, 5)
ECHO_KEYS = tuple(f"{prefix}_b{b}" for prefix in ("echo", "echo_sinks") for b in ECHO_BEAMS)
BG_BINS = 64
BASE = "b3_lp0.2"
BIDIR = "same_weights_bidir"
B8 = "b8_lp0.2"
PHASE_MAP = "phase_logprob_average"
DAY_GROUPS = {"days_0_33": range(34), "days_34_38": range(34, 39),
              "days_39_44": range(39, 45), "day_41": (41,)}
FREQUENCIES = ("unseen_0", "rare_1_4", "rare_lt5", "common_ge100")


def contrast_key(beam, weight):
    return f"contrast_b{beam}_lambda{weight:g}"


class ProjectedDecoder:
    """One unpadded encoder view. Reuse its cross-attention KV across all prefixes."""
    def __init__(self, model, hidden):
        self.hidden = hidden
        self.whisper = model.whisper
        self.decoder = self.whisper.model.decoder
        self.eos = int(self.whisper.config.eos_token_id)
        gen = self.whisper.generation_config
        self.forbidden = [t for t in (gen.suppress_tokens or ()) if 0 <= t < self.eos]
        self.initial = [t for t in (gen.begin_suppress_tokens or ()) if 0 <= t < self.eos]
        self.cross = DynamicCache()
        for i, layer in enumerate(self.decoder.layers):
            attn = layer.encoder_attn
            shape = (1, hidden.shape[1], attn.num_heads, attn.head_dim)
            key = attn.k_proj(hidden).reshape(shape).transpose(1, 2).contiguous()
            value = attn.v_proj(hidden).reshape(shape).transpose(1, 2).contiguous()
            self.cross.update(key, value, i)

    def _allowed_log_softmax(self, logits, *, step1=False):
        # Renormalize strictly over emittable tokens (<= EOS, excluding suppressed tokens)
        # so <|nocaptions|> mass above EOS never leaks into ILME or contrastive scores.
        allowed = logits[..., :self.eos + 1].float().clone()
        if self.forbidden:
            allowed[..., self.forbidden] = -torch.inf
        if step1 and self.initial:
            allowed[..., self.initial] = -torch.inf
        return allowed.log_softmax(-1)

    def decode(self, ids, self_cache):
        # Cross KV has batch 1 and broadcasts over paths in Whisper SDPA/eager.
        # Only the live self-attention cache is reindexed when beams branch.
        cache = EncoderDecoderCache(self_cache, self.cross)
        return self.decoder(input_ids=ids, encoder_hidden_states=self.hidden.expand(len(ids), -1, -1),
                            past_key_values=cache, use_cache=True).last_hidden_state

    def next_logprobs(self, ids, self_cache, *, step1=False):
        h = self.decode(ids, self_cache)
        return self._allowed_log_softmax(self.whisper.proj_out(h[:, -1]), step1=step1)

    def sequence_scores(self, paths, prompt):
        """Teacher-force original token IDs plus EOS over allowed tokens. Exclude prompt/padding."""
        scores = []
        eos = self.eos
        for start in range(0, len(paths), 4):
            batch = paths[start:start + 4]
            length = max(map(len, batch))
            ids = torch.tensor([list(prompt) + list(p) + [eos] * (length - len(p)) for p in batch],
                               device=self.hidden.device)
            state = self.decode(ids, DynamicCache())[:, len(prompt)-1:]
            targets = torch.tensor([list(p) + [eos] + [-100] * (length - len(p)) for p in batch],
                                   device=ids.device)
            logits = self.whisper.proj_out(state)[..., :eos + 1].float().clone()
            if self.forbidden:
                logits[..., self.forbidden] = -torch.inf
            if self.initial:
                logits[:, 0, self.initial] = -torch.inf
            logp = logits.log_softmax(-1)
            nll = F.nll_loss(logp.transpose(1, 2), targets, ignore_index=-100, reduction="none")
            scores.extend((-nll.sum(1)).tolist())
        return scores


def contrastive_beams(neural, background, prompt, limit, settings=CONTRAST, *, alpha=CONTRAST_ALPHA):
    """Plausibility-constrained, step-renormalized contrastive beam search over allowed tokens.

    For weight > 0, restrict lexical candidates to neural-plausible tokens
    (p_neural >= alpha * max p_neural) plus EOS, subtract weight * bg_lp, and
    re-normalize via log_softmax so every step score is <= 0 (preventing length
    runaway and enabling admissible early stopping). For weight == 0, run exact
    allowed-vocab beam search without plausibility pruning as a native sanity arm.
    """
    cfg = neural.whisper
    eos = int(cfg.config.eos_token_id)
    device = neural.hidden.device
    limit = min(limit, cfg.config.max_target_positions - len(prompt) + 1)
    if limit < 1:
        raise ValueError("Token budget must permit EOS")
    log_alpha = math.log(alpha) if alpha > 0. else -math.inf
    live = {setting: [((), 0.)] for setting in settings}
    best = {s: ((), -math.inf) for s in settings}
    caches = [DynamicCache(), DynamicCache()]
    paths = [()]
    ids = torch.tensor([list(prompt)], device=device)
    for step in range(1, limit + 1):
        lp = neural.next_logprobs(ids, caches[0], step1=(step == 1))
        bg_lp = background.next_logprobs(ids, caches[1], step1=(step == 1))
        index = {p: i for i, p in enumerate(paths)}
        next_live = {}
        for (width, weight), parents in live.items():
            idx = [index[p] for p, _ in parents]
            cur_lp = lp[idx, :eos + 1]
            if weight == 0.:
                scores = cur_lp
            else:
                cur_bg = bg_lp[idx, :eos + 1]
                max_lp = cur_lp.max(dim=-1, keepdim=True).values
                plausible = cur_lp >= (max_lp + log_alpha)
                plausible[:, eos] = True
                raw = torch.where(plausible, cur_lp - weight * cur_bg, torch.full_like(cur_lp, -torch.inf))
                scores = raw.log_softmax(-1)
            stops = scores[:, eos].tolist()
            lexical = scores[:, :eos]
            values, tokens = lexical.topk(min(width, eos), dim=1)
            children = []
            for (path, total), stop, vals, toks in zip(parents, stops, values.tolist(), tokens.tolist(), strict=True):
                if math.isfinite(stop):
                    rank = (total + stop) / step ** .2
                    if rank > best[width, weight][1]:
                        best[width, weight] = (path, rank)
                children.extend((path + (token,), total + val)
                                for val, token in zip(vals, toks, strict=True) if math.isfinite(val))
            if children:
                kept = sorted(children, key=lambda c: -c[1])[:width]
                # Admissible upper bound: since every future step score <= 0 and total <= 0,
                # max future normalized score <= kept[0][1] / limit**0.2.
                if kept[0][1] / (limit ** .2) > best[width, weight][1]:
                    next_live[width, weight] = kept
        if step == limit or not next_live:
            break
        live = next_live
        paths = list(dict.fromkeys(path for arm in live.values() for path, _ in arm))
        parent_ids = torch.tensor([index[p[:-1]] for p in paths], device=device)
        for cache in caches:
            cache.reorder_cache(parent_ids)
        ids = torch.tensor([[p[-1]] for p in paths], device=device)
    if any(not math.isfinite(score) for _, score in best.values()):
        raise ValueError("Contrastive beam produced no finite EOS candidate")
    return best


def encode_phase(model, xs, days, shift):
    if shift == 0:
        return vector_encode(model, xs, days, bidirectional=False)
    adapter = model.adapter.forward

    def shifted(inputs, *, lengths):
        padded = F.pad(inputs, (0, 0, shift, 0))
        return adapter(padded, lengths=lengths + shift)[:, shift:]

    with patch.object(model.adapter, "forward", shifted):
        return vector_encode(model, xs, days, bidirectional=False)


def echo_input(x, capacity):
    """Repeat the complete raw trial, then append as much of the single endpoint flush as fits."""
    remaining = capacity - 2 * len(x)
    if remaining < 0:
        return None
    return F.pad(torch.cat((x, x)), (0, 0, 0, min(FLUSH_BINS, remaining)))


def valid_hidden(encoder, i, start=0):
    return encoder.last_hidden_state[i:i+1, start:encoder.valid_lengths_cpu[i]]


def native_beam(model, tokenizer, encoder, width, limit, *, keep=0):
    committed = [[] for _ in range(encoder.last_hidden_state.shape[0])]
    if width == 1:
        return model.streaming_greedy(encoder, tokenizer.prefix_tokens, committed, limit)
    return model.streaming_beam(encoder, tokenizer.prefix_tokens, committed, limit,
                                beam_size=width, length_penalty=.2, save_nbest=keep)


def eos_paths(decoded, i, eos):
    finished = decoded.nbest[i]
    if not finished or any(int(c["stop_token"]) != eos for c in finished):
        raise ValueError("Expected at least one EOS-finished beam path")
    return [tuple(c["tokens"]) for c in finished]


def text_of(tokenizer, path):
    return normalize(tokenizer.decode(list(path), skip_special_tokens=True))


def score_trial(model, tokenizer, views, pools, top8, background, limit):
    """All ranking inputs are neural or generated. No reference enters this function."""
    prompt = tokenizer.prefix_tokens
    paths = list(dict.fromkeys(path for pool in pools for path in pool))
    # Preserve alternate BPE paths here; identical paths across phases are counted once.
    texts = [text_of(tokenizer, p) for p in paths]
    phase_scores = []
    for shift, hidden in zip(PHASES, views, strict=True):
        decoder = ProjectedDecoder(model, hidden)
        if shift == 0:
            union = list(dict.fromkeys(top8 + paths))
            lookup = dict(zip(union, decoder.sequence_scores(union, prompt), strict=True))
            nbest = [dict(tokens=p, text=text_of(tokenizer, p), neural=lookup[p], bg=bg)
                     for p, bg in zip(top8, background.sequence_scores(top8, prompt), strict=True)]
            contrast = contrastive_beams(decoder, background, prompt, limit)
            phase_scores.append([lookup[p] for p in paths])
        else:
            phase_scores.append(decoder.sequence_scores(paths, prompt))
        del decoder
    predictions = {contrast_key(*s): text_of(tokenizer, p) for s, (p, _) in contrast.items()}
    return dict(nbest=nbest, predictions=predictions,
                contrast_scores={contrast_key(*s): dict(tokens=p, score=rank) for s, (p, rank) in contrast.items()},
                phase_pool=[dict(tokens=p, text=t, logp=list(lp),
                                 from_phases=[s for s, pool in zip(PHASES, pools, strict=True) if p in pool])
                            for p, t, lp in zip(paths, texts, zip(*phase_scores, strict=True), strict=True)])


def evaluate_batch(model, tokenizer, raw, days, background, limit):
    capacity = model.neural_capacity
    xs = flush(raw, capacity)
    phases = [encode_phase(model, xs, days, s) for s in PHASES]
    base = phases[0]
    b3 = native_beam(model, tokenizer, base, 3, limit)
    bidir = native_beam(model, tokenizer, vector_encode(model, xs, days, bidirectional=True), 3, limit)
    b8 = native_beam(model, tokenizer, base, 8, limit, keep=8)
    b5s = [native_beam(model, tokenizer, enc, 5, limit, keep=5) for enc in phases]
    eos = model.whisper.config.eos_token_id
    rows = []
    for i in range(len(xs)):
        row = score_trial(model, tokenizer, [valid_hidden(enc, i) for enc in phases],
                          [eos_paths(beam, i, eos) for beam in b5s], eos_paths(b8, i, eos), background, limit)
        row["predictions"].update({BASE: text_of(tokenizer, b3.tokens[i]), BIDIR: text_of(tokenizer, bidir.tokens[i]),
                                   B8: text_of(tokenizer, b8.tokens[i])})
        rows.append(row)

    echoes = [echo_input(x, capacity) for x in raw]
    fit = [i for i, x in enumerate(echoes) if x is not None]
    if fit:
        doubled = vector_encode(model, [echoes[i] for i in fit], [days[i] for i in fit], bidirectional=False)
    for i, x in enumerate(raw):
        rows[i].update(echo_fit=echoes[i] is not None, raw_bins=len(x),
                       echo_flush_bins=len(echoes[i])-2*len(x) if echoes[i] is not None else None)
        if echoes[i] is not None:
            idx_fit = fit.index(i)
            sinks = model.prefix_sink_bins
            second_copy = valid_hidden(doubled, idx_fit, sinks + len(x))
            views_echo = {
                "echo": BaseModelOutput(last_hidden_state=second_copy),
                "echo_sinks": BaseModelOutput(
                    last_hidden_state=torch.cat((valid_hidden(doubled, idx_fit, 0)[:, :sinks], second_copy), dim=1)
                    if sinks > 0 else second_copy
                ),
            }
        else:
            fallback_mem = BaseModelOutput(last_hidden_state=valid_hidden(base, i))
            views_echo = {"echo": fallback_mem, "echo_sinks": fallback_mem}
        for width in ECHO_BEAMS:
            if echoes[i] is None:
                tokens = (b3 if width == 3 else b5s[0]).tokens[i] if width in (3, 5) else native_beam(
                    model, tokenizer, views_echo["echo"], width, limit).tokens[0]
                text = text_of(tokenizer, tokens)
                rows[i]["predictions"][f"echo_b{width}"] = text
                rows[i]["predictions"][f"echo_sinks_b{width}"] = text
            else:
                for prefix, mem in views_echo.items():
                    tokens = native_beam(model, tokenizer, mem, width, limit).tokens[0]
                    rows[i]["predictions"][f"{prefix}_b{width}"] = text_of(tokenizer, tokens)
    return rows


def ilme_scores(nbest, weight, bonus):
    """Sign-invariant ILME score: neural - lambda * bg + beta * (len + 1)."""
    return np.array([(c["neural"] - weight * c["bg"]) + bonus * (len(c["tokens"]) + 1) for c in nbest],
                    dtype=np.float64)


def phase_ensemble(pool):
    """Marginalize observed tokenizations per transcript, then average the four log probabilities."""
    by_text = {}
    for c in pool:
        by_text.setdefault(c["text"], []).append(c["logp"])
    return list(by_text), np.array([logsumexp(scores, axis=0).mean() for scores in by_text.values()])


def edit_matrix(texts):
    words = [normalize(text).split() for text in texts]
    return np.array([[editdistance.eval(a, b) for b in words] for a in words], dtype=np.float64)


def mbr_index(distances, scores, temperature):
    """Minimize posterior expected absolute word edits. Equal risks prefer higher posterior."""
    scores = np.asarray(scores, dtype=np.float64)
    mass = np.exp((scores - scores.max()) / temperature)
    risks = distances @ (mass / mass.sum())
    return min(range(len(scores)), key=lambda i: (risks[i], -scores[i], i))


def ilme_key(weight, bonus):
    return f"ilme_lambda{weight:g}_beta{bonus:g}"


def add_rankings(row):
    nbest = row["nbest"]
    hyp = row["predictions"]
    texts = [c["text"] for c in nbest]
    for w, bonus in product(LAMBDAS, BONUSES):
        hyp[ilme_key(w, bonus)] = texts[ilme_scores(nbest, w, bonus).argmax()]
    raw = ilme_scores(nbest, 0., 0.)
    distance = edit_matrix(texts)
    phase_texts, scores = phase_ensemble(row["phase_pool"])
    phase_distance = edit_matrix(phase_texts)
    hyp[PHASE_MAP] = phase_texts[scores.argmax()]
    for tau in TEMPS:
        hyp[f"raw_mbr_tau{tau:g}"] = texts[mbr_index(distance, raw, tau)]
        hyp[f"phase_mbr_tau{tau:g}"] = phase_texts[mbr_index(phase_distance, scores, tau)]


def add_ilme_mbr(rows, weight, penalty):
    prefix = ilme_key(weight, penalty) + "_mbr_tau"
    keys = [prefix + f"{tau:g}" for tau in TEMPS]
    for r in rows:
        if keys[0] in r["predictions"]:
            continue
        texts = [c["text"] for c in r["nbest"]]
        scores = ilme_scores(r["nbest"], weight, penalty)
        distance = edit_matrix(texts)
        for key, tau in zip(keys, TEMPS, strict=True):
            r["predictions"][key] = texts[mbr_index(distance, scores, tau)]
    return keys


@lru_cache(maxsize=32768)
def alignment(ref, hyp):
    r, h = normalize(ref).split(), normalize(hyp).split()
    tags, inserts = [], []
    for i, j in aligned_indices(r, h):
        if i is None:
            inserts.append(h[j])
        else:
            tags.append((r[i], "del" if j is None else ("ok" if r[i] == h[j] else "sub")))
    return tags, inserts


def freq_groups(count):
    if count == 0:
        return ("unseen_0", "rare_lt5")
    if count < 5:
        return ("rare_1_4", "rare_lt5")
    return ("common_ge100",) if count >= 100 else ()


def metrics(counts):
    n = counts["words"]
    edits = counts["sub"] + counts["del"] + counts["ins"]
    baseline_edits = counts["baseline_sd"] + counts["baseline_ins"]
    helped, hurt = counts["helped"], counts["hurt"]
    return dict(trials=counts["trials"], words=n, substitutions=counts["sub"], deletions=counts["del"],
                insertions=counts["ins"], word_edits=edits, wer=edits/n if n else None,
                reference_word_error_rate=(edits-counts["ins"])/n if n else None,
                baseline_word_edits=baseline_edits, baseline_wer=baseline_edits/n if n else None,
                delta_wer_pp=100*(edits-baseline_edits)/n if n else None,
                mcnemar=dict(baseline_wrong_arm_right=helped, baseline_right_arm_wrong=hurt,
                             baseline_insertions=counts["baseline_ins"], arm_insertions=counts["ins"],
                             exact_p=binomtest(helped, helped+hurt).pvalue if helped+hurt else (1. if n else None)))


def breakdown(rows, predictions, train_counts, baseline=BASE):
    counts = {k: Counter() for k in ("overall", *FREQUENCIES, *DAY_GROUPS)}
    for row, pred in zip(rows, predictions, strict=True):
        ref = row["ref"]
        tags, ins = alignment(ref, pred)
        base_tags, base_ins = alignment(ref, row["predictions"][baseline])
        cohort = ("overall", *(k for k, days in DAY_GROUPS.items() if row["day"] in days))
        seen = set(cohort)
        for (w, tag), (_, base_tag) in zip(tags, base_tags, strict=True):
            groups = (*cohort, *freq_groups(train_counts.get(w, 0)))
            seen.update(groups)
            for group in groups:
                counts[group].update(words=1, baseline_sd=int(base_tag != "ok"),
                                     helped=int(tag == "ok" and base_tag != "ok"),
                                     hurt=int(tag != "ok" and base_tag == "ok"))
                counts[group][tag] += 1
        for kind, items in (("ins", ins), ("baseline_ins", base_ins)):
            for w in items:
                groups = (*cohort, *freq_groups(train_counts.get(w, 0)))
                seen.update(groups)
                for group in groups:
                    counts[group][kind] += 1
        for group in seen:
            counts[group]["trials"] += 1
    return {group: metrics(c) for group, c in counts.items()}


def edit_totals(rows, key):
    pairs = [word_errors(r["ref"], r["predictions"][key]) for r in rows]
    edits, words = sum(e for e, _ in pairs), sum(n for _, n in pairs)
    return dict(trials=len(rows), word_edits=edits, words=words, wer=edits/words if words else None)


def report(rows, train_counts):
    for row in rows:
        add_rankings(row)
        row["held_out"] = {}
    folds = {f: [r for r in rows if r["fold"] == f] for f in ("A", "B")}
    if not all(sum(len(normalize(r["ref"]).split()) for r in subset) for subset in folds.values()):
        raise ValueError("Both within-day parity folds require validation reference words")
    ilme = {ilme_key(*s): s for s in product(LAMBDAS, BONUSES)}
    families = dict(ilme=list(ilme), contrast=[contrast_key(*s) for s in CONTRAST],
                    raw_mbr=[f"raw_mbr_tau{t:g}" for t in TEMPS],
                    phase_average=[PHASE_MAP], phase_mbr=[f"phase_mbr_tau{t:g}" for t in TEMPS],
                    echo=list(ECHO_KEYS))
    sweep = {}

    def totals(key):
        if key not in sweep:
            sweep[key] = {f: edit_totals(subset, key) for f, subset in folds.items()}
        return sweep[key]

    directions = {}
    for tune, held in (("A", "B"), ("B", "A")):
        def choose(keys):
            return min(keys, key=lambda k: totals(k)[tune]["word_edits"])

        # Best ILME is chosen for MAP on the tuning fold first. Freeze both
        # parameters before optimizing its MBR temperature on that same fold.
        prior = choose(families["ilme"])
        families["ilme_mbr"] = add_ilme_mbr(rows, *ilme[prior])
        winners = {family: choose(keys) for family, keys in families.items()}
        winners["best_causal"] = choose([BASE, *winners.values()])
        table = {}
        for family, key in winners.items():
            subset = folds[held]
            predictions = [r["predictions"][key] for r in subset]
            table[family] = dict(setting=key, tuning=totals(key)[tune],
                                 held_out=breakdown(subset, predictions, train_counts))
            for row, hyp in zip(subset, predictions, strict=True):
                row["held_out"][family] = dict(setting=key, hyp=hyp)
        directions[f"val-{tune}_to_val-{held}"] = table
    pooled = {family: breakdown(rows, [r["held_out"][family]["hyp"] for r in rows], train_counts)
              for family in rows[0]["held_out"]}
    controls = {key: breakdown(rows, [r["predictions"][key] for r in rows], train_counts)
                for key in (BASE, BIDIR, B8)}
    fit = [r for r in rows if r["echo_fit"]]
    echo = {}
    for key in [*ECHO_KEYS, "cross_fitted_echo"]:
        echo[key] = {}
        for name, subset in (("all_with_fallback", rows), ("fit_only", fit)):
            predictions = [r["held_out"]["echo"]["hyp"] if key == "cross_fitted_echo" else r["predictions"][key]
                           for r in subset]
            echo[key][name] = {base: breakdown(subset, predictions, train_counts, base)["overall"]
                               for base in (BASE, BIDIR)}
    words = controls[BASE]["overall"]["words"]
    oracle = sum(min(word_errors(r["ref"], c["text"])[0] for c in r["nbest"]) for r in rows)
    return dict(controls=controls, tuning_grid_by_fold=sweep, cross_validation=directions,
                pooled_held_out=pooled, echo_comparisons=echo, echo_fit_trials=len(fit),
                echo_fallback_trials=len(rows)-len(fit),
                echo_short_flush_trials=sum(r["echo_flush_bins"] < FLUSH_BINS for r in fit),
                beam8_oracle=dict(finished_hypotheses=sum(len(r["nbest"]) for r in rows),
                                  trials_with_eight=sum(len(r["nbest"]) == 8 for r in rows),
                                  word_edits=oracle, words=words, wer=oracle/words,
                                  b3_minus_oracle_edits=controls[BASE]["overall"]["word_edits"]-oracle,
                                  b8_minus_oracle_edits=controls[B8]["overall"]["word_edits"]-oracle))


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val-only", action="store_true", required=True)
    p.add_argument("--split", choices=["val"], default="val")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--limit", type=int, default=0, help="Optional cap on validation trials (0 = all) for CUDA smoke checks")
    return p


@torch.inference_mode()
def run(args):
    if not args.val_only or args.split != "val" or getattr(args, "allow_test", False):
        raise ValueError("This evaluator requires --val-only")
    if min(args.batch_size, args.max_tokens) < 1:
        raise ValueError("Batch size and token limit must be positive")
    info = fd.read_run_info(args.checkpoint_dir)
    ckpt, sha = fd.load_checkpoint(args.checkpoint_dir / "BEST.pt")
    manifest = info["manifest"]
    if (info.get("lookahead_bins") != 0 or manifest.get("future") != [] or ckpt.get("manifest") != manifest
            or ckpt.get("config") != info.get("config") or info["dataset"] != "brandman_2024_text"):
        raise ValueError("Expected matching zero-lookahead, all-days T15 checkpoint and manifest")
    model, tokenizer = cw.load_causal_model(args.checkpoint_dir)
    cw.restore(model, ckpt["model"])
    del ckpt
    if (not model.causal_unet or model.unet_causal_mode not in cw.FRAME_CAUSAL_MODES or model.lookahead_bins != 0
            or not model.neural_capacity or model.neural_capacity < BG_BINS):
        raise ValueError("Expected a bounded frame-causal SIRLOIN encoder")
    device = torch.device(args.device)
    model.configure("zero_shot", adapt_augment="off")
    model.to(device).eval()
    rows = []
    with h5py.File(args.cache, "r") as f:
        train, val = fd.CacheSplit(f, "train"), fd.CacheSplit(f, "val")
        if (val.dataset, val.in_channels) != (info["dataset"], model.in_channels):
            raise ValueError("Validation cache differs from checkpoint dataset/channels")
        fd.verify_manifest(train, val, manifest)
        train_counts = Counter(w for s in train.group["sentence"].asstr()[:] for w in normalize(s).split())
        folds = within_day_folds(val)
        ordered = np.argsort(np.diff(val.offsets), kind="stable").tolist()
        if args.limit > 0:
            ordered = ordered[:args.limit]
        bg_day = min(train.days.tolist())
        args.out.mkdir(parents=True, exist_ok=True)
        partial_path = args.out / "trials.partial.jsonl"
        with partial_path.open("w", encoding="utf-8") as partial_out, fd.autocast(device):
            zeros = torch.zeros((BG_BINS, model.in_channels), device=device)
            bg_enc = vector_encode(model, [zeros], [bg_day], bidirectional=False)
            background = ProjectedDecoder(model, valid_hidden(bg_enc, 0))
            for start in range(0, len(ordered), args.batch_size):
                ids = ordered[start:start+args.batch_size]
                days = [int(val.days[i]) for i in ids]
                batch = evaluate_batch(model, tokenizer, [val.spikes(i).to(device) for i in ids],
                                       days, background, args.max_tokens)
                for row, i, day in zip(batch, ids, days, strict=True):
                    row.update(trial=i, day=day, fold=folds[i], ref=val.reference(i))
                    partial_out.write(json.dumps(row, allow_nan=False) + "\n")
                partial_out.flush()
                rows.extend(batch)
                print(f"Scored {len(rows)}/{len(ordered)} validation trials", flush=True)
    rows.sort(key=lambda r: r["trial"])
    summary = dict(split="val", trials=len(rows), fold_counts=dict(Counter(r["fold"] for r in rows)),
                   checkpoint_sha256=sha, train_index_sha256=manifest["train_index_sha256"],
                   val_index_sha256=manifest["val_index_sha256"], train_word_tokens=sum(train_counts.values()),
                   train_word_types=len(train_counts), max_tokens=args.max_tokens, device=str(device),
                   neural_capacity=model.neural_capacity, lookahead_bins=0, endpoint_flush_bins=FLUSH_BINS,
                   bg_zero_bins=BG_BINS, bg_recording_day=bg_day, phases=list(PHASES),
                   contrast_alpha=CONTRAST_ALPHA,
                   baseline=BASE, baseline_encoder="baseline_causal", added_model_weight_bytes=0,
                   ranking="Allowed-vocab (<=EOS, minus suppressed) log-probs so <|nocaptions|> never leaks. ILME uses neural - lambda*bg + beta*(len+1). Contrast uses plausibility alpha=0.05, step log_softmax renormalization (scores<=0), and lp=0.2 (lambda=0 is native sanity).",
                   mbr="Posterior expected word edit count over EOS paths; raw MBR uses unnormalized sequence log-probs, ILME-MBR uses the cross-fitted ILME score (neural - lambda*bg + beta*(len+1)).",
                   ensemble="Deduplicate pooled paths, sum alternate-tokenization probability per text per view, average four log probabilities.",
                   echo="At the endpoint repeat the raw trial, append up to 24 flush bins, and cross-fit both second-copy-only (echo_b*) and prefix-sinks+second-copy (echo_sinks_b*) memories. Overflow uses the matching causal beam.",
                   selection="Within-day validation-cache ordinals alternate A/B. Minimize tuning-fold edits; grid order breaks ties, baseline first for best_causal.",
                   breakdown_definition="Reference words determine substitution/deletion bins. Inserted words use their own train frequency. rare_lt5 includes unseen_0.",
                   pairing="Two-sided exact McNemar on aligned reference-word correctness (exploratory; use paired trial bootstrap from trials.jsonl for paper CIs). Insertions enter WER separately.",
                   **report(rows, train_counts))
    tmp = args.out / "trials.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, allow_nan=False) + "\n")
    tmp.replace(args.out / "trials.jsonl")
    if partial_path.exists():
        partial_path.unlink()
    fd.write_json(args.out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    run(parser().parse_args())
