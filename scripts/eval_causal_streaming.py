#!/usr/bin/env python
"""Paper 1 Gate 1 streaming evaluator for CausalFettuccineWhisper and FETTUCCINE baselines.

Frame-causal checkpoints support 20 ms updates. Block-causal checkpoints use
320 ms quanta. The onset latch uses model no-speech probabilities and can be
calibrated on historical training trials. The optional aligned-start control
skips pre-speech chunks. Gate and edit statistics are written to summary.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutput

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import build_historical_t15_alignments as align_mod  # noqa: E402
from bit_experiments.causal_fettuccine_whisper import FRAME_CAUSAL_MODES
from bit_experiments import fettuccine_data as fd  # noqa: E402
from bit_experiments import mechinterp, phoneme_frames  # noqa: E402
from bit_experiments.fettuccine_streaming import (  # noqa: E402
    NEURAL_TO_MIC_OFFSET_ALL_MS,
    NEURAL_TO_MIC_OFFSET_FINAL_MS,
    NEURAL_TO_MIC_OFFSET_NONFINAL_MS,
    StreamingPolicyState,
    WordTrajectory,
    aggregate_scores,
    greedy_from_encoder,
    lcp_length,
    prefix_edit_distance,
    score_trial,
    token_word_boundaries,
)
from bit_experiments.textmetrics import aligned_indices, normalize  # noqa: E402

QUANTUM_MS = 320
QUANTUM_BINS = 16
ALL_POLICY_NAMES = (
    "unconstrained",
    "append_only",
    "la2",
    "la3",
    "conf_085",
    "alignatt_600",
    "alignatt_200",
    "ar_tail_w2_hyst",
    "ar_tail_w4_hyst",
    "ar_tail_w2_nohyst",
    "ar_tail_w4_nohyst",
)
PILOT_POLICY_NAMES = ("confla3_075_hyst015", "confla3_075_w4_hyst015")


@dataclass
class CausalOverflowTrim:
    max_bins: int = 1488
    threshold: float = 0.95
    lead_quanta: int = 6
    first_speech_quantum: int | None = None
    observed_quanta: int = 0
    dropped_quanta: int = 0
    unencoded_bins: int = 0

    def window(self, end: int, flush_bins: int, *, final: bool) -> tuple[int, int]:
        onset = self.first_speech_quantum
        # For an unlatched live trial, only completed, observed quanta can be dropped.
        silent = self.observed_quanta if onset is None else onset
        cap = self.max_bins if final else self.max_bins // QUANTUM_BINS * QUANTUM_BINS
        reserve = flush_bins if onset is not None else 0
        needed = max(0, -(-(end + reserve - cap) // QUANTUM_BINS))
        self.dropped_quanta = max(self.dropped_quanta, min(max(0, silent - self.lead_quanta), needed))
        start = self.dropped_quanta * QUANTUM_BINS
        self.unencoded_bins = max(0, end - start - cap)
        # When lead-in silence alone cannot accommodate the flush, shorten synthetic padding.
        pad = min(flush_bins, max(0, self.max_bins - (end - start))) if final else 0
        return start, pad

    def observe(self, start: int, end: int, no_speech_prob: float) -> None:
        if self.first_speech_quantum is None and no_speech_prob <= self.threshold:
            self.first_speech_quantum = start // QUANTUM_BINS
        self.observed_quanta = end // QUANTUM_BINS

GATE1_FULL_TARGETS = {
    1280: dict(wer_max=0.077, commit_lag_p50_max_ms=2620.0, ne_ref_max=0.94),
    640: dict(wer_max=0.095, commit_lag_p50_max_ms=1360.0, ne_ref_max=1.76),
    320: dict(wer_max=0.190, commit_lag_p50_max_ms=1060.0, ne_ref_max=3.08),
}


def compute_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float | None:
    """Exact rank-based AUROC (probability a positive scores higher than a negative)."""
    if not pos_scores or not neg_scores:
        return None
    scores = np.concatenate([np.asarray(pos_scores, dtype=np.float64), np.asarray(neg_scores, dtype=np.float64)])
    labels = np.concatenate([np.ones(len(pos_scores), dtype=np.int8), np.zeros(len(neg_scores), dtype=np.int8)])
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = scores[order]
    n = len(s_sorted)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    n_pos, n_neg = len(pos_scores), len(neg_scores)
    return float((float(ranks[labels == 1].sum()) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@dataclass
class OnsetLatch:
    """Model-based speech-onset latch: opens permanently on first chunk with no_speech_prob <= thresh."""

    thresh: float
    latched: bool = False
    latch_time_ms: int | None = None

    def update(self, no_speech_prob: float, time_ms: int, final: bool) -> bool:
        if self.latched:
            return True
        if final or float(no_speech_prob) <= self.thresh:
            self.latched = True
            self.latch_time_ms = int(time_ms)
        return self.latched


def calibrate_onset_threshold(ns_pre: Sequence[float], ns_in: Sequence[float]) -> dict:
    """Fit the model onset threshold maximizing Youden's J (open when no_speech_prob <= thresh)."""
    pre = np.asarray(ns_pre, dtype=np.float64)
    ins = np.asarray(ns_in, dtype=np.float64)
    if pre.size == 0 or ins.size == 0:
        raise ValueError("Need both pre-speech and in-speech training chunks to calibrate onset threshold")
    uniq = np.unique(np.concatenate([pre, ins]))
    mids = 0.5 * (uniq[:-1] + uniq[1:]) if uniq.size > 1 else np.zeros(0, dtype=np.float64)
    cands = np.unique(np.concatenate([[0.0], uniq, mids, [1.0]]))

    best_j = -2.0
    best_thresh = 0.5
    best_tpr = 0.0
    best_fpr = 0.0
    for th in cands:
        tpr = float(np.mean(ins <= th))
        fpr = float(np.mean(pre <= th))
        j = tpr - fpr
        if j > best_j + 1e-12 or (abs(j - best_j) <= 1e-12 and tpr > best_tpr):
            best_j = j
            best_thresh = float(th)
            best_tpr = tpr
            best_fpr = fpr
    return dict(
        threshold=best_thresh,
        youden_j=float(best_j),
        train_tpr_in=best_tpr,
        train_fpr_pre=best_fpr,
        train_auroc=compute_auroc(pre.tolist(), ins.tolist()),
        n_pre_chunks=int(pre.size),
        n_in_chunks=int(ins.size),
    )


@dataclass
class TailHystPolicyState:
    """Bounded tail-word editing with log-prob hysteresis (duck-typed to StreamingPolicyState).

    - Pure appends (`erased_now == 0`) and `final=True` accept immediately (`0` lag, `0` rescoring).
    - Non-final rewrites (`erased_now > 0`) accept iff `score_cand - score_prev >= delta`.
    - Prefix locking: locks `spans[:-1 - W]` into `committed_ids` on non-final chunks (and all on `final=True`).
    """

    name: str
    tail_words: int
    delta: float = 0.15
    kind: str = "ar_tail_hyst"
    committed_ids: tuple[int, ...] = ()
    committed_words: tuple[str, ...] = ()
    commit_times_ms: list[int] = field(default_factory=list)
    display_ids: tuple[int, ...] = ()
    traj: WordTrajectory = field(default_factory=WordTrajectory)
    events: list[dict] = field(default_factory=list)
    hyst_proposals: int = 0
    hyst_accepted: int = 0
    hyst_rejected: int = 0

    def _erased_now(self, tokenizer, hyp_ids: Sequence[int]) -> int:
        cand_text = tokenizer.decode(list(hyp_ids), skip_special_tokens=True)
        cand_words = tuple(normalize(cand_text).split())
        old_words = self.traj.words
        prefix_same = 0
        limit = min(len(old_words), len(cand_words))
        while prefix_same < limit and old_words[prefix_same] == cand_words[prefix_same]:
            prefix_same += 1
        return len(old_words) - prefix_same

    def needs_hysteresis_check(self, tokenizer, hyp_ids: Sequence[int], final: bool) -> bool:
        if final:
            return False
        ids = tuple(int(x) for x in hyp_ids)
        if ids[: len(self.committed_ids)] != self.committed_ids:
            raise ValueError(f"{self.name}: decoder violated committed prefix")
        return self._erased_now(tokenizer, ids) > 0

    def hysteresis_tails(self, hyp_ids: Sequence[int]) -> tuple[list[int], list[int]]:
        c_len = len(self.committed_ids)
        prev_tail = list(self.display_ids[c_len:])
        cand_tail = list(int(x) for x in hyp_ids[c_len:])
        return prev_tail, cand_tail

    def _commit_length(self, tokenizer, chosen_ids, proposed_ids, logprobs) -> int:
        spans = token_word_boundaries(tokenizer, chosen_ids)
        lock_spans = spans[: -1 - self.tail_words]
        return lock_spans[-1][1] if lock_spans else len(self.committed_ids)

    def _visible(self, tokenizer, ids) -> tuple[int, ...]:
        return ids

    def step(
        self,
        tokenizer,
        hyp_ids: Sequence[int],
        hyp_logprobs: Sequence[float],
        time_ms: int,
        final: bool,
        *,
        score_prev: float | None = None,
        score_cand: float | None = None,
        ended: bool = True,
        attn_peaks_bins: Sequence[float] | None = None,
        attn_valid_mass: Sequence[float] | None = None,
        prefix_bins_scaled: float | None = None,
        spoken_words_so_far: int | None = None,
        no_speech_prob: float | None = None,
    ) -> None:
        del attn_peaks_bins, attn_valid_mass, prefix_bins_scaled
        ids = tuple(int(x) for x in hyp_ids)
        if ids[: len(self.committed_ids)] != self.committed_ids:
            raise ValueError(f"{self.name}: decoder violated committed prefix")

        erased_now = self._erased_now(tokenizer, ids)
        if final or erased_now == 0:
            chosen_ids = ids
        else:
            self.hyst_proposals += 1
            if score_prev is not None and score_cand is not None:
                accept = (float(score_cand) - float(score_prev)) >= self.delta
            elif self.delta <= 0.0:
                accept = True
            else:
                raise ValueError(
                    f"{self.name}: score_prev and score_cand are required for non-final rewrite when delta > 0"
                )
            if accept:
                chosen_ids = ids
                self.hyst_accepted += 1
            else:
                chosen_ids = self.display_ids
                self.hyst_rejected += 1

        self.display_ids = chosen_ids
        new_commit_len = (
            len(chosen_ids) if final else self._commit_length(tokenizer, chosen_ids, ids, hyp_logprobs)
        )

        new_commit_len = max(len(self.committed_ids), min(new_commit_len, len(chosen_ids)))
        self.committed_ids = chosen_ids[:new_commit_len]
        visible_ids = chosen_ids if final else self._visible(tokenizer, chosen_ids)
        display_text = tokenizer.decode(list(visible_ids), skip_special_tokens=True)
        display_words = normalize(display_text).split()
        self.traj.update(display_words, time_ms)
        commit_text = tokenizer.decode(list(self.committed_ids), skip_special_tokens=True)
        new_commit_words = tuple(normalize(commit_text).split())
        if len(new_commit_words) > len(self.committed_words):
            self.commit_times_ms.extend([int(time_ms)] * (len(new_commit_words) - len(self.committed_words)))
            self.committed_words = new_commit_words
        elif new_commit_words != self.committed_words:
            self.committed_words = new_commit_words
            self.commit_times_ms = self.commit_times_ms[: len(new_commit_words)]

        extra_words = None
        if not final and spoken_words_so_far is not None:
            extra_words = max(0, len(display_words) - int(spoken_words_so_far))

        self.events.append(
            dict(
                time_ms=int(time_ms),
                final=bool(final),
                ended=bool(ended),
                no_speech_prob=float(no_speech_prob) if no_speech_prob is not None else None,
                n_display_words=len(display_words),
                n_committed_words=len(self.committed_words),
                spoken_words_so_far=spoken_words_so_far,
                extra_words=extra_words,
                display_text=display_text,
                commit_text=commit_text,
            )
        )


@dataclass
class ConfidenceLAPolicyState(TailHystPolicyState):
    kind: str = "confidence_la_hyst"
    recent_hyps: list[tuple[int, ...]] = field(default_factory=list)

    def _commit_length(self, tokenizer, chosen_ids, proposed_ids, logprobs) -> int:
        self.recent_hyps.append(proposed_ids)
        self.recent_hyps = self.recent_hyps[-3:]
        end = len(self.committed_ids)
        if len(self.recent_hyps) < 3:
            return end
        cutoff = min(lcp_length(chosen_ids, hyp) for hyp in self.recent_hyps)
        for start, stop, _ in token_word_boundaries(tokenizer, chosen_ids)[:-1]:
            if stop <= end:
                continue
            if stop > cutoff:
                break
            lexical = [
                i for i in range(start, stop)
                if normalize(tokenizer.decode([chosen_ids[i]], skip_special_tokens=True)).strip(" -'")
            ]
            if not lexical or lexical[-1] >= len(logprobs):
                break
            if sum(logprobs[i] for i in lexical) < math.log(0.75) * len(lexical):
                break
            end = stop
        return end

    def _visible(self, tokenizer, ids) -> tuple[int, ...]:
        if not self.tail_words:
            return ids
        spans = token_word_boundaries(tokenizer, ids)
        tail = [(start, end) for start, end, _ in spans if end > len(self.committed_ids)]
        return ids[:tail[self.tail_words - 1][1]] if len(tail) > self.tail_words else ids


def make_policies(
    selected: Sequence[str] | None = None,
    *,
    hyst_delta: float = 0.15,
) -> dict[str, StreamingPolicyState | TailHystPolicyState]:
    all_pols: dict[str, StreamingPolicyState | TailHystPolicyState] = {
        "unconstrained": StreamingPolicyState("unconstrained", "unconstrained"),
        "append_only": StreamingPolicyState("append_only", "append_only"),
        "la2": StreamingPolicyState("la2", "la", param=2),
        "la3": StreamingPolicyState("la3", "la", param=3),
        "conf_085": StreamingPolicyState("conf_085", "conf", param=0.85),
        "alignatt_600": StreamingPolicyState("alignatt_600", "alignatt", param=600.0),
        "alignatt_200": StreamingPolicyState("alignatt_200", "alignatt", param=200.0),
        "ar_tail_w2_hyst": TailHystPolicyState("ar_tail_w2_hyst", tail_words=2, delta=hyst_delta),
        "ar_tail_w4_hyst": TailHystPolicyState("ar_tail_w4_hyst", tail_words=4, delta=hyst_delta),
        "ar_tail_w2_nohyst": TailHystPolicyState("ar_tail_w2_nohyst", tail_words=2, delta=0.0),
        "ar_tail_w4_nohyst": TailHystPolicyState("ar_tail_w4_nohyst", tail_words=4, delta=0.0),
    }
    if selected is None:
        return all_pols
    all_pols.update({
        PILOT_POLICY_NAMES[0]: ConfidenceLAPolicyState(PILOT_POLICY_NAMES[0], tail_words=0),
        PILOT_POLICY_NAMES[1]: ConfidenceLAPolicyState(PILOT_POLICY_NAMES[1], tail_words=4),
    })
    unknown = [p for p in selected if p not in all_pols]
    if unknown:
        raise ValueError(f"Unknown policy names: {unknown}; valid: {list(all_pols)}")
    return {p: all_pols[p] for p in selected}


@torch.no_grad()
def score_tails_fettuccine(
    model,
    encoder_outputs,
    row_indices: Sequence[int],
    prompt: Sequence[int],
    committed_batch: Sequence[Sequence[int]],
    tail_batch: Sequence[Sequence[int]],
    stop_tokens: Sequence[int],
) -> list[float]:
    """Parallel 1-pass teacher-forced mean log-prob over `tail + [stop]` for unmodified FettuccineWhisper."""
    if not row_indices:
        return []
    device = encoder_outputs.last_hidden_state.device
    pad_id = int(model.whisper.config.pad_token_id)
    max_pos = int(model.whisper.config.max_target_positions)

    idx_t = torch.tensor(list(row_indices), device=device, dtype=torch.long)
    sub_enc = type(encoder_outputs)(last_hidden_state=encoder_outputs.last_hidden_state.index_select(0, idx_t))

    inputs: list[list[int]] = []
    targets: list[list[int]] = []
    start_positions: list[int] = []
    for comm, tail, stop_id in zip(committed_batch, tail_batch, stop_tokens, strict=True):
        prefix = list(prompt) + list(comm)
        seq_t = list(tail) + [int(stop_id)]
        inp = (prefix + seq_t[:-1])[:max_pos]
        start = len(prefix) - 1
        # Keep only targets within max_pos
        kept_t = seq_t[: max(0, len(inp) - start)]
        inputs.append(inp)
        targets.append(kept_t)
        start_positions.append(start)

    max_len = max(len(r) for r in inputs)
    dec_in = torch.tensor([r + [pad_id] * (max_len - len(r)) for r in inputs], device=device, dtype=torch.long)
    logits = model.whisper(encoder_outputs=sub_enc, decoder_input_ids=dec_in, use_cache=False).logits.float()
    log_probs = logits.log_softmax(-1)

    scores: list[float] = []
    for b, (start, tgt) in enumerate(zip(start_positions, targets, strict=True)):
        if not tgt:
            scores.append(0.0)
            continue
        pos_idx = torch.arange(start, start + len(tgt), device=device, dtype=torch.long)
        tok_idx = torch.tensor(tgt, device=device, dtype=torch.long)
        scores.append(float(log_probs[b, pos_idx, tok_idx].mean().item()))
    return scores


def _best_prefix_len(ref_words: Sequence[str], hyp_words: Sequence[str]) -> int:
    """Prefix length m in [0, len(ref_words)] minimizing (ED(ref[:m], hyp), |m - len(hyp)|)."""
    n, m_max = len(hyp_words), len(ref_words)
    if n == 0 or m_max == 0:
        return 0
    prev = list(range(m_max + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m_max
        hi = hyp_words[i - 1]
        for j in range(1, m_max + 1):
            cost = 0 if hi == ref_words[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return min(range(m_max + 1), key=lambda j: (prev[j], abs(j - n)))


def score_trial_extended(
    trial_id: int,
    day: int,
    ref: str,
    trial_duration_ms: int,
    word_intervals_ms: Sequence[tuple[int, int]] | None,
    state: StreamingPolicyState | TailHystPolicyState,
    append_only_text: str | None,
    *,
    word_end_margin_ms: float = 400.0,
) -> dict:
    """Gate 0b score_trial + non-frontier retrospective edits + aligned-complete prefix recall."""
    row = score_trial(trial_id, day, ref, trial_duration_ms, word_intervals_ms, state, append_only_text)
    ref_words = normalize(ref).split()

    # Map each event time_ms to the immediately preceding chunk's time_ms.
    prev_time_by_time: dict[int, int] = {}
    prev_t = 0
    for ev in state.events:
        t_cur = int(ev["time_ms"])
        if t_cur not in prev_time_by_time:
            prev_time_by_time[t_cur] = prev_t
        prev_t = t_cur

    # Non-frontier retrospective edit scoring: flag edits touching words already finished before current chunk.
    nf_helped = nf_hurt = nf_neutral = 0
    has_intervals = word_intervals_ms is not None and len(word_intervals_ms) == len(ref_words) and len(ref_words) > 0
    for ev in state.traj.edit_events:
        if not has_intervals:
            continue
        assert word_intervals_ms is not None
        prev_ms = prev_time_by_time.get(int(ev["time_ms"]), 0)
        old_w = ev["old_words"]
        new_w = ev["new_words"]
        fc = int(ev["first_changed_idx"])

        # Align old_w to its best-matching reference prefix (never global ref_words, which can
        # push a mismatched prefix word onto the end of the utterance).
        best_m = _best_prefix_len(ref_words, old_w)
        r_idx: int | None = None
        last_r: int | None = None
        for ri, hj in aligned_indices(ref_words[:best_m], old_w):
            if ri is not None:
                last_r = ri
            if hj == fc:
                r_idx = ri if ri is not None else last_r
                break
        if r_idx is None:
            r_idx = min(fc, len(word_intervals_ms) - 1)

        if word_intervals_ms[r_idx][1] <= prev_ms:
            cmp_new = new_w[: min(len(new_w), len(old_w))]
            err_before = prefix_edit_distance(ref_words, old_w)
            err_after = prefix_edit_distance(ref_words, cmp_new)
            if err_after < err_before:
                nf_helped += 1
            elif err_after > err_before:
                nf_hurt += 1
            else:
                nf_neutral += 1

    # Aligned-complete prefix word recall across non-final chunks.
    ac_hits = 0
    ac_total = 0
    if has_intervals:
        assert word_intervals_ms is not None
        for ev in state.events:
            if ev["final"]:
                continue
            t_ms = int(ev["time_ms"])
            k_comp = sum(1 for _, w_end in word_intervals_ms if w_end + word_end_margin_ms <= t_ms)
            if k_comp <= 0:
                continue
            disp_w = normalize(ev["display_text"]).split()
            target_prefix = ref_words[:k_comp]
            hits = sum(
                1
                for ri, hj in aligned_indices(target_prefix, disp_w)
                if ri is not None and hj is not None and target_prefix[ri] == disp_w[hj]
            )
            ac_hits += hits
            ac_total += k_comp

    # True pre-onset hallucination (t_ms <= first word onset, matching training & onset calibration)
    pre_onset_chunks = 0
    pre_onset_nonempty = 0
    if has_intervals and word_intervals_ms:
        first_onset_ms = int(word_intervals_ms[0][0])
        for ev in state.events:
            if not ev["final"] and int(ev["time_ms"]) <= first_onset_ms:
                pre_onset_chunks += 1
                if ev["n_display_words"] > 0:
                    pre_onset_nonempty += 1

    row.update(
        pre_onset_chunks=int(pre_onset_chunks),
        pre_onset_nonempty_chunks=int(pre_onset_nonempty),
        non_frontier_edits_helped=int(nf_helped),
        non_frontier_edits_hurt=int(nf_hurt),
        non_frontier_edits_neutral=int(nf_neutral),
        non_frontier_edits=int(nf_helped + nf_hurt + nf_neutral),
        aligned_complete_hits=int(ac_hits),
        aligned_complete_total=int(ac_total),
        hyst_proposals=int(getattr(state, "hyst_proposals", 0)),
        hyst_accepted=int(getattr(state, "hyst_accepted", 0)),
        hyst_rejected=int(getattr(state, "hyst_rejected", 0)),
    )
    return row


def aggregate_scores_extended(
    rows: Sequence[dict],
    *,
    mic_lead_ms: float | None = NEURAL_TO_MIC_OFFSET_NONFINAL_MS,
) -> dict:
    """Gate 0b aggregate_scores + edit_help_rate_incl_neutral + non-frontier + recall + hysteresis."""
    agg = aggregate_scores(rows, mic_lead_ms=mic_lead_ms)
    helped = agg["edits_helped"]
    hurt = agg["edits_hurt"]
    neutral = agg["edits_neutral"]
    total_edits = helped + hurt + neutral

    nf_h = sum(r["non_frontier_edits_helped"] for r in rows)
    nf_u = sum(r["non_frontier_edits_hurt"] for r in rows)
    nf_n = sum(r["non_frontier_edits_neutral"] for r in rows)
    nf_tot = nf_h + nf_u + nf_n

    ac_hits = sum(r["aligned_complete_hits"] for r in rows)
    ac_tot = sum(r["aligned_complete_total"] for r in rows)

    po_chunks = sum(r.get("pre_onset_chunks", 0) for r in rows)
    po_nonempty = sum(r.get("pre_onset_nonempty_chunks", 0) for r in rows)

    h_prop = sum(r["hyst_proposals"] for r in rows)
    h_acc = sum(r["hyst_accepted"] for r in rows)
    h_rej = sum(r["hyst_rejected"] for r in rows)

    agg.update(
        pre_onset_hallucination_rate=po_nonempty / po_chunks if po_chunks else None,
        edit_help_rate_incl_neutral=helped / total_edits if total_edits else None,
        non_frontier_edits=int(nf_tot),
        non_frontier_edits_helped=int(nf_h),
        non_frontier_edits_hurt=int(nf_u),
        non_frontier_edits_neutral=int(nf_n),
        non_frontier_edit_frac=nf_tot / agg["n_edit_events"] if agg["n_edit_events"] else None,
        non_frontier_edit_help_rate=nf_h / (nf_h + nf_u) if (nf_h + nf_u) else None,
        non_frontier_edit_help_rate_incl_neutral=nf_h / nf_tot if nf_tot else None,
        aligned_complete_word_recall=ac_hits / ac_tot if ac_tot else None,
        hyst_proposals=int(h_prop),
        hyst_accepted=int(h_acc),
        hyst_rejected=int(h_rej),
        hyst_accept_rate=h_acc / h_prop if h_prop else None,
    )
    return agg


def evaluate_kill_gates(
    offline_metrics: dict,
    chunks_report: dict[str, dict],
    *,
    start_at_speech_onset: bool = False,
    primary_policy: str | None = None,
) -> dict:
    """Evaluate Gate 1 Pilot, Gate 1 Full, and Gate 2 Headroom criteria per Gate 1 Spec §6."""
    # 1. Gate 1 Pilot (overgen <= 0.10, pre_onset <= 0.05; recall tracked for relative eos vs nocaptions check)
    pilot_by_chunk: dict[str, dict] = {}
    for ms_str, chunk_data in chunks_report.items():
        pols = chunk_data.get("policies") or {}
        ref_pol = pols.get("unconstrained") or (next(iter(pols.values())) if pols else {})
        og = ref_pol.get("overgen_chunk_rate")
        ps = ref_pol.get("pre_onset_hallucination_rate")
        if ps is None:
            ps = ref_pol.get("pre_speech_hallucination_rate")
        rec = ref_pol.get("aligned_complete_word_recall")
        og_ok = og is not None and og <= 0.10
        ps_ok = ps is not None and ps <= 0.05
        pilot_by_chunk[ms_str] = dict(
            overgen_chunk_rate=og,
            overgen_pass=og_ok,
            pre_speech_hallucination_rate=ps,
            pre_speech_pass=ps_ok,
            aligned_complete_word_recall=rec,
            pass_stop_control=bool(og_ok and ps_ok),
        )
    pilot_pass = bool(pilot_by_chunk) and all(v["pass_stop_control"] for v in pilot_by_chunk.values())

    # 2. Gate 1 Full (from trial start, offline WER <= 9.5%, pre-onset < 2%, pre-registered primary policy)
    off_wer = offline_metrics.get("wer")
    off_wer_ok = off_wer is not None and off_wer <= 0.095
    full_by_chunk: dict[str, dict] = {}
    passing_sets: list[set[str]] = []
    primary_ok_all = True
    for ms_int, targets in GATE1_FULL_TARGETS.items():
        ms_str = str(ms_int)
        if ms_str not in chunks_report:
            full_by_chunk[ms_str] = dict(evaluated=False, targets=targets, passing_policies=[], pass_chunk=False)
            passing_sets.append(set())
            primary_ok_all = False
            continue
        pols = chunks_report[ms_str].get("policies") or {}
        passing: list[str] = []
        policy_checks: dict[str, dict] = {}
        for pname, pm in pols.items():
            w = pm.get("wer")
            lag_p50 = (pm.get("commit_upl_neural_nonfinal_ms") or {}).get("p50")
            ne = pm.get("normalized_erasure_ref")
            ps = pm.get("pre_onset_hallucination_rate")
            if ps is None:
                ps = pm.get("pre_speech_hallucination_rate")
            w_ok = w is not None and w <= targets["wer_max"]
            lag_ok = lag_p50 is not None and lag_p50 <= targets["commit_lag_p50_max_ms"]
            ne_ok = ne is not None and ne <= targets["ne_ref_max"]
            ps_ok = (not start_at_speech_onset) and (ps is not None and ps < 0.02)
            ok = bool(w_ok and lag_ok and ne_ok and ps_ok)
            if ok:
                passing.append(pname)
            policy_checks[pname] = dict(wer=w, wer_pass=w_ok, commit_lag_p50_ms=lag_p50, lag_pass=lag_ok,
                                        ne_ref=ne, ne_pass=ne_ok, pre_speech=ps, pre_speech_pass=ps_ok, pass_policy=ok)
        if primary_policy is not None and not policy_checks.get(primary_policy, {}).get("pass_policy", False):
            primary_ok_all = False
        passing_sets.append(set(passing))
        full_by_chunk[ms_str] = dict(
            evaluated=True,
            targets=targets,
            passing_policies=passing,
            primary_policy_pass=(
                bool(policy_checks.get(primary_policy, {}).get("pass_policy", False))
                if primary_policy is not None
                else None
            ),
            pass_chunk=len(passing) > 0,
            policies=policy_checks,
        )
    common_passing_policies = sorted(set.intersection(*passing_sets)) if passing_sets else []
    policy_gate_ok = primary_ok_all if primary_policy is not None else (len(common_passing_policies) > 0)
    full_pass = bool(
        (not start_at_speech_onset)
        and off_wer_ok
        and policy_gate_ok
    )

    # 3. Gate 2 Headroom: requires BOTH append_only and unconstrained evaluated.
    headroom_by_chunk: dict[str, dict] = {}
    for ms_str, chunk_data in chunks_report.items():
        pols = chunk_data.get("policies") or {}
        if "unconstrained" not in pols or "append_only" not in pols:
            headroom_by_chunk[ms_str] = dict(
                append_only_wer=None,
                unconstrained_wer=None,
                headroom_pp=None,
                headroom_pass=False,
                non_frontier_edit_help_rate_incl_neutral=None,
                non_frontier_help_pass=False,
                pass_chunk=False,
            )
            continue
        unc = pols["unconstrained"]
        app = pols["append_only"]
        unc_wer = unc.get("wer")
        app_wer = app.get("wer")
        headroom_pp = 100.0 * (app_wer - unc_wer) if (app_wer is not None and unc_wer is not None) else None
        nf_help = unc.get("non_frontier_edit_help_rate_incl_neutral")
        hr_ok = headroom_pp is not None and headroom_pp >= 2.0
        nf_ok = nf_help is not None and nf_help > 0.50
        headroom_by_chunk[ms_str] = dict(
            append_only_wer=app_wer,
            unconstrained_wer=unc_wer,
            headroom_pp=headroom_pp,
            headroom_pass=hr_ok,
            non_frontier_edit_help_rate_incl_neutral=nf_help,
            non_frontier_help_pass=nf_ok,
            pass_chunk=bool(hr_ok and nf_ok),
        )
    any_hr_pass = any(v["pass_chunk"] for v in headroom_by_chunk.values())
    all_hr_pass = bool(headroom_by_chunk) and all(v["pass_chunk"] for v in headroom_by_chunk.values())

    return dict(
        gate1_pilot=dict(
            criteria=dict(overgen_chunk_rate_max=0.10, pre_speech_hallucination_rate_max=0.05),
            by_chunk=pilot_by_chunk,
            pass_gate=pilot_pass,
        ),
        gate1_full=dict(
            criteria=dict(offline_wer_max=0.095, pre_speech_hallucination_rate_lt=0.02,
                          requires_trial_start=True, requires_single_policy_across_chunks=True,
                          primary_policy=primary_policy,
                          chunks=GATE1_FULL_TARGETS),
            start_at_speech_onset=bool(start_at_speech_onset),
            offline_wer=off_wer,
            offline_wer_pass=off_wer_ok,
            primary_policy=primary_policy,
            primary_policy_pass=primary_ok_all,
            common_passing_policies=common_passing_policies,
            by_chunk=full_by_chunk,
            pass_gate=full_pass,
        ),
        gate2_headroom=dict(
            criteria=dict(headroom_pp_min=2.0, non_frontier_edit_help_rate_incl_neutral_gt=0.50),
            by_chunk=headroom_by_chunk,
            any_chunk_pass=any_hr_pass,
            all_chunks_pass=all_hr_pass,
            pass_gate=any_hr_pass,
        ),
    )


def load_legacy_phoneme_frames_intervals(
    phoneme_frames_dir: Path, split_name: str, split_obj: fd.CacheSplit, indices: list[int]
) -> tuple[dict[int, list[tuple[int, int]] | None], dict]:
    labels, meta = phoneme_frames.load_labels(phoneme_frames_dir)
    pf = labels[split_name]
    intervals: dict[int, list[tuple[int, int]] | None] = {}
    matched_count = exact_word_count = 0
    for idx in indices:
        ref_norm = normalize(split_obj.reference(idx))
        pf_sent = normalize(str(pf["sentences"][idx]))
        if ref_norm != pf_sent:
            raise ValueError(f"Trial {idx}: sentence mismatch cache={ref_norm!r} vs phoneme_frames={pf_sent!r}")
        n_bins = int(split_obj.offsets[idx + 1] - split_obj.offsets[idx])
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
        source="legacy_phoneme_frames",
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


def _decode_group(
    model,
    model_kind: str,
    enc_out,
    prompt: list[int],
    comm_key: tuple[tuple[int, ...], ...],
    max_tokens: int,
    *,
    is_final: bool,
    allow_empty_start: bool,
    need_attn: bool,
    valid_frames_scaled: list[int],
    device: torch.device,
    beam_size: int = 1,
    beam_len_pen: float = 0.6,
    ctc_beam_weight: float = 0.0,
    ctc_scorer_mode: str = "legacy",
    save_nbest: int = 0,
    bpe_lexicon_penalty: float = 0.0,
    lexicon=None,
    tokenizer=None,
):
    """Unified decode adapter returning (tokens, logprobs, ended, no_speech, peaks, mass)."""
    if model_kind == "causal":
        allow_wait = (not is_final) and (getattr(model, "stop_mode", "eos") == "nocaptions")
        with fd.autocast(device), torch.no_grad():
            if beam_size > 1:
                if need_attn:
                    raise ValueError("Beam search requires policies without alignment-head diagnostics")
                res = model.streaming_beam(
                    enc_out, prompt, comm_key, max_tokens, max_total_tokens=max_tokens,
                    **(dict(save_nbest=save_nbest) if save_nbest else {}),
                    **(dict(ctc_scorer_mode=ctc_scorer_mode) if ctc_scorer_mode != "legacy" else {}),
                    beam_size=beam_size, length_penalty=beam_len_pen, allow_wait=allow_wait,
                    **(dict(tokenizer=tokenizer, ctc_beam_weight=ctc_beam_weight, lexicon=lexicon,
                            bpe_lexicon_penalty=bpe_lexicon_penalty) if ctc_beam_weight or bpe_lexicon_penalty else {}),
                )
            else:
                res = model.streaming_greedy(
                    enc_out, prompt, comm_key, max_tokens, allow_empty_start=True,
                    allow_wait=allow_wait, return_attn_peaks=need_attn,
                )
        output = (res.tokens, res.logprobs, res.ended, res.no_speech_probs, res.attn_peaks_bins, res.attn_valid_mass)
        if not save_nbest:
            return output
        if beam_size > 1:
            return (*output, res.nbest)
        ranked = []
        for i, prefix in enumerate(comm_key):
            tail = res.logprobs[i][len(prefix):]
            score = (sum(tail) + res.stop_logprobs[i]) / (len(tail) + 1) ** beam_len_pen
            ranked.append([dict(tokens=res.tokens[i], score=score, stop_token=res.stop_tokens[i])] if res.ended[i] else [])
        return (*output, ranked)
    with fd.autocast(device), torch.no_grad():
        return greedy_from_encoder(
            model,
            enc_out,
            prompt,
            comm_key,
            max_tokens,
            allow_empty_start=allow_empty_start,
            return_attn_peaks=need_attn,
            valid_frames_scaled=valid_frames_scaled,
        )


def _score_tails(
    model,
    model_kind: str,
    enc_out,
    row_indices: list[int],
    prompt: list[int],
    committed_batch: list[list[int]],
    tail_batch: list[list[int]],
    stop_tokens: list[int],
    device: torch.device,
) -> list[float]:
    with fd.autocast(device), torch.no_grad():
        if model_kind == "causal":
            return model.score_tails_from_encoder(
                enc_out, row_indices, prompt, committed_batch, tail_batch, stop_tokens
            )
        return score_tails_fettuccine(model, enc_out, row_indices, prompt, committed_batch, tail_batch, stop_tokens)


def encode_prefixes(model, model_kind, prefixes, split, indices, *, final):
    options = fd.day_options(model, (int(split.days[i]) for i in indices))
    if model_kind == "causal":
        options.update(apply_jitter=False, strict_quantum=not final)
    return model.encode(prefixes, **options)


def _can_encode_once_prefix_slice(model, model_kind: str, *, causal_overflow_trim: bool = False) -> bool:
    """True when strictly frame-causal zero-lookahead encoding allows encode-once prefix slicing."""
    return (
        model_kind == "causal"
        and not causal_overflow_trim
        and not getattr(model, "training", False)
        and "encode" not in getattr(model, "__dict__", {})
        and not getattr(model, "_forward_hooks", None)
        and not getattr(model, "_forward_pre_hooks", None)
        and getattr(model, "unet_causal_mode", None) in FRAME_CAUSAL_MODES
        and getattr(model, "lookahead_bins", None) == 0
        and bool(getattr(model, "causal_unet", False))
    )


@torch.no_grad()
def preencode_frame_ln_trials(
    model,
    val_split: fd.CacheSplit,
    indices: Sequence[int],
    *,
    batch_size: int,
    final_pad_bins: int,
    device: torch.device,
    sync_cuda_timing: bool = False,
) -> tuple[dict[int, dict], float]:
    """Encode strictly frame-causal trials (with final_pad_bins) once in length-ordered batches."""
    ordered = sorted(indices, key=lambda i: int(val_split.offsets[i + 1] - val_split.offsets[i]))
    neural_capacity = getattr(model, "neural_capacity", None)
    sink = int(getattr(model, "prefix_sink_bins", 0))
    has_ctc = hasattr(model, "ctc_head") and model.ctc_head is not None
    ctc_from_adapter = getattr(model, "ctc_tap", "encoder") == "adapter"
    cache: dict[int, dict] = {}
    if sync_cuda_timing and device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for b_start in range(0, len(ordered), batch_size):
        batch_ids = ordered[b_start : b_start + batch_size]
        full_inputs: list[torch.Tensor] = []
        raw_lens: list[int] = []
        enc_neural_lens: list[int] = []
        for tid in batch_ids:
            raw = val_split.spikes(tid).to(device)
            raw_len = int(raw.shape[0])
            raw_lens.append(raw_len)
            full_x = (
                torch.cat([raw, raw.new_zeros((final_pad_bins, raw.shape[1]))], dim=0)
                if final_pad_bins > 0
                else raw
            )
            if neural_capacity is not None:
                full_x = full_x[:neural_capacity]
            enc_neural_lens.append(int(full_x.shape[0]))
            full_inputs.append(full_x)
        with fd.autocast(device):
            full_enc = encode_prefixes(model, "causal", full_inputs, val_split, batch_ids, final=True)
            full_adapter = getattr(full_enc, "adapter_out", None)
            if has_ctc:
                ctc_src = full_adapter if ctc_from_adapter else full_enc.last_hidden_state[:, sink:]
                full_ctc_logits = model.ctc_head(ctc_src)
            else:
                full_ctc_logits = None
        for pos, (tid, raw_len, n_len) in enumerate(zip(batch_ids, raw_lens, enc_neural_lens, strict=True)):
            cache[tid] = dict(
                raw_len=raw_len,
                encoded_neural_len=n_len,
                hidden=full_enc.last_hidden_state[pos, : sink + n_len].clone(),
                adapter_out=full_adapter[pos, :n_len].clone() if full_adapter is not None else None,
                ctc_logits=full_ctc_logits[pos, :n_len].clone() if full_ctc_logits is not None else None,
            )
    if sync_cuda_timing and device.type == "cuda":
        torch.cuda.synchronize(device)
    return cache, time.perf_counter() - t0


def _slice_preencoded_prefixes(
    model,
    cache: dict[int, dict],
    sub_ids: Sequence[int],
    eff_neural_lens: Sequence[int],
    device: torch.device,
) -> BaseModelOutput:
    """Slice pre-encoded frame_ln hidden states (and adapter_out / ctc_logits) for arbitrary chunk ends."""
    sink = int(getattr(model, "prefix_sink_bins", 0))
    valid_cpu = [sink + int(n) for n in eff_neural_lens]
    max_t_enc = max(valid_cpu)
    max_neural = max(int(n) for n in eff_neural_lens)
    first = cache[sub_ids[0]]
    h0 = first["hidden"]
    hidden = h0.new_zeros((len(sub_ids), max_t_enc, h0.size(-1)))
    has_adap = first["adapter_out"] is not None
    has_ctc = first["ctc_logits"] is not None
    adap = (
        first["adapter_out"].new_zeros((len(sub_ids), max_neural, first["adapter_out"].size(-1)))
        if has_adap
        else None
    )
    ctc_l = (
        first["ctc_logits"].new_zeros((len(sub_ids), max_neural, first["ctc_logits"].size(-1)))
        if has_ctc
        else None
    )
    for k, (tid, n_len, v_len) in enumerate(zip(sub_ids, eff_neural_lens, valid_cpu, strict=True)):
        entry = cache[tid]
        hidden[k, :v_len] = entry["hidden"][:v_len]
        if adap is not None and n_len > 0:
            adap[k, :n_len] = entry["adapter_out"][:n_len]
        if ctc_l is not None and n_len > 0:
            ctc_l[k, :n_len] = entry["ctc_logits"][:n_len]
    valid_lengths = torch.tensor(valid_cpu, dtype=torch.long, device=device)
    out = BaseModelOutput(last_hidden_state=hidden)
    out.__dict__["valid_lengths"] = valid_lengths
    out.__dict__["valid_lengths_cpu"] = valid_cpu
    out.__dict__["encoder_attention_mask"] = model._build_cross_attn_mask(valid_lengths, max_t_enc, dtype=torch.float32)
    out.__dict__["window_offsets"] = torch.zeros(len(sub_ids), dtype=torch.long, device=device)
    if adap is not None:
        out.__dict__["adapter_out"] = adap
    if ctc_l is not None:
        out.__dict__["ctc_logits"] = ctc_l
    return out


def _select_encoder_rows(enc_out, row_indices: Sequence[int], device: torch.device):
    """Select arbitrary batch rows (with repeats allowed) from causal or offline encoder_outputs."""
    idx_t = torch.tensor(list(row_indices), dtype=torch.long, device=device)
    sub = type(enc_out)(last_hidden_state=enc_out.last_hidden_state.index_select(0, idx_t))
    for tensor_attr in ("valid_lengths", "encoder_attention_mask", "window_offsets", "adapter_out", "ctc_logits"):
        val = getattr(enc_out, tensor_attr, None)
        if val is not None:
            sub.__dict__[tensor_attr] = val.index_select(0, idx_t)
    valid_cpu = getattr(enc_out, "valid_lengths_cpu", None)
    if valid_cpu is not None:
        sub.__dict__["valid_lengths_cpu"] = [valid_cpu[i] for i in row_indices]
    return sub


def calibrate_onset_on_train_split(
    model,
    model_kind: str,
    tokenizer,
    train_split: fd.CacheSplit,
    train_ids: list[int],
    train_intervals: dict[int, list[tuple[int, int]] | None],
    chunk_ms: int,
    *,
    batch_size: int,
    max_tokens: int,
    device: torch.device,
    allow_empty_start: bool,
    max_trials: int = 200,
) -> dict:
    """Collect pre-speech vs in-speech no_speech_prob on historical train and fit onset threshold."""
    eligible = [i for i in train_ids if train_intervals.get(i) and train_intervals[i][0][0] >= chunk_ms]
    if max_trials > 0 and len(eligible) > max_trials:
        step = len(eligible) / max_trials
        eligible = [eligible[int(k * step)] for k in range(max_trials)]
    if not eligible:
        raise ValueError("No eligible historical training trials with pre-speech silence for onset calibration")

    bins_per_chunk = chunk_ms // 20
    prompt = tokenizer.prefix_tokens
    enc_capacity = int(model.whisper.model.encoder.embed_positions.num_embeddings)
    ns_pre: list[float] = []
    ns_in: list[float] = []

    use_once = _can_encode_once_prefix_slice(model, model_kind, causal_overflow_trim=False)
    for b_start in range(0, len(eligible), batch_size):
        batch_ids = eligible[b_start : b_start + batch_size]
        raws = [train_split.spikes(i).to(device) for i in batch_ids]
        lengths = [int(r.shape[0]) for r in raws]
        # Each trial only contributes up to 2 chunks past its own speech onset (batch-size invariant).
        trial_max_steps = [
            min(-(-lengths[pos] // bins_per_chunk), max(2, (train_intervals[tid][0][0] // chunk_ms) + 3))
            for pos, tid in enumerate(batch_ids)
        ]
        max_steps = max(trial_max_steps)
        cal_cache: dict[int, dict] | None = None
        if use_once:
            cal_inputs = []
            cal_lens = []
            for pos, r in enumerate(raws):
                max_end = min(lengths[pos], trial_max_steps[pos] * bins_per_chunk)
                cal_inputs.append(r[:max_end])
                cal_lens.append(max_end)
            with fd.autocast(device), torch.no_grad():
                full_cal_enc = encode_prefixes(model, model_kind, cal_inputs, train_split, batch_ids, final=True)
            sink = int(getattr(model, "prefix_sink_bins", 0))
            full_adap = getattr(full_cal_enc, "adapter_out", None)
            cal_cache = {
                tid: dict(
                    raw_len=lengths[pos],
                    encoded_neural_len=cal_lens[pos],
                    hidden=full_cal_enc.last_hidden_state[pos, : sink + cal_lens[pos]],
                    adapter_out=full_adap[pos, : cal_lens[pos]] if full_adap is not None else None,
                    ctc_logits=None,
                )
                for pos, tid in enumerate(batch_ids)
            }
        for step in range(1, max_steps + 1):
            active_pos = [
                pos
                for pos, n in enumerate(lengths)
                if step <= trial_max_steps[pos] and step * bins_per_chunk < n
            ]
            if not active_pos:
                continue
            ends = [step * bins_per_chunk for _ in active_pos]
            sub_ids = [batch_ids[p] for p in active_pos]
            valid_frames = [end if model_kind == "causal" else min(enc_capacity, end) for end in ends]
            if cal_cache is not None:
                enc_out = _slice_preencoded_prefixes(model, cal_cache, sub_ids, ends, device)
            else:
                prefixes = [raws[pos][:end] for pos, end in zip(active_pos, ends, strict=True)]
                with fd.autocast(device), torch.no_grad():
                    enc_out = encode_prefixes(model, model_kind, prefixes, train_split, sub_ids, final=False)
            _, _, _, ns_b, _, _ = _decode_group(
                model,
                model_kind,
                enc_out,
                prompt,
                tuple(() for _ in active_pos),
                min(max_tokens, 4),
                is_final=False,
                allow_empty_start=allow_empty_start,
                need_attn=False,
                valid_frames_scaled=valid_frames,
                device=device,
            )
            t_ms = step * chunk_ms
            for local_i, pos in enumerate(active_pos):
                tid = batch_ids[pos]
                first_on = train_intervals[tid][0][0]
                if t_ms <= first_on:
                    ns_pre.append(float(ns_b[local_i]))
                else:
                    ns_in.append(float(ns_b[local_i]))

    cal = calibrate_onset_threshold(ns_pre, ns_in)
    cal["calibration_chunk_ms"] = int(chunk_ms)
    cal["calibration_trials"] = len(eligible)
    return cal


def evaluate_chunk_size(
    model,
    model_kind: str,
    tokenizer,
    val_split: fd.CacheSplit,
    indices: list[int],
    intervals: dict[int, list[tuple[int, int]] | None],
    chunk_ms: int,
    *,
    batch_size: int,
    max_tokens: int,
    device: torch.device,
    policy_names: Sequence[str] = ALL_POLICY_NAMES,
    hyst_delta: float = 0.15,
    word_end_margin_ms: float = 400.0,
    allow_empty_start: bool = False,
    start_at_speech_onset: bool = False,
    onset_no_speech_thresh: float | None = None,
    final_flush_pad_ms: float = 0.0,
    mic_lead_ms: float | None = None,
    onset_trace_out: list[dict] | None = None,
    causal_overflow_trim: bool = False,
    overflow_max_enc_bins: int | None = None,
    overflow_nsp_thresh: float = 0.95,
    overflow_lead_quanta: int = 6,
    beam_size: int = 1,
    beam_len_pen: float = 0.6,
    ctc_beam_weight: float = 0.0,
    ctc_scorer_mode: str = "legacy",
    save_nbest: int = 0,
    bpe_lexicon_penalty: float = 0.0,
    lexicon=None,
    beam_on_final_only: bool = False,
    record_emission_windows: bool = False,
    preencoded: dict[int, dict] | None = None,
    encode_once: bool = True,
    dedup_per_trial: bool = True,
    sync_cuda_timing: bool = False,
):
    final_nbest = {}
    quantum_ms = 20 if getattr(model, "unet_causal_mode", None) in FRAME_CAUSAL_MODES else QUANTUM_MS
    if model_kind == "causal" and (chunk_ms <= 0 or chunk_ms % quantum_ms):
        raise ValueError(f"Causal model requires chunk_ms to be a positive multiple of {quantum_ms} ms, got {chunk_ms}")

    bins_per_chunk = chunk_ms // 20
    final_pad_bins = max(0, int(round(float(final_flush_pad_ms) / 20.0))) if model_kind == "causal" else 0
    prompt = tokenizer.prefix_tokens
    eos_id = int(model.whisper.config.eos_token_id)
    wait_id = int(getattr(model, "wait_token_id", 50361))
    stop_mode = str(getattr(model, "stop_mode", "eos")) if model_kind == "causal" else "eos"
    enc_capacity = int(model.whisper.model.encoder.embed_positions.num_embeddings)
    neural_capacity = getattr(model, "neural_capacity", None) if model_kind == "causal" else None
    if causal_overflow_trim:
        if model_kind != "causal" or model.lookahead_bins != 0 or not model.causal_unet or start_at_speech_onset:
            raise ValueError("Overflow trim requires zero-lookahead causal streaming from trial start")
        if overflow_max_enc_bins is None:
            overflow_max_enc_bins = neural_capacity or 1488
        if neural_capacity is not None:
            overflow_max_enc_bins = min(overflow_max_enc_bins, neural_capacity)
    trims = {
        i: CausalOverflowTrim(overflow_max_enc_bins, overflow_nsp_thresh, overflow_lead_quanta)
        for i in indices
    } if causal_overflow_trim else {}
    emission_windows = {tid: {} for tid in indices} if record_emission_windows else {}
    ordered = sorted(indices, key=lambda i: int(val_split.offsets[i + 1] - val_split.offsets[i]))

    all_states: dict[int, dict[str, StreamingPolicyState | TailHystPolicyState]] = {}
    encode_time_s = 0.0
    decode_time_s = 0.0
    hyst_score_time_s = 0.0
    total_chunk_calls = 0
    total_decoder_calls = 0
    total_hyst_score_pairs = 0
    ns_pre_speech: list[float] = []
    ns_in_speech: list[float] = []
    t0_wall = time.perf_counter()

    use_encode_once = bool(
        encode_once and _can_encode_once_prefix_slice(model, model_kind, causal_overflow_trim=causal_overflow_trim)
    )
    shared_preencoded = preencoded if (use_encode_once and preencoded is not None) else None

    for b_start in range(0, len(ordered), batch_size):
        batch_ids = ordered[b_start : b_start + batch_size]
        batch_cache: dict[int, dict] | None = shared_preencoded
        if batch_cache is not None:
            raws = []
            lengths = [int(batch_cache[i]["raw_len"]) for i in batch_ids]
        elif use_encode_once:
            batch_cache, batch_enc_s = preencode_frame_ln_trials(
                model,
                val_split,
                batch_ids,
                batch_size=len(batch_ids),
                final_pad_bins=final_pad_bins,
                device=device,
                sync_cuda_timing=sync_cuda_timing,
            )
            encode_time_s += batch_enc_s
            raws = []
            lengths = [int(batch_cache[i]["raw_len"]) for i in batch_ids]
        else:
            raws = [val_split.spikes(i).to(device) for i in batch_ids]
            lengths = [int(r.shape[0]) for r in raws]
        onset_bins = []
        for tid, n in zip(batch_ids, lengths, strict=True):
            if start_at_speech_onset and intervals.get(tid):
                onset_bins.append(min(n, max(0, intervals[tid][0][0] // 20)))
            else:
                onset_bins.append(0)
        states = {i: make_policies(policy_names, hyst_delta=hyst_delta) for i in batch_ids}
        latches = {i: OnsetLatch(onset_no_speech_thresh) for i in batch_ids} if onset_no_speech_thresh is not None else None
        max_steps = max(-(-n // bins_per_chunk) for n in lengths)

        for step in range(1, max_steps + 1):
            active_pos = [
                pos
                for pos, n in enumerate(lengths)
                if (step - 1) * bins_per_chunk < n
                and (min(step * bins_per_chunk, n) > onset_bins[pos] or min(step * bins_per_chunk, n) == n)
            ]
            if not active_pos:
                continue

            # Split non-final vs final so causal models ALWAYS enforce strict_quantum=True on non-final chunks.
            sub_batches = []
            nf_pos = [pos for pos in active_pos if min(step * bins_per_chunk, lengths[pos]) < lengths[pos]]
            fn_pos = [pos for pos in active_pos if min(step * bins_per_chunk, lengths[pos]) == lengths[pos]]
            if nf_pos:
                sub_batches.append((nf_pos, False))
            if fn_pos:
                sub_batches.append((fn_pos, True))

            for sub_pos, is_final in sub_batches:
                sub_ids = [batch_ids[pos] for pos in sub_pos]
                ends = [lengths[pos] if is_final else step * bins_per_chunk for pos in sub_pos]
                if batch_cache is not None:
                    raw_eff_lens = [end + final_pad_bins if is_final else end for end in ends]
                    if neural_capacity is not None:
                        cap = neural_capacity if is_final else neural_capacity // model.chunk_bins * model.chunk_bins
                        eff_lens = [min(n, cap) for n in raw_eff_lens]
                    else:
                        eff_lens = raw_eff_lens
                    valid_frames_scaled = list(eff_lens)
                    if record_emission_windows:
                        for tid, end, p_len in zip(sub_ids, ends, eff_lens, strict=True):
                            stop = min(end, p_len)
                            emission_windows[tid][end * 20] = (0, stop, p_len - stop)
                    if sync_cuda_timing and device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t_enc = time.perf_counter()
                    enc_out = _slice_preencoded_prefixes(model, batch_cache, sub_ids, eff_lens, device)
                    if sync_cuda_timing and device.type == "cuda":
                        torch.cuda.synchronize(device)
                    encode_time_s += time.perf_counter() - t_enc
                else:
                    if causal_overflow_trim:
                        prefixes = []
                        for tid, pos, end in zip(sub_ids, sub_pos, ends, strict=True):
                            start, pad = trims[tid].window(end, final_pad_bins, final=is_final)
                            x = raws[pos][start:end - trims[tid].unencoded_bins]
                            prefixes.append(torch.cat((x, x.new_zeros((pad, x.shape[1])))) if pad else x)
                        valid_frames_scaled = list(map(len, prefixes))
                    elif is_final and final_pad_bins > 0:
                        prefixes = [
                            torch.cat(
                                [raws[pos][:end], raws[pos].new_zeros((final_pad_bins, raws[pos].shape[1]))],
                                dim=0,
                            )
                            for pos, end in zip(sub_pos, ends, strict=True)
                        ]
                        valid_frames_scaled = [end + final_pad_bins for end in ends]
                    else:
                        prefixes = [raws[pos][:end] for pos, end in zip(sub_pos, ends, strict=True)]
                        valid_frames_scaled = [
                            end if model_kind == "causal" else min(enc_capacity, end) for end in ends
                        ]

                    if neural_capacity is not None and not causal_overflow_trim:
                        cap = neural_capacity if is_final else neural_capacity // model.chunk_bins * model.chunk_bins
                        prefixes = [prefix[:cap] for prefix in prefixes]
                        valid_frames_scaled = list(map(len, prefixes))

                    if record_emission_windows:
                        for tid, end, prefix in zip(sub_ids, ends, prefixes, strict=True):
                            trim = trims.get(tid)
                            start = trim.dropped_quanta * QUANTUM_BINS if trim else 0
                            stop = min(end - (trim.unencoded_bins if trim else 0), start + len(prefix))
                            emission_windows[tid][end * 20] = (start, stop, len(prefix) - (stop - start))
                    if sync_cuda_timing and device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t_enc = time.perf_counter()
                    with fd.autocast(device), torch.no_grad():
                        enc_out = encode_prefixes(model, model_kind, prefixes, val_split, sub_ids, final=is_final)
                    if sync_cuda_timing and device.type == "cuda":
                        torch.cuda.synchronize(device)
                    encode_time_s += time.perf_counter() - t_enc
                total_chunk_calls += len(sub_ids)

                t_dec = time.perf_counter()
                policy_decoded: dict[str, tuple] = {}
                active_beam = 1 if beam_on_final_only and not is_final else beam_size
                decode_options = dict(ctc_scorer_mode=ctc_scorer_mode, save_nbest=save_nbest if is_final else 0)
                trim_probs = None
                if causal_overflow_trim and any(trims[tid].first_speech_quantum is None for tid in sub_ids):
                    with fd.autocast(device):
                        trim_probs = model.no_speech_probability(enc_out, prompt)
                    total_decoder_calls += len(sub_ids)
                    for tid, end, prob in zip(sub_ids, ends, trim_probs, strict=True):
                        trims[tid].observe((step - 1) * bins_per_chunk, end, prob)

                unlatched_mask = [False] * len(sub_ids)
                need_probe = latches is not None and any(not latches[tid].latched for tid in sub_ids)

                if dedup_per_trial:
                    trial_decode_cache: dict[tuple[int, tuple[int, ...], bool], tuple] = {}

                    def _run_trial_requests(reqs: list[tuple[int, tuple[int, ...]]], *, need_attn_flag: bool) -> None:
                        nonlocal total_decoder_calls
                        missing = [
                            req for req in dict.fromkeys(reqs) if (req[0], req[1], need_attn_flag) not in trial_decode_cache
                        ]
                        if not missing:
                            return
                        row_sel = [r for r, _ in missing]
                        sub_enc = (
                            enc_out
                            if row_sel == list(range(len(sub_ids)))
                            else _select_encoder_rows(enc_out, row_sel, device)
                        )
                        comm_sel = tuple(c for _, c in missing)
                        vf_sel = [valid_frames_scaled[r] for r in row_sel]
                        decoded = _decode_group(
                            model,
                            model_kind,
                            sub_enc,
                            prompt,
                            comm_sel,
                            max_tokens,
                            is_final=is_final,
                            allow_empty_start=allow_empty_start,
                            need_attn=need_attn_flag,
                            valid_frames_scaled=vf_sel,
                            device=device,
                            beam_size=active_beam, **decode_options,
                            beam_len_pen=beam_len_pen,
                            ctc_beam_weight=ctc_beam_weight,
                            lexicon=lexicon,
                            bpe_lexicon_penalty=bpe_lexicon_penalty,
                            tokenizer=tokenizer,
                        )
                        toks, lps, ended, ns, peaks, mass = decoded[:6]
                        total_decoder_calls += len(missing)
                        for k, (r, c) in enumerate(missing):
                            trial_decode_cache[(r, c, need_attn_flag)] = (
                                toks[k],
                                lps[k],
                                ended[k],
                                ns[k],
                                None if peaks is None else peaks[k],
                                None if mass is None else mass[k],
                                decoded[6][k] if len(decoded) > 6 else None,
                            )

                    non_attn_reqs: list[tuple[int, tuple[int, ...]]] = []
                    if need_probe and trim_probs is None:
                        for local_i, tid in enumerate(sub_ids):
                            if not latches[tid].latched:
                                non_attn_reqs.append((local_i, ()))
                    attn_reqs: list[tuple[int, tuple[int, ...]]] = []
                    for pname in policy_names:
                        target_list = attn_reqs if pname.startswith("alignatt") else non_attn_reqs
                        for local_i, tid in enumerate(sub_ids):
                            target_list.append((local_i, tuple(states[tid][pname].committed_ids)))

                    _run_trial_requests(non_attn_reqs, need_attn_flag=False)
                    if need_probe:
                        for local_i, (tid, end_bins) in enumerate(zip(sub_ids, ends, strict=True)):
                            if latches[tid].latched:
                                unlatched_mask[local_i] = False
                            else:
                                ns_val = (
                                    trim_probs[local_i]
                                    if trim_probs is not None
                                    else trial_decode_cache[(local_i, (), False)][3]
                                )
                                is_open = latches[tid].update(ns_val, end_bins * 20, is_final)
                                unlatched_mask[local_i] = not is_open
                    _run_trial_requests(attn_reqs, need_attn_flag=True)

                    for pname in policy_names:
                        need_attn = pname.startswith("alignatt")
                        entries = [
                            trial_decode_cache[(local_i, tuple(states[tid][pname].committed_ids), need_attn)]
                            for local_i, tid in enumerate(sub_ids)
                        ]
                        policy_decoded[pname] = (
                            [e[0] for e in entries],
                            [e[1] for e in entries],
                            [e[2] for e in entries],
                            [e[3] for e in entries],
                            [e[4] for e in entries] if need_attn else None,
                            [e[5] for e in entries] if need_attn else None,
                            [e[6] for e in entries],
                        )
                else:
                    decode_cache: dict[tuple[tuple[tuple[int, ...], ...], bool], tuple] = {}
                    if need_probe:
                        empty_key = (tuple(() for _ in sub_ids), False)
                        res0 = _decode_group(
                            model,
                            model_kind,
                            enc_out,
                            prompt,
                            empty_key[0],
                            max_tokens,
                            is_final=is_final,
                            allow_empty_start=allow_empty_start,
                            need_attn=False,
                            valid_frames_scaled=valid_frames_scaled,
                            device=device,
                            beam_size=active_beam, **decode_options,
                            beam_len_pen=beam_len_pen, ctc_beam_weight=ctc_beam_weight, lexicon=lexicon,
                            bpe_lexicon_penalty=bpe_lexicon_penalty, tokenizer=tokenizer,
                        )
                        decode_cache[empty_key] = res0
                        total_decoder_calls += len(sub_ids)
                        ns0 = res0[3] if trim_probs is None else trim_probs
                        for local_i, (tid, end_bins) in enumerate(zip(sub_ids, ends, strict=True)):
                            is_open = latches[tid].update(ns0[local_i], end_bins * 20, is_final)
                            unlatched_mask[local_i] = not is_open

                    for pname in policy_names:
                        need_attn = pname.startswith("alignatt")
                        comm_key = tuple(states[tid][pname].committed_ids for tid in sub_ids)
                        cache_key = (comm_key, need_attn)
                        if cache_key not in decode_cache:
                            res = _decode_group(
                                model,
                                model_kind,
                                enc_out,
                                prompt,
                                comm_key,
                                max_tokens,
                                is_final=is_final,
                                allow_empty_start=allow_empty_start,
                                need_attn=need_attn,
                                valid_frames_scaled=valid_frames_scaled,
                                device=device,
                                beam_size=active_beam, **decode_options,
                                beam_len_pen=beam_len_pen, ctc_beam_weight=ctc_beam_weight, lexicon=lexicon,
                                bpe_lexicon_penalty=bpe_lexicon_penalty, tokenizer=tokenizer,
                            )
                            decode_cache[cache_key] = res
                            total_decoder_calls += len(sub_ids)
                        policy_decoded[pname] = decode_cache[cache_key]

                # Batch all hysteresis tail-scoring requests across all TailHystPolicyState policies in one pass.
                hyst_scores: dict[tuple[str, int], tuple[float, float]] = {}
                if not is_final:
                    row_idxs: list[int] = []
                    comm_b: list[list[int]] = []
                    tail_b: list[list[int]] = []
                    stop_b: list[int] = []
                    req_keys: list[tuple[str, int]] = []
                    active_stop = (
                        wait_id
                        if (stop_mode == "nocaptions" and 0 <= wait_id < int(model.whisper.config.vocab_size))
                        else eos_id
                    )
                    max_pos = int(model.whisper.config.max_target_positions)
                    for pname in policy_names:
                        toks_b = policy_decoded[pname][0]
                        for local_i, tid in enumerate(sub_ids):
                            st = states[tid][pname]
                            if not isinstance(st, TailHystPolicyState) or unlatched_mask[local_i]:
                                continue
                            if st.needs_hysteresis_check(tokenizer, toks_b[local_i], is_final):
                                prev_tail, cand_tail = st.hysteresis_tails(toks_b[local_i])
                                cap = max(0, max_pos - len(prompt) - len(st.committed_ids))
                                prev_tail, cand_tail = prev_tail[:cap], cand_tail[:cap]
                                req_keys.append((pname, local_i))
                                row_idxs.extend([local_i, local_i])
                                comm_b.extend([list(st.committed_ids), list(st.committed_ids)])
                                tail_b.extend([prev_tail, cand_tail])
                                stop_b.extend([active_stop, active_stop])
                    if req_keys:
                        t_hs = time.perf_counter()
                        flat_scores = _score_tails(
                            model, model_kind, enc_out, row_idxs, prompt, comm_b, tail_b, stop_b, device
                        )
                        if sync_cuda_timing and device.type == "cuda":
                            torch.cuda.synchronize(device)
                        hyst_score_time_s += time.perf_counter() - t_hs
                        total_hyst_score_pairs += len(req_keys)
                        for idx_k, key in enumerate(req_keys):
                            hyst_scores[key] = (flat_scores[2 * idx_k], flat_scores[2 * idx_k + 1])

                ns_policy_name = "unconstrained" if "unconstrained" in policy_names else policy_names[0]
                for pname in policy_names:
                    toks_b, lps_b, ended_b, ns_b, peaks_b, mass_b = policy_decoded[pname][:6]
                    if is_final and save_nbest:
                        for tid, ranked in zip(sub_ids, policy_decoded[pname][6], strict=True):
                            final_nbest[tid, pname] = [
                                dict(hyp, text=tokenizer.decode(hyp["tokens"], skip_special_tokens=True)) for hyp in ranked
                            ]
                    for local_i, (tid, end_bins) in enumerate(zip(sub_ids, ends, strict=True)):
                        t_ms = end_bins * 20
                        spoken = spoken_words_by_time(intervals.get(tid), t_ms)
                        if (
                            pname == ns_policy_name
                            and not is_final
                            and len(states[tid][pname].committed_ids) == 0
                            and intervals.get(tid)
                        ):
                            first_on = intervals[tid][0][0]
                            is_pre_on = bool(t_ms <= first_on)
                            if is_pre_on:
                                ns_pre_speech.append(float(ns_b[local_i]))
                            else:
                                ns_in_speech.append(float(ns_b[local_i]))
                            if onset_trace_out is not None:
                                onset_trace_out.append(
                                    dict(
                                        trial_id=int(tid),
                                        day=int(val_split.days[tid]),
                                        t_ms=int(t_ms),
                                        first_onset_ms=int(first_on),
                                        is_pre_onset=is_pre_on,
                                        no_speech_prob=float(ns_b[local_i]),
                                    )
                                )

                        suppressed = unlatched_mask[local_i]
                        toks_i = [] if suppressed else toks_b[local_i]
                        lps_i = [] if suppressed else lps_b[local_i]
                        ended_i = False if suppressed else ended_b[local_i]
                        peaks_i = ([] if suppressed else peaks_b[local_i]) if peaks_b is not None else None
                        mass_i = ([] if suppressed else mass_b[local_i]) if mass_b is not None else None
                        prefix_scaled = float(valid_frames_scaled[local_i])

                        st = states[tid][pname]
                        if isinstance(st, TailHystPolicyState):
                            sp, sc = hyst_scores.get((pname, local_i), (None, None))
                            st.step(
                                tokenizer,
                                toks_i,
                                lps_i,
                                t_ms,
                                is_final,
                                score_prev=sp,
                                score_cand=sc,
                                ended=ended_i,
                                spoken_words_so_far=spoken,
                                no_speech_prob=ns_b[local_i],
                            )
                        else:
                            st.step(
                                tokenizer,
                                toks_i,
                                lps_i,
                                t_ms,
                                is_final,
                                ended=ended_i,
                                attn_peaks_bins=peaks_i,
                                attn_valid_mass=mass_i,
                                prefix_bins_scaled=prefix_scaled,
                                spoken_words_so_far=spoken,
                                no_speech_prob=ns_b[local_i],
                            )
                if sync_cuda_timing and device.type == "cuda":
                    torch.cuda.synchronize(device)
                decode_time_s += time.perf_counter() - t_dec

        for tid in batch_ids:
            all_states[tid] = states[tid]

        done = min(b_start + batch_size, len(ordered))
        if done % 80 < batch_size or done == len(ordered):
            elapsed = time.perf_counter() - t0_wall
            print(
                f"[chunk={chunk_ms}ms] {done}/{len(ordered)} trials ({elapsed:.1f}s | "
                f"enc={1000 * encode_time_s / max(1, total_chunk_calls):.2f}ms/chunk)",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    per_policy_rows: dict[str, list[dict]] = {p: [] for p in policy_names}
    for tid in indices:
        ref = val_split.reference(tid)
        day = int(val_split.days[tid])
        dur_ms = int(val_split.offsets[tid + 1] - val_split.offsets[tid]) * 20
        append_text = (
            all_states[tid]["append_only"].events[-1]["display_text"]
            if "append_only" in all_states[tid] and all_states[tid]["append_only"].events
            else None
        )
        for pname in policy_names:
            per_policy_rows[pname].append(
                score_trial_extended(
                    tid,
                    day,
                    ref,
                    dur_ms,
                    intervals.get(tid),
                    all_states[tid][pname],
                    append_text,
                    word_end_margin_ms=word_end_margin_ms,
                )
            )

    if save_nbest:
        for pname, rows in per_policy_rows.items():
            for row in rows:
                row["nbest"] = final_nbest[row["trial_id"], pname]
    if record_emission_windows:
        for pname, rows in per_policy_rows.items():
            for row in rows:
                tid = row["trial_id"]
                times = all_states[tid][pname].traj.stabilized_ms
                row["emission_ms"] = list(times)
                row["emission_windows"] = [emission_windows[tid][ms] for ms in times]
    summary = {
        pname: aggregate_scores_extended(rows, mic_lead_ms=mic_lead_ms)
        for pname, rows in per_policy_rows.items()
    }
    if causal_overflow_trim:
        for rows in per_policy_rows.values():
            for row in rows:
                row["dropped_quanta"] = trims[row["trial_id"]].dropped_quanta
                row["overflow_unencoded_bins"] = trims[row["trial_id"]].unencoded_bins
    timing = dict(
        wall_s=time.perf_counter() - t0_wall,
        encode_s=encode_time_s,
        decode_s=decode_time_s,
        hyst_score_s=hyst_score_time_s,
        total_chunk_calls=total_chunk_calls,
        total_decoder_calls=total_decoder_calls,
        total_hyst_score_pairs=total_hyst_score_pairs,
        mean_encode_ms_per_chunk=1000.0 * encode_time_s / max(1, total_chunk_calls),
        mean_decode_ms_per_call=1000.0 * decode_time_s / max(1, total_decoder_calls),
        no_speech_prob_pre_speech_mean=float(np.mean(ns_pre_speech)) if ns_pre_speech else None,
        no_speech_prob_in_speech_mean=float(np.mean(ns_in_speech)) if ns_in_speech else None,
        no_speech_prob_auroc=compute_auroc(ns_pre_speech, ns_in_speech),
        n_pre_speech_chunks=len(ns_pre_speech),
        n_in_speech_chunks=len(ns_in_speech),
    )
    if causal_overflow_trim:
        timing.update(
            n_trimmed_trials=sum(t.dropped_quanta > 0 for t in trims.values()),
            total_dropped_quanta=sum(t.dropped_quanta for t in trims.values()),
            n_overflow_unencoded_trials=sum(t.unencoded_bins > 0 for t in trims.values()),
            total_overflow_unencoded_bins=sum(t.unencoded_bins for t in trims.values()),
        )

    ref_policy = "unconstrained" if "unconstrained" in per_policy_rows else policy_names[0]
    ranked = sorted(per_policy_rows[ref_policy], key=lambda r: (-r["n_edit_events"], r["trial_id"]))[:15]
    examples = []
    for row in ranked:
        tid = row["trial_id"]
        examples.append(
            dict(
                trial_id=tid,
                day=row["day"],
                ref=row["ref"],
                word_intervals_ms=intervals.get(tid),
                unconstrained_edits=all_states[tid][ref_policy].traj.edit_events,
                finals={p: all_states[tid][p].events[-1]["display_text"] for p in policy_names},
            )
        )
    return summary, timing, per_policy_rows, examples


def historical_lexicon(train, past_days):
    if train.group.name != "/train":
        raise ValueError("Lexicon vocabulary requires the historical training split")
    try:
        import cmudict
    except ImportError:
        from nltk.corpus import cmudict
    vocabulary = {normalize(word) for word in cmudict.words()}
    for idx in train.indices(past_days):
        vocabulary.update(normalize(train.reference(idx)).split())
    return vocabulary


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    fd.split_arguments(p)
    p.add_argument("--all-days", action="store_true", help="Require an all-days checkpoint for validation replay")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--model-kind", choices=("causal", "fettuccine"), default="causal")
    p.add_argument("--alignments", type=Path, default=None, help="Historical alignment cache (<out>.npz/.json)")
    p.add_argument("--phoneme-frames", type=Path, default=None, help="Legacy phoneme_frames dir (optional fallback)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--chunk-ms", default="1280,640,320")
    p.add_argument("--policies", default=None, help="Optional comma-separated subset of policies")
    p.add_argument("--primary-policy", default="la3", help="Pre-registered primary policy for Gate 1 Full pass")
    p.add_argument("--hyst-delta", type=float, default=0.15, help="Hysteresis margin (nats/token) for ar_tail_w*_hyst")
    p.add_argument("--word-end-margin-ms", type=float, default=400.0)
    p.add_argument(
        "--final-flush-pad-ms",
        type=float,
        default=None,
        help="Zero-pad ms appended on final flush & offline check for causal models (default: auto-read from run.json)",
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--allow-empty-start", action="store_true", help="Unmask <EOS>/<|nocaptions|> at step=0 (fettuccine)")
    p.add_argument("--start-at-speech-onset", action="store_true", help="Aligned-start control: skip pre-speech chunks")
    p.add_argument("--onset-no-speech-thresh", type=float, default=None, help="Model no-speech threshold for the onset latch")
    p.add_argument(
        "--calibrate-onset-on-train",
        action="store_true",
        help="Fit --onset-no-speech-thresh strictly on historical train split (zero val leakage)",
    )
    p.add_argument("--calibrate-max-trials", type=int, default=200)
    p.add_argument("--max-trials", type=int, default=0, help="Optional cap for quick smoke tests (0 = all)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--causal-overflow-trim", action="store_true")
    p.add_argument("--overflow-max-enc-bins", type=int, help="Default to the checkpoint neural capacity")
    p.add_argument("--overflow-nsp-thresh", type=float, default=0.95)
    p.add_argument("--overflow-lead-quanta", type=int, default=6)
    p.add_argument("--ctc-scorer-mode", choices=("legacy", "unnorm"), default="legacy")
    p.add_argument("--save-nbest", type=int, default=0, help="Write up to K finished final-flush hypotheses per trial and policy")
    p.add_argument("--beam-size", type=int, default=1)
    p.add_argument(
        "--beam-sizes",
        default=None,
        help="Optional comma-separated beam widths (e.g. 1,3) sharing a single encoded trial cache",
    )
    p.add_argument("--beam-len-pen", type=float, default=0.6)
    p.add_argument("--max-source-positions", type=int, help="Opt in to an extended causal position table, e.g. 2560")
    p.add_argument("--ctc-beam-weight", type=float, default=0.0)
    p.add_argument("--bpe-lexicon-penalty", type=float, default=0.0)
    p.add_argument("--beam-on-final-only", action="store_true")
    p.add_argument("--sync-timing", action="store_true", help="Synchronize CUDA per inner step for component timing")
    return p


def _parse_beam_sizes(args: argparse.Namespace) -> list[int]:
    raw_multi = getattr(args, "beam_sizes", None)
    if raw_multi is None:
        return [int(args.beam_size)]
    if int(args.beam_size) != 1:
        raise ValueError("Specify either --beam-size or --beam-sizes, not both")
    parts = [int(x) for x in str(raw_multi).split(",") if x.strip()]
    if not parts or len(set(parts)) != len(parts) or min(parts) < 1:
        raise ValueError("--beam-sizes must be a comma-separated list of distinct positive integers")
    return parts


def run(args: argparse.Namespace) -> dict:
    if args.split == "test" and not args.allow_test:
        raise ValueError("--split test requires --allow-test")
    if args.alignments is None and args.phoneme_frames is None:
        raise ValueError("Provide --alignments (preferred historical cache) or --phoneme-frames")
    if args.onset_no_speech_thresh is not None and args.calibrate_onset_on_train:
        raise ValueError("Specify at most one of --onset-no-speech-thresh and --calibrate-onset-on-train")

    if args.save_nbest < 0:
        raise ValueError("Expected nonnegative --save-nbest")
    beam_sizes = _parse_beam_sizes(args)
    sync_cuda_timing = bool(getattr(args, "sync_timing", False))
    chunks = [int(x) for x in str(args.chunk_ms).split(",") if x.strip()]
    if not chunks or any(c < 20 or c % 20 for c in chunks):
        raise ValueError("--chunk-ms values must be positive multiples of 20")
    run_info = fd.read_run_info(args.checkpoint_dir)
    run_manifest = run_info.get("manifest") or {}
    all_days = run_manifest.get("future") == []
    if args.all_days and not all_days:
        raise ValueError("--all-days requires an all-days checkpoint")
    if all_days and (args.split != "val" or args.allow_test):
        raise ValueError("All-days replay requires --val-only")
    frame_ln = run_info.get("config", run_info).get("unet_causal_mode") in FRAME_CAUSAL_MODES
    if args.model_kind == "causal" and not frame_ln and any(c % QUANTUM_MS != 0 for c in chunks):
        raise ValueError(f"--model-kind causal requires --chunk-ms to be multiples of {QUANTUM_MS} ms: {chunks}")

    raw_policy_names = tuple(args.policies.split(",")) if args.policies else ALL_POLICY_NAMES
    policies_by_beam: dict[int, tuple[str, ...]] = {}
    for b_sz in beam_sizes:
        b_pols = (
            tuple(p for p in raw_policy_names if not p.startswith("alignatt"))
            if (b_sz > 1 and not args.policies)
            else raw_policy_names
        )
        make_policies(b_pols, hyst_delta=args.hyst_delta)
        if b_sz > 1 and any(p.startswith("alignatt") for p in b_pols):
            raise ValueError("Alignment-head policies require greedy decoding")
        policies_by_beam[b_sz] = b_pols

    policy_names = policies_by_beam[beam_sizes[0]]
    pilots = (
        args.causal_overflow_trim
        or args.save_nbest or args.ctc_scorer_mode != "legacy"
        or any(b != 1 for b in beam_sizes)
        or args.max_source_positions is not None
        or any(bool(set(pols) & set(PILOT_POLICY_NAMES)) for pols in policies_by_beam.values())
    )
    if args.max_source_positions is not None and args.max_source_positions < int(run_info.get("max_source_positions", 2560)):
        raise ValueError("The position-table override can only extend the checkpoint window")
    if pilots and (args.model_kind != "causal" or args.split != "val" or args.allow_test or args.start_at_speech_onset):
        raise ValueError("Pilot evaluation requires causal --val-only from trial start")
    if any(not 0 <= v < math.inf for v in (args.ctc_beam_weight, args.bpe_lexicon_penalty)):
        raise ValueError("Invalid CTC or lexicon weight")
    if (args.ctc_beam_weight or args.bpe_lexicon_penalty) and max(beam_sizes) < 2:
        raise ValueError("Hybrid decoding requires --beam-size >= 2")
    if min(beam_sizes) < 1 or not math.isfinite(args.beam_len_pen) or args.beam_len_pen < 0:
        raise ValueError("Invalid beam size or length penalty")
    if ((args.overflow_max_enc_bins is not None and args.overflow_max_enc_bins < QUANTUM_BINS) or args.overflow_lead_quanta < 0
            or not 0 <= args.overflow_nsp_thresh <= 1):
        raise ValueError("Invalid overflow cap, lead-in length, or no-speech threshold")

    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    if pilots:
        identity = (run_info["dataset"], run_info["in_channels"])
        cutoff = align_mod.HISTORICAL_MAX_DAY.get(identity)
        if (cutoff is None or run_info.get("lookahead_bins") != 0 or
                (not all_days and run_manifest.get("past") != list(range(cutoff + 1)))):
            raise ValueError("Pilot evaluation requires a complete historical zero-lookahead checkpoint")
    if args.model_kind == "causal":
        from bit_experiments import causal_fettuccine_whisper as cw

        window = {} if args.max_source_positions is None else {"max_source_positions": args.max_source_positions}
        model, tokenizer = cw.load_causal_model(args.checkpoint_dir, **window)
        if args.overflow_max_enc_bins is None:
            args.overflow_max_enc_bins = model.neural_capacity or 1488
        ckpt, ckpt_sha = fd.load_checkpoint(args.checkpoint_dir / "BEST.pt")
        if ckpt.get("config") != run_info.get("config"):
            raise ValueError("Causal checkpoint configuration differs from run.json")
        cw.restore(model, ckpt["model"])
    else:
        model, tokenizer = fd.load_model(args.checkpoint_dir)
        ckpt, ckpt_sha = fd.load_checkpoint(args.checkpoint_dir / "BEST.pt")
        fd.restore(model, ckpt["model"])
    model.configure("zero_shot", adapt_augment="off")
    model.to(device).eval()

    checkpoint_manifest = ckpt.get("manifest")
    if pilots or all_days or (checkpoint_manifest or {}).get("future") == []:
        if checkpoint_manifest != run_manifest:
            raise ValueError("Checkpoint manifest differs from the historical run")
    with h5py.File(args.cache, "r") as cache:
        train_split = fd.CacheSplit(cache, "train", allow_test=args.allow_test)
        val_split = fd.CacheSplit(cache, args.split, allow_test=args.allow_test)
        split_manifest = checkpoint_manifest or run_info.get("manifest")
        if pilots or all_days:
            if (train_split.dataset, train_split.in_channels) != (run_info["dataset"], run_info["in_channels"]):
                raise ValueError("Evaluation cache and checkpoint must match the historical run")
        if split_manifest is not None:
            fd.verify_manifest(train_split, val_split, split_manifest)
            past_days = split_manifest["past"]
        else:
            past_days = sorted(val_split.dates)
        lexicon = historical_lexicon(train_split, past_days) if args.bpe_lexicon_penalty else None
        val_split.preload()

        indices = val_split.indices(past_days)
        if args.max_trials > 0:
            indices = indices[: args.max_trials]

        train_intervals: dict[int, list[tuple[int, int]] | None] = {}
        if args.alignments is not None:
            if split_manifest is None:
                raise ValueError("Checkpoint manifest is required to verify historical --alignments")
            loaded, align_meta = align_mod.load_and_verify_alignments(
                args.alignments,
                split_manifest,
                split_objs={"train": train_split, "val": val_split} if args.split == "val" else None,
            )
            intervals = loaded[args.split] if args.split in loaded else {}
            train_intervals = loaded["train"]
        else:
            intervals, align_meta = load_legacy_phoneme_frames_intervals(
                args.phoneme_frames, args.split, val_split, indices
            )
            if args.calibrate_onset_on_train:
                train_intervals, _ = load_legacy_phoneme_frames_intervals(
                    args.phoneme_frames, "train", train_split, train_split.indices(past_days)
                )

        onset_thresh = args.onset_no_speech_thresh
        onset_calibration = None
        if args.calibrate_onset_on_train:
            # Read only the <=calibrate_max_trials calibration trials on demand (avoid preloading 13+ GiB train split).
            onset_calibration = calibrate_onset_on_train_split(
                model,
                args.model_kind,
                tokenizer,
                train_split,
                train_split.indices(past_days),
                train_intervals,
                chunks[0],
                batch_size=args.batch_size,
                max_tokens=args.max_tokens,
                device=device,
                allow_empty_start=args.allow_empty_start,
                max_trials=args.calibrate_max_trials,
            )
            onset_thresh = onset_calibration["threshold"]
            print(f"[onset-cal] {json.dumps(onset_calibration)}", flush=True)

        final_flush_pad_ms = (
            float(args.final_flush_pad_ms)
            if args.final_flush_pad_ms is not None
            else (
                float(run_info.get("settings", {}).get("final_flush_pad_ms", 0.0))
                if args.model_kind == "causal"
                else 0.0
            )
        )
        final_pad_bins = max(0, int(round(final_flush_pad_ms / 20.0))) if args.model_kind == "causal" else 0

        shared_preencoded: dict[int, dict] | None = None
        preencode_wall_s = 0.0
        if _can_encode_once_prefix_slice(model, args.model_kind, causal_overflow_trim=args.causal_overflow_trim):
            shared_preencoded, preencode_wall_s = preencode_frame_ln_trials(
                model,
                val_split,
                indices,
                batch_size=args.batch_size,
                final_pad_bins=final_pad_bins,
                device=device,
                sync_cuda_timing=sync_cuda_timing,
            )

        t_off = time.perf_counter()
        if args.model_kind == "causal":
            off_rows = []
            if shared_preencoded is not None:
                for start in range(0, len(indices), args.batch_size):
                    batch = indices[start : start + args.batch_size]
                    eff_lens = [int(shared_preencoded[i]["encoded_neural_len"]) for i in batch]
                    enc_batch = _slice_preencoded_prefixes(model, shared_preencoded, batch, eff_lens, device)
                    with fd.autocast(device), torch.no_grad():
                        decoded_b = model.streaming_greedy(
                            enc_batch,
                            tokenizer.prefix_tokens,
                            [[] for _ in batch],
                            args.max_tokens,
                            allow_empty_start=True,
                            allow_wait=False,
                            return_attn_peaks=False,
                        )
                    for i, toks in zip(batch, decoded_b.tokens, strict=True):
                        off_rows.append(
                            dict(
                                trial_id=i,
                                ref=val_split.reference(i),
                                hyp=tokenizer.decode(toks, skip_special_tokens=True),
                                day=int(val_split.days[i]),
                            )
                        )
            else:
                for start in range(0, len(indices), args.batch_size):
                    batch = indices[start : start + args.batch_size]
                    batch_spikes = []
                    for i in batch:
                        s = val_split.spikes(i).to(device)
                        if final_pad_bins > 0:
                            s = torch.cat([s, s.new_zeros((final_pad_bins, s.shape[1]))], dim=0)
                        batch_spikes.append(s)
                    with fd.autocast(device), torch.no_grad():
                        decoded = model.greedy(
                            batch_spikes,
                            tokenizer.prefix_tokens,
                            args.max_tokens,
                            allow_empty_start=True,
                            allow_wait=False,
                            **(dict(day_ids=[int(val_split.days[i]) for i in batch])
                               if getattr(model, "day_input", None) is not None else {}),
                        )
                    for i, res in zip(batch, decoded, strict=True):
                        off_rows.append(
                            dict(
                                trial_id=i,
                                ref=val_split.reference(i),
                                hyp=tokenizer.decode(res.tokens, skip_special_tokens=True),
                                day=int(val_split.days[i]),
                            )
                        )
        else:
            off_rows = fd.predictions(model, tokenizer, val_split, indices, args.batch_size, device, args.max_tokens)
        off_metrics = fd.metrics(off_rows)
        off_metrics["wall_s"] = (time.perf_counter() - t_off) + preencode_wall_s
        print(
            f"Offline sanity check ({args.model_kind}): WER={100 * off_metrics['wer']:.2f}% "
            f"CER={100 * off_metrics['cer']:.2f}% ({off_metrics['trials']} trials in {off_metrics['wall_s']:.1f}s)",
            flush=True,
        )

        mic_lead_ms: float | None = None
        if args.alignments is not None:
            mic_cc = (align_meta.get("day25_validation") or {}).get("mic_crosscheck") or {}
            nf_signed = mic_cc.get("median_offset_nonfinal_signed_ms")
            if nf_signed is not None:
                mic_lead_ms = float(-nf_signed)
        else:
            mic_lead_ms = float(NEURAL_TO_MIC_OFFSET_NONFINAL_MS)

        def _make_beam_report(b_sz: int, b_pols: Sequence[str]) -> dict:
            b_pilots = (
                args.causal_overflow_trim
                or b_sz != 1
                or args.max_source_positions is not None
                or bool(set(b_pols) & set(PILOT_POLICY_NAMES))
            )
            rep: dict = dict(
                gate="gate1_causal_streaming",
                model_kind=args.model_kind,
                split=args.split,
                allow_empty_start=bool(args.allow_empty_start or args.model_kind == "causal"),
                start_at_speech_onset=bool(args.start_at_speech_onset),
                onset_no_speech_thresh=onset_thresh,
                onset_calibration=onset_calibration,
                hyst_delta=float(args.hyst_delta),
                word_end_margin_ms=float(args.word_end_margin_ms),
                final_flush_pad_ms=float(final_flush_pad_ms),
                max_tokens=int(args.max_tokens),
                policies=list(b_pols),
                checkpoint_dir=str(args.checkpoint_dir),
                checkpoint_best_sha256=ckpt_sha,
                n_trials=len(indices),
                days=past_days,
                alignment=align_meta,
                offline=off_metrics,
                chunks={},
                kill_gates={},
            )
            if b_pilots:
                rep["config"] = {
                    key: (b_sz if key == "beam_size" else getattr(args, key))
                    for key in (
                        "causal_overflow_trim", "overflow_max_enc_bins", "overflow_nsp_thresh",
                        "overflow_lead_quanta", "beam_size", "beam_len_pen", "beam_on_final_only",
                        "ctc_beam_weight", "bpe_lexicon_penalty",
                    )
                }
            if b_sz == 1 and "config" in rep and (args.ctc_beam_weight or args.bpe_lexicon_penalty):
                rep["config"].update(ctc_beam_weight=0., bpe_lexicon_penalty=0.)
            if args.save_nbest or args.ctc_scorer_mode != "legacy":
                rep.setdefault("config", {}).update(save_nbest=args.save_nbest, ctc_scorer_mode=args.ctc_scorer_mode)
            if args.max_source_positions is not None:
                rep["config"].update(
                    max_source_positions=model.max_source_positions,
                    neural_capacity=model.neural_capacity,
                )
            return rep

        def _evaluate_beam_into(b_sz: int, b_pols: Sequence[str], target_dirs: Sequence[Path]) -> dict:
            for d in target_dirs:
                d.mkdir(parents=True, exist_ok=True)
            rep = _make_beam_report(b_sz, b_pols)
            for ms in chunks:
                onset_trace: list[dict] = []
                summary, timing, per_policy_rows, examples = evaluate_chunk_size(
                    model,
                    args.model_kind,
                    tokenizer,
                    val_split,
                    indices,
                    intervals,
                    ms,
                    batch_size=args.batch_size,
                    max_tokens=args.max_tokens,
                    device=device,
                    policy_names=b_pols,
                    hyst_delta=args.hyst_delta,
                    word_end_margin_ms=args.word_end_margin_ms,
                    allow_empty_start=args.allow_empty_start,
                    start_at_speech_onset=args.start_at_speech_onset,
                    onset_no_speech_thresh=onset_thresh,
                    final_flush_pad_ms=final_flush_pad_ms,
                    mic_lead_ms=mic_lead_ms,
                    onset_trace_out=onset_trace,
                    causal_overflow_trim=args.causal_overflow_trim,
                    overflow_max_enc_bins=args.overflow_max_enc_bins,
                    overflow_nsp_thresh=args.overflow_nsp_thresh,
                    overflow_lead_quanta=args.overflow_lead_quanta,
                    beam_size=b_sz,
                    beam_len_pen=args.beam_len_pen,
                    ctc_beam_weight=args.ctc_beam_weight if b_sz > 1 else 0.,
                    ctc_scorer_mode=args.ctc_scorer_mode, save_nbest=args.save_nbest,
                    bpe_lexicon_penalty=args.bpe_lexicon_penalty if b_sz > 1 else 0.,
                    lexicon=lexicon,
                    beam_on_final_only=args.beam_on_final_only,
                    preencoded=shared_preencoded,
                    sync_cuda_timing=sync_cuda_timing,
                )
                if shared_preencoded is not None:
                    timing["preencode_shared_wall_s"] = float(preencode_wall_s)
                rep["chunks"][str(ms)] = dict(timing=timing, policies=summary)
                rep["kill_gates"] = evaluate_kill_gates(
                    off_metrics,
                    rep["chunks"],
                    start_at_speech_onset=args.start_at_speech_onset,
                    primary_policy=args.primary_policy,
                )
                for out_dir in target_dirs:
                    for pname, rows in per_policy_rows.items():
                        path = out_dir / f"chunk_{ms}_{pname}.jsonl"
                        with path.open("w", encoding="utf-8") as f:
                            for r in rows:
                                f.write(json.dumps(r, allow_nan=False) + "\n")
                    if onset_trace:
                        with (out_dir / f"onset_trace_chunk_{ms}.jsonl").open("w", encoding="utf-8") as f:
                            for r in onset_trace:
                                f.write(json.dumps(r, allow_nan=False) + "\n")
                    fd.write_json(out_dir / f"examples_chunk_{ms}.json", examples)
                    fd.write_json(out_dir / "summary.json", rep)
            return rep

        if len(beam_sizes) == 1:
            report = _evaluate_beam_into(beam_sizes[0], policies_by_beam[beam_sizes[0]], (args.out,))
        else:
            by_beam: dict[str, dict] = {}
            for idx_b, b_sz in enumerate(beam_sizes):
                dirs = (args.out, args.out / f"beam_{b_sz}") if idx_b == 0 else (args.out / f"beam_{b_sz}",)
                by_beam[str(b_sz)] = _evaluate_beam_into(b_sz, policies_by_beam[b_sz], dirs)
            report = dict(by_beam[str(beam_sizes[0])])
            report["beam_sizes"] = list(beam_sizes)
            report["by_beam"] = by_beam
            fd.write_json(args.out / "summary.json", report)

    print("GATE1_STREAMING_EVAL_DONE", flush=True)
    return report


if __name__ == "__main__":
    run(parser().parse_args())
