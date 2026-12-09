"""Chunk-driven conversational decoding and word-level scoring (50 neural bins/s)."""
from dataclasses import dataclass
from itertools import groupby
from typing import Literal

import numpy as np
import torch

from .textmetrics import aligned_indices


def silence_donor_ranges(trials, intervals, min_lead=16):
    """Select pre-speech ranges per day, using trailing ranges only on lead-free days."""
    leads, tails = {}, {}
    for i, day, size in trials:
        words = intervals.get(i)
        if not words:
            continue
        end = min(size, int(words[0][0]) // 20 - 10)
        if end >= min_lead:
            leads.setdefault(day, []).append((i, 0, end))
        else:
            start = int(words[-1][1]) // 20 + 8
            if size - 10 - start >= 16:
                tails.setdefault(day, []).append((i, start, size - 10))
    for day, ranges in tails.items():
        leads.setdefault(day, ranges)
    return leads


@dataclass(frozen=True)
class Observation:
    words: tuple[str, ...]
    confidence: tuple[float, ...]
    committed: int
    stop_token: int | None
    no_speech_prob: float


def validate_quiet_tail(quanta, eos_hold_quanta):
    if quanta < 0 or 0 < quanta < eos_hold_quanta:
        raise ValueError("quiet_tail_quanta must be zero or at least eos_hold_quanta")


class ConversationalRollingController:
    """The backend implements activity(raw), decode(raw, time_bin), and reset()."""

    quantum_bins = 16

    def __init__(self, backend, *, wake_mode="ctc_gated_decoder", w_preroll=144,
                 w_active=1488, ctc_thresh=.35, ctc_min_frames=2, nsp_wake_thresh=.5,
                 false_wake_abort_quanta=4, eos_hold_quanta=5, eos_id=50256, quiet_tail_quanta: int = 0,
                 reviser=None, w_reviser_preroll: int | None = None,
                 reviser_trim_hold: bool = True, w_reviser_max: int = 1500,
                 reviser_min_lead_bins: int = 0, reviser_max_len_delta: int = 2):
        if wake_mode not in ("ctc_gated_decoder", "ctc_or_nsp", "decoder_only"):
            raise ValueError("unknown wake mode")
        if not (32 <= w_preroll < w_active <= 1488 and w_active % 16 == w_preroll % 16 == 0):
            raise ValueError("invalid quantum-aligned window sizes")
        validate_quiet_tail(quiet_tail_quanta, eos_hold_quanta)
        if (not 1 <= ctc_min_frames <= 32 or min(false_wake_abort_quanta, eos_hold_quanta) < 1
                or not 0 <= ctc_thresh <= 1 or not 0 <= nsp_wake_thresh <= 1):
            raise ValueError("invalid gate configuration")
        self.w_reviser_preroll = w_preroll if w_reviser_preroll is None else w_reviser_preroll
        if (self.w_reviser_preroll < 0 or self.w_reviser_preroll % self.quantum_bins
                or w_reviser_max < self.quantum_bins or min(reviser_min_lead_bins, reviser_max_len_delta) < 0):
            raise ValueError("Invalid reviser window or length guard")
        self.reviser = reviser
        self.reviser_trim_hold = reviser_trim_hold
        self.w_reviser_max = w_reviser_max
        self.reviser_min_lead_bins = reviser_min_lead_bins
        self.reviser_max_len_delta = reviser_max_len_delta
        self.reviser_buf = None
        self.reviser_buf_start = 0
        self.active_wake_bin = None
        self.turn_rolled_over = self.reviser_truncated = False
        self.backend = backend
        self.wake_mode = wake_mode
        self.w_preroll, self.w_active = w_preroll, w_active
        self.ctc_thresh, self.ctc_min_frames = ctc_thresh, ctc_min_frames
        self.nsp_wake_thresh = nsp_wake_thresh
        self.quiet_tail_quanta = quiet_tail_quanta
        self.quiet_tail_streak: int = 0
        self.abort_after, self.hold, self.eos_id = false_wake_abort_quanta, eos_hold_quanta, eos_id
        self.state: Literal["IDLE", "SPEAKING"] = "IDLE"
        self.cur_bin = self.turn_floor = self.win_start = 0
        self.buffer = None
        self.turns = []
        self.events = []
        self.display_bins = []
        self.idle_ends = []
        self._reset_segment()
        self.carry = []
        self.overlap_words = ()

    def _reset_segment(self):
        self.backend.reset()
        self.previous = ()
        self.latest = []
        self.empty = self.eos_streak = 0

    def _idle(self, *, endpoint=True):
        self.state = "IDLE"
        self.quiet_tail_streak = 0
        if endpoint:
            self.turn_floor = self.cur_bin
            self.reviser_buf = None
            self.reviser_buf_start = self.cur_bin
        self.active_wake_bin = None
        self.turn_rolled_over = self.reviser_truncated = False
        keep = min(self.cur_bin - self.turn_floor, self.w_preroll)
        self.buffer = self.buffer[-keep:].clone() if keep else None
        self.carry = []
        self.overlap_words = ()
        self._reset_segment()

    @property
    def pending(self):
        return self.carry + self.latest[self._overlap_length():]

    def _overlap_length(self):
        # Only consider carry words observed in the replayed 64 bins. Preserve
        # identical words elsewhere in the turn (e.g. intentional repetition).
        words = []
        for word, _, arrival in self.latest:
            if arrival > self.win_start + 64:
                break
            words.append(word)
        words = tuple(words)
        for n in range(min(len(words), len(self.overlap_words)), 0, -1):
            if words[:n] == self.overlap_words[-n:]:
                return n
        return 0

    def _finalize_turn(self, live_records, *, from_eos_hold: bool, quiet_tail_trim_quanta: int | None = None) -> dict:
        live_words = list(live_records)
        wake = self.cur_bin if self.active_wake_bin is None else self.active_wake_bin
        start = max(self.turn_floor, wake - self.w_reviser_preroll)
        trim_quanta = self.hold - 1 if from_eos_hold else (quiet_tail_trim_quanta or 0)
        trim = trim_quanta * self.quantum_bins if self.reviser_trim_hold else 0
        end = min(self.cur_bin, max(start + self.quantum_bins, self.cur_bin - trim))
        turn = dict(end_bin=self.cur_bin, wake_bin=self.active_wake_bin, from_eos_hold=from_eos_hold,
                    words=live_words, live_words=live_words, revised=False, reviser_called=False,
                    reviser_window=[start, end], reviser_lead_bins=wake - start)
        if self.quiet_tail_quanta:
            if quiet_tail_trim_quanta is not None:
                turn["endpoint_reason"] = "quiet_tail"
            else:
                turn["endpoint_reason"] = "eos_hold" if from_eos_hold else "timeout"
        if self.reviser is None:
            reason = "no_reviser"
        elif not live_words:
            reason = "empty_live"
        elif self.turn_rolled_over:
            reason = "rollover"
        elif self.reviser_truncated or start < self.reviser_buf_start:
            reason = "truncated_buffer"
        elif end - start > self.w_reviser_max:
            reason = "exceeds_max_bins"
        elif wake - start < self.reviser_min_lead_bins:
            reason = "insufficient_lead"
        else:
            assert 0 <= self.turn_floor <= start < end <= self.cur_bin
            clip = self.reviser_buf[start - self.reviser_buf_start:end - self.reviser_buf_start]
            assert len(clip) == end - start
            text = [w for w, _, _ in live_words]
            rev = self.reviser.revise(clip, live_words=text)
            turn["reviser_called"] = True
            if not rev:
                reason = "guard_empty"
            elif ((len(text) <= 2 and len(rev) > len(text))
                  or abs(len(rev) - len(text)) > self.reviser_max_len_delta):
                reason = "guard_length"
            else:
                reason = None
                turn["words"] = [(w, c, self.cur_bin) for w, c in rev]
                turn["revised"] = [w for w, _ in rev] != text
        turn["reviser_fallback_reason"] = reason
        return turn

    def step(self, chunk, *, track_activity=False):
        if len(chunk) != self.quantum_bins:
            raise ValueError("supply one complete 16-bin quantum")
        self.cur_bin += len(chunk)
        if self.reviser is not None:
            history = self.reviser_buf
            self.reviser_buf = (chunk.clone() if history is None
                                else torch.cat((history, chunk))[-self.w_reviser_max:])
            self.reviser_buf_start = self.cur_bin - len(self.reviser_buf)
            if self.active_wake_bin is not None:
                desired = max(self.turn_floor, self.active_wake_bin - self.w_reviser_preroll)
                self.reviser_truncated |= desired < self.reviser_buf_start
        self.buffer = chunk.clone() if self.buffer is None else torch.cat((self.buffer, chunk))
        idle = self.state == "IDLE"
        if idle:
            self.idle_ends.append(self.cur_bin)
            self.buffer = self.buffer[-self.w_preroll:]
        # Save the activity decision on the exact window consumed by this step.
        self.ctc_prob = self.no_speech_prob = None
        self.gate_score = -1.
        self.gate_fired = False
        use_ctc_gate = self.wake_mode != "decoder_only"
        if (use_ctc_gate and (idle or track_activity)) or (self.quiet_tail_quanta and not idle):
            scores = sorted(self.backend.activity(self.buffer)[-32:], reverse=True)
            if len(scores) >= self.ctc_min_frames:
                self.ctc_prob = float(scores[self.ctc_min_frames - 1])
                if use_ctc_gate:
                    self.gate_score = self.ctc_prob
                    self.gate_fired = self.ctc_prob >= self.ctc_thresh
        if idle and self.wake_mode == "ctc_gated_decoder" and not self.gate_fired:
            return
        observation = self.backend.decode(self.buffer, self.cur_bin)
        self.no_speech_prob = observation.no_speech_prob
        if self.wake_mode != "ctc_gated_decoder" and observation.words:
            # Express both thresholds on the CTC decision-margin scale for diagnostics.
            margin = self.nsp_wake_thresh - observation.no_speech_prob
            self.gate_score = max(self.gate_score, self.ctc_thresh + margin)
            self.gate_fired |= margin >= 0
        if idle:
            if not self.gate_fired:
                self._reset_segment()
                return
            self.win_start = self.cur_bin - len(self.buffer)
            self.state = "SPEAKING"
            self.quiet_tail_streak = 0
            self.active_wake_bin = self.cur_bin
            self.turn_rolled_over = self.reviser_truncated = False
            self.events.append(("wake", self.cur_bin))

        if self.quiet_tail_quanta:
            old_display = [w for w, _, _ in self.pending]
        words = observation.words
        # Retain the original arrival time for words surviving a display revision.
        common = 0
        for old, new in zip(self.previous, words):
            if old != new:
                break
            common += 1
        arrivals = {j: self.latest[j][1:] for j in range(common)}
        for i, j in aligned_indices(self.previous[common:], words[common:]):
            if i is not None and j is not None and self.previous[common+i] == words[common+j]:
                arrivals[common+j] = self.latest[common+i][1:]
        self.latest = [(w, *arrivals.get(j, (c, self.cur_bin)))
                       for j, (w, c) in enumerate(zip(words, observation.confidence, strict=True))]
        self.display_bins.extend(self.cur_bin for j in range(self._overlap_length(), len(words))
                                 if j not in arrivals)
        self.empty = 0 if words else self.empty + 1
        words_unchanged = words == self.previous
        is_eos = observation.stop_token == self.eos_id
        stable = bool(words and words_unchanged and is_eos)
        self.eos_streak = self.eos_streak + 1 if stable else 0
        if self.quiet_tail_quanta:
            quiet = (not idle and old_display and old_display == [w for w, _, _ in self.pending]
                     and observation.stop_token is not None
                     and self.ctc_prob is not None and self.ctc_prob < self.ctc_thresh)
            self.quiet_tail_streak = self.quiet_tail_streak + 1 if quiet else 0
        self.previous = words
        eos_endpoint = self.eos_streak >= self.hold
        if eos_endpoint or (self.quiet_tail_quanta and self.quiet_tail_streak >= self.quiet_tail_quanta):
            turn = self._finalize_turn(self.pending, from_eos_hold=eos_endpoint,
                                       quiet_tail_trim_quanta=None if eos_endpoint else self.quiet_tail_quanta - 1)
            self.turns.append(turn)
            self.events.append(("endpoint", self.cur_bin))
            self._idle()
        elif self.empty >= self.abort_after:
            self.events.append(("false_wake", self.cur_bin))
            if self.carry:
                self.turns.append(self._finalize_turn(self.carry, from_eos_hold=False))
                self.events.append(("endpoint", self.cur_bin))
            self._idle(endpoint=bool(self.carry))
        elif len(self.buffer) >= self.w_active:
            self.turn_rolled_over = True
            self.carry.extend(self.latest[self._overlap_length():])
            self.overlap_words = tuple(r[0] for r in self.carry)
            self.buffer = self.buffer[-64:].clone()
            self.win_start = self.cur_bin - len(self.buffer)
            self.events.append(("rollover", self.cur_bin))
            self._reset_segment()
            # Decode just the replayed audio before any new signal arrives.
            overlap = self.backend.decode(self.buffer, self.cur_bin)
            self.latest = [(w, c, self.cur_bin) for w, c in zip(overlap.words, overlap.confidence, strict=True)]
            self.previous = overlap.words
            self.overlap_words = overlap.words[:self._overlap_length()]
            if len(self.latest) > len(self.overlap_words):
                self.quiet_tail_streak = 0
            self.display_bins.extend(self.cur_bin for _ in self.latest[len(self.overlap_words):])


def _ratio(n, d):
    return n / d if d else None


def false_words_per_minute(false_words, silence_sec):
    return _ratio(60 * false_words, silence_sec)


def false_wakes_per_minute(false_wakes, silence_sec):
    return _ratio(60 * false_wakes, silence_sec)


def confidence_metrics(samples, reference_words=None):
    """Confidence and exact-match indicator for each emitted word. Deletions have no score."""
    samples = sorted(samples)
    errors = sum(not ok for _, ok in samples)
    correct = len(samples) - errors
    higher_correct = correct
    pairs = 0.
    for _, group in groupby(samples, key=lambda x: x[0]):
        group = list(group)
        hits = sum(ok for _, ok in group)
        higher_correct -= hits
        pairs += (len(group) - hits) * (higher_correct + .5 * hits)
    curve = []
    for threshold in (.40, .50, .65, .75, .85):
        above = [ok for c, ok in samples if c >= threshold]
        curve.append(dict(threshold=threshold, retained=len(above), coverage=_ratio(len(above), len(samples)),
                          emitted_word_coverage=_ratio(len(above), len(samples)),
                          reference_normalized_coverage=_ratio(sum(above), reference_words),
                          accuracy=_ratio(sum(above), len(above)), error_rate=_ratio(len(above)-sum(above), len(above))))
    low = [ok for c, ok in samples if c < .75]
    low_errors = len(low) - sum(low)
    return dict(n_words=len(samples), errors=errors, auroc=_ratio(pairs, correct * errors),
                high_accuracy=curve[3]["accuracy"], high_error_rate=curve[3]["error_rate"],
                low_accuracy=_ratio(sum(low), len(low)), low_error_rate=_ratio(low_errors, len(low)),
                fraction_errors_caught=_ratio(low_errors, errors), abstention_curve=curve)


def score_stream(references, records):
    """Partition the minimum-edit stream alignment by reference turn (insertions attach left)."""
    ref = [w for words in references for w in words]
    owners = [k for k, words in enumerate(references) for _ in words]
    hyp = [r[0] for r in records]
    turns = [dict(edits=0, words=len(words)) for words in references]
    samples, matches, error_times = [], [], []
    owner = 0
    for i, j in aligned_indices(ref, hyp):
        if i is not None:
            owner = owners[i]
        ok = i is not None and j is not None and ref[i] == hyp[j]
        if j is not None:
            samples.append((records[j][1], ok))
            if not ok:
                error_times.append(records[j][2])
        if ok:
            matches.append(i)
        elif turns:
            turns[owner]["edits"] += 1
    return turns, samples, matches, error_times


def endpoint_metrics(rows):
    lags = [r["lag_ms"] for r in rows if r.get("lag_ms") is not None]
    known = [r["premature"] for r in rows if r.get("premature") is not None]
    return dict(premature_cut_rate=_ratio(sum(known), len(known)),
                timeout_rate=_ratio(sum(r["timeout"] for r in rows), len(rows)),
                finalize_lag_p50_ms=float(np.percentile(lags, 50)) if lags else None,
                finalize_lag_p90_ms=float(np.percentile(lags, 90)) if lags else None)
