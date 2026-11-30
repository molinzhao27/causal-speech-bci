"""Prefix-causal Stage-2 simulation. Clocks measure neural acquisition time in ms.

Each nonterminal chunk permits a fixed number of new token slots. At the
end-of-utterance signal both arms may finish up to the common token cap.
An EOS on a partial prefix ends the current draft only. Neural encoder states
and decoder KV caches are never reused across different input prefixes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .textmetrics import aligned_indices, char_errors, normalize


@dataclass(frozen=True)
class Draft:
    ids: tuple = ()
    logprobs: tuple = ()
    ended: bool = False


class Stage2Stream:
    def __init__(self, checkpoint, trial_id=0):
        self.ck = checkpoint
        self.diffusion = checkpoint.diffusion
        if checkpoint.smoothing:
            from .temporal_smoothing import phase_of
            # Offline random phase uses the transcript and final length. A stable pre-stream
            # trial ID samples the same phase distribution without either future input.
            self.phase = phase_of(checkpoint.smoothing, checkpoint.seed, f"stream-trial-{trial_id}")

    @torch.inference_mode()
    def encode(self, raw, day):
        if self.ck.smoothing:
            from .temporal_smoothing import smooth, window_bins
            e = self.ck.smoothing
            raw = smooth(raw, window_bins(e), self.phase, e["filter"], e["hold"])
        inputs = self.ck.inputs(raw, day)
        model = self.ck.model
        with self.ck.autocast():
            spikes, text, mask, _ = model.prepare_embeds(inputs["input_ids"], inputs["spikes"], inputs["spikes_mask"],
                                                         inputs["spikes_timestamp"], inputs["dataset_name"], inputs["day_idx"])
            split = int(inputs["input_split"].item())
            prefix = torch.cat([text[0, :split], spikes[0, mask[0].bool()].to(text.dtype), text[0, split:]])
            if self.diffusion:
                prefix = model._align(prefix)
            return prefix.to(model.llm.dtype)

    @torch.inference_mode()
    def decode(self, prefix, previous, locked, budget, threshold):
        """Generate a continuation conditioned on the *actual* locked token embeddings."""
        model = self.ck.model
        ids, lp = previous.ids[:locked], previous.logprobs[:locked]
        if locked >= budget:
            return Draft(ids, lp, previous.ended and locked == len(previous.ids))
        with self.ck.autocast():
            if ids:
                token_ids = torch.tensor(ids, device=prefix.device)
                prefix = torch.cat([prefix, model.llm.get_input_embeddings()(token_ids).to(prefix.dtype)])
            if self.diffusion:
                warm = []
                if threshold is not None:
                    warm = [(tok, logp) if math.exp(logp) >= threshold else None
                            for tok, logp in zip(previous.ids[locked:], previous.logprobs[locked:], strict=True)]
                saved = model.commit_logprobs
                model.commit_logprobs = []
                try:
                    with model._layout(training=False):
                        new = model._denoise(prefix, budget - locked, False, 1., 1., self.ck.eos, warm_start=warm)
                    logs = model.commit_logprobs[-1]["logprobs"]
                finally:
                    model.commit_logprobs = saved
            else:
                mask = torch.ones((1, len(prefix)), dtype=torch.long, device=prefix.device)
                new = model.llm.generate(inputs_embeds=prefix[None], attention_mask=mask, do_sample=False,
                                         max_new_tokens=budget - locked, eos_token_id=self.ck.eos,
                                         pad_token_id=self.ck.tok.vocab_size)[0].tolist()
                logs = ()
        ended = self.ck.eos in new
        stop = new.index(self.ck.eos) if ended else len(new)
        return Draft(ids + tuple(new[:stop]), lp + tuple(logs[:stop]), ended)

    def text(self, ids):
        return self.ck.tok.decode(list(ids), skip_special_tokens=True)


@dataclass
class Trajectory:
    """Track births and replacements of displayed token/word occurrences by edit alignment."""
    values: tuple = ()
    times: list = field(default_factory=list)
    emitted: int = 0
    revised: int = 0
    first_ms: int | None = None

    def update(self, values, time):
        values = tuple(values)
        times = []
        for i, j in aligned_indices(self.values, values):
            if i is not None and j is not None and self.values[i] == values[j]:
                times.append(self.times[i])
            else:
                self.revised += int(i is not None)
                if j is not None:
                    times.append(time)
                    self.emitted += 1
        if values and self.first_ms is None:
            self.first_ms = time
        self.values, self.times = values, times


@dataclass
class Policy:
    """The active suffix is explicit. AR commits after lag consecutive unchanged chunk transitions."""
    window: int | None = None
    lag: int = 0
    locked: int = 0
    draft: Draft = field(default_factory=Draft)
    ages: list = field(default_factory=list)
    words: Trajectory = field(default_factory=Trajectory)
    tokens: Trajectory = field(default_factory=Trajectory)
    events: list = field(default_factory=list)

    def advance(self, decoder, prefix, budget, threshold, time, final):
        draft = decoder.decode(prefix, self.draft, self.locked, budget, threshold)
        if draft.ids[:self.locked] != self.draft.ids[:self.locked] or len(draft.ids) > budget:
            raise ValueError("decoder violated committed prefix or token budget")
        if self.window is None:
            self.ages = [self.ages[i] + 1 if i < len(self.ages) and tok == self.draft.ids[i] else 0
                         for i, tok in enumerate(draft.ids)]
            while self.locked < len(draft.ids) and self.ages[self.locked] >= self.lag:
                self.locked += 1
        else:
            self.locked = max(self.locked, len(draft.ids) - self.window)
        if final:
            self.locked = len(draft.ids)
        self.draft = draft
        text = decoder.text(draft.ids)
        words = normalize(text).split()
        # A capped BPE draft can end in a partial word. Wait for a boundary, EOS or end signal.
        if not (draft.ended or final) and text and (text[-1].isalpha() or text[-1] in "'-"):
            words = words[:-1]
        self.tokens.update(draft.ids, time)
        self.words.update(words, time)
        self.events.append(dict(time_ms=time, ids=draft.ids, text=text, displayed_words=words,
                                committed_tokens=self.locked, eos=draft.ended))


def stream_trial(decoder, raw, day, chunk_ms, policies, *, tokens_per_chunk=2, max_tokens=25, remask_thresh=None):
    """Only raw[:end] reaches encode, including on the final, possibly shorter chunk.

    All policies see identical encoder states. The append-only counterfactual
    is a separate causal decode, locking every previously emitted lexical token.
    """
    if (not len(raw) or chunk_ms < 20 or chunk_ms % 20 or min(tokens_per_chunk, max_tokens) < 1
            or (remask_thresh is not None and not 0 <= remask_thresh <= 1)):
        raise ValueError("invalid trial length, chunk, token budget or remask threshold")
    bins = chunk_ms // 20
    all_policies = {"first_draft_without_revision": Policy(window=0), **policies}
    for step, start in enumerate(range(0, len(raw), bins), 1):
        end = min(start + bins, len(raw))
        final = end == len(raw)
        arrived = raw[:end]
        state = decoder.encode(arrived.clone() if torch.is_tensor(arrived) else arrived.copy(), day)
        budget = max_tokens if final else min(max_tokens, step * tokens_per_chunk)
        for policy in all_policies.values():
            policy.advance(decoder, state, budget, remask_thresh, end * 20, final)
    return all_policies


def _error_slots(ref, hyp):
    """One error slot per reference word plus insertion counts at its surrounding gaps."""
    words = normalize(ref).split()
    decoded = normalize(hyp).split()
    slots = [0] * (2 * len(words) + 1)
    gap = 0
    for i, j in aligned_indices(words, decoded):
        if i is None:
            slots[2 * gap] += 1
        else:
            slots[2 * i + 1] = int(j is None or words[i] != decoded[j])
            gap = i + 1
    return slots


def trial_metrics(trial_id, ref, first, final):
    before, after = (_error_slots(ref, p.events[-1]["text"]) for p in (first, final))
    changes = [a - b for a, b in zip(before, after, strict=True)]
    hyp = final.events[-1]["text"]
    ce, chars = char_errors(ref, hyp)
    return dict(trial_id=trial_id, ref=ref, hyp=hyp, first_draft_without_revision=first.events[-1]["text"],
                ref_words=len(normalize(ref).split()), word_edits=sum(after), first_word_edits=sum(before),
                rescues=sum(max(0, d) for d in changes), regressions=sum(max(0, -d) for d in changes),
                char_edits=ce, ref_chars=chars, ttfw_ms=final.words.first_ms, word_emission_ms=final.words.times,
                word_emissions=final.words.emitted, word_revisions=final.words.revised,
                token_emissions=final.tokens.emitted, token_revisions=final.tokens.revised)


def aggregate(rows):
    """Acquisition-clock latencies exclude compute. Word latency is from utterance onset to
    the surviving emission of each final word. T15 supplies no word-onset annotations.
    Revision rates count replaced/deleted displayed versions over all versions emitted.
    """
    def total(k):
        return sum(r[k] for r in rows)
    def ratio(n, d):
        return n / d if d else None
    first = [r["ttfw_ms"] for r in rows if r["ttfw_ms"] is not None]
    times = [ms for r in rows for ms in r["word_emission_ms"]]
    return dict(n=len(rows), final_wer=ratio(total("word_edits"), total("ref_words")),
                final_cer=ratio(total("char_edits"), total("ref_chars")),
                first_draft_wer=ratio(total("first_word_edits"), total("ref_words")),
                net_revision_gain_pp=ratio(100 * (total("first_word_edits") - total("word_edits")), total("ref_words")),
                rescues=total("rescues"), regressions=total("regressions"),
                mean_ttfw_ms=ratio(sum(first), len(first)), trials_with_words=len(first),
                mean_word_emission_latency_ms=ratio(sum(times), len(times)),
                word_revision_rate=ratio(total("word_revisions"), total("word_emissions")),
                token_revision_rate=ratio(total("token_revisions"), total("token_emissions")))
