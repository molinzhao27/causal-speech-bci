"""End-of-turn Whisper search and rescoring. All paths exclude the prompt and EOS.

The decoder uses the probability simplex of emittable tokens. Beam ranks (which
may carry a length penalty) and raw EOS-inclusive likelihoods are separate.
Nothing in this module needs a reference transcript or a saved alignment.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

from . import causal_fettuccine_whisper as cw
from . import fettuccine_data as fd
from .textmetrics import aligned_indices, normalize

MAX_TOKENS = 48
FLUSH_BINS = 24
BACKGROUND_BINS = 64
OFFLINE_AUX_BINS = 1500
TokenPath = tuple[int, ...]


def tokenizer_key(tokenizer) -> tuple:
    """Check the complete BPE mapping as well as control tokens before fusion."""
    vocabulary = sorted(tokenizer.get_vocab().items(), key=lambda x: x[0])
    digest = hashlib.sha256(repr(vocabulary).encode()).hexdigest()
    return (digest, tuple(tokenizer.prefix_tokens), int(tokenizer.eos_token_id))


def retokenize(tokenizer, text: str) -> TokenPath:
    """Cross-vocabulary scores are only meaningful for round-trippable texts."""
    text = normalize(text)
    tokens = tuple(tokenizer.encode(text, add_special_tokens=False))
    if normalize(tokenizer.decode(list(tokens), skip_special_tokens=True)) != text:
        raise ValueError(f"Whisper text round trip failed for {text!r}")
    return tokens


@dataclass(frozen=True)
class BeamPath:
    tokens: TokenPath
    logprob: float
    rank: float
    complete: bool = True


class ProjectedDecoder:
    """Cache one view's projected cross-attention KV and broadcast across paths."""

    @torch.no_grad()
    def __init__(self, model, hidden: torch.Tensor, *, vocab_key=None):
        if hidden.ndim != 3 or hidden.size(0) != 1 or hidden.size(1) == 0:
            raise ValueError("Expected one nonempty unpadded encoder view")
        self.hidden = hidden
        self.whisper = model.whisper
        self.decoder = self.whisper.model.decoder
        self.eos = int(self.whisper.config.eos_token_id)
        self.vocab_key = vocab_key
        gen = self.whisper.generation_config
        self.forbidden = sorted({int(t) for t in gen.suppress_tokens or () if 0 <= t <= self.eos})
        self.initial = sorted({int(t) for t in gen.begin_suppress_tokens or () if 0 <= t <= self.eos})
        if self.eos in self.forbidden or len(set(self.forbidden + self.initial)) > self.eos:
            raise ValueError("Generation constraints prevent a valid completion")
        self.cross = DynamicCache()
        for i, layer in enumerate(self.decoder.layers):
            attn = layer.encoder_attn
            shape = (1, hidden.shape[1], attn.num_heads, attn.head_dim)
            k = attn.k_proj(hidden).reshape(shape).transpose(1, 2).contiguous()
            v = attn.v_proj(hidden).reshape(shape).transpose(1, 2).contiguous()
            self.cross.update(k, v, i)

    @classmethod
    def from_encoder(cls, model, encoder, row=0, *, vocab_key=None):
        lengths = getattr(encoder, "valid_lengths_cpu", None)
        if lengths is None:
            lengths = getattr(encoder, "valid_lengths", None)
        end = None if lengths is None else int(lengths[row])
        return cls(model, encoder.last_hidden_state[row : row + 1, :end], vocab_key=vocab_key)

    @classmethod
    @torch.no_grad()
    def silence(cls, model, *, day=0, vocab_key=None):
        """Each checkpoint supplies its own 64-zero-bin state, with no flush."""
        x = next(model.parameters()).new_zeros((BACKGROUND_BINS, model.in_channels))
        opts = fd.day_options(model, [day])
        if isinstance(model, cw.CausalFettuccineWhisper):
            opts.update(apply_jitter=False)
        return cls.from_encoder(model, model.encode([x], **opts), vocab_key=vocab_key)

    def _allowed_log_softmax(self, logits, *, step1=False):
        allowed = logits[..., : self.eos + 1].float().clone()
        if self.forbidden:
            allowed[..., self.forbidden] = -torch.inf
        if step1 and self.initial:
            # A forced batch includes all steps. Restrict only position zero.
            first = allowed[:, 0] if allowed.ndim == 3 else allowed
            first[..., self.initial] = -torch.inf
        return allowed.log_softmax(-1)

    def decode(self, ids, self_cache):
        cache = EncoderDecoderCache(self_cache, self.cross)
        return self.decoder(
            input_ids=ids,
            encoder_hidden_states=self.hidden.expand(len(ids), -1, -1),
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        ).last_hidden_state

    def next_logprobs(self, ids, self_cache, *, step1=False):
        state = self.decode(ids, self_cache)
        return self._allowed_log_softmax(self.whisper.proj_out(state[:, -1]), step1=step1)

    @torch.no_grad()
    def sequence_scores(self, paths: Sequence[TokenPath], prompt, *, batch_size=16) -> list[float]:
        """Sum raw allowed log P over lexical IDs and one EOS, excluding all padding."""
        if not prompt or batch_size < 1:
            raise ValueError("Need a nonempty prompt and a positive batch size")
        if any(len(prompt) + len(p) > self.whisper.config.max_target_positions for p in paths):
            raise ValueError("Forced path including EOS exceeds decoder capacity")
        if any(t < 0 or t >= self.eos for p in paths for t in p):
            raise ValueError("Paths must be lexical IDs without EOS, prompt or control tokens")
        sums = []
        for start in range(0, len(paths), batch_size):
            batch = paths[start : start + batch_size]
            size = max(map(len, batch))
            inp = [list(prompt) + list(p) + [self.eos] * (size - len(p)) for p in batch]
            ids = torch.tensor(inp, dtype=torch.long, device=self.hidden.device)
            state = self.decode(ids, DynamicCache())[:, len(prompt) - 1 :]
            labels = torch.tensor([list(p) + [self.eos] + [-100] * (size - len(p)) for p in batch], device=ids.device)
            logp = self._allowed_log_softmax(self.whisper.proj_out(state), step1=True)
            scores = logp.gather(-1, labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
            sums.append(scores.masked_fill(labels.eq(-100), 0.0).sum(-1))
        return torch.cat(sums).tolist() if sums else []

    def beam(self, prompt, width=32, *, max_tokens=MAX_TOKENS, length_penalty=0.2):
        return ensemble_beam([self], [1.0], prompt, width=width, max_tokens=max_tokens, length_penalty=length_penalty)


@torch.no_grad()
def ensemble_beam(
    decoders, weights, prompt, *, width=32, max_tokens=MAX_TOKENS, length_penalty=0.2, background=None, gamma_step=0.0
) -> list[BeamPath]:
    """Fuse allowed log probabilities on the same prefix *before* top-k pruning.

    Retain separate live and finished beams. The upper bound for early stopping
    requires nonpositive increments, so it is disabled for background subtraction.
    Width one follows greedy's actual stop decision, including unfinished tails.
    """
    if (
        not prompt
        or not decoders
        or len(weights) != len(decoders)
        or width < 1
        or not 0 <= length_penalty < math.inf
        or not 0 <= gamma_step < math.inf
        or any(not 0 <= w < math.inf for w in weights)
        or not any(weights)
        or (gamma_step and background is None)
    ):
        raise ValueError("Invalid beam, prompt, weights or background")
    terms = [(d, float(w)) for d, w in zip(decoders, weights, strict=True) if w]
    if gamma_step:
        terms.append((background, -float(gamma_step)))
    first = terms[0][0]
    device, eos = first.hidden.device, first.eos
    limit = int(max_tokens)
    for d, _ in terms:
        if (
            d.eos != eos
            or d.whisper.config.vocab_size != first.whisper.config.vocab_size
            or d.vocab_key != first.vocab_key
            or d.hidden.device != device
            or d.forbidden != first.forbidden
            or d.initial != first.initial
            or (d.vocab_key is not None and tuple(prompt) != d.vocab_key[1])
        ):
            raise ValueError("Step fusion requires identical tokenizer, prompt, device and allowed vocabulary")
        limit = min(limit, int(d.whisper.config.max_target_positions) - len(prompt) + 1)
    if limit < 1:
        raise ValueError("Token budget must permit EOS")

    caches = [DynamicCache() for _ in terms]
    live = [()]
    totals = torch.zeros(1, device=device, dtype=torch.float64)
    ids = torch.tensor([list(prompt)], dtype=torch.long, device=device)
    finished = []
    for step in range(1, limit + 1):
        pooled = None
        for (view, w), cache in zip(terms, caches, strict=True):
            lp = view.next_logprobs(ids, cache, step1=(step == 1))
            if w < 0:
                # Do not subtract -inf from a suppressed -inf.
                lp = lp.masked_fill(~torch.isfinite(lp), 0.0)
            if pooled is None:
                pooled = lp.mul(w)
            else:
                pooled.add_(lp, alpha=w)
        if width == 1:
            token = int(pooled[0].argmax())
            totals += pooled[0, token]
            if token == eos or step == limit:
                raw = float(totals[0])
                path = live[0] if token == eos else live[0] + (token,)
                return [BeamPath(path, raw, raw / step**length_penalty, token == eos)]
            live = [live[0] + (token,)]
            ids = ids.new_tensor([[token]])
            continue

        stops = (totals + pooled[:, eos]).tolist()
        finished.extend(
            BeamPath(p, v, v / step**length_penalty) for p, v in zip(live, stops, strict=True) if math.isfinite(v)
        )
        finished.sort(key=lambda p: -p.rank)
        del finished[width:]
        if step == limit:
            break
        # Two-stage top-k bounds the fp64 work to width^2 prefix extensions.
        values, tokens = pooled[:, :eos].topk(min(width, eos), dim=1)
        extension = values + totals[:, None]
        values, flat = extension.flatten().topk(min(width, extension.numel()))
        best = float(values[0])
        if not math.isfinite(best) or (
            not gamma_step and len(finished) == width and best / limit**length_penalty <= finished[-1].rank
        ):
            break
        if not math.isfinite(float(values[-1])):
            keep = torch.isfinite(values)
            flat, values = flat[keep], values[keep]
        parents = flat // tokens.size(1)
        ids = tokens.flatten().index_select(0, flat)[:, None]
        live = [live[parent] + (tok,) for parent, tok in torch.stack((parents, ids[:, 0]), 1).tolist()]
        totals = values
        for cache in caches:
            cache.reorder_cache(parents)
    if not finished:
        raise ValueError("Beam produced no finite EOS-finished path")
    return finished


@dataclass(frozen=True)
class PooledText:
    text: str
    acoustic: float
    best: int
    paths: tuple[int, ...]


def pool_paths(
    paths, texts, order, scores: Mapping[str, Sequence[float]], weights: Mapping[str, float]
) -> list[PooledText]:
    """Deduplicate globally, blend each exact BPE path, then marginalize spellings.

    The index of the winning path also selects *all* its background terms.
    Insertion order is the Wave 4 first-occurrence tie break.
    """
    seen, groups = set(), {}
    for idx in order:
        path = tuple(paths[idx])
        if path in seen:
            continue
        seen.add(path)
        text = normalize(texts[idx])
        if not text:
            continue
        value = sum(w * scores[name][idx] for name, w in weights.items() if w)
        if not math.isfinite(value):
            raise ValueError("Nonfinite forced score for an admitted path")
        groups.setdefault(text, []).append((idx, value))
    out = []
    for text, entries in groups.items():
        best, peak = max(entries, key=lambda pair: pair[1])
        marginal = peak + math.log(sum(math.exp(v - peak) for _, v in entries))
        out.append(PooledText(text, marginal, best, tuple(i for i, _ in entries)))
    return out


def ctc_targets(texts, classes):
    if classes == 28:
        return [cw.encode_ctc_text(text) for text in texts]
    if classes == 41:
        encode = fd.phoneme_ctc_encoder()
        targets = [encode(normalize(text)) for text in texts]
        if any(not ids or ids[-1] != 40 for ids in targets):
            raise ValueError("Expected utterance-final SIL=40")
        return targets
    raise ValueError("Expected char28 or phoneme41 posteriors")


def ctc_log_scores(logp, targets, *, batch_size=128):
    """Exact CTC marginal minus all-blank likelihood per target unit.

    A length-zero target is the all-blank path and gets a zero difference.
    Impossible targets keep -inf. Never turn them into perfect paths via zero_infinity.
    """
    if logp.ndim != 2 or not len(logp) or batch_size < 1:
        raise ValueError("Expected [frames, classes] log probabilities and a positive batch size")
    if any(not 0 < token < logp.shape[1] for ids in targets for token in ids):
        raise ValueError("CTC targets cannot contain blank or out-of-vocabulary units")
    if logp.dtype not in (torch.float32, torch.float64):
        logp = logp.float()
    blank = logp[:, 0].sum()
    result = []
    for start in range(0, len(targets), batch_size):
        chunk = targets[start : start + batch_size]
        lengths = [len(ids) for ids in chunk]
        labels = torch.tensor([t for ids in chunk for t in ids], device=logp.device, dtype=torch.long)
        lp = logp[:, None].expand(-1, len(chunk), -1)
        raw = -F.ctc_loss(lp, labels, [len(logp)] * len(chunk), lengths, blank=0, reduction="none", zero_infinity=False)
        units = torch.tensor(lengths, device=logp.device)
        result.append(torch.where(units > 0, (raw - blank) / units.clamp_min(1), 0.0))
    return torch.cat(result).tolist() if result else []


def sirloin_ctc(model, encoder, *, row=0):
    """Sinks precede final-layer char states. The intermediate tap already removed them."""
    sinks = model.prefix_sink_bins
    end = encoder.valid_lengths_cpu[row]
    depth = len(model.whisper.model.encoder.layers)
    tap = model.inter_ctc_layer
    if (model.ctc_tap != "encoder" or model.inter_ctc_head is None
            or not 0 < tap <= depth or getattr(encoder, "inter_hidden", None) is None):
        raise ValueError("Expected SIRLOIN encoder char and intermediate phoneme heads")
    char = model.ctc_head(encoder.last_hidden_state[row, sinks:end])
    phone = model.inter_ctc_head(encoder.inter_hidden[row, : end - sinks])
    if char.shape != (end - sinks, 28) or phone.shape != (end - sinks, 41):
        raise ValueError("Unexpected SIRLOIN CTC geometry")
    # Preserve the legacy final-head label for reduced-depth Small test fixtures.
    final = depth if depth > tap else 2 * tap
    return {f"L{final}": char.float().log_softmax(-1), f"L{tap}": phone.float().log_softmax(-1)}


def offline_ctc(model, features, raw_bins, *, row=0):
    """Score only the archived Small.en adapter's native, unflushed CTC frames."""
    length = min(raw_bins, features.shape[1], OFFLINE_AUX_BINS)
    if length < 1:
        raise ValueError("Expected at least one unflushed adapter frame")
    out = model.aux_ctc(features[row, :length])
    if out.shape != (length, 41):
        raise ValueError("Expected an offline phoneme41 head")
    return out.float().log_softmax(-1)


def ctc_viterbi(logp, target) -> list[tuple[int, int]]:
    """Return the half-open occupied frame interval for each candidate unit."""
    lp = logp.detach().cpu().double().numpy() if torch.is_tensor(logp) else np.asarray(logp)
    if lp.ndim != 2 or not len(lp) or any(not 0 < t < lp.shape[1] for t in target):
        raise ValueError("Invalid CTC alignment input")
    if not target:
        return []
    states = np.zeros(2 * len(target) + 1, np.int64)
    states[1::2] = target
    skip = np.flatnonzero((states[2:] != states[:-2]) & (states[2:] != 0)) + 2
    prev = np.full(len(states), -np.inf)
    prev[0] = 0
    back = np.empty((len(lp), len(states)), np.int8)
    moves = np.full((3, len(states)), -np.inf)
    for t, frame in enumerate(lp):
        moves[0] = prev
        moves[1, 1:] = prev[:-1]
        moves[2, skip] = prev[skip - 2]
        back[t] = moves.argmax(axis=0)
        prev = moves.max(axis=0) + frame[states]
    pos = len(states) - 2 + int(prev[-1] > prev[-2])
    if not np.isfinite(prev[pos]):
        raise ValueError("Candidate has no CTC alignment")
    path = np.empty(len(lp), dtype=np.int32)
    for t in reversed(range(len(lp))):
        path[t] = pos
        pos -= int(back[t, pos])
    return [
        (int(np.searchsorted(path, i)), int(np.searchsorted(path, i, side="right"))) for i in range(1, len(states), 2)
    ]


def differing_word_masks(logp, text_a, text_b, *, raw_bins, seed, padding=4):
    """Align *both candidate strings* and draw an equal-length random control.

    Use the union of changed words' occupied char frames. A deletion only
    contributes frames from the candidate containing the word.
    """
    if logp.shape[1] != 28 or not 0 < raw_bins <= len(logp) or padding < 0:
        raise ValueError("Expected char28 posteriors covering the unflushed recording")
    a, b = normalize(text_a).split(), normalize(text_b).split()
    diff = [(i, j) for i, j in aligned_indices(a, b) if i is None or j is None or a[i] != b[j]]
    mask = np.zeros(raw_bins, dtype=bool)
    for side, words in enumerate((a, b)):
        ids, owners = cw.encode_ctc_words(" ".join(words))
        spans = ctc_viterbi(logp, ids)
        for index in {pair[side] for pair in diff} - {None}:
            frames = [span for owner, span in zip(owners, spans, strict=True) if owner == index]
            if frames:
                left, right = frames[0][0], frames[-1][1]
                mask[max(0, left - padding) : min(raw_bins, right + padding)] = True
    # A circular shift preserves the lengths and spacing of all mask runs.
    rng = np.random.default_rng(seed)
    control = np.roll(mask, rng.integers(1, raw_bins)) if raw_bins > 1 else mask.copy()
    return torch.from_numpy(np.stack((mask, control)))
