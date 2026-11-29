"""P4. Train-only character-conditioned encoder latents and matched external-text controls."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
import re
import unicodedata

import numpy as np

from bit_experiments.phoneme_frames import segment_labels  # generic CTC state -> token position
from bit_experiments.subword_ctc import CharTokenizer, clean_for_ctc


def _canonical(sentence):
    # Normalize lexical boundaries before the encoder's punctuation stripping can
    # concatenate adjacent words (e.g. a tab, slash or em dash between words).
    text = unicodedata.normalize("NFKC", sentence).casefold().replace("’", "").replace("'", "")
    return re.sub("[^a-z]+", " ", text).strip()


def _features(text):
    words = text.split()
    return (set(words), set(zip(words, words[1:], words[2:], words[3:])),
            {text[i:i + 4] for i in range(len(text) - 3)})


def _near(a, b):
    aw, ag, ac = a
    bw, bg, bc = b
    # Token Jaccard, containment of the shorter word 4-gram inventory
    # (also catches embedded held-out prompts), or character 4-gram Jaccard.
    return (len(aw & bw) >= 0.8 * len(aw | bw)
            or bool(ag and bg and len(ag & bg) >= 0.8 * min(len(ag), len(bg)))
            or bool(ac and bc and len(ac & bc) >= 0.8 * len(ac | bc)))


def filter_external_sentences(external_sents: Iterable[str], forbidden_eval_sents: Iterable[str]) -> list[str]:
    """Return eligible originals in input order, deduplicated by normalized character text."""
    forbidden = {key for s in forbidden_eval_sents for key in (_canonical(s), clean_for_ctc(s)) if key}
    if not forbidden:
        raise ValueError("held-out prompts are required for decontamination")
    seen = set(forbidden)
    heldout = [_features(s) for s in forbidden]
    short_refs = {tuple(s.split()) for s in forbidden if len(s.split()) < 4}
    short_lengths = {len(ref) for ref in short_refs}
    kept = []
    for sentence in external_sents:
        keys = {_canonical(sentence), clean_for_ctc(sentence)}
        if "" in keys or seen.intersection(keys):
            continue
        seen.update(keys)
        if any(tuple(words[i:i + n]) in short_refs for words in map(str.split, keys)
               for n in short_lengths for i in range(len(words) - n + 1)):
            continue
        if not any(_near(features, other) for features in map(_features, keys) for other in heldout):
            kept.append(sentence)
    return kept


@dataclass(frozen=True)
class AlignedTrial:
    """One unpadded Stage 1 trial. ctc_states is the forced character Viterbi path:
    0,2,... are blanks, 1,3,... index successive normalized transcript characters.
    """
    split: str
    source: str
    sentence: str
    ctc_states: np.ndarray
    encoder_outputs: np.ndarray


@dataclass(frozen=True)
class SyntheticTrial:
    sentence: str
    latent_sentence: str
    latents: np.ndarray


@dataclass(frozen=True)
class Char2LatentGenerator:
    """Frame-weighted character means, per-coordinate residual SDs, and observed token durations."""
    embeddings: dict[str, np.ndarray]
    residual_sd: dict[str, np.ndarray]
    durations: dict[str, np.ndarray]

    @classmethod
    def fit(cls, trials: Iterable[AlignedTrial]):
        sums, squares = {}, {}
        durations = defaultdict(list)
        tokenizer = CharTokenizer()
        for trial in trials:
            if (trial.split, trial.source) != ("train", "real"):
                raise ValueError("character-latent fitting requires real training trials")
            sentence = clean_for_ctc(trial.sentence)
            ids = np.asarray(tokenizer.encode(sentence))
            states = np.asarray(trial.ctc_states)
            frames = np.asarray(trial.encoder_outputs, dtype=np.float64)
            if (states.ndim != 1 or not len(states) or not len(ids)
                    or frames.shape != (len(states), 384) or not np.isfinite(frames).all()):
                raise ValueError("expected a nonempty character alignment and finite [T, 384] encoder outputs")
            if (not np.issubdtype(states.dtype, np.integer) or states.min() < 0 or states.max() > 2 * len(ids)
                    or states[0] > 1 or states[-1] < 2 * len(ids) - 1):
                raise ValueError("invalid character CTC path")
            steps = np.diff(states.astype(np.int64))
            jumps = states[1:][steps == 2]
            if (np.any((steps < 0) | (steps > 2)) or np.any(jumps % 2 == 0)
                    or np.any(ids[jumps // 2] == ids[jumps // 2 - 1])):
                raise ValueError("invalid character CTC transition")
            # Count occurrences separately, including adjacent identical letters.
            # Inter-character blanks are split at their midpoint; end silence is omitted.
            _, positions = segment_labels(states, ids, margin=0)
            lengths = np.bincount(positions[positions >= 0], minlength=len(ids))
            start = int(np.flatnonzero(positions >= 0)[0])
            for ch, length in zip(sentence, lengths):
                chunk = frames[start:start + length]
                start += length
                durations[ch].append(length)
                sums[ch] = sums.get(ch, 0) + chunk.sum(axis=0)
                squares[ch] = squares.get(ch, 0) + np.square(chunk).sum(axis=0)
        if not durations:
            raise ValueError("no real training trials")
        means, sd = {}, {}
        for ch, lengths in durations.items():
            count = sum(lengths)
            mean = sums[ch] / count
            means[ch] = mean.astype(np.float32)
            sd[ch] = np.sqrt(np.maximum(squares[ch] / count - mean**2, 0)).astype(np.float32)
        return cls(means, sd, {ch: np.array(v) for ch, v in durations.items()})

    def _draw_lengths(self, sentence, rng):
        missing = set(sentence) - self.durations.keys()
        if missing:
            raise ValueError(f"characters absent from training alignments: {sorted(missing)}")
        return np.array([rng.choice(self.durations[ch]) for ch in sentence])

    def _draw_frames(self, text, lengths, rng):
        means = np.repeat([self.embeddings[ch] for ch in text], lengths, axis=0)
        scales = np.repeat([self.residual_sd[ch] for ch in text], lengths, axis=0)
        return means + scales * rng.standard_normal(means.shape, dtype=np.float32)

    def sample(self, sentence: str, *, forbidden_eval_sents: Iterable[str], rng: np.random.Generator):
        """Draw one decontaminated external trial at empirical character durations."""
        if not filter_external_sentences([sentence], forbidden_eval_sents):
            raise ValueError("external sentence failed decontamination")
        text = clean_for_ctc(sentence)
        return self._draw_frames(text, self._draw_lengths(text, rng), rng)


def _match_total(lengths, target):
    """Allocate a shared frame budget in proportion to sampled durations, keeping every character."""
    if lengths.sum() == target:
        return lengths
    extra = target - len(lengths)
    # Preserve one frame per character. Distribute the remainder by largest remainder.
    weights = lengths - 1
    if not weights.any():
        weights = np.ones_like(lengths)
    quotas = weights * (extra / weights.sum())
    floors = np.floor(quotas).astype(int)
    order = np.argsort(-(quotas - floors), kind="stable")
    floors[order[:extra - floors.sum()]] += 1
    return floors + 1


def build_synthetic_arms(generator: Char2LatentGenerator, external_sents: Iterable[str], *,
                         val_sentences: Iterable[str], test_sentences: Iterable[str], seed: int):
    """Return the extra trials to add to a common real training set for each of the three arms.

    Sort sampled durations into adjacent pairs (one triple for odd N), using seeded tie breaks.
    Within each group use the same total frame budget for all members, then cycle the single
    sampled latent bank. Every label gets exactly the same frame count across arms. Duration
    adjustment applies to both arms, and no member supplies its own control latents.
    """
    val, test = list(val_sentences), list(test_sentences)
    if not all(any(_canonical(s) for s in split) for split in (val, test)):
        raise ValueError("both val and test prompts are required")
    sentences = filter_external_sentences(external_sents, val + test)
    if len(sentences) < 2:
        raise ValueError("derangement needs at least two distinct eligible sentences")
    rng = np.random.default_rng(seed)
    texts = [clean_for_ctc(s) for s in sentences]
    lengths = [generator._draw_lengths(s, rng) for s in texts]
    order = sorted(rng.permutation(len(texts)), key=lambda i: lengths[i].sum())
    paired, control = {}, {}
    start = 0
    while start < len(order):
        size = 3 if len(order) - start == 3 else 2
        group = order[start:start + size]
        start += size
        target = max(int(np.median([lengths[i].sum() for i in group])), max(len(texts[i]) for i in group))
        for i in group:
            frames = generator._draw_frames(texts[i], _match_total(lengths[i], target), rng)
            paired[i] = SyntheticTrial(sentences[i], sentences[i], frames)
        for i, donor in zip(group, group[1:] + group[:1]):
            control[i] = SyntheticTrial(sentences[i], sentences[donor], paired[donor].latents)
    return {"real_only": [], "paired": [paired[i] for i in range(len(texts))],
            "shuffled_control": [control[i] for i in range(len(texts))]}
