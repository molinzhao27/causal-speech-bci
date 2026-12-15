#!/usr/bin/env python
"""Hidden-96 Exposure Gate & Matched Multi-Arm Scratch GRU-CTC Synthetic Killer Runner.

Strictly ``--val-only`` (refuses ``--split test`` and never opens ``/test``).

Implements the zero-leakage Hidden-96 exposure gate and matched-step comparison across:
  - ``seen``: per-day & frame-length-matched real baseline
  - ``hidden``: real-only baseline with 100% of hidden-word train trials excluded
  - ``control_splice``: duration-matched deranged splice control (strictly on Hidden pool)
  - ``control_generator``: duration-matched deranged generator control (strictly on Hidden pool)
  - ``splice``: diphone concatenative splice bank (strictly on Hidden pool)
  - ``generator``: contextual phoneme-phase ridge + AR(1) repeat-noise generator (Hidden pool)
  - ``generator_hybrid``: ridge mean + matched donor residual generator (Hidden pool)
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import editdistance
import h5py
import numpy as np
from scipy.stats import t as student_t
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bit_experiments import ctc_recal as ctc
from bit_experiments import fettuccine_data as fd
from bit_experiments.compositional_synth import (
    CanonicalPhonemeSynth,
    DayCanonicalMap,
    DiphoneSpliceBank,
    NeuralTrial,
    PhonemeSpan,
    SyntheticCorpusBuilder,
    SyntheticRecord,
    extract_phoneme_spans_from_ctc,
    filter_hidden_trials,
    hidden_phone_string_leakage_report,
    normalize_words,
    partition_word_strata,
    save_synthetic_bank,
    select_hidden_words,
)
from bit_experiments.fettuccine_whisper import FettuccineTable11Augment, InputRecalibration
from bit_experiments.phoneme_frames import BLANK, N_VOCAB
from bit_experiments.synthetic_latents import filter_external_sentences
from bit_experiments.textmetrics import aligned_indices, normalize

ALL_ARMS: tuple[str, ...] = (
    "seen",
    "hidden",
    "control_splice",
    "control_generator",
    "splice",
    "generator",
    "generator_hybrid",
)
DEFAULT_ARMS: str = "seen,hidden,control_splice,control_generator,splice,generator"
SYNTH_RUNNER_ARMS: tuple[str, ...] = (
    "control_splice",
    "control_generator",
    "splice",
    "generator",
    "generator_hybrid",
)
MAX_LEAD_IN_BINS: int = 25

# Deterministic grapheme-to-ARPAbet fallback table used ONLY when --allow-rule-g2p is
# explicitly enabled in offline CPU smoke environments.
_DIGRAPH_TO_PHONE: dict[str, str] = {
    "ch": "CH",
    "sh": "SH",
    "th": "TH",
    "ng": "NG",
    "ph": "F",
    "wh": "W",
    "ck": "K",
    "ee": "IY",
    "oo": "UW",
    "ea": "IY",
    "ai": "EY",
    "ay": "EY",
    "oa": "OW",
    "oi": "OY",
    "oy": "OY",
    "ou": "AW",
    "ow": "AW",
    "au": "AO",
    "aw": "AO",
    "er": "ER",
    "ir": "ER",
    "ur": "ER",
    "ar": "AA",
    "or": "AO",
}
_CHAR_TO_PHONE: dict[str, str] = {
    "a": "AE",
    "b": "B",
    "c": "K",
    "d": "D",
    "e": "EH",
    "f": "F",
    "g": "G",
    "h": "HH",
    "i": "IH",
    "j": "JH",
    "k": "K",
    "l": "L",
    "m": "M",
    "n": "N",
    "o": "AO",
    "p": "P",
    "q": "K",
    "r": "R",
    "s": "S",
    "t": "T",
    "u": "AH",
    "v": "V",
    "w": "W",
    "x": "K",
    "y": "Y",
    "z": "Z",
}


class ResilientPhonemeCodec:
    """Unified phoneme encoder requiring BIT's g2p_en tokenizer unless ``allow_rule_fallback=True``."""

    def __init__(self, *, allow_rule_fallback: bool = False) -> None:
        ctc.enable_bit_imports()
        self.tokenizer = ctc.PhonemeTargets().tokenizer
        self.id_to_piece: list[str] = list(self.tokenizer.id_to_piece)
        self.piece_to_id: dict[str, int] = {p: i for i, p in enumerate(self.id_to_piece)}
        self.sil_id: int = int(self.piece_to_id["SIL"])
        self.allow_rule_fallback: bool = bool(allow_rule_fallback)
        self.backend: str = "bit_phoneme_tokenizer"
        self.fallback_count: int = 0
        self._sent_cache: dict[str, list[int]] = {}
        self._word_cache: dict[str, list[str]] = {}

    def _rule_word_phones(self, word: str) -> list[str]:
        letters = [ch for ch in normalize(word) if "a" <= ch <= "z"]
        if not letters:
            return ["AH"]
        s = "".join(letters)
        out: list[str] = []
        i = 0
        while i < len(s):
            if i + 1 < len(s) and s[i : i + 2] in _DIGRAPH_TO_PHONE:
                out.append(_DIGRAPH_TO_PHONE[s[i : i + 2]])
                i += 2
            else:
                ph = _CHAR_TO_PHONE.get(s[i], "AH")
                if not out or out[-1] != ph:
                    out.append(ph)
                i += 1
        return out or ["AH"]

    def _rule_encode_sentence(self, text: str) -> list[int]:
        ids: list[int] = []
        for w in normalize_words(text):
            phones = self._rule_word_phones(w)
            ids.extend(self.piece_to_id[p] for p in phones if p in self.piece_to_id)
            ids.append(self.sil_id)
        return ids or [self.sil_id]

    def prepare(self, sentences: Iterable[str]) -> None:
        missing = list(dict.fromkeys(str(s) for s in sentences if str(s) not in self._sent_cache))
        if not missing:
            return
        if self.backend == "bit_phoneme_tokenizer":
            try:
                self.tokenizer.prepare(missing)
                for s in missing:
                    self._sent_cache[s] = [int(x) for x in self.tokenizer.encode(s)]
                return
            except (ImportError, ModuleNotFoundError, LookupError) as exc:
                if not self.allow_rule_fallback:
                    raise RuntimeError(
                        "g2p_en / NLTK phoneme resources are unavailable "
                        f"({type(exc).__name__}: {exc}). Install g2p_en and required NLTK data "
                        "(e.g., cmudict, averaged_perceptron_tagger) or pass --allow-rule-g2p "
                        "explicitly for offline CPU smoke tests."
                    ) from exc
                self.backend = "rule_fallback"
        for s in missing:
            self._sent_cache[s] = self._rule_encode_sentence(s)
            self.fallback_count += 1

    def encode_ids(self, sentence: str) -> list[int]:
        s = str(sentence)
        if s not in self._sent_cache:
            self.prepare([s])
        return list(self._sent_cache[s])

    def encode_phones(self, sentence: str) -> list[str]:
        return [self.id_to_piece[i] for i in self.encode_ids(sentence) if i != BLANK]

    def word_phones(self, word: str) -> list[str]:
        w = normalize(word)
        if not w:
            return []
        if w not in self._word_cache:
            ids = self.encode_ids(w)
            self._word_cache[w] = [
                self.id_to_piece[i] for i in ids if i != BLANK and self.id_to_piece[i] != "SIL"
            ]
        return list(self._word_cache[w])

    def decode(self, ids: Sequence[int]) -> str:
        return " ".join(self.id_to_piece[int(i)] for i in ids if int(i) != BLANK)


class _ConfigurableGruCTC(nn.Module):
    """Scratch multi-layer GRU-CTC matching ctc_recal.GruCTC with optional width/depth overrides."""

    def __init__(self, channels: int, hidden: int = 512, num_layers: int = 5) -> None:
        super().__init__()
        self.gru = nn.GRU(
            channels * 4,
            hidden,
            num_layers=num_layers,
            dropout=0.4 if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden, N_VOCAB)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(x.size(1), device=x.device)
        x = x.masked_fill((t >= lengths[:, None]).unsqueeze(-1), 0)
        x = F.pad(x, (0, 0, 0, -x.size(1) % 4)).reshape(len(x), -1, 4 * x.size(-1))
        h, _ = self.gru(x)
        return self.head(h), (lengths + 3) // 4


class _CustomCTCRecal(nn.Module):
    """CTCRecal-compatible wrapper used when hidden_dim/num_layers or non-standard channel count is overridden."""

    def __init__(self, channels: int, hidden: int, num_layers: int) -> None:
        super().__init__()
        self.in_channels = int(channels)
        self.decoder = _ConfigurableGruCTC(self.in_channels, hidden=hidden, num_layers=num_layers)
        self.augment = FettuccineTable11Augment()
        self.pre_adapter = InputRecalibration("zero_shot", 42, self.in_channels)
        self.condition = "full_finetune"

    def train(self, mode: bool = True):
        super().train(mode)
        self.decoder.train(mode)
        self.augment.train(mode)
        return self

    def forward(self, trials: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        device = next(self.decoder.parameters()).device
        raw = nn.utils.rnn.pad_sequence(trials, batch_first=True, padding_value=-100.0).to(device, torch.float32)
        lengths = torch.tensor([len(x) for x in trials], device=device)
        pad = (torch.arange(raw.size(1), device=device) >= lengths[:, None]).unsqueeze(-1)
        raw = self.pre_adapter(raw).masked_fill(pad, -100.0)
        raw = self.augment(raw)
        amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits, out_lens = self.decoder(raw, lengths)
        return logits.float().log_softmax(-1), out_lens

    @torch.no_grad()
    def greedy(self, trials: Sequence[torch.Tensor]):
        self.eval()
        return ctc.greedy_confidence(*self(trials))

    def trainable_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_gru_ctc_model(
    dataset: str,
    in_channels: int,
    *,
    hidden_dim: int | None = None,
    num_layers: int | None = None,
) -> nn.Module:
    """Instantiate production CTCRecal('gru_phoneme_ctc', dataset) by default, or test-configured GRU."""
    expected_ch = ctc.DATASETS[dataset][0]
    if hidden_dim is None and num_layers is None and in_channels == expected_ch:
        return ctc.CTCRecal("gru_phoneme_ctc", dataset)
    return _CustomCTCRecal(
        channels=in_channels,
        hidden=512 if hidden_dim is None else int(hidden_dim),
        num_layers=5 if num_layers is None else int(num_layers),
    )


def load_word_list(path: Path) -> list[str]:
    """Load words from a JSON list/dict or newline-separated text file."""
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if path.suffix.lower() == ".json" or raw.startswith(("[", "{")):
        obj = json.loads(raw)
        if isinstance(obj, dict):
            obj = obj.get("hidden_words", obj.get("words", []))
        if not isinstance(obj, list):
            raise ValueError(f"Expected JSON list or dict with 'hidden_words' in {path}")
        items = [str(w) for w in obj]
    else:
        items = [line.strip() for line in raw.splitlines() if line.strip()]
    words = sorted({tok for w in items for tok in normalize_words(w)})
    return words


def load_sentences_file(path: Path) -> list[str]:
    """Load sentences from a JSON list or newline-separated text file."""
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if path.suffix.lower() == ".json" or raw.startswith(("[", "{")):
        obj = json.loads(raw)
        if isinstance(obj, dict):
            obj = obj.get("sentences", obj.get("prompts", []))
        if not isinstance(obj, list):
            raise ValueError(f"Expected JSON list of sentences in {path}")
        return [str(s).strip() for s in obj if str(s).strip()]
    return [line.strip() for line in raw.splitlines() if line.strip()]


def split_val_within_day_parity(
    val_ids: Sequence[int],
    val_days: np.ndarray,
) -> tuple[list[int], list[int]]:
    """Split ``val_ids`` into deterministic within-day even (``val_a``) and odd (``val_b``) folds."""
    by_day: dict[int, list[int]] = defaultdict(list)
    for pos, tid in enumerate(val_ids):
        by_day[int(val_days[tid])].append(pos)

    val_a_pos: list[int] = []
    val_b_pos: list[int] = []
    for day in sorted(by_day):
        for within_idx, pos in enumerate(by_day[day]):
            if within_idx % 2 == 0:
                val_a_pos.append(pos)
            else:
                val_b_pos.append(pos)

    val_a_pos.sort()
    val_b_pos.sort()
    return [int(val_ids[p]) for p in val_a_pos], [int(val_ids[p]) for p in val_b_pos]


def synthesize_target_prompts(
    hidden_words: Sequence[str],
    kept_train_texts: Sequence[str],
    val_texts: Sequence[str],
    *,
    n_needed: int,
    seed: int = 42,
) -> list[str]:
    """Synthesize fresh decontaminated prompts containing hidden words without touching hidden train trials."""
    if not hidden_words:
        raise ValueError("Cannot synthesize target prompts with an empty hidden_words list")
    rng = np.random.default_rng(seed)

    # Extract safe carrier words strictly from kept (non-hidden) training texts.
    hidden_set = set(hidden_words)
    carrier_counts: Counter[str] = Counter()
    for text in kept_train_texts:
        for w in normalize_words(text):
            if w not in hidden_set:
                carrier_counts[w] += 1
    carriers = [w for w, _ in carrier_counts.most_common(128)]
    if not carriers:
        carriers = ["the", "a", "we", "see", "now", "here", "today", "again", "please", "very"]

    templates = [
        "{c0} {w0} {c1} {c2}",
        "{c0} {c1} {w0} {c2}",
        "{c0} {w0} {c1} {w1} {c2}",
        "{c0} {c1} {c2} {w0}",
        "{w0} {c0} {c1} {c2} {w1}",
        "{c0} {c1} {w0} {c2} {c3}",
    ]

    # Generate generous candidate pool so decontamination against /val leaves ample clean prompts.
    n_cand = max(n_needed * 4, len(hidden_words) * 16, 200)
    candidates: list[str] = []
    hw_list = list(hidden_words)
    for idx in range(n_cand):
        w0 = hw_list[idx % len(hw_list)]
        w1 = hw_list[int(rng.integers(len(hw_list)))]
        c_draw = [carriers[int(rng.integers(len(carriers)))] for _ in range(4)]
        tpl = templates[idx % len(templates)]
        candidates.append(
            tpl.format(w0=w0, w1=w1, c0=c_draw[0], c1=c_draw[1], c2=c_draw[2], c3=c_draw[3])
        )

    clean = filter_external_sentences(candidates, val_texts)
    if not clean:
        raise ValueError("No synthesized target prompts survived /val decontamination")
    return clean


def _uniform_spans(phones: Sequence[str], n_bins: int) -> list[PhonemeSpan]:
    seq = [str(p) for p in phones if p]
    if not seq or n_bins <= 0:
        return []
    n = len(seq)
    if n_bins < n:
        return [PhonemeSpan(seq[i], i, i + 1) for i in range(n_bins)]
    base = n_bins // n
    rem = n_bins % n
    spans: list[PhonemeSpan] = []
    pos = 0
    for i, ph in enumerate(seq):
        dur = base + (1 if i < rem else 0)
        spans.append(PhonemeSpan(ph, pos, pos + dur))
        pos += dur
    return spans


def estimate_lead_in_bins(
    aligned_trials: Sequence[NeuralTrial],
    *,
    max_lead_in: int = MAX_LEAD_IN_BINS,
) -> np.ndarray:
    """Estimate empirical pre-speech silence lead-in distribution (bins before first non-SIL phone)."""
    leads: list[int] = []
    cap = max(0, int(max_lead_in))
    for tr in aligned_trials:
        first_speech = next((sp for sp in tr.spans if sp.phone != "SIL"), None)
        if first_speech is None:
            continue
        leads.append(int(min(max(first_speech.start, 0), cap)))
    if not leads:
        return np.zeros((1,), dtype=np.int64)
    return np.asarray(leads, dtype=np.int64)


def prepend_matched_lead_in(
    records: Sequence[SyntheticRecord],
    lead_in_dist: np.ndarray,
    *,
    arm: str,
    splice_bank: DiphoneSpliceBank | None,
    generator: CanonicalPhonemeSynth | None,
    canonical_map: DayCanonicalMap,
    seed: int,
) -> tuple[list[SyntheticRecord], dict[str, Any]]:
    """Prepend empirical pre-speech ``SIL`` neural bins to synthesized trials without altering targets."""
    if len(lead_in_dist) == 0 or not np.any(lead_in_dist > 0):
        return list(records), {
            "lead_in_applied": False,
            "lead_in_mean_bins": 0.0,
            "lead_in_max_bins": 0,
            "n_records_prepended": 0,
        }

    rng = np.random.default_rng(seed)
    use_splice = arm in ("splice", "control_splice")
    noise_mode = "matched_donor" if arm == "generator_hybrid" else "repeat_ar"
    out: list[SyntheticRecord] = []
    drawn_lengths: list[int] = []

    for rec in records:
        lead_len = int(lead_in_dist[int(rng.integers(len(lead_in_dist)))])
        drawn_lengths.append(lead_len)
        if lead_len <= 0:
            out.append(rec)
            continue

        lead_spikes: np.ndarray
        if use_splice and splice_bank is not None and "SIL" in splice_bank.monophones:
            lead_spikes, _ = splice_bank.synthesize(
                ["SIL"],
                rec.day,
                rng,
                target_durations=[lead_len],
            )
        elif generator is not None:
            lead_spikes, _ = generator.synthesize(
                ["SIL"],
                rec.day,
                rng,
                noise_mode=noise_mode,
                durations=[lead_len],
            )
        elif splice_bank is not None and "SIL" in splice_bank.monophones:
            lead_spikes, _ = splice_bank.synthesize(
                ["SIL"],
                rec.day,
                rng,
                target_durations=[lead_len],
            )
        else:
            zeros_can = np.zeros((lead_len, canonical_map.in_channels), dtype=np.float64)
            lead_spikes = canonical_map.from_canonical(zeros_can, rec.day).astype(np.float32, copy=False)

        actual_lead = int(len(lead_spikes))
        if actual_lead != lead_len:
            # Ensure exact requested lead_len even if splice fallback truncated or expanded.
            if actual_lead > lead_len:
                lead_spikes = lead_spikes[:lead_len]
            else:
                pad_n = lead_len - actual_lead
                lead_spikes = np.concatenate([lead_spikes, np.repeat(lead_spikes[-1:], pad_n, axis=0)], axis=0)
            actual_lead = lead_len

        joined_spikes = np.concatenate([lead_spikes.astype(np.float32, copy=False), rec.spikes], axis=0)
        shifted_spans = (PhonemeSpan("SIL", 0, actual_lead),) + tuple(
            PhonemeSpan(sp.phone, sp.start + actual_lead, sp.end + actual_lead) for sp in rec.spans
        )
        out.append(
            SyntheticRecord(
                spikes=joined_spikes,
                day=rec.day,
                text=rec.text,
                spike_source_text=rec.spike_source_text,
                phone_ids=rec.phone_ids,
                phones=rec.phones,
                domain=rec.domain,
                spans=shifted_spans,
            )
        )

    arr = np.asarray(drawn_lengths, dtype=np.float64)
    return out, {
        "lead_in_applied": True,
        "lead_in_mean_bins": float(arr.mean()) if len(arr) else 0.0,
        "lead_in_max_bins": int(arr.max()) if len(arr) else 0,
        "n_records_prepended": int(np.sum(arr > 0)),
    }


def load_precomputed_spans(
    path: Path,
    train_ids: Sequence[int],
    lengths_by_id: dict[int, int],
    codec: ResilientPhonemeCodec,
    phone_ids_by_id: dict[int, list[int]],
) -> dict[int, list[PhonemeSpan]]:
    """Load precomputed 50 Hz spans for ``train_ids`` from an ``.npz`` archive."""
    out: dict[int, list[PhonemeSpan]] = {}
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        if {"span_starts", "span_ends", "span_phone_ids", "span_offsets"}.issubset(keys):
            vocab = (
                json.loads(str(z["phone_vocab_json"]))
                if "phone_vocab_json" in keys
                else (
                    [str(x) for x in z["phone_vocab"].tolist()]
                    if "phone_vocab" in keys
                    else codec.id_to_piece
                )
            )
            starts = z["span_starts"]
            ends = z["span_ends"]
            pids = z["span_phone_ids"]
            offsets = z["span_offsets"]
            if "trial_ids" in keys:
                id_to_pos = {int(tid): pos for pos, tid in enumerate(z["trial_ids"].tolist())}
            else:
                id_to_pos = {int(tid): int(tid) for tid in train_ids}
            for tid in train_ids:
                pos = id_to_pos.get(int(tid))
                if pos is None or pos + 1 >= len(offsets):
                    continue
                u0, u1 = int(offsets[pos]), int(offsets[pos + 1])
                spans = [
                    PhonemeSpan(str(vocab[int(pids[k])]), int(starts[k]), int(ends[k]))
                    for k in range(u0, u1)
                    if int(ends[k]) > int(starts[k])
                ]
                if spans:
                    out[int(tid)] = spans
        elif {"ctc_states", "state_offsets"}.issubset(keys):
            states = z["ctc_states"]
            offsets = z["state_offsets"]
            stride = int(z["stride"]) if "stride" in keys else 1
            if "trial_ids" in keys:
                id_to_pos = {int(tid): pos for pos, tid in enumerate(z["trial_ids"].tolist())}
            else:
                id_to_pos = {int(tid): int(tid) for tid in train_ids}
            for tid in train_ids:
                pos = id_to_pos.get(int(tid))
                if pos is None or pos + 1 >= len(offsets):
                    continue
                s0, s1 = int(offsets[pos]), int(offsets[pos + 1])
                spans = extract_phoneme_spans_from_ctc(
                    states[s0:s1],
                    phone_ids_by_id[int(tid)],
                    codec.id_to_piece,
                    stride=stride,
                    n_bins=lengths_by_id[int(tid)],
                )
                if spans:
                    out[int(tid)] = spans
        else:
            raise ValueError(
                f"Unsupported alignment archive keys in {path}: {sorted(keys)}. "
                "Expected span_starts/span_ends/span_phone_ids/span_offsets or ctc_states/state_offsets."
            )
    return out


def align_hidden_train_trials(
    train_split: fd.CacheSplit,
    hidden_train_ids: Sequence[int],
    hidden_words: Sequence[str],
    codec: ResilientPhonemeCodec,
    *,
    val_split: fd.CacheSplit,
    non_hidden_val_ids: Sequence[int],
    val_ref_phones: dict[int, str],
    max_aligner_per: float,
    alignments_path: Path | None,
    aligner_epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: str,
    hidden_dim: int | None,
    num_layers: int | None,
) -> tuple[list[NeuralTrial], dict[str, Any]]:
    """Build 50 Hz aligned NeuralTrials strictly on ``hidden_train_ids`` (ZERO hidden-word trials!)."""
    hidden_set = set(hidden_words)
    texts_by_id: dict[int, str] = {}
    phone_ids_by_id: dict[int, list[int]] = {}
    lengths_by_id: dict[int, int] = {}

    for tid in hidden_train_ids:
        text = train_split.reference(tid)
        overlap = set(normalize_words(text)) & hidden_set
        if overlap:
            raise ValueError(f"Zero-leakage violation in aligner input: trial {tid} contains {sorted(overlap)}")
        texts_by_id[tid] = text
        lengths_by_id[tid] = int(train_split.offsets[tid + 1] - train_split.offsets[tid])

    codec.prepare(texts_by_id.values())
    for tid, text in texts_by_id.items():
        phone_ids_by_id[tid] = codec.encode_ids(text)

    spans_by_id: dict[int, list[PhonemeSpan]] = {}
    method = "uniform_fallback"
    aligner_val_per: float | None = None
    aligner_val_trials: int = 0

    if alignments_path is not None:
        spans_by_id = load_precomputed_spans(
            alignments_path, hidden_train_ids, lengths_by_id, codec, phone_ids_by_id
        )
        method = "precomputed_npz"
    elif aligner_epochs > 0:
        torch.manual_seed(seed + 777)
        aligner = build_gru_ctc_model(
            train_split.dataset,
            train_split.in_channels,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        ).to(device)
        optimizer = torch.optim.AdamW(aligner.parameters(), lr=lr, weight_decay=1e-5)
        rng = np.random.default_rng(seed + 777)
        for _ in range(aligner_epochs):
            order = [hidden_train_ids[int(i)] for i in rng.permutation(len(hidden_train_ids))]
            for lo in range(0, len(order), batch_size):
                batch_ids = order[lo : lo + batch_size]
                ctc.train_batch(
                    aligner,
                    optimizer,
                    [train_split.spikes(i) for i in batch_ids],
                    [phone_ids_by_id[i] for i in batch_ids],
                )
        aligner.eval()

        # Strictly read-only aligner quality gate on non-hidden /val trials (I8).
        if non_hidden_val_ids:
            diag_rows = score_gru_val(
                aligner,
                val_split,
                non_hidden_val_ids,
                val_ref_phones,
                codec,
                batch_size,
                hidden_set=hidden_set,
            )
            diag_m = aggregate_per(diag_rows)
            aligner_val_per = diag_m["per"]
            aligner_val_trials = len(diag_rows)
            if aligner_val_per is not None and aligner_val_per > float(max_aligner_per):
                raise ValueError(
                    f"Hidden-only CTC aligner non-hidden /val PER ({aligner_val_per:.4f}) exceeds "
                    f"--max-aligner-per ({float(max_aligner_per):.4f}); increase --aligner-epochs, "
                    "supply --alignments, or raise --max-aligner-per for CPU smoke tests."
                )

        with torch.no_grad():
            for lo in range(0, len(hidden_train_ids), batch_size):
                batch_ids = list(hidden_train_ids[lo : lo + batch_size])
                logp, out_lens = aligner([train_split.spikes(i) for i in batch_ids])
                logp_np = logp.cpu().numpy()
                lens_list = out_lens.cpu().tolist()
                for row_i, tid in enumerate(batch_ids):
                    n_f = int(lens_list[row_i])
                    spans = extract_phoneme_spans_from_ctc(
                        logp_np[row_i, :n_f],
                        phone_ids_by_id[tid],
                        codec.id_to_piece,
                        stride=4,
                        n_bins=lengths_by_id[tid],
                    )
                    if spans:
                        spans_by_id[tid] = spans
        method = f"hidden_only_ctc_aligner_{aligner_epochs}ep"

    n_ctc = 0
    n_fallback = 0
    trials: list[NeuralTrial] = []
    for tid in hidden_train_ids:
        sp = train_split.spikes(tid).numpy().astype(np.float32, copy=False)
        day = int(train_split.days[tid])
        text = texts_by_id[tid]
        spans = spans_by_id.get(tid)
        if spans:
            n_ctc += 1
        else:
            phones = [codec.id_to_piece[p] for p in phone_ids_by_id[tid] if p != BLANK]
            spans = _uniform_spans(phones, len(sp))
            n_fallback += 1
        trials.append(NeuralTrial(spikes=sp, day=day, text=text, spans=tuple(spans), split="train"))

    lead_dist = estimate_lead_in_bins(trials, max_lead_in=MAX_LEAD_IN_BINS)
    info = {
        "alignment_method": method,
        "n_trials_aligned": len(trials),
        "n_ctc_spans": n_ctc,
        "n_uniform_fallback": n_fallback,
        "hidden_word_overlap_count": 0,
        "aligner_val_per": aligner_val_per,
        "aligner_val_trials": aligner_val_trials,
        "max_aligner_per": float(max_aligner_per),
        "lead_in_bins_median": float(np.median(lead_dist)) if len(lead_dist) else 0.0,
        "lead_in_bins_mean": float(np.mean(lead_dist)) if len(lead_dist) else 0.0,
        "lead_in_bins_max": int(np.max(lead_dist)) if len(lead_dist) else 0,
    }
    return trials, info


def build_size_matched_seen_ids(
    all_train_ids: Sequence[int],
    hidden_train_ids: Sequence[int],
    excluded_train_ids: Sequence[int],
    *,
    days_by_id: dict[int, int] | None = None,
    lengths_by_id: dict[int, int] | None = None,
    seed: int,
) -> tuple[list[int], dict[str, Any]]:
    """Build per-day & frame-length-matched ``seen`` baseline (I10).

    Within each day ``d``, excludes the exact same count of non-hidden trials as the excluded
    hidden trials on day ``d``, chosen greedily to minimize ``|len(cand) - len(hidden_trial)|``.
    """
    target_size = len(hidden_train_ids)
    rng = np.random.default_rng([seed, 1001])

    if not excluded_train_ids:
        return list(all_train_ids), {
            "per_day_count_matched": True,
            "seen_frames": int(sum(lengths_by_id[i] for i in all_train_ids)) if lengths_by_id else None,
            "hidden_frames": int(sum(lengths_by_id[i] for i in hidden_train_ids)) if lengths_by_id else None,
            "seen_vs_hidden_frame_ratio": 1.0,
        }

    # If day/length metadata omitted, default to single day and unit length.
    if days_by_id is None:
        days_by_id = {int(i): 0 for i in all_train_ids}
    if lengths_by_id is None:
        lengths_by_id = {int(i): 1 for i in all_train_ids}

    non_hid_by_day: dict[int, list[int]] = defaultdict(list)
    excl_by_day: dict[int, list[int]] = defaultdict(list)
    for tid in hidden_train_ids:
        non_hid_by_day[int(days_by_id[int(tid)])].append(int(tid))
    for tid in excluded_train_ids:
        excl_by_day[int(days_by_id[int(tid)])].append(int(tid))

    all_days = sorted(set(non_hid_by_day.keys()) | set(excl_by_day.keys()))
    tie_vals = {int(tid): float(rng.random()) for tid in all_train_ids}
    selected: list[int] = []

    for d in all_days:
        nh_pool = list(non_hid_by_day.get(d, []))
        ex_pool = list(excl_by_day.get(d, []))
        target_d = len(nh_pool)
        if not ex_pool:
            selected.extend(nh_pool)
            continue
        if len(ex_pool) <= target_d:
            # Keep every excluded hidden trial on day d and drop the closest-length non-hidden trial.
            ex_order = sorted(ex_pool, key=lambda i: (lengths_by_id[i], tie_vals[i]))
            remaining_nh = list(nh_pool)
            for h_id in ex_order:
                h_len = lengths_by_id[h_id]
                best_pos = min(
                    range(len(remaining_nh)),
                    key=lambda p: (abs(lengths_by_id[remaining_nh[p]] - h_len), tie_vals[remaining_nh[p]]),
                )
                remaining_nh.pop(best_pos)
            selected.extend(remaining_nh)
            selected.extend(ex_pool)
        else:
            # Edge case: >50% of day d trials contain hidden words; match target_d by picking
            # excluded trials closest in frame length to nh_pool.
            nh_order = sorted(nh_pool, key=lambda i: (lengths_by_id[i], tie_vals[i]))
            remaining_ex = list(ex_pool)
            for nh_id in nh_order:
                t_len = lengths_by_id[nh_id]
                best_pos = min(
                    range(len(remaining_ex)),
                    key=lambda p: (abs(lengths_by_id[remaining_ex[p]] - t_len), tie_vals[remaining_ex[p]]),
                )
                selected.append(remaining_ex.pop(best_pos))

    combined = sorted(selected)
    if len(combined) != target_size:
        raise RuntimeError(
            f"Per-day frame matching invariant violated: got {len(combined)} != target {target_size}"
        )

    seen_day_counts = Counter(int(days_by_id[i]) for i in combined)
    hidden_day_counts = Counter(int(days_by_id[i]) for i in hidden_train_ids)
    per_day_matched = seen_day_counts == hidden_day_counts
    seen_frames = int(sum(lengths_by_id[i] for i in combined))
    hidden_frames = int(sum(lengths_by_id[i] for i in hidden_train_ids))
    ratio = float(seen_frames / max(hidden_frames, 1))
    return combined, {
        "per_day_count_matched": bool(per_day_matched),
        "seen_frames": seen_frames,
        "hidden_frames": hidden_frames,
        "seen_vs_hidden_frame_ratio": ratio,
    }


def _locate_hidden_word_phone_spans(
    text: str,
    ref_toks: Sequence[str],
    hidden_set: set[str],
    codec: ResilientPhonemeCodec,
) -> list[tuple[int, int]]:
    """Locate exact half-open phoneme index spans ``(start, end)`` in ``ref_toks`` for hidden words."""
    if not hidden_set or not ref_toks:
        return []
    words = normalize_words(text)
    if not words or not (set(words) & hidden_set):
        return []

    # Split ref_toks into non-SIL word runs.
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for idx, tok in enumerate(ref_toks):
        if tok == "SIL":
            if start is not None:
                runs.append((start, idx))
                start = None
        else:
            if start is None:
                start = idx
    if start is not None:
        runs.append((start, len(ref_toks)))

    if len(runs) == len(words):
        return [runs[k] for k, w in enumerate(words) if w in hidden_set]

    # Fallback when punctuation/contraction causes run count != word count: sequential scan.
    spans: list[tuple[int, int]] = []
    cursor = 0
    n_ref = len(ref_toks)
    for w in words:
        w_ph = codec.word_phones(w)
        if not w_ph:
            continue
        m = len(w_ph)
        found = -1
        for pos in range(cursor, n_ref - m + 1):
            if list(ref_toks[pos : pos + m]) == w_ph:
                found = pos
                break
        if found >= 0:
            if w in hidden_set:
                spans.append((found, found + m))
            cursor = found + m
    return spans


def compute_hidden_word_span_errors(
    text: str,
    ref_phones: str,
    hyp_phones: str,
    hidden_set: set[str],
    codec: ResilientPhonemeCodec,
) -> tuple[int, int]:
    """Compute ``(hidden_span_edits, hidden_span_phones)`` via Levenshtein edit backtrace (I9)."""
    ref_toks = ref_phones.split()
    hyp_toks = hyp_phones.split()
    spans = _locate_hidden_word_phone_spans(text, ref_toks, hidden_set, codec)
    if not spans:
        return 0, 0

    ref_to_span_id: dict[int, int] = {}
    span_phones = 0
    for sid, (s, e) in enumerate(spans):
        span_phones += e - s
        for r_idx in range(s, e):
            ref_to_span_id[r_idx] = sid

    alignment = aligned_indices(ref_toks, hyp_toks)
    n_al = len(alignment)
    # Precompute next non-None ref index after each alignment position for internal-insertion check.
    next_ref = [None] * n_al
    nxt: int | None = None
    for k in range(n_al - 1, -1, -1):
        next_ref[k] = nxt
        if alignment[k][0] is not None:
            nxt = alignment[k][0]

    span_edits = 0
    prev_ref: int | None = None
    for k, (ri, hj) in enumerate(alignment):
        if ri is not None:
            if ri in ref_to_span_id:
                if hj is None or ref_toks[ri] != hyp_toks[hj]:
                    span_edits += 1
            prev_ref = ri
        else:
            # Count insertions strictly inside a hidden-word phoneme span.
            nr = next_ref[k]
            if (
                prev_ref is not None
                and nr is not None
                and prev_ref in ref_to_span_id
                and nr in ref_to_span_id
                and ref_to_span_id[prev_ref] == ref_to_span_id[nr]
            ):
                span_edits += 1

    return int(span_edits), int(span_phones)


def score_gru_val(
    model: nn.Module,
    val_split: fd.CacheSplit,
    val_ids: Sequence[int],
    val_ref_phones: dict[int, str],
    codec: ResilientPhonemeCodec,
    batch_size: int,
    *,
    hidden_set: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Score greedy whole-trial PER and hidden-word-span PER per /val trial."""
    rows: list[dict[str, Any]] = []
    hset = hidden_set or set()
    model.eval()
    for lo in range(0, len(val_ids), batch_size):
        batch = list(val_ids[lo : lo + batch_size])
        results = model.greedy([val_split.spikes(i) for i in batch])
        for tid, (tokens, conf) in zip(batch, results, strict=True):
            hyp = codec.decode(tokens)
            ref = val_ref_phones[tid]
            text = val_split.reference(tid)
            ref_toks = ref.split()
            hyp_toks = hyp.split()
            edits = int(editdistance.eval(ref_toks, hyp_toks))
            n_ph = len(ref_toks)
            span_edits, span_phones = compute_hidden_word_span_errors(
                text, ref, hyp, hset, codec
            )
            rows.append(
                {
                    "trial_id": int(tid),
                    "day": int(val_split.days[tid]),
                    "ref": ref,
                    "hyp": hyp,
                    "edits": edits,
                    "phonemes": n_ph,
                    "hidden_span_edits": span_edits,
                    "hidden_span_phones": span_phones,
                    "confidence": float(conf) if math.isfinite(conf) else None,
                }
            )
    return rows


def aggregate_per(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"per": None, "edits": 0, "phonemes": 0, "trials": 0}
    edits = int(sum(r["edits"] for r in rows))
    phonemes = int(sum(r["phonemes"] for r in rows))
    return {
        "per": float(edits / max(phonemes, 1)),
        "edits": edits,
        "phonemes": phonemes,
        "trials": len(rows),
    }


def paired_ratio_bootstrap(
    edits_a: np.ndarray,
    denom_a: np.ndarray,
    edits_b: np.ndarray,
    denom_b: np.ndarray,
    *,
    n_draws: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministic paired trial bootstrap for ``rate(A) - rate(B)``."""
    ea = np.asarray(edits_a, dtype=np.float64)
    da = np.asarray(denom_a, dtype=np.float64)
    eb = np.asarray(edits_b, dtype=np.float64)
    db = np.asarray(denom_b, dtype=np.float64)
    n = len(ea)
    if n == 0 or da.sum() <= 0.0 or db.sum() <= 0.0:
        return {
            "n_trials": int(n),
            "rate_a": None,
            "rate_b": None,
            "diff": None,
            "ci95_lo": None,
            "ci95_hi": None,
            "p_boot_two_sided": None,
        }
    rate_a = float(ea.sum() / max(da.sum(), 1.0))
    rate_b = float(eb.sum() / max(db.sum(), 1.0))
    point = rate_a - rate_b

    rng = np.random.default_rng(seed)
    draws = max(int(n_draws), 1)
    diffs = np.empty(draws, dtype=np.float64)
    chunk = 1024
    for lo in range(0, draws, chunk):
        hi = min(draws, lo + chunk)
        k = hi - lo
        idx = rng.integers(0, n, size=(k, n))
        ra = ea[idx].sum(axis=1) / np.maximum(da[idx].sum(axis=1), 1.0)
        rb = eb[idx].sum(axis=1) / np.maximum(db[idx].sum(axis=1), 1.0)
        diffs[lo:hi] = ra - rb

    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5]).tolist()
    p_le0 = float(np.mean(diffs <= 0.0))
    p_ge0 = float(np.mean(diffs >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_le0, p_ge0)))
    return {
        "n_trials": int(n),
        "rate_a": rate_a,
        "rate_b": rate_b,
        "diff": float(point),
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "p_boot_two_sided": p_two,
    }


def _ctc_trial_is_valid(n_bins: int, target: Sequence[int]) -> bool:
    """Exact validity check matching ``ctc_recal.train_batch`` for stride-4 GRU-CTC."""
    if not target:
        return False
    out_frames = (int(n_bins) + 3) // 4
    min_frames = len(target) + sum(1 for a, b in zip(target, target[1:]) if a == b)
    return min_frames <= out_frames


def _across_seed_summary(
    seeds: Sequence[int],
    rates_a: Sequence[float | None],
    rates_b: Sequence[float | None],
) -> dict[str, Any]:
    """Compute per-seed deltas and across-seed mean/std/95% t-CI (I13)."""
    per_seed: dict[str, dict[str, float | None]] = {}
    deltas: list[float] = []
    for s, ra, rb in zip(seeds, rates_a, rates_b, strict=True):
        delta = None if (ra is None or rb is None) else float(ra - rb)
        per_seed[str(s)] = {"rate_a": ra, "rate_b": rb, "delta": delta}
        if delta is not None:
            deltas.append(delta)

    n = len(deltas)
    if n == 0:
        return {
            "n_seeds": 0,
            "per_seed": per_seed,
            "mean_delta": None,
            "std_delta": None,
            "se_delta": None,
            "ci95_lo": None,
            "ci95_hi": None,
        }
    arr = np.asarray(deltas, dtype=np.float64)
    mean_d = float(arr.mean())
    if n >= 2:
        std_d = float(arr.std(ddof=1))
        se_d = float(std_d / math.sqrt(n))
        t_crit = float(student_t.ppf(0.975, df=n - 1))
        ci_lo = float(mean_d - t_crit * se_d)
        ci_hi = float(mean_d + t_crit * se_d)
    else:
        std_d = 0.0
        se_d = None
        ci_lo = None
        ci_hi = None
    return {
        "n_seeds": int(n),
        "per_seed": per_seed,
        "mean_delta": mean_d,
        "std_delta": std_d,
        "se_delta": se_d,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
    }


def train_single_gru_arm(
    *,
    arm: str,
    seed: int,
    train_split: fd.CacheSplit,
    val_split: fd.CacheSplit,
    real_train_ids: Sequence[int],
    real_phone_ids: dict[int, list[int]],
    synth_records: Sequence[SyntheticRecord] | None,
    select_epoch_mode: str,
    select_val_ids: Sequence[int],
    report_val_ids: Sequence[int],
    val_ref_phones: dict[int, str],
    hidden_set: set[str],
    codec: ResilientPhonemeCodec,
    epochs: int,
    steps_per_epoch: int,
    batch_size: int,
    mix_ratio: float,
    lr: float,
    device: str,
    hidden_dim: int | None,
    num_layers: int | None,
    out_dir: Path,
) -> dict[str, Any]:
    """Train one GRU-CTC arm for an exact matched optimizer step budget without val leakage."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = build_gru_ctc_model(
        train_split.dataset,
        train_split.in_channels,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)

    use_synth = synth_records is not None and len(synth_records) > 0 and mix_ratio > 0.0
    if use_synth:
        n_synth_batch = int(round(batch_size * mix_ratio))
        if n_synth_batch == 0:
            n_synth_batch = 1
        n_synth_batch = min(n_synth_batch, batch_size)
        n_real_batch = batch_size - n_synth_batch
        synth_targets = [[int(x) for x in rec.phone_ids.tolist() if int(x) != BLANK] for rec in synth_records]
        synth_spikes_t = [torch.from_numpy(rec.spikes) for rec in synth_records]
    else:
        n_synth_batch = 0
        n_real_batch = batch_size
        synth_targets = []
        synth_spikes_t = []

    real_ids_arr = np.asarray(real_train_ids, dtype=np.int64)
    total_steps = 0
    best_select_per = math.inf
    selected_epoch = epochs
    selected_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []

    tot_real_tokens = 0
    tot_synth_tokens = 0
    tot_real_dropped = 0
    tot_synth_dropped = 0

    for epoch in range(1, epochs + 1):
        torch.manual_seed(seed * 1000 + epoch)
        rng = np.random.default_rng([seed, epoch, len(real_train_ids)])
        loss_sum = 0.0
        tok_sum = 0
        ep_steps = 0
        ep_real_tokens = 0
        ep_synth_tokens = 0
        ep_real_dropped = 0
        ep_synth_dropped = 0

        for _ in range(steps_per_epoch):
            batch_spikes: list[torch.Tensor] = []
            batch_targets: list[list[int]] = []

            if n_real_batch > 0:
                replace_r = n_real_batch > len(real_ids_arr)
                chosen_r = rng.choice(len(real_ids_arr), size=n_real_batch, replace=replace_r)
                for idx_r in chosen_r.tolist():
                    tid = int(real_ids_arr[idx_r])
                    sp_r = train_split.spikes(tid)
                    tgt_r = real_phone_ids[tid]
                    batch_spikes.append(sp_r)
                    batch_targets.append(tgt_r)
                    if _ctc_trial_is_valid(len(sp_r), tgt_r):
                        ep_real_tokens += len(tgt_r)
                    else:
                        ep_real_dropped += 1

            if n_synth_batch > 0:
                replace_s = n_synth_batch > len(synth_spikes_t)
                chosen_s = rng.choice(len(synth_spikes_t), size=n_synth_batch, replace=replace_s)
                for idx_s in chosen_s.tolist():
                    sp_s = synth_spikes_t[idx_s]
                    tgt_s = synth_targets[idx_s]
                    batch_spikes.append(sp_s)
                    batch_targets.append(tgt_s)
                    if _ctc_trial_is_valid(len(sp_s), tgt_s):
                        ep_synth_tokens += len(tgt_s)
                    else:
                        ep_synth_dropped += 1

            loss, n_tok = ctc.train_batch(model, optimizer, batch_spikes, batch_targets)
            if n_tok > 0:
                loss_sum += loss * n_tok
                tok_sum += n_tok
                ep_steps += 1
                total_steps += 1

        tot_real_tokens += ep_real_tokens
        tot_synth_tokens += ep_synth_tokens
        tot_real_dropped += ep_real_dropped
        tot_synth_dropped += ep_synth_dropped
        ep_denom = ep_real_tokens + ep_synth_tokens
        ep_synth_share = float(ep_synth_tokens / ep_denom) if ep_denom > 0 else 0.0

        select_val_per: float | None = None
        if select_epoch_mode == "val_a":
            sel_rows = score_gru_val(
                model,
                val_split,
                select_val_ids,
                val_ref_phones,
                codec,
                batch_size,
                hidden_set=hidden_set,
            )
            sel_m = aggregate_per(sel_rows)
            select_val_per = sel_m["per"]
            if select_val_per is not None and select_val_per < best_select_per:
                best_select_per = float(select_val_per)
                selected_epoch = epoch
                selected_state = {k: v.detach().cpu().clone() for k, v in model.decoder.state_dict().items()}

        rec = {
            "epoch": epoch,
            "train_loss": float(loss_sum / max(tok_sum, 1)),
            "steps": ep_steps,
            "tokens": tok_sum,
            "real_valid_tokens": int(ep_real_tokens),
            "synth_valid_tokens": int(ep_synth_tokens),
            "real_dropped_trials": int(ep_real_dropped),
            "synth_dropped_trials": int(ep_synth_dropped),
            "synth_token_share": ep_synth_share,
            "select_val_per": select_val_per,
        }
        history.append(rec)

    if select_epoch_mode == "last" or selected_state is None:
        selected_epoch = epochs
        selected_state = {k: v.detach().cpu().clone() for k, v in model.decoder.state_dict().items()}
    else:
        model.decoder.load_state_dict(selected_state)

    # Evaluate reporting split ONCE on the selected checkpoint (zero peeking!).
    report_val_rows = score_gru_val(
        model,
        val_split,
        report_val_ids,
        val_ref_phones,
        codec,
        batch_size,
        hidden_set=hidden_set,
    )
    report_m = aggregate_per(report_val_rows)
    report_per = report_m["per"]

    fd.save_checkpoint(
        out_dir / "BEST.pt",
        {
            "arm": arm,
            "seed": seed,
            "select_epoch_mode": select_epoch_mode,
            "selected_epoch": selected_epoch,
            "select_val_per": best_select_per if select_epoch_mode == "val_a" else None,
            "report_val_per": report_per,
            "model": selected_state,
        },
    )
    (out_dir / "log.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in history),
        encoding="utf-8",
    )

    tot_denom = tot_real_tokens + tot_synth_tokens
    return {
        "arm": arm,
        "seed": seed,
        "n_real_train": len(real_train_ids),
        "n_synth_bank": len(synth_records) if synth_records is not None else 0,
        "total_optimizer_steps": total_steps,
        "steps_per_epoch": steps_per_epoch,
        "selected_epoch": selected_epoch,
        "select_val_per": best_select_per if select_epoch_mode == "val_a" else None,
        "report_val_per": report_per,
        "trainable_parameters": int(model.trainable_count()),
        "token_accounting": {
            "real_valid_tokens": int(tot_real_tokens),
            "synth_valid_tokens": int(tot_synth_tokens),
            "real_dropped_trials": int(tot_real_dropped),
            "synth_dropped_trials": int(tot_synth_dropped),
            "synth_token_share": float(tot_synth_tokens / tot_denom) if tot_denom > 0 else 0.0,
        },
        "val_rows": report_val_rows,
    }


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--cache", type=Path, required=True, help="Path to HDF5 neural cache")
    p.add_argument("--out", type=Path, required=True, help="Output directory")
    p.add_argument(
        "--arms",
        type=str,
        default=DEFAULT_ARMS,
        help=f"Comma-separated subset of {','.join(ALL_ARMS)}",
    )
    p.add_argument("--seeds", type=str, default="42", help="Comma-separated integer seeds")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument(
        "--select-epoch",
        choices=("last", "val_a"),
        default="last",
        help="Epoch selection policy: 'last' (fixed budget, full /val reporting) or 'val_a' (even within-day select, odd val_b report)",
    )
    p.add_argument("--steps-per-epoch", type=int, default=None, help="Matched optimizer steps per epoch")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--mix-ratio", type=float, default=0.20)
    p.add_argument("--seen-fraction", type=float, default=0.50)
    p.add_argument("--hidden-words-file", type=Path, default=None)
    p.add_argument("--max-hidden-words", type=int, default=96)
    p.add_argument("--min-train-count", type=int, default=5)
    p.add_argument("--max-train-count", type=int, default=40)
    p.add_argument("--external-sentences-file", type=Path, default=None)
    p.add_argument("--alignments", type=Path, default=None, help="Optional precomputed 50 Hz spans .npz")
    p.add_argument("--aligner-epochs", type=int, default=5, help="Epochs for Hidden-only CTC aligner if --alignments omitted")
    p.add_argument(
        "--max-aligner-per",
        type=float,
        default=0.45,
        help="Max allowed non-hidden /val greedy PER for fitted Hidden-only CTC aligner",
    )
    p.add_argument("--n-synth-trials", type=int, default=1000)
    p.add_argument("--bootstrap-draws", type=int, default=10000)
    p.add_argument("--guardrail-tol", type=float, default=0.02, help="Max allowed PER degradation on frequent non-hidden trials")
    p.add_argument("--pretrain-max-day", type=int, default=None, help="Optional inclusive max day index")
    p.add_argument("--hidden-dim", type=int, default=None, help="Optional GRU hidden size override (default 512)")
    p.add_argument("--num-layers", type=int, default=None, help="Optional GRU layer count override (default 5)")
    p.add_argument(
        "--allow-rule-g2p",
        action="store_true",
        default=False,
        help="Explicitly allow deterministic grapheme-to-phoneme rule fallback if g2p_en is unavailable",
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--val-only", action="store_true", default=True, help="Strictly lock evaluation to /val")
    p.add_argument("--split", choices=("val", "test"), default="val", help="Must remain 'val'; 'test' is forbidden")
    return p


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.split != "val":
        raise ValueError("Test split is strictly forbidden (--val-only lock); never open /test")
    if args.epochs < 1 or args.batch_size < 1 or not (0.0 < args.lr < math.inf):
        raise ValueError("Invalid epochs, batch_size, or lr")
    if not (0.0 <= args.mix_ratio <= 1.0) or not (0.0 <= args.seen_fraction <= 1.0):
        raise ValueError("mix_ratio and seen_fraction must be in [0, 1]")
    if args.steps_per_epoch is not None and args.steps_per_epoch < 1:
        raise ValueError("--steps-per-epoch must be >= 1")
    if args.n_synth_trials < 1 or args.bootstrap_draws < 1:
        raise ValueError("--n-synth-trials and --bootstrap-draws must be >= 1")
    if args.max_aligner_per < 0.0:
        raise ValueError("--max-aligner-per must be >= 0")

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms or any(a not in ALL_ARMS for a in arms):
        raise ValueError(f"Unsupported --arms {args.arms!r}; expected subset of {ALL_ARMS}")
    arms = list(dict.fromkeys(arms))
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise ValueError("--seeds must specify at least one integer seed")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    codec = ResilientPhonemeCodec(allow_rule_fallback=bool(args.allow_rule_g2p))

    with h5py.File(args.cache, "r") as cache:
        # Strictly open ONLY /train and /val; never touch /test.
        train = fd.CacheSplit(cache, "train")
        val = fd.CacheSplit(cache, "val")
        if args.device == "cuda":
            train.preload()
            val.preload()

        if args.pretrain_max_day is not None:
            train_days = sorted(d for d in train.dates if d <= args.pretrain_max_day)
            val_days_list = sorted(d for d in val.dates if d <= args.pretrain_max_day)
            all_train_ids = train.indices(train_days)
            all_val_ids = val.indices(val_days_list)
        else:
            all_train_ids = list(range(len(train.days)))
            all_val_ids = list(range(len(val.days)))

        if not all_train_ids or not all_val_ids:
            raise ValueError("Non-empty /train and /val splits are required")

        # C6: Epoch selection vs reporting fold split.
        if args.select_epoch == "val_a":
            select_val_ids, report_val_ids = split_val_within_day_parity(all_val_ids, val.days)
            if not select_val_ids or not report_val_ids:
                raise ValueError(
                    f"--select-epoch val_a requires non-empty within-day parity folds; "
                    f"got val_a={len(select_val_ids)}, val_b={len(report_val_ids)}"
                )
            eval_split_policy = "val_a_select_val_b_report"
        else:
            select_val_ids = []
            report_val_ids = list(all_val_ids)
            eval_split_policy = "last_epoch_full_val"

        all_train_texts = [train.reference(i) for i in all_train_ids]
        all_val_texts = [val.reference(i) for i in all_val_ids]
        report_val_texts = [val.reference(i) for i in report_val_ids]

        # Prepare phoneme codec BEFORE hidden word selection (I3 & I11).
        codec.prepare(all_train_texts + all_val_texts)

        # 1. Select or load hidden_words (with homophone exclusion via g2p_word_fn) and save provenance.
        if args.hidden_words_file is not None:
            hidden_words = load_word_list(args.hidden_words_file)
            hidden_source = str(args.hidden_words_file)
        else:
            hidden_words = select_hidden_words(
                all_train_texts,
                report_val_texts,
                min_train_count=args.min_train_count,
                max_train_count=args.max_train_count,
                max_words=args.max_hidden_words,
                seed=seeds[0],
                g2p_word_fn=codec.word_phones,
                split="val",
            )
            hidden_source = "auto_select_hidden_words"

        hidden_sha256 = hashlib.sha256(
            json.dumps(sorted(hidden_words), separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        # 2. Strict zero-leakage filtering on /train.
        kept_rel, excluded_rel = filter_hidden_trials(all_train_texts, hidden_words)
        hidden_train_ids = [all_train_ids[i] for i in kept_rel]
        excluded_train_ids = [all_train_ids[i] for i in excluded_rel]
        hidden_train_texts = [all_train_texts[i] for i in kept_rel]
        if not hidden_train_ids:
            raise ValueError("All training trials were excluded by hidden_words")

        hidden_set = set(hidden_words)
        if any(set(normalize_words(t)) & hidden_set for t in hidden_train_texts):
            raise RuntimeError("Zero-leakage invariant violated in hidden_train_ids")

        # I11: Hidden phoneme-string leakage audit (exact + homophones + subsequences).
        phone_leakage = hidden_phone_string_leakage_report(
            hidden_words, hidden_train_texts, codec.word_phones
        )
        fd.write_json(
            out / "hidden_words.json",
            {
                "hidden_words": hidden_words,
                "count": len(hidden_words),
                "sha256": hidden_sha256,
                "source": hidden_source,
                "phone_string_leakage": phone_leakage,
            },
        )

        # Prepare phoneme targets for all real train and val trials.
        real_phone_ids = {tid: codec.encode_ids(txt) for tid, txt in zip(all_train_ids, all_train_texts, strict=True)}
        val_ref_phones = {tid: codec.decode(codec.encode_ids(txt)) for tid, txt in zip(all_val_ids, all_val_texts, strict=True)}
        train_days_by_id = {int(tid): int(train.days[tid]) for tid in all_train_ids}
        train_lengths_by_id = {
            int(tid): int(train.offsets[tid + 1] - train.offsets[tid]) for tid in all_train_ids
        }

        # 3. Lexical & phonetic strata on reporting /val split.
        natural_strata = partition_word_strata(
            all_train_texts,
            report_val_texts,
            codec.word_phones,
            hidden_words=hidden_words,
            split="val",
        )
        hidden_strata = partition_word_strata(
            hidden_train_texts,
            report_val_texts,
            codec.word_phones,
            hidden_words=hidden_words,
            split="val",
        )

        # Classify every reporting val trial into evaluation strata.
        val_trial_tags: dict[str, list[int]] = {
            "overall": list(range(len(report_val_ids))),
            "hidden_word_trials": [],
            "non_hidden_frequent_trials": [],
            "oov_seen_diphones_trials": [],
            "oov_unseen_diphones_trials": [],
            "oov_triphone_covered_trials": [],
            "oov_triphone_unseen_trials": [],
        }
        nat_triphones = natural_strata["train_triphone_counts"]
        nat_word_stratum = natural_strata["word_stratum"]
        hid_word_stratum = hidden_strata["word_stratum"]

        non_hidden_any_freq: list[int] = []
        non_hidden_all_freq: list[int] = []
        for pos, text in enumerate(report_val_texts):
            words = normalize_words(text)
            wset = set(words)
            has_hidden = bool(wset & hidden_set)
            if has_hidden:
                val_trial_tags["hidden_word_trials"].append(pos)
            else:
                if words and all(hid_word_stratum.get(w) == "seen" for w in words):
                    non_hidden_all_freq.append(pos)
                if any(hid_word_stratum.get(w) == "seen" for w in words):
                    non_hidden_any_freq.append(pos)

            nat_oov_words = [w for w in words if nat_word_stratum.get(w) in ("oov_seen_diphones", "oov_unseen_diphones")]
            if any(nat_word_stratum.get(w) == "oov_seen_diphones" for w in words):
                val_trial_tags["oov_seen_diphones_trials"].append(pos)
            if any(nat_word_stratum.get(w) == "oov_unseen_diphones" for w in words):
                val_trial_tags["oov_unseen_diphones_trials"].append(pos)
            if nat_oov_words:
                all_tri_cov = True
                for w in nat_oov_words:
                    ph = codec.word_phones(w)
                    tris = [(ph[k - 1], ph[k], ph[k + 1]) for k in range(1, len(ph) - 1)]
                    if not all(nat_triphones.get(tp, 0) >= 1 for tp in tris):
                        all_tri_cov = False
                        break
                if all_tri_cov:
                    val_trial_tags["oov_triphone_covered_trials"].append(pos)
                else:
                    val_trial_tags["oov_triphone_unseen_trials"].append(pos)

        val_trial_tags["non_hidden_frequent_trials"] = (
            non_hidden_all_freq if non_hidden_all_freq else non_hidden_any_freq
        )

        # Non-hidden val IDs for read-only aligner quality diagnostic (I8).
        # Under --select-epoch val_a, restrict to val_a so val_b stays 100% untouched until final report.
        aligner_val_pool = select_val_ids if args.select_epoch == "val_a" else all_val_ids
        non_hidden_val_ids_for_aligner = [
            tid for tid in aligner_val_pool
            if not (set(normalize_words(val.reference(tid))) & hidden_set)
        ]

        # 4. Fit Hidden-only alignment + canonical map + splice bank + generator when needed.
        requested_synth_arms = [a for a in arms if a in SYNTH_RUNNER_ARMS]
        alignment_info: dict[str, Any] = {"alignment_method": "skipped_no_synth_arms"}
        canonical_map: DayCanonicalMap | None = None
        aligned_hidden_trials: list[NeuralTrial] = []
        lead_in_dist = np.zeros((1,), dtype=np.int64)
        splice_bank: DiphoneSpliceBank | None = None
        generator: CanonicalPhonemeSynth | None = None
        target_prompts: list[str] = []
        prompt_source: str | None = None

        if requested_synth_arms:
            aligned_hidden_trials, alignment_info = align_hidden_train_trials(
                train,
                hidden_train_ids,
                hidden_words,
                codec,
                val_split=val,
                non_hidden_val_ids=non_hidden_val_ids_for_aligner,
                val_ref_phones=val_ref_phones,
                max_aligner_per=args.max_aligner_per,
                alignments_path=args.alignments,
                aligner_epochs=args.aligner_epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=seeds[0],
                device=args.device,
                hidden_dim=args.hidden_dim,
                num_layers=args.num_layers,
            )
            lead_in_dist = estimate_lead_in_bins(aligned_hidden_trials, max_lead_in=MAX_LEAD_IN_BINS)

            expected_ch = ctc.DATASETS[train.dataset][0]
            canon_ds = train.dataset if train.in_channels == expected_ch else None
            canonical_map = DayCanonicalMap.fit(
                aligned_hidden_trials,
                dataset=canon_ds,
                split="train",
                rotation_mode="identity",
            )
            canonical_map.save(out / "day_canonical_map.npz")

            need_splice = any(a in ("splice", "control_splice") for a in requested_synth_arms)
            need_gen = any(a in ("generator", "generator_hybrid", "control_generator") for a in requested_synth_arms)

            if need_splice:
                splice_bank = DiphoneSpliceBank.fit(
                    aligned_hidden_trials,
                    canonical_map,
                    split="train",
                    excluded_words=hidden_words,
                )
            if need_gen:
                generator = CanonicalPhonemeSynth.fit(
                    aligned_hidden_trials,
                    canonical_map,
                    split="train",
                    excluded_words=hidden_words,
                    store_donor_residuals=("generator_hybrid" in requested_synth_arms),
                )

            if args.external_sentences_file is not None:
                prompt_source = "external_file"
                raw_prompts = load_sentences_file(args.external_sentences_file)
                target_prompts = filter_external_sentences(raw_prompts, all_val_texts)
                if not target_prompts:
                    raise ValueError("No external sentences survived /val decontamination")
            else:
                prompt_source = "carrier_word_template"
                target_prompts = synthesize_target_prompts(
                    hidden_words,
                    hidden_train_texts,
                    all_val_texts,
                    n_needed=max(args.n_synth_trials, 64),
                    seed=seeds[0] + 313,
                )

            if splice_bank is not None:
                avail_phones = set(splice_bank.monophones.keys()) | {"SIL"}
                spliceable = [
                    s for s in target_prompts if set(codec.encode_phones(s)).issubset(avail_phones)
                ]
                if spliceable:
                    target_prompts = spliceable

        # 5. Matched optimizer step budget across every arm.
        steps_per_epoch = (
            int(args.steps_per_epoch)
            if args.steps_per_epoch is not None
            else max(1, math.ceil(len(hidden_train_ids) / args.batch_size))
        )

        # 6. Train all requested (arm, seed) runs.
        arm_seed_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
        synth_bank_paths: dict[str, dict[str, str]] = {}
        seen_match_by_seed: dict[str, dict[str, Any]] = {}

        for seed in seeds:
            seen_train_ids, seen_match_report = build_size_matched_seen_ids(
                all_train_ids,
                hidden_train_ids,
                excluded_train_ids,
                days_by_id=train_days_by_id,
                lengths_by_id=train_lengths_by_id,
                seed=seed,
            )
            seen_match_by_seed[str(seed)] = seen_match_report
            if len(seen_train_ids) != len(hidden_train_ids) or not seen_match_report["per_day_count_matched"]:
                raise RuntimeError("Per-day size matching invariant violated between seen and hidden arms")

            for arm in arms:
                arm_dir = out / f"{arm}_s{seed}"
                arm_dir.mkdir(parents=True, exist_ok=True)
                synth_records: list[SyntheticRecord] | None = None

                if arm in SYNTH_RUNNER_ARMS:
                    assert canonical_map is not None
                    if arm == "control_splice":
                        builder_arm = "deranged"
                        deranged_source = "splice"
                    elif arm == "control_generator":
                        builder_arm = "deranged"
                        deranged_source = "generator"
                    else:
                        builder_arm = arm
                        deranged_source = "auto"

                    builder = SyntheticCorpusBuilder(
                        arm=builder_arm,
                        g2p_fn=codec.encode_phones,
                        splice_bank=splice_bank,
                        generator=generator,
                        seen_fraction=args.seen_fraction,
                        seed=seed + 100 * (SYNTH_RUNNER_ARMS.index(arm) + 1),
                        phone_vocab=codec.id_to_piece,
                        deranged_source=deranged_source,
                        train_trials=aligned_hidden_trials,
                    )
                    synth_records, synth_meta = builder.build(
                        seen_texts=hidden_train_texts,
                        target_texts=target_prompts,
                        forbidden_eval_texts=all_val_texts,
                        days=sorted(set(int(train.days[i]) for i in hidden_train_ids)),
                        n_total=args.n_synth_trials,
                        hidden_words=hidden_words,
                        split="train",
                        train_trials=aligned_hidden_trials,
                    )
                    synth_records, lead_meta = prepend_matched_lead_in(
                        synth_records,
                        lead_in_dist,
                        arm=arm,
                        splice_bank=splice_bank,
                        generator=generator,
                        canonical_map=canonical_map,
                        seed=seed + 2000 + 37 * SYNTH_RUNNER_ARMS.index(arm),
                    )
                    synth_meta["runner_arm"] = arm
                    synth_meta["deranged_source"] = deranged_source if builder_arm == "deranged" else None
                    synth_meta["source_pool_trial_ids"] = [int(i) for i in hidden_train_ids]
                    synth_meta["source_pool_hidden_word_overlap"] = 0
                    synth_meta.update(lead_meta)
                    bank_path = save_synthetic_bank(arm_dir / "synthetic_bank.npz", synth_records, synth_meta)
                    synth_bank_paths.setdefault(arm, {})[str(seed)] = str(bank_path)

                real_ids_for_arm = seen_train_ids if arm == "seen" else hidden_train_ids
                train_id_payload: dict[str, Any] = {
                    "arm": arm,
                    "seed": seed,
                    "n_real_train": len(real_ids_for_arm),
                    "train_ids": [int(i) for i in real_ids_for_arm],
                    "hidden_word_overlap_count": int(
                        sum(1 for i in real_ids_for_arm if set(normalize_words(train.reference(i))) & hidden_set)
                    ),
                }
                if arm == "seen":
                    train_id_payload.update(seen_match_report)
                fd.write_json(arm_dir / "train_ids.json", train_id_payload)

                res = train_single_gru_arm(
                    arm=arm,
                    seed=seed,
                    train_split=train,
                    val_split=val,
                    real_train_ids=real_ids_for_arm,
                    real_phone_ids=real_phone_ids,
                    synth_records=synth_records,
                    select_epoch_mode=args.select_epoch,
                    select_val_ids=select_val_ids,
                    report_val_ids=report_val_ids,
                    val_ref_phones=val_ref_phones,
                    hidden_set=hidden_set,
                    codec=codec,
                    epochs=args.epochs,
                    steps_per_epoch=steps_per_epoch,
                    batch_size=args.batch_size,
                    mix_ratio=args.mix_ratio,
                    lr=args.lr,
                    device=args.device,
                    hidden_dim=args.hidden_dim,
                    num_layers=args.num_layers,
                    out_dir=arm_dir,
                )
                arm_seed_runs[arm].append(res)

    # 7. Aggregate per-arm stratified metrics (including hidden_word_spans) and per-trial arrays.
    arm_summaries: dict[str, Any] = {}
    arm_trial_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    arm_span_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    arm_seed_stratum_rates: dict[str, dict[str, list[float | None]]] = {}

    n_report_val = len(report_val_ids)
    for arm in arms:
        runs = arm_seed_runs[arm]
        edits_mat = np.zeros((len(runs), n_report_val), dtype=np.float64)
        ph_mat = np.zeros((len(runs), n_report_val), dtype=np.float64)
        span_edits_mat = np.zeros((len(runs), n_report_val), dtype=np.float64)
        span_ph_mat = np.zeros((len(runs), n_report_val), dtype=np.float64)

        for s_i, r in enumerate(runs):
            for pos, row in enumerate(r["val_rows"]):
                edits_mat[s_i, pos] = float(row["edits"])
                ph_mat[s_i, pos] = float(row["phonemes"])
                span_edits_mat[s_i, pos] = float(row["hidden_span_edits"])
                span_ph_mat[s_i, pos] = float(row["hidden_span_phones"])

        mean_edits = edits_mat.mean(axis=0)
        mean_ph = ph_mat.mean(axis=0)
        mean_span_edits = span_edits_mat.mean(axis=0)
        mean_span_ph = span_ph_mat.mean(axis=0)
        arm_trial_arrays[arm] = (mean_edits, mean_ph)
        arm_span_arrays[arm] = (mean_span_edits, mean_span_ph)

        strata_metrics: dict[str, Any] = {}
        seed_rates: dict[str, list[float | None]] = {}

        # Hidden-word-span PER stratum (I9).
        span_pos = [pos for pos in range(n_report_val) if mean_span_ph[pos] > 0.0]
        if not span_pos:
            strata_metrics["hidden_word_spans"] = {"per": None, "edits": 0.0, "phonemes": 0.0, "trials": 0}
            seed_rates["hidden_word_spans"] = [None for _ in runs]
        else:
            se_s = float(mean_span_edits[span_pos].sum())
            sp_s = float(mean_span_ph[span_pos].sum())
            strata_metrics["hidden_word_spans"] = {
                "per": float(se_s / max(sp_s, 1.0)),
                "edits": se_s,
                "phonemes": sp_s,
                "trials": len(span_pos),
            }
            seed_rates["hidden_word_spans"] = [
                float(span_edits_mat[s_i, span_pos].sum() / max(span_ph_mat[s_i, span_pos].sum(), 1.0))
                for s_i in range(len(runs))
            ]

        for tag, idxs in val_trial_tags.items():
            if not idxs:
                strata_metrics[tag] = {"per": None, "edits": 0.0, "phonemes": 0.0, "trials": 0}
                seed_rates[tag] = [None for _ in runs]
            else:
                e_s = float(mean_edits[idxs].sum())
                p_s = float(mean_ph[idxs].sum())
                strata_metrics[tag] = {
                    "per": float(e_s / max(p_s, 1.0)),
                    "edits": e_s,
                    "phonemes": p_s,
                    "trials": len(idxs),
                }
                seed_rates[tag] = [
                    float(edits_mat[s_i, idxs].sum() / max(ph_mat[s_i, idxs].sum(), 1.0))
                    for s_i in range(len(runs))
                ]

        arm_seed_stratum_rates[arm] = seed_rates

        tok_real_tot = int(sum(r["token_accounting"]["real_valid_tokens"] for r in runs))
        tok_synth_tot = int(sum(r["token_accounting"]["synth_valid_tokens"] for r in runs))
        drop_real_tot = int(sum(r["token_accounting"]["real_dropped_trials"] for r in runs))
        drop_synth_tot = int(sum(r["token_accounting"]["synth_dropped_trials"] for r in runs))
        tok_denom = tok_real_tot + tok_synth_tot

        arm_summaries[arm] = {
            "n_seeds": len(runs),
            "n_real_train": runs[0]["n_real_train"],
            "n_synth_bank": runs[0]["n_synth_bank"],
            "steps_per_epoch": runs[0]["steps_per_epoch"],
            "total_optimizer_steps": [r["total_optimizer_steps"] for r in runs],
            "selected_epochs": [r["selected_epoch"] for r in runs],
            "trainable_parameters": runs[0]["trainable_parameters"],
            "overall_per": strata_metrics["overall"]["per"],
            "hidden_span_per": strata_metrics["hidden_word_spans"]["per"],
            "hidden_trial_per": strata_metrics["hidden_word_trials"]["per"],
            "token_accounting": {
                "real_valid_tokens": tok_real_tot,
                "synth_valid_tokens": tok_synth_tot,
                "real_dropped_trials": drop_real_tot,
                "synth_dropped_trials": drop_synth_tot,
                "synth_token_share": float(tok_synth_tot / tok_denom) if tok_denom > 0 else 0.0,
                "per_seed": [r["token_accounting"] for r in runs],
            },
            "strata": strata_metrics,
        }

    # 8. Paired trial bootstrap 95% CIs + per-seed contrasts (C5, I9, I13).
    comparison_pairs = [
        ("hidden_minus_seen", "hidden", "seen"),
        ("splice_minus_hidden", "splice", "hidden"),
        ("control_splice_minus_hidden", "control_splice", "hidden"),
        ("splice_minus_control_splice", "splice", "control_splice"),
        ("generator_minus_hidden", "generator", "hidden"),
        ("control_generator_minus_hidden", "control_generator", "hidden"),
        ("generator_minus_control_generator", "generator", "control_generator"),
        ("generator_minus_splice", "generator", "splice"),
        ("generator_hybrid_minus_splice", "generator_hybrid", "splice"),
        ("generator_hybrid_minus_control_generator", "generator_hybrid", "control_generator"),
    ]
    paired_bootstrap: dict[str, dict[str, Any]] = {}
    per_seed_contrasts: dict[str, dict[str, Any]] = {}
    contrast_strata = ("hidden_word_spans", "hidden_word_trials", "overall", "non_hidden_frequent_trials")

    for pair_idx, (label, arm_a, arm_b) in enumerate(comparison_pairs):
        if arm_a not in arm_trial_arrays or arm_b not in arm_trial_arrays:
            continue
        ea, da = arm_trial_arrays[arm_a]
        eb, db = arm_trial_arrays[arm_b]
        sea, sda = arm_span_arrays[arm_a]
        seb, sdb = arm_span_arrays[arm_b]
        paired_bootstrap[label] = {}
        per_seed_contrasts[label] = {}
        for tag_idx, tag in enumerate(contrast_strata):
            if tag == "hidden_word_spans":
                span_idxs = [p for p in range(n_report_val) if sda[p] > 0.0 and sdb[p] > 0.0]
                paired_bootstrap[label][tag] = paired_ratio_bootstrap(
                    sea[span_idxs],
                    sda[span_idxs],
                    seb[span_idxs],
                    sdb[span_idxs],
                    n_draws=args.bootstrap_draws,
                    seed=seeds[0] + 10000 + pair_idx * 97 + tag_idx,
                )
            else:
                idxs = val_trial_tags[tag]
                paired_bootstrap[label][tag] = paired_ratio_bootstrap(
                    ea[idxs],
                    da[idxs],
                    eb[idxs],
                    db[idxs],
                    n_draws=args.bootstrap_draws,
                    seed=seeds[0] + 10000 + pair_idx * 97 + tag_idx,
                )
            per_seed_contrasts[label][tag] = _across_seed_summary(
                seeds,
                arm_seed_stratum_rates[arm_a][tag],
                arm_seed_stratum_rates[arm_b][tag],
            )

    # 9. Pre-registered verdict block & safe gap_closed_fraction (C5, I9, I14, M4).
    def _stratum_per(arm_name: str, tag: str) -> float | None:
        if arm_name not in arm_summaries:
            return None
        return arm_summaries[arm_name]["strata"][tag]["per"]

    has_hidden_spans = bool(
        arms and arm_summaries[arms[0]]["strata"]["hidden_word_spans"]["trials"] > 0
    )
    primary_stratum = (
        "hidden_word_spans"
        if has_hidden_spans
        else ("hidden_word_trials" if val_trial_tags["hidden_word_trials"] else "overall")
    )

    h_span = _stratum_per("hidden", "hidden_word_spans")
    s_span = _stratum_per("seen", "hidden_word_spans")
    h_trial = _stratum_per("hidden", "hidden_word_trials")
    s_trial = _stratum_per("seen", "hidden_word_trials")

    exposure_delta_span = None if (h_span is None or s_span is None) else float(h_span - s_span)
    exposure_delta_trial = None if (h_trial is None or s_trial is None) else float(h_trial - s_trial)
    exposure_gate_passed: bool | None = (
        None if exposure_delta_span is None else bool(exposure_delta_span >= 0.05)
    )

    # I14: Return None for gap_closed_fraction whenever not exposure_gate_passed!
    gap_closed: dict[str, dict[str, float | None]] = {}
    if "hidden" in arm_summaries and "seen" in arm_summaries:
        for tag in ("hidden_word_spans", "hidden_word_trials", "overall"):
            h_err = _stratum_per("hidden", tag)
            s_err = _stratum_per("seen", tag)
            gap_closed[tag] = {}
            if not exposure_gate_passed or h_err is None or s_err is None:
                for arm in requested_synth_arms:
                    gap_closed[tag][arm] = None
                continue
            gap = float(h_err) - float(s_err)
            if gap <= 0.0:
                for arm in requested_synth_arms:
                    gap_closed[tag][arm] = None
                continue
            for arm in requested_synth_arms:
                a_err = _stratum_per(arm, tag)
                gap_closed[tag][arm] = None if a_err is None else float((float(h_err) - float(a_err)) / gap)

    sp_primary = _stratum_per("splice", primary_stratum)
    csp_primary = _stratum_per("control_splice", primary_stratum)
    g_primary = _stratum_per("generator", primary_stratum)
    cg_primary = _stratum_per("control_generator", primary_stratum)

    def _contrast_ci_below_zero(name: str) -> bool | None:
        c = paired_bootstrap.get(name, {}).get(primary_stratum)
        if not c or c.get("ci95_hi") is None:
            return None
        return bool(float(c["ci95_hi"]) < 0.0)

    splice_beats_control_splice = (
        None if (sp_primary is None or csp_primary is None) else bool(sp_primary < csp_primary)
    )
    generator_beats_control_generator = (
        None if (g_primary is None or cg_primary is None) else bool(g_primary < cg_primary)
    )
    generator_beats_splice = (
        None if (g_primary is None or sp_primary is None) else bool(g_primary < sp_primary)
    )
    splice_beats_control_splice_ci = _contrast_ci_below_zero("splice_minus_control_splice")
    generator_beats_control_generator_ci = _contrast_ci_below_zero("generator_minus_control_generator")
    generator_beats_splice_ci = _contrast_ci_below_zero("generator_minus_splice")

    # M4: frequent_guardrail_ok must be None when no hidden arm ran.
    freq_hidden = _stratum_per("hidden", "non_hidden_frequent_trials")
    if "hidden" in arm_summaries and freq_hidden is not None and requested_synth_arms:
        freq_deltas = {
            arm: float(_stratum_per(arm, "non_hidden_frequent_trials") - freq_hidden)
            for arm in requested_synth_arms
            if _stratum_per(arm, "non_hidden_frequent_trials") is not None
        }
        if freq_deltas:
            max_freq_deg: float | None = max(freq_deltas.values())
            frequent_guardrail_ok: bool | None = bool(max_freq_deg <= float(args.guardrail_tol))
        else:
            max_freq_deg = None
            frequent_guardrail_ok = None
    else:
        freq_deltas = {}
        max_freq_deg = None
        frequent_guardrail_ok = None

    verdict = {
        "primary_stratum": primary_stratum,
        "exposure_delta_hidden_span_per": exposure_delta_span,
        "exposure_delta_hidden_trial_per": exposure_delta_trial,
        "exposure_delta_hidden_minus_seen": exposure_delta_span,
        "exposure_gate_threshold": 0.05,
        "exposure_gate_passed": exposure_gate_passed,
        "gap_closed_fraction": (
            gap_closed.get(primary_stratum) if exposure_gate_passed else None
        ),
        "splice_beats_control_splice": splice_beats_control_splice,
        "splice_beats_control_splice_ci": splice_beats_control_splice_ci,
        "generator_beats_control_generator": generator_beats_control_generator,
        "generator_beats_control_generator_ci": generator_beats_control_generator_ci,
        "generator_beats_splice": generator_beats_splice,
        "generator_beats_splice_ci": generator_beats_splice_ci,
        "frequent_guardrail_tol": float(args.guardrail_tol),
        "frequent_guardrail_deltas": freq_deltas,
        "max_frequent_degradation": max_freq_deg,
        "frequent_guardrail_ok": frequent_guardrail_ok,
    }

    first_seen_match = seen_match_by_seed[str(seeds[0])]
    summary = {
        "split": "val",
        "val_only": True,
        "cache": str(args.cache),
        "g2p_backend": codec.backend,
        "g2p_fallback_count": int(codec.fallback_count),
        "prompt_source": prompt_source,
        "eval_split_policy": eval_split_policy,
        "select_epoch": args.select_epoch,
        "val_a_count": len(select_val_ids),
        "val_b_count": len(report_val_ids),
        "arms_run": arms,
        "seeds": seeds,
        "epochs": args.epochs,
        "steps_per_epoch": steps_per_epoch,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "mix_ratio": args.mix_ratio,
        "seen_fraction": args.seen_fraction,
        "n_train_total": len(all_train_ids),
        "n_train_hidden_kept": len(hidden_train_ids),
        "n_train_hidden_excluded": len(excluded_train_ids),
        "n_val_total": len(all_val_ids),
        "n_val": len(report_val_ids),
        "per_day_count_matched": bool(first_seen_match["per_day_count_matched"]),
        "seen_vs_hidden_frame_ratio": float(first_seen_match["seen_vs_hidden_frame_ratio"]),
        "seen_matching_by_seed": seen_match_by_seed,
        "hidden_words_count": len(hidden_words),
        "hidden_words_sha256": hidden_sha256,
        "hidden_phone_string_leakage": phone_leakage,
        "alignment": alignment_info,
        "synthetic_banks": synth_bank_paths,
        "lexical_strata_full_train": {
            k: natural_strata[k]
            for k in (
                "total_val_tokens",
                "strata_counts",
                "strata_fractions",
                "total_oov_tokens",
                "oov_triphone_covered_tokens",
                "oov_triphone_unseen_tokens",
                "pooled_oov_diphone_coverage",
                "pooled_oov_triphone_coverage",
                "hidden_tokens",
            )
        },
        "lexical_strata_hidden_train": {
            k: hidden_strata[k]
            for k in (
                "total_val_tokens",
                "strata_counts",
                "strata_fractions",
                "total_oov_tokens",
                "pooled_oov_diphone_coverage",
                "pooled_oov_triphone_coverage",
                "hidden_tokens",
            )
        },
        "val_trial_counts": {k: len(v) for k, v in val_trial_tags.items()},
        "arms": arm_summaries,
        "paired_bootstrap": paired_bootstrap,
        "per_seed_contrasts": per_seed_contrasts,
        "gap_closed_fraction": gap_closed,
        "verdict": verdict,
    }
    fd.write_json(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    result = run(parser().parse_args())
    print(json.dumps(result["verdict"], indent=2))
