"""Fast CPU unit and end-to-end integration tests for the killer-experiment runners."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import WhisperConfig, WhisperForConditionalGeneration, WhisperTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run_synth_killer_gru as gru_runner  # noqa: E402
import run_synth_killer_sirloin as sirloin_runner  # noqa: E402
from bit_experiments import causal_fettuccine_whisper as cw  # noqa: E402
from bit_experiments import fettuccine_data as fd  # noqa: E402
from bit_experiments.compositional_synth import (  # noqa: E402
    CanonicalPhonemeSynth,
    DayCanonicalMap,
    NeuralTrial,
    SyntheticCorpusBuilder,
    load_synthetic_bank,
    normalize_words,
    save_synthetic_bank,
)


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def guard_test_split(monkeypatch):
    """Fail immediately if any code ever attempts to access the locked /test group."""
    original = h5py.Group.__getitem__

    def guarded(group, key):
        if isinstance(key, str):
            parts = (group.name + "/" + key).split("/")
            assert "test" not in parts, f"Forbidden access to locked /test split: {group.name}/{key}"
        return original(group, key)

    monkeypatch.setattr(h5py.Group, "__getitem__", guarded)


def _make_gru_killer_cache(path: Path, *, in_channels: int = 16, seed: int = 11) -> None:
    """Create a 2-day synthetic T15-format HDF5 cache with frequent, hidden-candidate, and OOV words."""
    rng = np.random.default_rng(seed)

    # Frequent non-hidden sentences (words appear > 40 times in train).
    frequent_sents = [
        "cat dog bad",
        "bat bog dot",
        "cab tab cod",
        "cat bog dot",
        "bat dog cab",
        "tab cod bad",
    ]
    # Sentences containing mid-frequency hidden-candidate content words ("bag", "got", "dad"):
    # all their phonemes appear in frequent_sents (just like real T15/T12 Hidden-96),
    # and each appears 8 times in train (within [5, 40]) and >= 1 time in val_a and val_b.
    hidden_cand_sents = [
        "cat bag dog",
        "bat bag dot",
        "cab got bad",
        "tab got cod",
        "dog dad bog",
        "cat dad cab",
    ]

    train_sents: list[str] = []
    train_days: list[int] = []
    for day in (0, 1):
        for _ in range(12):
            for s in frequent_sents:
                train_sents.append(s)
                train_days.append(day)
        for s in hidden_cand_sents:
            train_sents.append(s)
            train_days.append(day)
            train_sents.append(s)
            train_days.append(day)

    # Ensure BOTH within-day even (val_a) and odd (val_b) folds contain frequent AND hidden words.
    val_sents = [
        "cat dog bad",         # day 0, pos 0 (val_a): frequent
        "cat bag dog",         # day 0, pos 1 (val_b): hidden
        "dog dad bog",         # day 0, pos 2 (val_a): hidden
        "cat dog bad",         # day 0, pos 3 (val_b): frequent
        "bat bog dot",         # day 1, pos 0 (val_a): frequent
        "cab got bad",         # day 1, pos 1 (val_b): hidden
        "bat xzqplm dot",      # day 1, pos 2 (val_a): natural OOV unseen diphone
        "tab bag got",         # day 1, pos 3 (val_b): hidden
        "cat kag bad",         # day 0, pos 4 (val_a): natural OOV seen diphone
        "dog dad bog",         # day 1, pos 4 (val_a): hidden
    ]
    val_days = [0, 0, 0, 0, 1, 1, 1, 1, 0, 1]

    test_sents = ["forbidden test sentence"]
    test_days = [0]

    with h5py.File(path, "w") as f:
        f.attrs["dataset"] = "brandman_2024_text"
        for split_name, sents, days in (
            ("train", train_sents, train_days),
            ("val", val_sents, val_days),
            ("test", test_sents, test_days),
        ):
            g = f.create_group(split_name)
            n = len(sents)
            g["day_idx"] = np.asarray(days, dtype=np.int64)
            g["block"] = np.arange(n, dtype=np.int64)
            g["trial_num"] = np.arange(n, dtype=np.int64)
            g["day"] = [json.dumps([2024, 1, int(d + 1)]) for d in days]
            g["sentence"] = sents
            lengths = [64 + (i % 4) * 4 for i in range(n)]
            offsets = np.r_[0, np.cumsum(lengths)].astype(np.int64)
            g["offsets"] = offsets
            g["spikes"] = rng.normal(0.0, 1.0, size=(int(offsets[-1]), in_channels)).astype(np.float32)


def _make_tiny_sirloin_checkpoint(
    ckpt_dir: Path,
    *,
    in_channels: int = 16,
    d_model: int = 16,
    excluded_words: list[str] | None = None,
    day_input_mode: str = "none",
    day_ids: list[int] | None = None,
    unfreeze_encoder_ln: bool = False,
    prefix_sink_bins: int = 0,
    dual_mask_bidir_prob: float = 0.0,
    stop_mode: str = "eos",
    final_flush_pad_ms: float = 0.0,
) -> tuple[cw.CausalFettuccineWhisper, WhisperTokenizerFast]:
    """Create a tiny 2-layer CausalFettuccineWhisper checkpoint directory (backbone + run.json + BEST.pt)."""
    vocab = {
        "<|endoftext|>": 0,
        "<|startoftranscript|>": 1,
        "<|notimestamps|>": 2,
        "<|nocaptions|>": 3,
        "cat": 4,
        " dog": 5,
        " bad": 6,
        "bat": 7,
        " bog": 8,
        " dot": 9,
        "cab": 10,
        " tab": 11,
        " cod": 12,
        " bag": 13,
        " got": 14,
        " dad": 15,
        "bag": 16,
        "got": 17,
        "dad": 18,
        " doggy": 19,
    }
    tok_backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    tok_backend.pre_tokenizer = pre_tokenizers.Split(pattern=" ", behavior="merged_with_next")
    tokenizer = WhisperTokenizerFast(
        tokenizer_object=tok_backend,
        bos_token="<|startoftranscript|>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        unk_token="<|endoftext|>",
    )

    cfg = WhisperConfig(
        vocab_size=32,
        num_mel_bins=80,
        d_model=d_model,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        max_source_positions=128,
        max_target_positions=32,
        pad_token_id=0,
        eos_token_id=0,
        bos_token_id=1,
        decoder_start_token_id=1,
        suppress_tokens=[3],
        begin_suppress_tokens=[0, 3],
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(17)
    backbone = WhisperForConditionalGeneration(cfg)
    backbone.generation_config.suppress_tokens = [3]
    backbone.generation_config.begin_suppress_tokens = [0, 3]
    backbone.generation_config.alignment_heads = [[0, 0], [1, 1]]

    backbone_dir = ckpt_dir / "backbone"
    backbone_dir.mkdir(parents=True, exist_ok=True)
    backbone.save_pretrained(backbone_dir)
    tokenizer.save_pretrained(backbone_dir)

    widths = (16, 8, 8, 8)
    model = cw.CausalFettuccineWhisper(
        backbone,
        widths=widths,
        in_channels=in_channels,
        chunk_bins=16,
        lookahead_bins=0,
        stop_mode=stop_mode,
        wait_token_id=3,
        max_source_positions=128,
        causal_unet=True,
        unet_causal_mode="frame_ln",
        lora_rank=4,
        lora_targets="attn_cross_all",
        lora_dropout=0.0,
        unfreeze_encoder_ln=unfreeze_encoder_ln,
        prefix_sink_bins=prefix_sink_bins,
        dual_mask_bidir_prob=dual_mask_bidir_prob,
        day_input_mode=day_input_mode,
        day_ids=day_ids,
    )
    model.dataset = "brandman_2024_text"

    run_info: dict[str, object] = {
        "dataset": "brandman_2024_text",
        "in_channels": in_channels,
        "adapter_widths": list(widths),
        "chunk_bins": 16,
        "lookahead_bins": 0,
        "stop_mode": stop_mode,
        "wait_token_id": 3,
        "max_source_positions": 128,
        "causal_unet": True,
        "unet_causal_mode": "frame_ln",
        "lora_rank": 4,
        "lora_targets": "attn_cross_all",
        "lora_dropout": 0.0,
        "unfreeze_encoder_ln": unfreeze_encoder_ln,
        "prefix_sink_bins": prefix_sink_bins,
        "dual_mask_bidir_prob": dual_mask_bidir_prob,
        "day_input_mode": day_input_mode,
        "settings": {
            "final_flush_pad_ms": final_flush_pad_ms,
        },
    }
    if day_ids is not None:
        run_info["manifest"] = {"past": list(day_ids)}
    if excluded_words is not None:
        norm_excl = sorted({tok for w in excluded_words for tok in normalize_words(w)})
        run_info["excluded_words_sha256"] = hashlib.sha256(
            json.dumps(norm_excl, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    fd.write_json(ckpt_dir / "run.json", run_info)
    fd.save_checkpoint(ckpt_dir / "BEST.pt", {"model": cw.learned_state(model), "epoch": 1})
    return model, tokenizer


def _make_tiny_synth_bank(
    path: Path,
    *,
    in_channels: int = 16,
    arm: str = "generator",
    seed: int = 9,
) -> Path:
    rng = np.random.default_rng(seed)
    codec = gru_runner.ResilientPhonemeCodec(allow_rule_fallback=True)
    phrases = ["cat dog bad", "bat bog dot", "cab tab cod"]
    trials: list[NeuralTrial] = []
    for day in (0, 1):
        for _ in range(3):
            for text in phrases:
                phones = codec.encode_phones(text)
                n_bins = max(48, len(phones) * 4)
                spans = gru_runner._uniform_spans(phones, n_bins)
                trials.append(
                    NeuralTrial(
                        spikes=rng.normal(size=(n_bins, in_channels)).astype(np.float32),
                        day=day,
                        text=text,
                        spans=tuple(spans),
                        split="train",
                    )
                )
    cmap = DayCanonicalMap.fit(trials, dataset=None, split="train", rotation_mode="identity")
    gen = CanonicalPhonemeSynth.fit(trials, cmap, split="train", excluded_words=["zebra", "mango"])
    builder = SyntheticCorpusBuilder(
        arm=arm,
        g2p_fn=codec.encode_phones,
        generator=gen,
        seen_fraction=0.5,
        seed=seed,
        phone_vocab=codec.id_to_piece,
        deranged_source="generator",
        train_trials=trials,
    )
    records, meta = builder.build(
        seen_texts=phrases,
        target_texts=["cat zebra bog dot", "bat mango cod bad"],
        forbidden_eval_texts=["unrelated forbidden eval prompt"],
        days=[0, 1],
        n_total=8,
        hidden_words=["zebra", "mango"],
        split="train",
        train_trials=trials,
    )
    return save_synthetic_bank(path, records, meta)


# --------------------------------------------------------------------------- #
# Test 1: GRU Killer End-to-End 6 Default Arms + Zero Leakage + Verdict + Lock
# --------------------------------------------------------------------------- #

def test_gru_killer_end_to_end_five_arms_and_zero_leakage(tmp_path: Path) -> None:
    cache_path = tmp_path / "t15_tiny.h5"
    out_dir = tmp_path / "gru_out"
    _make_gru_killer_cache(cache_path, in_channels=16)

    # --split test must be strictly rejected before touching cache.
    bad_args = gru_runner.parser().parse_args(
        ["--cache", str(cache_path), "--out", str(tmp_path / "bad"), "--split", "test"]
    )
    with pytest.raises(ValueError, match="strictly forbidden"):
        gru_runner.run(bad_args)

    args = gru_runner.parser().parse_args(
        [
            "--cache",
            str(cache_path),
            "--out",
            str(out_dir),
            "--seeds",
            "42",
            "--epochs",
            "2",
            "--steps-per-epoch",
            "3",
            "--batch-size",
            "8",
            "--mix-ratio",
            "0.25",
            "--seen-fraction",
            "0.5",
            "--aligner-epochs",
            "1",
            "--max-aligner-per",
            "1.0",
            "--n-synth-trials",
            "20",
            "--bootstrap-draws",
            "200",
            "--hidden-dim",
            "16",
            "--num-layers",
            "1",
            "--allow-rule-g2p",
            "--device",
            "cpu",
            "--val-only",
        ]
    )
    summary = gru_runner.run(args)
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "hidden_words.json").is_file()
    assert summary["eval_split_policy"] == "last_epoch_full_val"
    assert summary["val_a_count"] == 0
    assert summary["val_b_count"] == 10
    assert summary["prompt_source"] == "carrier_word_template"
    assert summary["per_day_count_matched"] is True
    assert 0.9 <= summary["seen_vs_hidden_frame_ratio"] <= 1.1
    assert summary["hidden_phone_string_leakage"]["has_phone_string_leakage"] is False

    hw_data = json.loads((out_dir / "hidden_words.json").read_text())
    hidden_words = set(hw_data["hidden_words"])
    assert len(hidden_words) > 0
    assert hidden_words.issubset({"bag", "got", "dad"})

    # Zero hidden words in hidden/control_splice/control_generator/splice/generator train indices or synth pools.
    with h5py.File(cache_path, "r") as f:
        train_texts = f["train/sentence"].asstr()[:].tolist()

    expected_arms = ("seen", "hidden", "control_splice", "control_generator", "splice", "generator")
    assert tuple(summary["arms_run"]) == expected_arms

    for arm in ("hidden", "control_splice", "control_generator", "splice", "generator"):
        audit = json.loads((out_dir / f"{arm}_s42/train_ids.json").read_text())
        assert audit["hidden_word_overlap_count"] == 0
        for tid in audit["train_ids"]:
            assert not (set(normalize_words(train_texts[tid])) & hidden_words)

    for arm in ("control_splice", "control_generator", "splice", "generator"):
        bank_path = Path(summary["synthetic_banks"][arm]["42"])
        assert bank_path.is_file()
        records, meta = load_synthetic_bank(bank_path)
        assert len(records) == 20
        assert meta["source_pool_hidden_word_overlap"] == 0
        assert meta["actual_seen_fraction"] == pytest.approx(0.5)
        if arm == "control_splice":
            assert meta["deranged_source"] == "splice"
        elif arm == "control_generator":
            assert meta["deranged_source"] == "generator"
        for tid in meta["source_pool_trial_ids"]:
            assert not (set(normalize_words(train_texts[tid])) & hidden_words)
        for rec in records:
            if rec.domain == "seen":
                assert not (set(normalize_words(rec.text)) & hidden_words)

    assert summary["alignment"]["hidden_word_overlap_count"] == 0
    assert summary["alignment"]["aligner_val_per"] is not None

    # Exact size matching between seen and hidden baselines.
    assert summary["arms"]["seen"]["n_real_train"] == summary["arms"]["hidden"]["n_real_train"]
    seen_audit = json.loads((out_dir / "seen_s42/train_ids.json").read_text())
    assert seen_audit["n_real_train"] == summary["n_train_hidden_kept"]
    assert seen_audit["hidden_word_overlap_count"] > 0
    assert seen_audit["per_day_count_matched"] is True

    # Matched optimizer steps across all 6 arms.
    for arm in expected_arms:
        assert arm in summary["arms"]
        assert summary["arms"][arm]["total_optimizer_steps"] == [6]
        assert summary["arms"][arm]["overall_per"] is not None
        assert summary["arms"][arm]["hidden_span_per"] is not None
        assert summary["arms"][arm]["hidden_trial_per"] is not None

    # Paired bootstrap CIs and per-seed contrasts with per-source matched controls.
    for comp in (
        "hidden_minus_seen",
        "splice_minus_hidden",
        "control_splice_minus_hidden",
        "splice_minus_control_splice",
        "generator_minus_hidden",
        "control_generator_minus_hidden",
        "generator_minus_control_generator",
        "generator_minus_splice",
    ):
        assert comp in summary["paired_bootstrap"]
        assert comp in summary["per_seed_contrasts"]
        for stratum in ("hidden_word_spans", "hidden_word_trials", "overall"):
            ci = summary["paired_bootstrap"][comp][stratum]
            assert ci["n_trials"] > 0
            assert ci["ci95_lo"] <= ci["ci95_hi"]

    assert "hidden_word_spans" in summary["gap_closed_fraction"]
    assert "hidden_word_trials" in summary["gap_closed_fraction"]
    for arm in ("control_splice", "control_generator", "splice", "generator"):
        assert arm in summary["gap_closed_fraction"]["hidden_word_spans"]

    verdict = summary["verdict"]
    for key in (
        "exposure_gate_passed",
        "splice_beats_control_splice",
        "generator_beats_control_generator",
        "generator_beats_splice",
        "frequent_guardrail_ok",
    ):
        assert key in verdict
        assert isinstance(verdict[key], bool)


# --------------------------------------------------------------------------- #
# Test 2: SIRLOIN --freeze-whisper-backbone Exact Bit-for-Bit Parameter Lock
# --------------------------------------------------------------------------- #

def test_sirloin_freeze_whisper_backbone_exact_parameter_lock(tmp_path: Path, monkeypatch) -> None:
    cache_path = tmp_path / "sirloin_cache.h5"
    ckpt_dir = tmp_path / "sirloin_ckpt"
    bank_path = tmp_path / "synth_bank.npz"
    out_dir = tmp_path / "sirloin_out"

    _make_gru_killer_cache(cache_path, in_channels=16)
    _make_tiny_sirloin_checkpoint(ckpt_dir, in_channels=16, d_model=16)
    _make_tiny_synth_bank(bank_path, in_channels=16)

    real_freeze = sirloin_runner.apply_backbone_freeze
    captured: dict[str, object] = {}

    def _capturing_freeze(model, freeze_whisper: bool = True):
        report = real_freeze(model, freeze_whisper=freeze_whisper)
        captured["model"] = model
        captured["whisper_before"] = {k: v.detach().cpu().clone() for k, v in model.whisper.state_dict().items()}
        captured["adapter_before"] = {k: v.detach().cpu().clone() for k, v in model.adapter.state_dict().items()}
        return report

    monkeypatch.setattr(sirloin_runner, "apply_backbone_freeze", _capturing_freeze)

    args = sirloin_runner.parser().parse_args(
        [
            "--cache",
            str(cache_path),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--out",
            str(out_dir),
            "--synthetic-bank",
            str(bank_path),
            "--mix-ratio",
            "0.5",
            "--freeze-whisper-backbone",
            "--epochs",
            "2",
            "--max-steps",
            "2",
            "--batch-size",
            "4",
            "--lr",
            "1e-2",
            "--beam-size",
            "1",
            "--max-tokens",
            "8",
            "--bootstrap-draws",
            "100",
            "--allow-rule-g2p",
            "--device",
            "cpu",
            "--val-only",
        ]
    )
    summary = sirloin_runner.run(args)
    assert summary["steps_completed"] == 2
    assert summary["checkpoint_state_key"] == "model"
    assert summary["freeze_report"]["freeze_whisper"] is True
    assert summary["freeze_report"]["whisper_trainable_params"] == 0
    assert summary["freeze_report"]["non_frontend_trainable_params"] == 0
    assert summary["freeze_report"]["frontend_trainable_params"] > 0

    model = captured["model"]
    assert isinstance(model, cw.CausalFettuccineWhisper)
    whisper_before: dict[str, torch.Tensor] = captured["whisper_before"]  # type: ignore[assignment]
    adapter_before: dict[str, torch.Tensor] = captured["adapter_before"]  # type: ignore[assignment]

    whisper_after = model.whisper.state_dict()
    assert set(whisper_after.keys()) == set(whisper_before.keys())
    lora_keys = [k for k in whisper_after if k.endswith((".a.weight", ".b.weight"))]
    assert len(lora_keys) > 0, "Expected encoder + cross-attention LoRA tensors inside model.whisper"
    for k, before_t in whisper_before.items():
        after_t = whisper_after[k].detach().cpu()
        assert torch.equal(before_t, after_t), f"Frozen Whisper tensor mutated during training: {k}"

    adapter_after = model.adapter.state_dict()
    changed_adapter = [
        k for k, before_t in adapter_before.items() if not torch.equal(before_t, adapter_after[k].detach().cpu())
    ]
    assert len(changed_adapter) > 0, "Expected neural adapter parameters to update during training"
    assert "project.weight" in changed_adapter

    assert (out_dir / "summary.json").is_file()
    assert "overall_wer_trained_minus_base" in summary["paired_bootstrap_vs_base"]
    for st in ("seen", "rare", "hidden", "oov_seen_diphones", "oov_unseen_diphones"):
        assert st in summary["trained_val"]["strata"]


# --------------------------------------------------------------------------- #
# Test 3: SIRLOIN --exclude-words-file, --val-only Lock & False Target Subs
# --------------------------------------------------------------------------- #

def test_sirloin_exclude_words_and_false_target_substitution_metric(tmp_path: Path) -> None:
    # Part A: Exact unit test of count_false_target_substitutions.
    target_words = ["zebra", "mango"]
    refs = [
        "the zebra ran fast",       # zebra -> true hit
        "the zebra ate apples",     # zebra -> miss (substituted with horse)
        "the dog ran fast",         # dog -> false sub to zebra
        "the cat slept here",       # extra inserted mango -> false insertion
        "the zebra saw a bird",     # zebra -> cross-target sub to mango (1 miss + 1 false sub!)
        "the cat sat down",         # non-target sub (cat -> rat): NOT a false target sub
    ]
    hyps = [
        "the zebra ran fast",
        "the horse ate apples",
        "the zebra ran fast",
        "the mango cat slept here",
        "the mango saw a bird",
        "the rat sat down",
    ]
    metrics = sirloin_runner.count_false_target_substitutions(refs, hyps, target_words)
    assert metrics["target_word_count"] == 2
    assert metrics["target_ref_count"] == 3
    assert metrics["true_hits"] == 1
    assert metrics["target_misses"] == 2
    assert metrics["false_substitutions"] == 2
    assert metrics["false_insertions"] == 1
    assert metrics["false_total"] == 3
    assert metrics["target_recall"] == pytest.approx(1 / 3)
    assert metrics["target_precision"] == pytest.approx(1 / 4)
    assert metrics["per_trial_false"] == [0, 0, 1, 1, 1, 0]

    # Part B: --exclude-words-file with matching checkpoint excluded_words_sha256 & --split test refused.
    cache_path = tmp_path / "sirloin_excl.h5"
    ckpt_dir = tmp_path / "sirloin_excl_ckpt"
    out_dir = tmp_path / "sirloin_excl_out"
    excl_file = tmp_path / "excluded.json"
    excl_file.write_text(json.dumps(["bag", "got"]), encoding="utf-8")

    _make_gru_killer_cache(cache_path, in_channels=16)
    _make_tiny_sirloin_checkpoint(ckpt_dir, in_channels=16, d_model=16, excluded_words=["bag", "got"])

    bad_args = sirloin_runner.parser().parse_args(
        [
            "--cache",
            str(cache_path),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--out",
            str(tmp_path / "bad_sirloin"),
            "--split",
            "test",
        ]
    )
    with pytest.raises(ValueError, match="strictly forbidden"):
        sirloin_runner.run(bad_args)

    args = sirloin_runner.parser().parse_args(
        [
            "--cache",
            str(cache_path),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--out",
            str(out_dir),
            "--exclude-words-file",
            str(excl_file),
            "--freeze-whisper-backbone",
            "--epochs",
            "1",
            "--max-steps",
            "1",
            "--batch-size",
            "4",
            "--max-tokens",
            "6",
            "--bootstrap-draws",
            "50",
            "--allow-rule-g2p",
            "--device",
            "cpu",
            "--val-only",
        ]
    )
    summary = sirloin_runner.run(args)
    assert summary["checkpoint_saw_hidden_words"] is False
    assert summary["excluded_words_sha256"] == summary["checkpoint_excluded_words_sha256"]
    filt = json.loads((out_dir / "train_filter.json").read_text())
    assert filt["n_train_excluded"] > 0
    assert filt["kept_hidden_word_overlap"] == 0
    assert summary["n_train_kept"] + summary["n_train_excluded"] == summary["n_train_total"]

    with h5py.File(cache_path, "r") as f:
        train_sents = f["train/sentence"].asstr()[:].tolist()
    for tid in filt["kept_train_ids"]:
        assert not (set(normalize_words(train_sents[tid])) & {"bag", "got"})
    for tid in filt["excluded_train_ids"]:
        assert set(normalize_words(train_sents[tid])) & {"bag", "got"}


# --------------------------------------------------------------------------- #
# Test 4: SIRLOIN --unfreeze-all + Clean-Audio Rehearsal + Beam>1
# --------------------------------------------------------------------------- #

def test_sirloin_unfreeze_all_audio_rehearsal_and_beam_decode(tmp_path: Path) -> None:
    """Verify --unfreeze-all enables LoRA updates, Clean-Audio Rehearsal runs cleanly, and beam>1 works."""
    cache_path = tmp_path / "sirloin_joint.h5"
    ckpt_dir = tmp_path / "sirloin_joint_ckpt"
    audio_path = tmp_path / "audio_rehearsal.h5"
    out_dir = tmp_path / "sirloin_joint_out"

    _make_gru_killer_cache(cache_path, in_channels=16)
    _make_tiny_sirloin_checkpoint(ckpt_dir, in_channels=16, d_model=16)

    rng = np.random.default_rng(23)
    with h5py.File(audio_path, "w") as af:
        af.attrs.update(sample_rate=16000, n_mels=80)
        mels = rng.normal(size=(96, 80)).astype(np.float16)
        af.create_dataset("log_mel", data=mels)
        af.create_dataset("offsets", data=np.array([0, 32, 64, 96], dtype=np.int64))
        af.create_dataset("sentence", data=["cat dog bad", "bat bog dot", "cab tab cod"], dtype=h5py.string_dtype("utf-8"))

    args = sirloin_runner.parser().parse_args(
        [
            "--cache",
            str(cache_path),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--out",
            str(out_dir),
            "--unfreeze-all",
            "--audio-rehearsal-cache",
            str(audio_path),
            "--audio-rehearsal-weight",
            "0.25",
            "--audio-rehearsal-batch-size",
            "2",
            "--epochs",
            "1",
            "--max-steps",
            "2",
            "--batch-size",
            "4",
            "--lr",
            "1e-2",
            "--beam-size",
            "2",
            "--max-tokens",
            "6",
            "--bootstrap-draws",
            "50",
            "--allow-rule-g2p",
            "--device",
            "cpu",
            "--val-only",
        ]
    )
    summary = sirloin_runner.run(args)
    assert summary["steps_completed"] == 2
    assert summary["freeze_report"]["freeze_whisper"] is False
    assert summary["freeze_report"]["whisper_trainable_params"] > 0
    assert summary["audio_rehearsal_weight"] == pytest.approx(0.25)
    assert summary["beam_size"] == 2
    log_rows = [json.loads(line) for line in (out_dir / "train_log.jsonl").read_text().splitlines()]
    assert len(log_rows) == 2
    assert all(r["audio_ce"] > 0.0 for r in log_rows)


# --------------------------------------------------------------------------- #
# Regression Test 5 (I1): SIRLOIN Freeze + Audio Rehearsal Refusal
# --------------------------------------------------------------------------- #

def test_sirloin_freeze_plus_audio_rehearsal_raises(tmp_path: Path) -> None:
    cache_path = tmp_path / "sirloin_i1.h5"
    ckpt_dir = tmp_path / "sirloin_i1_ckpt"
    audio_path = tmp_path / "audio.h5"
    _make_gru_killer_cache(cache_path, in_channels=16)
    _make_tiny_sirloin_checkpoint(ckpt_dir, in_channels=16, d_model=16)
    audio_path.write_bytes(b"placeholder")

    # Default --freeze-whisper-backbone + --audio-rehearsal-weight > 0 must raise immediately.
    args = sirloin_runner.parser().parse_args(
        [
            "--cache",
            str(cache_path),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--out",
            str(tmp_path / "out_i1"),
            "--audio-rehearsal-cache",
            str(audio_path),
            "--audio-rehearsal-weight",
            "0.25",
            "--allow-rule-g2p",
            "--device",
            "cpu",
        ]
    )
    with pytest.raises(ValueError, match="Cannot combine --freeze-whisper-backbone with Clean-Audio Rehearsal"):
        sirloin_runner.run(args)

    # Even without cache, --freeze-whisper-backbone + --audio-rehearsal-weight > 0 must raise.
    args_w_only = sirloin_runner.parser().parse_args(
        [
            "--cache",
            str(cache_path),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--out",
            str(tmp_path / "out_i1b"),
            "--freeze-whisper-backbone",
            "--audio-rehearsal-weight",
            "0.1",
            "--allow-rule-g2p",
            "--device",
            "cpu",
        ]
    )
    with pytest.raises(ValueError, match="Cannot combine --freeze-whisper-backbone with Clean-Audio Rehearsal"):
        sirloin_runner.run(args_w_only)


# --------------------------------------------------------------------------- #
# Regression Test 6 (C2): Checkpoint Already Saw Hidden Words Refusal & Override
# --------------------------------------------------------------------------- #

def test_sirloin_checkpoint_seen_hidden_refusal_and_override(tmp_path: Path) -> None:
    cache_path = tmp_path / "sirloin_c2.h5"
    ckpt_dir = tmp_path / "sirloin_c2_ckpt"
    excl_file = tmp_path / "excluded.json"
    excl_file.write_text(json.dumps(["bag", "got"]), encoding="utf-8")

    _make_gru_killer_cache(cache_path, in_channels=16)
    # Checkpoint trained WITHOUT excluded_words_sha256 in run.json.
    _make_tiny_sirloin_checkpoint(ckpt_dir, in_channels=16, d_model=16, excluded_words=None)

    base_argv = [
        "--cache",
        str(cache_path),
        "--checkpoint-dir",
        str(ckpt_dir),
        "--exclude-words-file",
        str(excl_file),
        "--freeze-whisper-backbone",
        "--epochs",
        "1",
        "--max-steps",
        "1",
        "--batch-size",
        "4",
        "--max-tokens",
        "6",
        "--bootstrap-draws",
        "50",
        "--allow-rule-g2p",
        "--device",
        "cpu",
        "--val-only",
    ]

    # Without --allow-checkpoint-seen-hidden: MUST refuse with ValueError.
    refuse_args = sirloin_runner.parser().parse_args(base_argv + ["--out", str(tmp_path / "refuse")])
    with pytest.raises(ValueError, match="excluded_words_sha256"):
        sirloin_runner.run(refuse_args)

    # With --allow-checkpoint-seen-hidden: MUST succeed, flag checkpoint_saw_hidden_words=True,
    # build strata against full train (so 'bag'/'got' are 'seen', NOT OOV), and report
    # 'hidden_but_seen_by_checkpoint' stratum.
    override_out = tmp_path / "override"
    override_args = sirloin_runner.parser().parse_args(
        base_argv + ["--out", str(override_out), "--allow-checkpoint-seen-hidden"]
    )
    summary = sirloin_runner.run(override_args)
    assert summary["checkpoint_saw_hidden_words"] is True
    trained_strata = summary["trained_val"]["strata"]
    assert "hidden_but_seen_by_checkpoint" in trained_strata
    assert trained_strata["hidden_but_seen_by_checkpoint"]["word_tokens"] > 0
    assert trained_strata["hidden"]["word_tokens"] == 0
    # Hidden words ("bag", "got") appeared 8x in full train -> must NOT be counted as OOV!
    # Only natural OOV words ("kag", "xzqplm") should be in OOV strata (1 token each).
    assert trained_strata["oov_seen_diphones"]["word_tokens"] == 1
    assert trained_strata["oov_unseen_diphones"]["word_tokens"] == 1


# --------------------------------------------------------------------------- #
# Regression Test 7 (I3): Strict g2p_en Refusal Without --allow-rule-g2p
# --------------------------------------------------------------------------- #

def test_rule_g2p_fallback_refused_without_flag(tmp_path: Path, monkeypatch) -> None:
    cache_path = tmp_path / "g2p_guard.h5"
    ckpt_dir = tmp_path / "g2p_ckpt"
    _make_gru_killer_cache(cache_path, in_channels=16)
    _make_tiny_sirloin_checkpoint(ckpt_dir, in_channels=16, d_model=16)

    # Simulate missing g2p_en / NLTK data deterministically regardless of host environment.
    from bit_experiments.subword_ctc import PhonemeTokenizer

    def _broken_prepare(self, sentences):
        raise LookupError("Resource cmudict not found")

    monkeypatch.setattr(PhonemeTokenizer, "prepare", _broken_prepare)

    # 1. GRU runner MUST refuse without --allow-rule-g2p.
    gru_args = gru_runner.parser().parse_args(
        [
            "--cache",
            str(cache_path),
            "--out",
            str(tmp_path / "gru_no_flag"),
            "--arms",
            "seen,hidden",
            "--epochs",
            "1",
            "--steps-per-epoch",
            "1",
            "--hidden-dim",
            "16",
            "--num-layers",
            "1",
            "--device",
            "cpu",
        ]
    )
    with pytest.raises(RuntimeError, match="--allow-rule-g2p"):
        gru_runner.run(gru_args)

    # 2. SIRLOIN runner MUST refuse without --allow-rule-g2p.
    sirloin_args = sirloin_runner.parser().parse_args(
        [
            "--cache",
            str(cache_path),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--out",
            str(tmp_path / "sirloin_no_flag"),
            "--epochs",
            "1",
            "--max-steps",
            "1",
            "--batch-size",
            "4",
            "--max-tokens",
            "6",
            "--device",
            "cpu",
        ]
    )
    with pytest.raises(RuntimeError, match="--allow-rule-g2p"):
        sirloin_runner.run(sirloin_args)

    # 3. With --allow-rule-g2p, BOTH succeed and record g2p_backend='rule_fallback' & g2p_fallback_count > 0.
    gru_ok = gru_runner.parser().parse_args(
        [
            "--cache",
            str(cache_path),
            "--out",
            str(tmp_path / "gru_ok"),
            "--arms",
            "seen,hidden",
            "--epochs",
            "1",
            "--steps-per-epoch",
            "1",
            "--bootstrap-draws",
            "50",
            "--hidden-dim",
            "16",
            "--num-layers",
            "1",
            "--allow-rule-g2p",
            "--device",
            "cpu",
        ]
    )
    gru_summary = gru_runner.run(gru_ok)
    assert gru_summary["g2p_backend"] == "rule_fallback"
    assert gru_summary["g2p_fallback_count"] > 0

    sirloin_ok = sirloin_runner.parser().parse_args(
        [
            "--cache",
            str(cache_path),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--out",
            str(tmp_path / "sirloin_ok"),
            "--epochs",
            "1",
            "--max-steps",
            "1",
            "--batch-size",
            "4",
            "--max-tokens",
            "6",
            "--bootstrap-draws",
            "50",
            "--allow-rule-g2p",
            "--device",
            "cpu",
        ]
    )
    sirloin_summary = sirloin_runner.run(sirloin_ok)
    assert sirloin_summary["g2p_backend"] == "rule_fallback"
    assert sirloin_summary["g2p_fallback_count"] > 0


# --------------------------------------------------------------------------- #
# Regression Test 8 (C5, C6, I8, I9, I10, I12, I13, I14, M4): GRU Rigor Suite
# --------------------------------------------------------------------------- #

def test_gru_val_a_selection_and_per_day_frame_matched_seen_and_span_per(tmp_path: Path) -> None:
    # Part A: Exact unit check of hidden-word-span PER (I9).
    codec = gru_runner.ResilientPhonemeCodec(allow_rule_fallback=True)
    text = "cat bag dog"
    ref_p = "K AE T SIL B AE G SIL D AO G SIL"
    # Completely corrupt non-hidden words "cat" and "dog", keep hidden word "bag" exact -> 0 span edits!
    hyp_clean_hidden = "P IY Z SIL B AE G SIL M UW N SIL"
    e_clean, n_clean = gru_runner.compute_hidden_word_span_errors(text, ref_p, hyp_clean_hidden, {"bag"}, codec)
    assert (e_clean, n_clean) == (0, 3)

    # Corrupt hidden word "bag" with 1 sub + 1 internal insertion ("B R EH G") -> 2 span edits / 3 phones.
    hyp_err_hidden = "K AE T SIL B R EH G SIL D AO G SIL"
    e_err, n_err = gru_runner.compute_hidden_word_span_errors(text, ref_p, hyp_err_hidden, {"bag"}, codec)
    assert (e_err, n_err) == (2, 3)

    # Delete hidden word "bag" completely -> 3 span edits / 3 phones.
    hyp_del_hidden = "K AE T SIL SIL D AO G SIL"
    e_del, n_del = gru_runner.compute_hidden_word_span_errors(text, ref_p, hyp_del_hidden, {"bag"}, codec)
    assert (e_del, n_del) == (3, 3)

    # Part A2: Unit check of matched pre-speech silence lead-in estimation & prepending (I8).
    from bit_experiments.compositional_synth import PhonemeSpan, SyntheticRecord

    lead_trials = [
        NeuralTrial(
            spikes=np.zeros((40, 8), dtype=np.float32),
            day=0,
            text="cat",
            spans=(PhonemeSpan("SIL", 0, 7), PhonemeSpan("K", 7, 15), PhonemeSpan("AE", 15, 25), PhonemeSpan("T", 25, 40)),
            split="train",
        ),
        NeuralTrial(
            spikes=np.zeros((50, 8), dtype=np.float32),
            day=0,
            text="dog",
            spans=(PhonemeSpan("SIL", 0, 40), PhonemeSpan("D", 40, 50)),  # capped to MAX_LEAD_IN_BINS=25
            split="train",
        ),
    ]
    lead_dist = gru_runner.estimate_lead_in_bins(lead_trials)
    assert lead_dist.tolist() == [7, 25]
    cmap_tiny = DayCanonicalMap.fit(lead_trials, dataset=None, split="train", rotation_mode="identity")
    dummy_rec = SyntheticRecord(
        spikes=np.ones((20, 8), dtype=np.float32),
        day=0,
        text="cat",
        spike_source_text="cat",
        phone_ids=np.array([1, 2, 3], dtype=np.int32),
        phones=("K", "AE", "T"),
        domain="target",
        spans=(PhonemeSpan("K", 0, 6), PhonemeSpan("AE", 6, 13), PhonemeSpan("T", 13, 20)),
    )
    prep_recs, lead_meta = gru_runner.prepend_matched_lead_in(
        [dummy_rec],
        np.array([6], dtype=np.int64),
        arm="splice",
        splice_bank=None,
        generator=None,
        canonical_map=cmap_tiny,
        seed=5,
    )
    assert lead_meta["lead_in_applied"] is True
    assert lead_meta["lead_in_mean_bins"] == pytest.approx(6.0)
    assert len(prep_recs[0].spikes) == 26
    assert prep_recs[0].spans[0] == PhonemeSpan("SIL", 0, 6)
    assert prep_recs[0].spans[1] == PhonemeSpan("K", 6, 12)
    assert np.array_equal(prep_recs[0].phone_ids, dummy_rec.phone_ids)

    # Part B: Aligner quality gate (I8) refuses poor aligner when max_aligner_per is tight.
    cache_path = tmp_path / "gru_rigor.h5"
    _make_gru_killer_cache(cache_path, in_channels=16)

    tight_aligner_args = gru_runner.parser().parse_args(
        [
            "--cache",
            str(cache_path),
            "--out",
            str(tmp_path / "gru_tight_aligner"),
            "--arms",
            "hidden,splice",
            "--epochs",
            "1",
            "--steps-per-epoch",
            "1",
            "--aligner-epochs",
            "1",
            "--max-aligner-per",
            "0.05",
            "--n-synth-trials",
            "8",
            "--hidden-dim",
            "16",
            "--num-layers",
            "1",
            "--allow-rule-g2p",
            "--device",
            "cpu",
        ]
    )
    with pytest.raises(ValueError, match="--max-aligner-per"):
        gru_runner.run(tight_aligner_args)

    # Part C: Full --select-epoch val_a, 2 seeds, per-day frame-matched seen, token accounting, safe gap_closed.
    out_dir = tmp_path / "gru_val_a"
    args = gru_runner.parser().parse_args(
        [
            "--cache",
            str(cache_path),
            "--out",
            str(out_dir),
            "--arms",
            "seen,hidden,control_splice,control_generator,splice,generator",
            "--seeds",
            "42,43",
            "--select-epoch",
            "val_a",
            "--epochs",
            "2",
            "--steps-per-epoch",
            "3",
            "--batch-size",
            "8",
            "--mix-ratio",
            "0.25",
            "--aligner-epochs",
            "1",
            "--max-aligner-per",
            "1.0",
            "--n-synth-trials",
            "16",
            "--bootstrap-draws",
            "100",
            "--hidden-dim",
            "16",
            "--num-layers",
            "1",
            "--allow-rule-g2p",
            "--device",
            "cpu",
        ]
    )
    summary = gru_runner.run(args)

    # C6: Within-day parity split: day 0 has 5 trials (3 val_a, 2 val_b), day 1 has 5 trials (3 val_a, 2 val_b).
    assert summary["eval_split_policy"] == "val_a_select_val_b_report"
    assert summary["val_a_count"] == 6
    assert summary["val_b_count"] == 4
    assert summary["n_val"] == 4
    assert summary["n_val_total"] == 10

    # I10: Exact per-day count match & tight frame-length match between seen and hidden baselines.
    assert summary["per_day_count_matched"] is True
    with h5py.File(cache_path, "r") as f:
        train_days = f["train/day_idx"][:]
    seen_ids = json.loads((out_dir / "seen_s42/train_ids.json").read_text())["train_ids"]
    hidden_ids = json.loads((out_dir / "hidden_s42/train_ids.json").read_text())["train_ids"]
    assert Counter(int(train_days[i]) for i in seen_ids) == Counter(int(train_days[i]) for i in hidden_ids)
    assert 0.95 <= summary["seen_vs_hidden_frame_ratio"] <= 1.05

    # I12: Token accounting logged per epoch and aggregated in summary.
    for arm in ("control_splice", "control_generator", "splice", "generator"):
        ta = summary["arms"][arm]["token_accounting"]
        assert ta["real_valid_tokens"] > 0
        assert ta["synth_valid_tokens"] > 0
        assert 0.0 < ta["synth_token_share"] < 1.0
        log_rows = [json.loads(line) for line in (out_dir / f"{arm}_s42/log.jsonl").read_text().splitlines()]
        assert len(log_rows) == 2
        for lr_row in log_rows:
            for k in (
                "real_valid_tokens",
                "synth_valid_tokens",
                "real_dropped_trials",
                "synth_dropped_trials",
                "synth_token_share",
                "select_val_per",
            ):
                assert k in lr_row
            assert lr_row["select_val_per"] is not None

    # I13: Per-seed contrasts with across-seed std & t-CI for 2 seeds.
    psc = summary["per_seed_contrasts"]["splice_minus_control_splice"]["hidden_word_spans"]
    assert psc["n_seeds"] == 2
    assert set(psc["per_seed"].keys()) == {"42", "43"}
    assert psc["std_delta"] is not None
    assert psc["ci95_lo"] is not None and psc["ci95_hi"] is not None

    # I14: Safe gap_closed_fraction is None whenever exposure_gate_passed is False.
    if not summary["verdict"]["exposure_gate_passed"]:
        assert summary["verdict"]["gap_closed_fraction"] is None
        for tag in ("hidden_word_spans", "hidden_word_trials", "overall"):
            for arm_name, val in summary["gap_closed_fraction"][tag].items():
                assert val is None, f"Expected None gap_closed_fraction for {tag}/{arm_name} when gate failed"

    # M4: frequent_guardrail_ok must be None when no hidden arm ran.
    no_hid_args = gru_runner.parser().parse_args(
        [
            "--cache",
            str(cache_path),
            "--out",
            str(tmp_path / "gru_no_hidden"),
            "--arms",
            "seen,splice",
            "--epochs",
            "1",
            "--steps-per-epoch",
            "1",
            "--aligner-epochs",
            "1",
            "--max-aligner-per",
            "1.0",
            "--n-synth-trials",
            "8",
            "--bootstrap-draws",
            "50",
            "--hidden-dim",
            "16",
            "--num-layers",
            "1",
            "--allow-rule-g2p",
            "--device",
            "cpu",
        ]
    )
    no_hid_summary = gru_runner.run(no_hid_args)
    assert no_hid_summary["verdict"]["frequent_guardrail_ok"] is None


# --------------------------------------------------------------------------- #
# Regression Test 9 (I19, I15, M5, M7): Freeze Updates BOTH adapter & day_input,
# Locks Whisper + Encoder LN + LoRA + proj_out + mode_embedding + prefix_sink,
# and Runs Matched real/deranged/synthetic Arms
# --------------------------------------------------------------------------- #

def test_sirloin_freeze_updates_both_adapter_and_day_input(tmp_path: Path, monkeypatch) -> None:
    cache_path = tmp_path / "sirloin_128.h5"
    ckpt_dir = tmp_path / "sirloin_128_ckpt"
    synth_bank = tmp_path / "synth_128.npz"
    deranged_bank = tmp_path / "deranged_128.npz"
    out_dir = tmp_path / "sirloin_128_out"

    _make_gru_killer_cache(cache_path, in_channels=128)
    _make_tiny_sirloin_checkpoint(
        ckpt_dir,
        in_channels=128,
        d_model=16,
        day_input_mode="shift_scale_ortho",
        day_ids=[0, 1],
        unfreeze_encoder_ln=True,
        prefix_sink_bins=2,
        dual_mask_bidir_prob=0.5,
        stop_mode="nocaptions",
        final_flush_pad_ms=80.0,
    )
    _make_tiny_synth_bank(synth_bank, in_channels=128, arm="generator", seed=13)
    _make_tiny_synth_bank(deranged_bank, in_channels=128, arm="deranged", seed=14)

    real_freeze = sirloin_runner.apply_backbone_freeze
    snapshots: list[dict[str, object]] = []

    def _capturing_freeze(model, freeze_whisper: bool = True):
        report = real_freeze(model, freeze_whisper=freeze_whisper)
        snapshots.append(
            {
                "model": model,
                "whisper_before": {k: v.detach().cpu().clone() for k, v in model.whisper.state_dict().items()},
                "adapter_before": {k: v.detach().cpu().clone() for k, v in model.adapter.state_dict().items()},
                "day_input_before": {k: v.detach().cpu().clone() for k, v in model.day_input.state_dict().items()},
                "mode_embedding_before": model.mode_embedding.weight.detach().cpu().clone(),
                "prefix_sink_before": model.prefix_sink.detach().cpu().clone(),
                "ctc_head_before": {k: v.detach().cpu().clone() for k, v in model.ctc_head.state_dict().items()},
            }
        )
        return report

    monkeypatch.setattr(sirloin_runner, "apply_backbone_freeze", _capturing_freeze)

    args = sirloin_runner.parser().parse_args(
        [
            "--cache",
            str(cache_path),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--out",
            str(out_dir),
            "--arms",
            "real,deranged,synthetic",
            "--synthetic-bank",
            str(synth_bank),
            "--deranged-bank",
            str(deranged_bank),
            "--mix-ratio",
            "0.5",
            "--freeze-whisper-backbone",
            "--epochs",
            "1",
            "--max-steps",
            "2",
            "--batch-size",
            "4",
            "--lr",
            "1e-2",
            "--beam-size",
            "1",
            "--max-tokens",
            "8",
            "--bootstrap-draws",
            "50",
            "--allow-rule-g2p",
            "--device",
            "cpu",
            "--val-only",
        ]
    )
    summary = sirloin_runner.run(args)

    # I15: Matched multi-arm execution and checkpoint-faithful target formatting.
    assert summary["arms_run"] == ["real", "deranged", "synthetic"]
    assert summary["target_formatting"]["stop_mode"] == "nocaptions"
    assert summary["target_formatting"]["final_flush_pad_bins"] == 4
    for arm in ("real", "deranged", "synthetic"):
        assert summary["arms"][arm]["steps_completed"] == 2
        assert (out_dir / arm / "trained.pt").is_file()
        assert (out_dir / arm / "val_predictions.csv").is_file()
    for comp in ("synthetic_minus_real", "synthetic_minus_deranged", "deranged_minus_real"):
        assert comp in summary["paired_bootstrap_arms"]
        assert "overall_wer" in summary["paired_bootstrap_arms"][comp]
        assert "false_target_sub_rate" in summary["paired_bootstrap_arms"][comp]

    # Check exact parameter lock on the final arm ("synthetic") right after training!
    snap = snapshots[-1]
    model = snap["model"]
    assert isinstance(model, cw.CausalFettuccineWhisper)
    assert model.day_input is not None
    assert model.mode_embedding is not None
    assert hasattr(model, "prefix_sink")

    # 1. Whisper (including encoder LayerNorms, LoRAs, and proj_out) MUST be bit-for-bit identical.
    whisper_before: dict[str, torch.Tensor] = snap["whisper_before"]  # type: ignore[assignment]
    whisper_after = model.whisper.state_dict()
    assert any("_norm." in k for k in whisper_after if k.startswith("model.encoder.")), "Expected encoder LayerNorms"
    assert any(k.endswith((".a.weight", ".b.weight")) for k in whisper_after), "Expected LoRA tensors"
    assert "proj_out.weight" in whisper_after, "Expected proj_out.weight"
    for k, before_t in whisper_before.items():
        assert torch.equal(before_t, whisper_after[k].detach().cpu()), f"Frozen Whisper tensor mutated: {k}"

    # 2. mode_embedding, prefix_sink, and ctc_head MUST be bit-for-bit identical.
    assert torch.equal(snap["mode_embedding_before"], model.mode_embedding.weight.detach().cpu())  # type: ignore[arg-type]
    assert torch.equal(snap["prefix_sink_before"], model.prefix_sink.detach().cpu())  # type: ignore[arg-type]
    ctc_before: dict[str, torch.Tensor] = snap["ctc_head_before"]  # type: ignore[assignment]
    ctc_after = model.ctc_head.state_dict()
    for k, before_t in ctc_before.items():
        assert torch.equal(before_t, ctc_after[k].detach().cpu()), f"Frozen ctc_head tensor mutated: {k}"

    # 3. BOTH adapter AND day_input MUST strictly update!
    adapter_before: dict[str, torch.Tensor] = snap["adapter_before"]  # type: ignore[assignment]
    adapter_after = model.adapter.state_dict()
    changed_adapter = [k for k, t in adapter_before.items() if not torch.equal(t, adapter_after[k].detach().cpu())]
    assert len(changed_adapter) > 0, "Expected adapter parameters to update"

    day_before: dict[str, torch.Tensor] = snap["day_input_before"]  # type: ignore[assignment]
    day_after = model.day_input.state_dict()
    changed_day = [
        k for k, t in day_before.items()
        if t.is_floating_point() and not torch.equal(t, day_after[k].detach().cpu())
    ]
    assert len(changed_day) > 0, "Expected day_input parameters to update under --freeze-whisper-backbone"

    # M5: Verify dead "neural_adapter." prefix was removed.
    assert sirloin_runner.FRONTEND_PARAM_PREFIXES == ("adapter.", "day_input.")
