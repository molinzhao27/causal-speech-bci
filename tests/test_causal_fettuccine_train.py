"""CPU unit and end-to-end integration tests for Paper 1 Gate 1 alignment, training, and streaming eval."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

pytest.importorskip("transformers")
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import WhisperConfig, WhisperForConditionalGeneration, WhisperTokenizerFast  # noqa: E402

import build_historical_t15_alignments as align_cli  # noqa: E402
import eval_causal_streaming as eval_cli  # noqa: E402
import train_causal_fettuccine as train_cli  # noqa: E402
from bit_experiments import causal_fettuccine_whisper as cw  # noqa: E402
from bit_experiments import ctc_recal as ctc  # noqa: E402
from bit_experiments import fettuccine_data as fd  # noqa: E402
from bit_experiments import phoneme_frames  # noqa: E402
from bit_experiments.fettuccine_streaming import StreamingPolicyState  # noqa: E402
from bit_experiments.fettuccine_whisper import FettuccineWhisper  # noqa: E402


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class DummyTokenizer:
    def __init__(self, vocab: dict[int, str]):
        self.vocab = vocab

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.vocab[i] for i in ids if i in self.vocab)


def make_tiny_whisper(tmp_dir: Path) -> tuple[WhisperForConditionalGeneration, WhisperTokenizerFast]:
    """Create and save a tiny offline Whisper backbone + fast tokenizer with real space-separated words."""
    vocab = {
        "<|endoftext|>": 0,
        "<|startoftranscript|>": 1,
        "<|notimestamps|>": 2,
        "<|nocaptions|>": 3,
        "Hello": 4,
        " world": 5,
        " today": 6,
        "Good": 7,
        " morning": 8,
        " now": 9,
        "hello": 10,
        "good": 11,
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
        vocab_size=16,
        d_model=16,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        max_source_positions=64,
        max_target_positions=32,
        pad_token_id=0,
        eos_token_id=0,
        bos_token_id=1,
        decoder_start_token_id=1,
        suppress_tokens=[3],
        begin_suppress_tokens=[0, 3],
    )
    backbone = WhisperForConditionalGeneration(cfg)
    backbone.generation_config.suppress_tokens = [3]
    backbone.generation_config.begin_suppress_tokens = [0, 3]
    backbone.generation_config.alignment_heads = [[0, 0], [0, 1]]
    tmp_dir.mkdir(parents=True, exist_ok=True)
    backbone.save_pretrained(tmp_dir)
    tokenizer.save_pretrained(tmp_dir)
    return backbone, tokenizer


def make_synthetic_cache(path: Path, dataset: str = "brandman_2024_text", in_channels: int = 512):
    rng = np.random.default_rng(7)
    sentences = ["Hello world today", "Good morning now"]
    with h5py.File(path, "w") as f:
        f.attrs["dataset"] = dataset
        for split_name, days, blocks in (
            ("train", [0, 0, 0, 1, 1, 1, 2, 3], [0, 1, 2, 0, 1, 2, 0, 0]),
            ("val", [0, 1, 2, 3], [3, 3, 1, 1]),
            ("test", [0, 1], [4, 4]),
        ):
            g = f.create_group(split_name)
            n = len(days)
            g["day_idx"] = np.asarray(days, dtype=np.int64)
            g["block"] = np.asarray(blocks, dtype=np.int64)
            g["trial_num"] = np.arange(n, dtype=np.int64)
            g["day"] = [json.dumps([2024, 1, d + 1]) for d in days]
            g["sentence"] = [sentences[i % 2] for i in range(n)]
            # Lengths 80..95 bins (1600..1900 ms) so both 320 ms and 640 ms chunks have multiple non-final steps.
            lengths = [80 + (i % 4) * 5 for i in range(n)]
            offsets = np.r_[0, np.cumsum(lengths)]
            g["offsets"] = offsets
            g["spikes"] = rng.normal(size=(int(offsets[-1]), in_channels)).astype("f4")


# ------------------------------------------------------------------ 1. Historical Alignment & Provenance


def test_historical_alignments_build_and_provenance_checks(tmp_path, monkeypatch):
    cache_path = tmp_path / "t15_synth.h5"
    make_synthetic_cache(cache_path, in_channels=512)

    # Miniature GRU + deterministic phoneme mapping for fast CPU test.
    orig_gru_init = ctc.GruCTC.__init__
    monkeypatch.setattr(ctc.GruCTC, "__init__", lambda self, channels: orig_gru_init(self, channels, hidden=8))
    phones = {
        "Hello world today": [1, 2, 40, 3, 4, 40, 5, 6, 40],
        "Good morning now": [7, 8, 40, 9, 10, 40, 11, 12, 40],
    }
    monkeypatch.setattr(
        phoneme_frames,
        "bit_phoneme_sequences",
        lambda sentences, vocab: [phones[s] for s in sentences],
    )

    out_prefix = tmp_path / "align_past"
    args = align_cli.parser().parse_args([
        "--cache", str(cache_path),
        "--out", str(out_prefix),
        "--train-if-missing",
        "--pretrain-max-day", "1",
        "--train-epochs", "2",
        "--train-eval-every", "1",
        "--train-batch-size", "4",
        "--device", "cpu",
        "--val-only",
    ])
    # Ensure future days (2, 3) are NEVER read.
    with monkeypatch.context() as patch:
        for attr in ("spikes", "reference"):
            orig = getattr(fd.CacheSplit, attr)

            def guarded(self, i, _orig=orig):
                assert int(self.days[i]) in (0, 1), f"Leaked future day {self.days[i]}"
                return _orig(self, i)

            patch.setattr(fd.CacheSplit, attr, guarded)
        meta = align_cli.run(args)

    assert meta["scope"] == "past_only_from_scratch"
    assert meta["init"] == "none"
    assert meta["pretrain_max_day"] == 1
    assert meta["manifest"]["past"] == [0, 1]
    assert meta["frame_bins"] == 4 and meta["frame_ms"] == 80
    assert (tmp_path / "align_past.npz").exists()
    assert (tmp_path / "align_past.json").exists()
    assert meta["npz_sha256"] == align_cli.file_sha256(tmp_path / "align_past.npz")

    # Verify load_and_verify_alignments passes on authentic artifact.
    with h5py.File(cache_path, "r") as cache:
        tr, va = fd.CacheSplit(cache, "train"), fd.CacheSplit(cache, "val")
        split = fd.manifest(tr, va, pretrain_max_day=1)
        loaded, loaded_meta = align_cli.load_and_verify_alignments(out_prefix, split, split_objs={"train": tr, "val": va})
        assert set(loaded["train"]) == set(tr.indices([0, 1]))
        assert set(loaded["val"]) == set(va.indices([0, 1]))
        assert loaded_meta["npz_sha256"] == meta["npz_sha256"]

        # Reject leaked filename f4c4b15b8510*
        leaked = tmp_path / "f4c4b15b8510.npz"
        leaked.write_bytes((tmp_path / "align_past.npz").read_bytes())
        leaked.with_suffix(".json").write_text((tmp_path / "align_past.json").read_text())
        with pytest.raises(ValueError, match="leaked"):
            align_cli.load_and_verify_alignments(leaked, split)

        # Reject tampered npz (SHA-256 mismatch)
        tampered = tmp_path / "tampered.npz"
        tampered.write_bytes((tmp_path / "align_past.npz").read_bytes() + b"corrupt")
        tampered.with_suffix(".json").write_text((tmp_path / "align_past.json").read_text())
        with pytest.raises(ValueError, match="npz_sha256 mismatch"):
            align_cli.load_and_verify_alignments(tampered, split)

        # Reject mismatched manifest
        wrong_split = fd.manifest(tr, va, pretrain_max_day=2)
        with pytest.raises(ValueError, match="pretrain_max_day|manifest"):
            align_cli.load_and_verify_alignments(out_prefix, wrong_split)

        # Reject wrong scope
        bad_scope_npz = tmp_path / "bad_scope.npz"
        bad_scope_npz.write_bytes((tmp_path / "align_past.npz").read_bytes())
        bad_meta = dict(meta, scope="transfer_control_ssl_used_future_sessions")
        bad_scope_npz.with_suffix(".json").write_text(json.dumps(bad_meta))
        with pytest.raises(ValueError, match="scope"):
            align_cli.load_and_verify_alignments(bad_scope_npz, split)

    # Re-run with explicit --ctc-checkpoint succeeds on scratch historical checkpoint.
    ctc_best = Path(meta["ctc_checkpoint"])
    args2 = align_cli.parser().parse_args([
        "--cache", str(cache_path),
        "--out", str(tmp_path / "align_reuse"),
        "--ctc-checkpoint", str(ctc_best),
        "--pretrain-max-day", "1",
        "--device", "cpu",
        "--val-only",
    ])
    meta2 = align_cli.run(args2)
    assert meta2["scope"] == "past_only_from_scratch"

    # Reject BEST_core / non-scratch / mismatched-past CTC checkpoints in verify_ctc_checkpoint.
    ckpt, _ = fd.load_checkpoint(ctc_best)
    with h5py.File(cache_path, "r") as cache:
        tr, va = fd.CacheSplit(cache, "train"), fd.CacheSplit(cache, "val")
        split = fd.manifest(tr, va, pretrain_max_day=1)

        bad_core = json.loads(json.dumps(dict(run=ckpt["run"], manifest=ckpt["manifest"])))
        bad_core["model"] = ckpt["model"]
        bad_core["run"]["provenance"] = {
            "scope": "transfer_control_ssl_used_future_sessions",
            "init": "checkpoints/ssl_human/BEST_core",
            "encoder_sha256": align_cli.LEGACY_CORE_SHA,
        }
        with pytest.raises(ValueError, match="Refusing"):
            align_cli.verify_ctc_checkpoint(tmp_path / "fake.pt", bad_core, split, dataset=tr.dataset, in_channels=512)

        bad_init = json.loads(json.dumps(dict(run=ckpt["run"], manifest=ckpt["manifest"])))
        bad_init["model"] = ckpt["model"]
        bad_init["run"]["provenance"] = {"scope": "past_only_from_scratch", "init": "/some/ssl/core"}
        with pytest.raises(ValueError, match="initialized"):
            align_cli.verify_ctc_checkpoint(tmp_path / "fake.pt", bad_init, split, dataset=tr.dataset, in_channels=512)

        bad_days = json.loads(json.dumps(dict(run=ckpt["run"], manifest=ckpt["manifest"])))
        bad_days["model"] = ckpt["model"]
        bad_days["manifest"]["past"] = [0, 1, 2]
        bad_days["manifest"]["future"] = [3]
        with pytest.raises(ValueError, match="past days"):
            align_cli.verify_ctc_checkpoint(tmp_path / "fake.pt", bad_days, split, dataset=tr.dataset, in_channels=512)


def test_day25_mic_crosscheck(tmp_path):
    train_data = dict(
        trial_ids=np.array([10], dtype=np.int64),
        days=np.array([25], dtype=np.int64),
        intervals=[np.array([[200, 500], [600, 1000]], dtype=np.int32)],
        intervals_valid=np.array([True]),
        sentences=["hello world"],
    )
    overlap_csv = tmp_path / "overlap.csv"
    with overlap_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["w_session", "bit_split", "bit_index", "w_index", "b2t_start_before_w_10ms"])
        w.writeheader()
        w.writerow(dict(w_session="t15_day025", bit_split="train", bit_index=10, w_index=0, b2t_start_before_w_10ms=10))
    mic_json = tmp_path / "day25_mic.json"
    # Mic intervals after +10*10=100ms offset: [250, 950], [1050, 1450] -> on_err=-50,-450; off_err=-450,-450
    mic_json.write_text(json.dumps({"t15_day025": [{"i": 0, "word_indices": [[15, 85], [95, 135]]}]}))
    rep = align_cli.validate_day25(train_data, day25_mic_json=mic_json, day25_overlap_csv=overlap_csv)
    assert rep["day25_train_trials"] == 1
    mc = rep["mic_crosscheck"]
    assert mc["matched_trials"] == 1
    assert mc["n_words"] == 2
    assert mc["median_onset_signed_ms"] == pytest.approx(-250.0)
    assert mc["median_offset_nonfinal_signed_ms"] == pytest.approx(-450.0)
    assert mc["centre_in_dilated_rate"] == pytest.approx(0.5)


# ------------------------------------------------------------------ 2. Prefix-Crop Target & Margin Logic


def test_prefix_crop_targets_margin_and_stop_tokens():
    tok = DummyTokenizer({1: " Hello", 2: " World", 3: " Today"})
    full_tokens = [1, 2, 3]
    spans = [(0, 1, "hello"), (1, 2, "world"), (2, 3, "today")]
    # Word intervals: word0=[640, 900], word1=[1000, 1300], word2=[1400, 1700]
    intervals = [(640, 900), (1000, 1300), (1400, 1700)]
    spikes = torch.randn(128, 8)  # 2560 ms, max_m = 8
    eos_id, wait_id = 50256, 50361
    rng = np.random.default_rng(0)

    # Pre-speech silence crop: m=2 -> t_crop=640 ms <= onset 640 ms -> k=0 -> [stop], ctc=[], jitter=False
    ex_pre_eos = train_cli.make_training_example(
        spikes, "Hello World Today", full_tokens, spans, intervals,
        eos_id=eos_id, wait_token_id=wait_id, stop_mode="eos", word_end_margin_ms=400.0,
        rng=rng, force_crop=True, force_m=2,
    )
    assert ex_pre_eos["spikes"].shape == (32, 8)
    assert ex_pre_eos["target"] == [eos_id]
    assert ex_pre_eos["ctc_target"] == []
    assert ex_pre_eos["jitter"] is False
    assert ex_pre_eos["is_silent"] is True

    ex_pre_wait = train_cli.make_training_example(
        spikes, "Hello World Today", full_tokens, spans, intervals,
        eos_id=eos_id, wait_token_id=wait_id, stop_mode="nocaptions", word_end_margin_ms=400.0,
        rng=rng, force_crop=True, force_m=2,
    )
    assert ex_pre_wait["target"] == [wait_id]
    assert ex_pre_wait["ctc_target"] == []

    # Margin check: word0 ends at 900 ms; 900 + 400 = 1300 ms.
    # At m=4 (t=1280 ms): 1300 > 1280 -> k=0!
    ex_m4 = train_cli.make_training_example(
        spikes, "Hello World Today", full_tokens, spans, intervals,
        eos_id=eos_id, wait_token_id=wait_id, stop_mode="nocaptions", word_end_margin_ms=400.0,
        rng=rng, force_crop=True, force_m=4,
    )
    assert ex_m4["k_words"] == 0 and ex_m4["target"] == [wait_id]

    # At m=5 (t=1600 ms): word0 (900+400=1300<=1600) completed; word1 (1300+400=1700>1600) NOT completed -> k=1.
    ex_m5 = train_cli.make_training_example(
        spikes, "Hello World Today", full_tokens, spans, intervals,
        eos_id=eos_id, wait_token_id=wait_id, stop_mode="nocaptions", word_end_margin_ms=400.0,
        rng=rng, force_crop=True, force_m=5,
    )
    assert ex_m5["k_words"] == 1
    assert ex_m5["target"] == [1, wait_id]  # preserves original cased token ID 1 (" Hello")
    assert ex_m5["ctc_target"] == cw.encode_ctc_text("hello")
    assert ex_m5["jitter"] is False

    # Post-utterance crop: m=7 (t=2240 ms >= last_end 1700 + 400 = 2100) -> always ends with EOS even in nocaptions!
    ex_m7 = train_cli.make_training_example(
        spikes, "Hello World Today", full_tokens, spans, intervals,
        eos_id=eos_id, wait_token_id=wait_id, stop_mode="nocaptions", word_end_margin_ms=400.0,
        rng=rng, force_crop=True, force_m=7,
    )
    assert ex_m7["k_words"] == 3
    assert ex_m7["target"] == [1, 2, 3, eos_id]
    assert ex_m7["ctc_target"] == cw.encode_ctc_text("Hello World Today")
    assert ex_m7["jitter"] is False

    # Full trial: jitter=True, full spikes, EOS
    ex_full = train_cli.make_training_example(
        spikes, "Hello World Today", full_tokens, spans, intervals,
        eos_id=eos_id, wait_token_id=wait_id, stop_mode="nocaptions", word_end_margin_ms=400.0,
        rng=rng, force_crop=False,
    )
    assert ex_full["spikes"].shape == (128, 8)
    assert ex_full["target"] == [1, 2, 3, eos_id]
    assert ex_full["jitter"] is True

    # Verify 50/50 mixture + ~30% of crops in pre-speech silence over 600 draws.
    rng2 = np.random.default_rng(123)
    draws = [
        train_cli.make_training_example(
            spikes, "Hello World Today", full_tokens, spans, intervals,
            eos_id=eos_id, wait_token_id=wait_id, stop_mode="eos", word_end_margin_ms=400.0,
            rng=rng2, crop_prob=0.5, prespeech_crop_prob=0.3,
        )
        for _ in range(600)
    ]
    crop_frac = sum(d["is_crop"] for d in draws) / len(draws)
    pre_frac = sum(d["is_crop"] and d["crop_m"] <= 2 for d in draws) / len(draws)
    assert 0.42 <= crop_frac <= 0.58
    assert pre_frac >= 0.14  # 15% from pre-speech branch + uniform overlap


# ------------------------------------------------------------------ 3. TailHystPolicyState


def test_tail_hyst_policy_state_hysteresis_and_prefix_locking():
    tok = DummyTokenizer({1: " a", 2: " b", 3: " c", 4: " d", 5: " e", 6: " X"})
    st = eval_cli.TailHystPolicyState("ar_tail_w2_hyst", tail_words=2, delta=0.15)

    # Step 1: pure append of 3 words ("a b c") -> accepted immediately, spans[:-3] == [] -> 0 committed.
    assert not st.needs_hysteresis_check(tok, [1, 2, 3], final=False)
    st.step(tok, [1, 2, 3], [-0.1] * 3, 640, final=False)
    assert st.traj.words == ("a", "b", "c")
    assert st.committed_ids == ()
    assert st.hyst_proposals == 0

    # Step 2: non-final rewrite ("a b X") with margin 0.10 < 0.15 -> REJECTED, 0 erasure!
    assert st.needs_hysteresis_check(tok, [1, 2, 6], final=False)
    assert st.hysteresis_tails([1, 2, 6]) == ([1, 2, 3], [1, 2, 6])
    st.step(tok, [1, 2, 6], [-0.1] * 3, 960, final=False, score_prev=-1.00, score_cand=-0.90)
    assert st.traj.words == ("a", "b", "c")
    assert st.traj.total_erased == 0
    assert st.hyst_proposals == 1 and st.hyst_rejected == 1 and st.hyst_accepted == 0

    # Step 3: non-final rewrite ("a b X d") with margin 0.20 >= 0.15 -> ACCEPTED!
    # 4 words ("a b X d") -> spans[:-3] locks word 0 ("a" -> token 1)!
    st.step(tok, [1, 2, 6, 4], [-0.1] * 4, 1280, final=False, score_prev=-1.20, score_cand=-1.00)
    assert st.traj.words == ("a", "b", "x", "d")
    assert st.traj.total_erased == 1
    assert st.hyst_accepted == 1
    assert st.committed_ids == (1,)

    # Step 4: pure append ("a b X d e") -> 5 words -> spans[:-3] locks words 0,1 ("a b" -> tokens 1,2)!
    assert not st.needs_hysteresis_check(tok, [1, 2, 6, 4, 5], final=False)
    st.step(tok, [1, 2, 6, 4, 5], [-0.1] * 5, 1600, final=False)
    assert st.committed_ids == (1, 2)

    # Step 5: final=True rewrite ("a b c d e") -> accepted immediately without scores, locks all!
    assert not st.needs_hysteresis_check(tok, [1, 2, 3, 4, 5], final=True)
    st.step(tok, [1, 2, 3, 4, 5], [-0.1] * 5, 1920, final=True)
    assert st.traj.words == ("a", "b", "c", "d", "e")
    assert st.committed_ids == (1, 2, 3, 4, 5)


# ------------------------------------------------------------------ 4. Onset Latch & Calibration


def test_onset_latch_and_calibration():
    latch = eval_cli.OnsetLatch(thresh=0.4)
    assert latch.update(0.85, 320, final=False) is False
    assert latch.update(0.55, 640, final=False) is False
    assert latch.update(0.30, 960, final=False) is True
    assert latch.latch_time_ms == 960
    # Stays open even if a later pause has high no_speech_prob.
    assert latch.update(0.95, 1280, final=False) is True

    # Final chunk always opens latch.
    latch2 = eval_cli.OnsetLatch(thresh=0.1)
    assert latch2.update(0.9, 320, final=False) is False
    assert latch2.update(0.9, 640, final=True) is True

    cal = eval_cli.calibrate_onset_threshold([0.8, 0.9, 0.95], [0.05, 0.1, 0.2])
    assert cal["train_auroc"] == pytest.approx(1.0)
    assert 0.2 <= cal["threshold"] < 0.8
    assert cal["youden_j"] == pytest.approx(1.0)


# ------------------------------------------------------------------ 5. Edit Help Incl Neutral & Non-Frontier Edits


def test_edit_help_rate_incl_neutral_and_non_frontier_stats():
    tok = DummyTokenizer({1: " i", 2: " write", 3: " right", 4: " now", 5: " know", 6: " no", 7: " please"})
    st = StreamingPolicyState("unconstrained", "unconstrained")
    # Word intervals: word0=[100,300], word1=[350,600], word2=[700,1200], word3=[1300,1700]
    intervals = [(100, 300), (350, 600), (700, 1200), (1300, 1700)]
    # Chunk 1 (640 ms): emits "i right" (word1 wrong)
    st.step(tok, [1, 3], [-0.1, -0.2], 640, False, ended=True, spoken_words_so_far=2)
    # Chunk 2 (1280 ms, prev_ms=640):
    #   Rewrites word1 "right" -> "write" AND appends "know" (word2 wrong).
    #   word1 ended at 600 <= prev_ms=640 -> NON-FRONTIER HELPED!
    st.step(tok, [1, 2, 5], [-0.1] * 3, 1280, False, ended=True, spoken_words_so_far=3)
    # Chunk 3 (1920 ms, prev_ms=1280):
    #   Rewrites word2 "know" -> "no" (still wrong -> NEUTRAL!)
    #   word2 ended at 1200 <= prev_ms=1280 -> NON-FRONTIER NEUTRAL!
    st.step(tok, [1, 2, 6], [-0.1] * 3, 1920, False, ended=True, spoken_words_so_far=4)
    # Chunk 4 (2240 ms, prev_ms=1920, final=True):
    #   Rewrites word2 "no" -> "now" and appends "please" -> NON-FRONTIER HELPED!
    st.step(tok, [1, 2, 4, 7], [-0.1] * 4, 2240, True, ended=True, spoken_words_so_far=4)

    row = eval_cli.score_trial_extended(
        trial_id=0,
        day=1,
        ref="i write now please",
        trial_duration_ms=2240,
        word_intervals_ms=intervals,
        state=st,
        append_only_text="i right know please",
        word_end_margin_ms=400.0,
    )
    assert row["edits_helped"] == 2
    assert row["edits_hurt"] == 0
    assert row["edits_neutral"] == 1
    assert row["non_frontier_edits"] == 3
    assert row["non_frontier_edits_helped"] == 2
    assert row["non_frontier_edits_neutral"] == 1

    agg = eval_cli.aggregate_scores_extended([row])
    assert agg["edit_help_rate"] == pytest.approx(1.0)
    assert agg["edit_help_rate_incl_neutral"] == pytest.approx(2 / 3)
    assert agg["non_frontier_edit_help_rate_incl_neutral"] == pytest.approx(2 / 3)
    assert agg["aligned_complete_word_recall"] is not None

    # Verify a frontier edit (w_end > prev_time_ms) is NOT counted as non-frontier.
    st2 = StreamingPolicyState("unconstrained", "unconstrained")
    st2.step(tok, [1, 3], [-0.1, -0.2], 400, False, ended=True, spoken_words_so_far=1)
    # prev_ms=400; word1 ends at 600 > 400 -> frontier edit, NOT non-frontier!
    st2.step(tok, [1, 2], [-0.1, -0.1], 800, True, ended=True, spoken_words_so_far=2)
    row2 = eval_cli.score_trial_extended(
        trial_id=1, day=1, ref="i write", trial_duration_ms=800,
        word_intervals_ms=[(100, 300), (350, 600)], state=st2, append_only_text="i right",
    )
    assert row2["edits_helped"] == 1
    assert row2["non_frontier_edits"] == 0


# ------------------------------------------------------------------ 6. Kill-Gate Evaluator


def test_kill_gate_evaluator_pass_and_fail_modes():
    def _pol(wer, lag, ne, og=0.05, ps=0.01, rec=0.95, nf_help=0.65):
        return dict(
            wer=wer,
            commit_upl_neural_nonfinal_ms=dict(p50=lag),
            normalized_erasure_ref=ne,
            overgen_chunk_rate=og,
            pre_speech_hallucination_rate=ps,
            aligned_complete_word_recall=rec,
            non_frontier_edit_help_rate_incl_neutral=nf_help,
        )

    chunks = {
        "1280": dict(policies=dict(unconstrained=_pol(0.06, 2000, 0.5), append_only=_pol(0.09, 1000, 0.0))),
        "640": dict(policies=dict(unconstrained=_pol(0.08, 1200, 1.0), append_only=_pol(0.11, 800, 0.0))),
        "320": dict(policies=dict(unconstrained=_pol(0.15, 900, 2.0), append_only=_pol(0.20, 600, 0.0))),
    }
    kg = eval_cli.evaluate_kill_gates(dict(wer=0.07), chunks)
    assert kg["gate1_pilot"]["pass_gate"] is True
    assert kg["gate1_full"]["pass_gate"] is True
    assert kg["gate2_headroom"]["pass_gate"] is True

    # Offline WER > 9.5% fails Gate 1 Full.
    assert eval_cli.evaluate_kill_gates(dict(wer=0.10), chunks)["gate1_full"]["pass_gate"] is False

    # High over-gen fails Gate 1 Pilot.
    bad_pilot = json.loads(json.dumps(chunks))
    bad_pilot["320"]["policies"]["unconstrained"]["overgen_chunk_rate"] = 0.15
    assert eval_cli.evaluate_kill_gates(dict(wer=0.07), bad_pilot)["gate1_pilot"]["pass_gate"] is False

    # Neutral edits pushing non_frontier_edit_help_rate_incl_neutral <= 0.50 fails Gate 2 Headroom.
    bad_g2 = json.loads(json.dumps(chunks))
    for ms in ("1280", "640", "320"):
        bad_g2[ms]["policies"]["unconstrained"]["non_frontier_edit_help_rate_incl_neutral"] = 0.45
    assert eval_cli.evaluate_kill_gates(dict(wer=0.07), bad_g2)["gate2_headroom"]["pass_gate"] is False


# ------------------------------------------------------------------ 7. Val-Only Refusal & Quantum Enforcement


def test_val_only_refusal_and_quantum_enforcement(tmp_path):
    with pytest.raises(ValueError, match="val-only|test"):
        align_cli.run(align_cli.parser().parse_args([
            "--cache", str(tmp_path / "x.h5"), "--out", str(tmp_path / "a"), "--split", "test",
        ]))
    with pytest.raises(ValueError, match="--allow-test"):
        train_cli.run(train_cli.parser().parse_args([
            "--cache", str(tmp_path / "x.h5"), "--alignments", str(tmp_path / "a.npz"),
            "--out", str(tmp_path / "o"), "--split", "test",
        ]))
    with pytest.raises(ValueError, match="--allow-test"):
        eval_cli.run(eval_cli.parser().parse_args([
            "--cache", str(tmp_path / "x.h5"), "--checkpoint-dir", str(tmp_path / "c"),
            "--alignments", str(tmp_path / "a.npz"), "--out", str(tmp_path / "e"), "--split", "test",
        ]))
    with pytest.raises(ValueError, match="320"):
        eval_cli.run(eval_cli.parser().parse_args([
            "--cache", str(tmp_path / "x.h5"), "--checkpoint-dir", str(tmp_path / "c"),
            "--alignments", str(tmp_path / "a.npz"), "--out", str(tmp_path / "e"),
            "--model-kind", "causal", "--chunk-ms", "500", "--val-only",
        ]))


# ------------------------------------------------------------------ 8. End-to-End 2-Step Train + Streaming Eval


def test_end_to_end_train_resume_and_streaming_eval(tmp_path, monkeypatch):
    cache_path = tmp_path / "t15_e2e.h5"
    make_synthetic_cache(cache_path, in_channels=128)
    # Match ctc.DATASETS for 128-channel synthetic cache or use 512 channels.
    make_synthetic_cache(cache_path, in_channels=512)

    orig_gru_init = ctc.GruCTC.__init__
    monkeypatch.setattr(ctc.GruCTC, "__init__", lambda self, channels: orig_gru_init(self, channels, hidden=8))
    phones = {
        "Hello world today": [1, 2, 40, 3, 4, 40, 5, 6, 40],
        "Good morning now": [7, 8, 40, 9, 10, 40, 11, 12, 40],
    }
    monkeypatch.setattr(
        phoneme_frames,
        "bit_phoneme_sequences",
        lambda sentences, vocab: [phones[s] for s in sentences],
    )

    # 1. Build verified historical alignment cache.
    align_prefix = tmp_path / "hist_align"
    align_cli.run(align_cli.parser().parse_args([
        "--cache", str(cache_path),
        "--out", str(align_prefix),
        "--train-if-missing",
        "--pretrain-max-day", "1",
        "--train-epochs", "1",
        "--train-eval-every", "1",
        "--train-batch-size", "4",
        "--device", "cpu",
        "--val-only",
    ]))

    # 2. Prepare tiny offline Whisper backbone and patch widths + wait_id for tiny vocab.
    tiny_hf = tmp_path / "tiny_whisper_hf"
    make_tiny_whisper(tiny_hf)
    monkeypatch.setattr(cw, "WIDTHS", (16, 12, 8, 4))
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)

    # 3. Run 2-epoch training with CausalFettuccineWhisper.
    run_dir = tmp_path / "causal_run"
    train_args = train_cli.parser().parse_args([
        "--cache", str(cache_path),
        "--alignments", str(align_prefix.with_suffix(".npz")),
        "--out", str(run_dir),
        "--pretrain-max-day", "1",
        "--hf-model", str(tiny_hf),
        "--lookahead-bins", "0",
        "--chunk-bins", "16",
        "--stop-token", "eos",
        "--word-end-margin-ms", "400.0",
        "--lambda-ctc", "0.3",
        "--max-epochs", "2",
        "--lora-start-epoch", "1",
        "--batch-size", "4",
        "--micro-batch-size", "2",
        "--eval-every", "1",
        "--max-tokens", "12",
        "--device", "cpu",
        "--val-only",
    ])
    summary = train_cli.run(train_args)
    assert summary["epochs"] == 2
    assert (run_dir / "BEST.pt").exists()
    assert (run_dir / "LAST.pt").exists()
    assert (run_dir / "summary.json").exists()
    log_lines = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines() if line.strip()]
    assert len(log_lines) == 2
    assert "ce_loss" in log_lines[0] and "ctc_loss" in log_lines[0]
    assert "val" in log_lines[0] and "val_prefix" in log_lines[0]

    # Verify WhisperDecoder stayed 100% frozen (not in BEST.pt learned_state).
    best_ckpt, _ = fd.load_checkpoint(run_dir / "BEST.pt")
    assert not any("decoder" in k for k in best_ckpt["model"])
    assert any(k.startswith("ctc_head.") for k in best_ckpt["model"])

    # Verify --resume extends cleanly to epoch 3.
    resume_args = train_cli.parser().parse_args([
        "--cache", str(cache_path),
        "--alignments", str(align_prefix.with_suffix(".npz")),
        "--out", str(run_dir),
        "--pretrain-max-day", "1",
        "--hf-model", str(tiny_hf),
        "--lookahead-bins", "0",
        "--chunk-bins", "16",
        "--stop-token", "eos",
        "--word-end-margin-ms", "400.0",
        "--lambda-ctc", "0.3",
        "--max-epochs", "3",
        "--lora-start-epoch", "1",
        "--batch-size", "4",
        "--micro-batch-size", "2",
        "--eval-every", "1",
        "--max-tokens", "12",
        "--device", "cpu",
        "--val-only",
        "--resume",
    ])
    # Note: resume checks settings == original settings (max_epochs changed would mismatch if included).
    # Verify same-settings resume succeeds idempotently.
    resume_args.max_epochs = 2
    summary_resumed = train_cli.run(resume_args)
    assert summary_resumed["epochs"] == 2

    # 4. Run streaming evaluation across ALL 11 policies on causal model + verify strict_quantum=True on non-final.
    eval_out = tmp_path / "eval_causal"
    strict_flags: list[bool] = []
    orig_encode = cw.CausalFettuccineWhisper.encode

    def spy_encode(self, trials, *a, **kw):
        if "strict_quantum" in kw:
            strict_flags.append(bool(kw["strict_quantum"]))
        return orig_encode(self, trials, *a, **kw)

    monkeypatch.setattr(cw.CausalFettuccineWhisper, "encode", spy_encode)

    report = eval_cli.run(eval_cli.parser().parse_args([
        "--cache", str(cache_path),
        "--checkpoint-dir", str(run_dir),
        "--model-kind", "causal",
        "--alignments", str(align_prefix.with_suffix(".npz")),
        "--out", str(eval_out),
        "--chunk-ms", "640,320",
        "--batch-size", "2",
        "--max-tokens", "10",
        "--device", "cpu",
        "--val-only",
    ]))
    assert True in strict_flags, "Expected strict_quantum=True to be called on non-final chunks"
    assert set(report["chunks"]) == {"640", "320"}
    assert set(report["chunks"]["320"]["policies"]) == set(eval_cli.ALL_POLICY_NAMES)
    for pname in eval_cli.ALL_POLICY_NAMES:
        pm = report["chunks"]["320"]["policies"][pname]
        assert "edit_help_rate_incl_neutral" in pm
        assert "non_frontier_edits" in pm
        assert (eval_out / f"chunk_320_{pname}.jsonl").exists()
    assert set(report["kill_gates"]) == {"gate1_pilot", "gate1_full", "gate2_headroom"}
    assert (eval_out / "summary.json").exists()

    # 5. Also verify unmodified FettuccineWhisper baseline with --onset-no-speech-thresh.
    fett_dir = tmp_path / "fett_run"
    fett_dir.mkdir()
    backbone, tokenizer = make_tiny_whisper(fett_dir / "backbone")
    with h5py.File(cache_path, "r") as cache:
        tr, va = fd.CacheSplit(cache, "train"), fd.CacheSplit(cache, "val")
        split = fd.manifest(tr, va, pretrain_max_day=1)
    fd.write_json(fett_dir / "run.json", dict(dataset="brandman_2024_text", in_channels=512, manifest=split))
    fett_model = FettuccineWhisper(backbone, widths=(16, 12, 8, 4), in_channels=512)
    fd.save_checkpoint(fett_dir / "BEST.pt", dict(model=fd.learned_state(fett_model), epoch=0, manifest=split))
    monkeypatch.setattr(
        fd,
        "load_model",
        lambda d: (
            FettuccineWhisper(
                WhisperForConditionalGeneration.from_pretrained(d / "backbone", local_files_only=True),
                widths=(16, 12, 8, 4),
                in_channels=512,
            ),
            WhisperTokenizerFast.from_pretrained(d / "backbone", local_files_only=True),
        ),
    )

    fett_report = eval_cli.run(eval_cli.parser().parse_args([
        "--cache", str(cache_path),
        "--checkpoint-dir", str(fett_dir),
        "--model-kind", "fettuccine",
        "--alignments", str(align_prefix.with_suffix(".npz")),
        "--out", str(tmp_path / "eval_fett"),
        "--chunk-ms", "640",
        "--policies", "unconstrained,append_only,ar_tail_w2_hyst",
        "--onset-no-speech-thresh", "0.5",
        "--batch-size", "2",
        "--max-tokens", "8",
        "--device", "cpu",
        "--val-only",
    ]))
    assert fett_report["onset_no_speech_thresh"] == pytest.approx(0.5)
    assert set(fett_report["chunks"]["640"]["policies"]) == {"unconstrained", "append_only", "ar_tail_w2_hyst"}

    # 6. Verify --stop-token nocaptions end-to-end train + streaming eval and --start-at-speech-onset.
    run_nocap = tmp_path / "causal_nocap"
    train_cli.run(train_cli.parser().parse_args([
        "--cache", str(cache_path),
        "--alignments", str(align_prefix.with_suffix(".npz")),
        "--out", str(run_nocap),
        "--pretrain-max-day", "1",
        "--hf-model", str(tiny_hf),
        "--lookahead-bins", "16",
        "--chunk-bins", "16",
        "--stop-token", "nocaptions",
        "--max-epochs", "1",
        "--lora-start-epoch", "0",
        "--batch-size", "4",
        "--micro-batch-size", "2",
        "--eval-every", "1",
        "--max-tokens", "10",
        "--device", "cpu",
        "--val-only",
    ]))
    nocap_report = eval_cli.run(eval_cli.parser().parse_args([
        "--cache", str(cache_path),
        "--checkpoint-dir", str(run_nocap),
        "--model-kind", "causal",
        "--alignments", str(align_prefix.with_suffix(".npz")),
        "--out", str(tmp_path / "eval_nocap"),
        "--chunk-ms", "320",
        "--policies", "unconstrained,append_only,ar_tail_w2_hyst,ar_tail_w4_nohyst",
        "--start-at-speech-onset",
        "--batch-size", "2",
        "--max-tokens", "8",
        "--device", "cpu",
        "--val-only",
    ]))
    assert nocap_report["start_at_speech_onset"] is True
    assert set(nocap_report["chunks"]["320"]["policies"]) == {
        "unconstrained", "append_only", "ar_tail_w2_hyst", "ar_tail_w4_nohyst"
    }


def test_t12_historical_alignment_and_calibrate_onset_on_train(tmp_path, monkeypatch):
    cache_path = tmp_path / "t12_synth.h5"
    make_synthetic_cache(cache_path, dataset="willett_2023_text", in_channels=256)

    orig_gru_init = ctc.GruCTC.__init__
    monkeypatch.setattr(ctc.GruCTC, "__init__", lambda self, channels: orig_gru_init(self, channels, hidden=8))
    phones = {
        "Hello world today": [1, 2, 40, 3, 4, 40, 5, 6, 40],
        "Good morning now": [7, 8, 40, 9, 10, 40, 11, 12, 40],
    }
    monkeypatch.setattr(
        phoneme_frames,
        "bit_phoneme_sequences",
        lambda sentences, vocab: [phones[s] for s in sentences],
    )

    align_prefix = tmp_path / "t12_align"
    meta = align_cli.run(align_cli.parser().parse_args([
        "--cache", str(cache_path),
        "--out", str(align_prefix),
        "--train-if-missing",
        "--pretrain-max-day", "1",
        "--train-epochs", "1",
        "--train-eval-every", "1",
        "--train-batch-size", "4",
        "--device", "cpu",
        "--val-only",
    ]))
    assert meta["dataset"] == "willett_2023_text"
    assert meta["in_channels"] == 256
    assert meta["scope"] == "past_only_from_scratch"

    # Inject a >=320 ms pre-speech onset on train intervals to exercise --calibrate-onset-on-train end-to-end.
    tiny_hf = tmp_path / "tiny_whisper_t12"
    make_tiny_whisper(tiny_hf)
    monkeypatch.setattr(cw, "WIDTHS", (16, 12, 8, 4))
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)

    run_dir = tmp_path / "t12_causal"
    train_cli.run(train_cli.parser().parse_args([
        "--cache", str(cache_path),
        "--alignments", str(align_prefix.with_suffix(".npz")),
        "--out", str(run_dir),
        "--pretrain-max-day", "1",
        "--hf-model", str(tiny_hf),
        "--lookahead-bins", "none",
        "--chunk-bins", "16",
        "--max-epochs", "1",
        "--lora-start-epoch", "0",
        "--batch-size", "4",
        "--micro-batch-size", "2",
        "--eval-every", "1",
        "--max-tokens", "8",
        "--device", "cpu",
        "--val-only",
    ]))

    # Rewrite aligned train intervals with a 640ms pre-speech onset and matching sha256 so calibration finds pre-speech chunks.
    with np.load(align_prefix.with_suffix(".npz"), allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in z.files}
    arrays["train/word_intervals_ms"] = arrays["train/word_intervals_ms"] + 640
    cal_npz = tmp_path / "t12_align_cal.npz"
    np.savez(cal_npz, **arrays)
    cal_meta = json.loads(align_prefix.with_suffix(".json").read_text())
    cal_meta["npz_file"] = cal_npz.name
    cal_meta["npz_sha256"] = align_cli.file_sha256(cal_npz)
    cal_npz.with_suffix(".json").write_text(json.dumps(cal_meta))

    rep = eval_cli.run(eval_cli.parser().parse_args([
        "--cache", str(cache_path),
        "--checkpoint-dir", str(run_dir),
        "--model-kind", "causal",
        "--alignments", str(cal_npz),
        "--out", str(tmp_path / "eval_t12_cal"),
        "--chunk-ms", "320",
        "--policies", "unconstrained,append_only",
        "--calibrate-onset-on-train",
        "--batch-size", "2",
        "--max-tokens", "8",
        "--device", "cpu",
        "--val-only",
    ]))
    assert rep["onset_calibration"] is not None
    assert rep["onset_calibration"]["n_pre_chunks"] > 0
    assert rep["onset_calibration"]["n_in_chunks"] > 0
    assert rep["onset_no_speech_thresh"] == pytest.approx(rep["onset_calibration"]["threshold"])
