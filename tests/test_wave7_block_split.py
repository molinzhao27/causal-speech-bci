"""Local, CPU-only regressions for the frozen Wave 7 /train split."""
import json
import sys
from itertools import combinations, product
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_historical_t15_alignments as align
import build_wave7_block_split as wave7
import train_causal_fettuccine as train
from bit_experiments import causal_fettuccine_whisper as cw, fettuccine_data as fd
from bit_experiments.textmetrics import normalize
from test_causal_ddp import _distributed
from test_paper1_training_speedups import _make_variable_length_cache_and_alignments, make_tiny_whisper


def assert_isolated(split, manifest):
    inner, select, confirm, dropped = (manifest[name + "_ids"]
                                       for name in ("inner_train", "cal_select", "cal_confirm", "dropped"))
    assert sorted(inner + select + confirm + dropped) == list(range(len(split.days)))
    pairs = list(zip(split.days, split.blocks, strict=True))
    assert set(pairs[i] for i in inner).isdisjoint(pairs[i] for i in select + confirm + dropped)
    for i in select + confirm + dropped:
        assert split.blocks[i] == max(split.blocks[split.days == split.days[i]])
    prompts = [normalize(s) for s in split.group["sentence"].asstr()[:]]
    groups = [{prompts[i] for i in ids} for ids in (inner, select, confirm)]
    assert all(a.isdisjoint(b) for a, b in combinations(groups, 2))
    assert all(prompts[i] in groups[0] for i in dropped)
    assert manifest["train_index_sha256"] == split.signature()
    assert manifest["split_sha256"] == wave7.fingerprint({k: v for k, v in manifest.items() if k != "split_sha256"})


def test_frozen_real_t15_manifest(monkeypatch):
    assert wave7.DEFAULT_OUT.is_file()
    cache = Path.home() / "data/data/t15_b2t25_cache.h5"
    if not cache.is_file():
        pytest.skip("T15 cache unavailable locally")
    original = h5py.File.__getitem__

    def train_only(self, name):
        assert name == "/" or name.strip("/") == "train"  # h5py opens root for the dataset attribute.
        return original(self, name)

    monkeypatch.setattr(h5py.File, "__getitem__", train_only)
    wave7.main(["--cache", str(cache), "--val-only"])
    with h5py.File(cache, "r") as h:
        split = fd.CacheSplit(h, "train")
        frozen = wave7.load_manifest(wave7.DEFAULT_OUT, split)
        assert_isolated(split, frozen)
    counts = frozen["counts"]
    assert (counts["inner_train"], counts["cal_select"], counts["cal_confirm"], counts["dropped"]) == (6083, 1441, 360, 188)
    assert counts["cal_words"] == 11746
    assert [frozen["late_day_counts"][k] for k in ("cal_select", "cal_confirm")] == [152, 38]
    for part in ("cal_select", "cal_confirm"):
        assert sum(bool(c[part]) for c in frozen["per_day_counts"].values()) == 42
    assert all(abs(c["cal_confirm"] - c["cal"] / 5) < 1 for c in frozen["per_day_counts"].values())


@pytest.fixture
def case(tmp_path, monkeypatch):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)
    cache, _ = _make_variable_length_cache_and_alignments(tmp_path, 512, 24, all_days=True)
    texts = ["Hello " + " ".join(words) for words in product(("world", "today", "morning"), repeat=3)][:24]
    texts[12] = texts[0].upper() + "!"  # Excluded by normalized prompt overlap.
    texts[14] = texts[13].lower() + "."  # Cross-day repeat must stay in one fold.
    with h5py.File(cache, "r+") as h:
        del h["val"]
        h["train/sentence"][:] = texts
        h["train/block"][:] = [0] * 8 + [1] * 4 + [4] * 12
    path = tmp_path / "split.json"
    frozen = wave7.main(["--cache", str(cache), "--out", str(path), "--val-only"])
    yield cache, path, frozen
    torch.set_num_threads(previous)


def test_repeated_prompts_and_tampering(case):
    cache, path, frozen = case
    with h5py.File(cache, "r") as h:
        split = fd.CacheSplit(h, "train")
        assert_isolated(split, frozen)
        assert frozen["dropped_ids"] == [12]
        assert frozen["inner_train_ids"] == list(range(12))
        assert wave7.load_manifest(path, split) == frozen
        frozen["inner_train_ids"].append(13)
        del frozen["split_sha256"]
        frozen["split_sha256"] = wave7.fingerprint(frozen)
        path.write_text(json.dumps(frozen))
        with pytest.raises(ValueError, match="block split"):
            wave7.load_manifest(path, split)


@pytest.fixture
def aligned(case, tmp_path, monkeypatch):
    cache, path, frozen = case
    original = align.ctc.GruCTC.__init__
    monkeypatch.setattr(align.ctc.GruCTC, "__init__", lambda self, channels: original(self, channels, hidden=8))
    monkeypatch.setattr(align.phoneme_frames, "bit_phoneme_sequences",
                        lambda texts, vocab: [[2, 40] * len(t.split()) for t in texts])
    out = tmp_path / "aligned.npz"
    args = align.parser().parse_args([
        "--cache", str(cache), "--out", str(out), "--device", "cpu", "--val-only", "--all-days",
        "--train-ids-manifest", str(path), "--train-epochs", "1",
        "--train-batch-size", "4", "--train-eval-every", "1",
    ])
    seen = []
    spikes = fd.CacheSplit.spikes
    hypotheses = align.ctc.hypotheses

    def track(self, i):
        assert self.group.name == "/train"
        seen.append(i)
        return spikes(self, i)

    def select(model, split, ids, *a):
        assert sorted(seen) == frozen["inner_train_ids"]
        assert ids == frozen["cal_select_ids"]
        return hypotheses(model, split, ids, *a)

    with monkeypatch.context() as patch:
        patch.setattr(fd.CacheSplit, "spikes", track)
        patch.setattr(align.ctc, "hypotheses", select)
        meta = align.run(args)
    assert seen[12:] == frozen["cal_select_ids"] + list(range(24))
    assert meta["train_ids_sha256"] == wave7.fingerprint(frozen["inner_train_ids"])
    assert meta["split_sha256"] == frozen["split_sha256"]
    assert meta["selection_split"] == "cal_select"
    assert meta["aligner_ckpt_sha256"] == align.file_sha256(tmp_path / "aligned_gru_ctc/BEST.pt")
    with np.load(out) as z:
        assert z["train/trial_ids"].tolist() == list(range(24))
        assert all(k.startswith("train/") for k in z.files)
    return args


def test_aligner_rejects_wrong_selection_and_can_explicitly_align_val(aligned, tmp_path):
    aligned.ctc_checkpoint = tmp_path / "aligned_gru_ctc/BEST.pt"
    with h5py.File(aligned.cache, "r+") as h:
        h.copy("train", "val")
    aligned.include_val = True
    meta = align.run(aligned)
    assert meta["stats"]["val"]["n_trials"] == 24
    assert meta["stats"]["val"]["ctc_per"] is None
    ckpt = torch.load(aligned.ctc_checkpoint, weights_only=True)
    ckpt["run"]["provenance"]["selection_split"] = "val"
    aligned.ctc_checkpoint = tmp_path / "wrong.pt"
    torch.save(ckpt, aligned.ctc_checkpoint)
    with pytest.raises(ValueError, match="provenance"):
        align.run(aligned)


def training_args(args, tmp_path):
    make_tiny_whisper(tmp_path / "tiny")
    return [
        "--cache", str(args.cache), "--alignments", str(args.out), "--hf-model", str(tmp_path / "tiny"),
        "--device", "cpu", "--all-days", "--val-only", "--select-on-internal-cal",
        "--block-split-manifest", str(args.train_ids_manifest), "--adapter-widths", "16,8,8,8",
        "--max-source-positions", "512", "--max-tokens", "2", "--micro-batch-size", "2",
        "--batch-size", "5", "--epochs", "2", "--eval-every", "1", "--lora-start-epoch", "1",
        "--unet-causal-mode", "frame_ln_stationary", "--prefix-sink-bins", "4",
        "--time-rescale-prob", "1", "--time-rescale-min", ".75", "--time-rescale-max", ".85",
        "--day-balance-alpha", ".70",
    ]


@pytest.mark.parametrize("ddp", [False, True])
def test_train_only_and_fast_speech(case, aligned, tmp_path, monkeypatch, ddp):
    _, _, frozen = case
    out = tmp_path / "trained"
    argv = training_args(aligned, tmp_path)
    if ddp:
        last = _distributed([*argv, "--dual-view-crop-weight", ".25", "--stop-token", "nocaptions"], out)
    else:
        order, spikes = train.epoch_order, fd.CacheSplit.spikes
        selected = []

        def trace(ids, days, alpha, rng):
            assert ids == frozen["inner_train_ids"] and alpha == .70
            sample = order(ids, days, alpha, rng)
            assert set(sample) <= set(ids)
            selected.append(sample)
            return sample

        def guard(self, i):
            assert self.group.name == "/train"
            assert i in frozen["inner_train_ids"] + frozen["cal_select_ids"]
            return spikes(self, i)

        monkeypatch.setattr(train, "epoch_order", trace)
        monkeypatch.setattr(fd.CacheSplit, "spikes", guard)
        train.run(train.parser().parse_args([*argv, "--out", str(out)]))
        assert len(selected) == 2
        last = torch.load(out / "LAST.pt", weights_only=True)
    info = fd.read_run_info(out)
    assert info["world_size"] == (2 if ddp else 1)
    assert info["block_split_sha256"] == frozen["split_sha256"]
    assert info["selection_split"] == "cal_select"
    for key in ("inner_train", "cal_select", "cal_confirm"):
        assert info["n_" + key] == info["manifest"]["n_" + key] == len(frozen[key + "_ids"])
    assert [r["trial_id"] for r in last["best"]["rows"]] == frozen["cal_select_ids"]
    for row in last["history"]:
        assert row["time_rescaled_trials"] == row["speed_augmented_trials"] == 12
        assert np.isfinite(row["loss"])
    for name in ("BEST", "BEST_WER", "LAST", "FINAL_EMA"):
        assert torch.load(out / f"{name}.pt", weights_only=True)["manifest"] == info["manifest"]


def test_unclean_aligner_rejected(aligned, tmp_path):
    sidecar = aligned.out.with_suffix(".json")
    meta = json.loads(sidecar.read_text())
    meta["train_ids_sha256"] = "0" * 64
    sidecar.write_text(json.dumps(meta))
    argv = training_args(aligned, tmp_path)
    with pytest.raises(ValueError, match="Wave 7"):
        train.run(train.parser().parse_args([*argv, "--out", str(tmp_path / "invalid")]))


@pytest.mark.parametrize("flags, match", [
    ([], "--select-on-internal-cal"),
    (["--select-on-internal-cal", "--time-rescale-prob", "nan"], "time-rescale"),
    (["--select-on-internal-cal", "--time-rescale-min", ".98", "--time-rescale-max", ".7"], "time-rescale"),
    (["--select-on-internal-cal", "--extra-train-h5", "unopened"], "extra training"),
])
def test_invalid_configuration_fails_before_opening_cache(flags, match):
    argv = ["--block-split-manifest", "unopened", "--alignments", "unopened", "--cache", "unopened",
            "--all-days", "--device", "cpu", "--out", "unopened", "--val-only"]
    with pytest.raises(ValueError, match=match):
        train.run(train.parser().parse_args(argv + flags))


def test_speed_prefix_and_crop_timing():
    x = torch.arange(160, dtype=torch.float32)[:, None]
    times = [(0, 1600), (1600, 3200)]
    fast, shifted, changed = train.compress_trial(x, times, .75)
    assert changed and len(fast) == 120 and shifted == [(0, 1200), (1200, 2400)]
    assert train.compress_trial(x, times, 1.)[0] is x
    for m, k in [(3, 0), (4, 1), (7, 1)]:
        bins = m * 16
        changed_future = x.clone()
        changed_future[bins * len(x) // len(fast):] += 10000
        assert torch.equal(train.compress_trial(changed_future, times, .75)[0][:bins], fast[:bins])
        crop = train.make_training_example(
            fast, "Hello world", [4, 5], [(0, 1, "Hello"), (1, 2, "world")], shifted,
            rng=np.random.default_rng(0), force_crop=True, force_m=m, word_end_margin_ms=80,
            stop_mode="nocaptions", wait_token_id=3, eos_id=0,
        )
        assert crop["target"] == [4] * k + [3] and crop["k_words"] == k
