"""Local torchrun-equivalent tests using tiny, offline Whisper and train/val fixtures."""
import json
import math
import os
import socket
from contextlib import nullcontext
from datetime import timedelta
from unittest.mock import patch

import h5py
import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

from test_paper1_training_speedups import _make_variable_length_cache_and_alignments, make_tiny_whisper
import train_causal_fettuccine as train
from bit_experiments import causal_fettuccine_whisper as cw, fettuccine_data as fd
from test_fettuccine_frontier_teacher import assert_state_equal


@pytest.fixture
def case(tmp_path, monkeypatch):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    torch.manual_seed(17)
    # Two uneven global steps and a singleton tail with an empty rank.
    cache, align = _make_variable_length_cache_and_alignments(tmp_path, in_channels=512, n_train=11, all_days=True)
    source = tmp_path / "backbone"
    backbone, _ = make_tiny_whisper(source)
    # Leave room for lexical top-k and a nonempty tail below EOS.
    backbone.config.eos_token_id = 12
    backbone.save_pretrained(source)
    arch = dict(adapter_widths=[16, 8, 8, 8], extend_encoder_positions=128)
    teacher = fd.teacher_from_metadata(backbone, dict(architecture=arch))
    fd.save_checkpoint(tmp_path / "teacher.pt", dict(
        model=fd.learned_state(teacher), manifest=json.loads(align.with_suffix(".json").read_text())["manifest"],
        architecture=arch,
    ))
    with h5py.File(tmp_path / "mel.h5", "w") as f:
        f.attrs.update(sample_rate=16000, n_mels=80)
        f["log_mel"] = np.random.default_rng(7).normal(size=(130, 80)).astype("f2")
        f["offsets"] = np.array([0, 32, 72, 130], dtype=np.int64)
        f["sentence"] = ["Hello", "Good morning", "Hello world today"]
    yield [
        "--cache", str(cache), "--alignments", str(align), "--hf-model", str(source),
        "--all-days", "--val-only", "--device", "cpu", "--adapter-widths", "16,8,8,8",
        "--unet-causal-mode", "frame_ln_stationary", "--prefix-sink-bins", "4",
        "--max-source-positions", "128", "--lora-start-epoch", "1", "--lora-dropout", "0",
        "--epochs", "2", "--batch-size", "5", "--micro-batch-size", "2", "--eval-every", "1",
        "--eval-batch-size", "2", "--max-tokens", "2", "--prefix-eval-max-trials", "3",
        "--ema-decay", ".9", "--lr-max", ".00004", "--lr-min", "1e-6", "--seed", "42",
    ]
    torch.set_num_threads(previous)


def _run(argv, deterministic=False):
    args = train.parser().parse_args(argv)
    load = cw.load_causal_model
    students = []

    def capture(*a, **kw):
        model, tok = load(*a, **kw)
        if deterministic:
            model.adapt_augment = "off"
            for module in model.modules():
                if isinstance(module, torch.nn.Dropout):
                    module.p = 0.
        students.append(model)
        return model, tok

    with patch.object(cw, "load_causal_model", capture):
        summary = train.run(args)
    assert summary["epochs"] == 2
    last = torch.load(args.out / "LAST.pt", weights_only=True)
    # Compare both ranks' actual post-update parameters to rank zero, including
    # occasionally unused heads and LoRAs activated only in the second epoch.
    assert_state_equal(cw.learned_state(students[0]), last["model"])
    return last


def _worker(rank, port, argv, deterministic):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank),
                      LOCAL_RANK=str(rank), WORLD_SIZE="2")
    torch.set_num_threads(1)
    cw.WHISPER_WAIT_ID = 3
    init = torch.distributed.init_process_group

    def init_test_group(backend, *, timeout):
        assert backend == "gloo" and timeout >= timedelta(minutes=30)
        return init(backend, timeout=timedelta(seconds=60))

    guard = patch.object(fd, "save_checkpoint", side_effect=AssertionError("nonzero rank wrote weights"))
    with patch.object(torch.distributed, "init_process_group", init_test_group), (guard if rank else nullcontext()):
        _run(argv, deterministic)
    assert not torch.distributed.is_initialized()


def _distributed(argv, out, deterministic=False):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(port, [*argv, "--out", str(out)], deterministic), nprocs=2, join=True)
    return torch.load(out / "LAST.pt", weights_only=True)


def test_ddp_dual_view_rehearsal_and_sparse_kd(case, tmp_path):
    out = tmp_path / "dual"
    flags = [
        *case, "--dual-view-crop-weight", ".25", "--stop-token", "nocaptions",
        "--dual-mask-bidir-prob", ".0001", "--unfreeze-encoder-ln", "--lr-lora", ".00002",
        "--teacher-ckpt", str(tmp_path / "teacher.pt"), "--kd-logit-mode", "top_k_tail",
        "--kd-top-k", "4", "--kd-logit-weight", ".65", "--kd-every-n", "2",
        "--audio-rehearsal-cache", str(tmp_path / "mel.h5"), "--audio-rehearsal-prob", ".6",
        "--audio-rehearsal-batch-size", "3", "--audio-rehearsal-ctc-weight", ".2",
        "--stem-align-weight", ".25", "--length-bucket-mult", "3", "--bucket-token-norm", "mega",
        "--save-eval-snapshots", "--resume", "--day-input-mode", "shift_scale_ortho",
        "--freeze-day-stage1", "--day-identity-dropout", ".05",
    ]
    last = _distributed(flags, out)
    history = last["history"]
    assert [r["audio_steps"] for r in history] == [1, 2]
    for record in history:
        assert record["steps"] == 3
        assert all(math.isfinite(v) for k, v in record.items() if k.endswith("loss"))
        assert min(record[k] for k in ("crop_ce_loss", "audio_ce_loss", "kd_logit_loss")) > 0
    assert any(w.abs().sum() > 0 for k, w in last["model"].items() if k.endswith(".b.weight"))
    assert [row["trial_id"] for row in last["best"]["rows"]] == list(range(4))
    for name, expected in [("BEST", last["best"]["model"]), ("FINAL_EMA", last["ema_state"]),
                           ("EVAL1", last["ema_state"])]:
        saved = torch.load(out / f"{name}.pt", weights_only=True)
        assert_state_equal(saved["model"], expected)
    assert len((out / "log.jsonl").read_text().splitlines()) == 2
    assert json.loads((out / "summary.json").read_text())["n_val"] == 4


@pytest.mark.parametrize("mode", ["legacy", "full", "dual"])
def test_ddp_matches_deterministic_global_batch(case, tmp_path, mode):
    # One example per forward preserves identical padding and normalization.
    flags = [*case, "--micro-batch-size", "1", "--lambda-ctc", ".25" if mode == "dual" else "0"]
    if mode == "dual":
        flags += ["--dual-view-crop-weight", ".2", "--stop-token", "nocaptions"]
    elif mode == "full":
        flags += ["--teacher-ckpt", str(tmp_path / "teacher.pt"), "--kd-logit-mode", "top_k_tail",
                  "--kd-top-k", "4", "--kd-logit-weight", ".5", "--kd-every-n", "2",
                  "--audio-rehearsal-cache", str(tmp_path / "mel.h5"), "--audio-rehearsal-prob", ".6",
                  "--audio-rehearsal-batch-size", "3"]
    single = _run([*flags, "--out", str(tmp_path / "single")], deterministic=True)
    parallel = _distributed(flags, tmp_path / "parallel", deterministic=True)
    for a, b in zip(single["history"], parallel["history"], strict=True):
        assert a["steps"] == b["steps"] == 3
        for key in ("loss", "ce_loss", "crop_frac", "ctc_loss"):
            assert a[key] == pytest.approx(b[key], rel=2e-6)
        assert a["val"] == b["val"] and a["val_prefix"] == b["val_prefix"]
    for key in ("model", "ema_state"):
        torch.testing.assert_close(single[key], parallel[key], rtol=1e-5, atol=2e-6)


def test_world_size_one_is_legacy_path(case, tmp_path, monkeypatch):
    legacy = _run([*case, "--out", str(tmp_path / "legacy")])
    rng = torch.get_rng_state()
    monkeypatch.setenv("WORLD_SIZE", "1")
    with patch.object(torch.distributed, "init_process_group", side_effect=AssertionError):
        one = _run([*case, "--out", str(tmp_path / "one")])
    assert torch.equal(rng, torch.get_rng_state())
    for state in (legacy, one):
        for row in state["history"]:
            row.pop("wall_s")
    assert_state_equal(legacy, one)


def test_ddp_production_augmentations_and_conversation(case, tmp_path):
    """Exercise real dropout, silence donors, pause recovery and stem alignment on both ranks."""
    args = train.parser().parse_args([*case, "--out", str(tmp_path / "production")])
    with np.load(args.alignments) as src:
        arrays = dict(src)
    with h5py.File(args.cache, "r+") as cache:
        for split in ("train", "val"):
            # Give both days usable pre-speech silence and a six-word recovery probe.
            texts = list(cache[f"{split}/sentence"].asstr()[:])
            for i in ([1, 2] if split == "train" else [0, 1]):
                texts[i] = "Hello world today now world today"
                cache[f"{split}/sentence"][i] = texts[i]
            intervals, offsets = [], [0]
            for i, text in enumerate(texts):
                start = 540 if arrays[f"{split}/n_bins"][i] >= 64 else 100
                intervals.extend((start + j * 100, start + j * 100 + 80) for j in range(len(text.split())))
                offsets.append(len(intervals))
            arrays[f"{split}/sentences"] = np.array(texts)
            arrays[f"{split}/word_intervals_ms"] = np.array(intervals)
            arrays[f"{split}/word_intervals_offsets"] = np.array(offsets)
    np.savez(args.alignments, **arrays)
    sidecar = args.alignments.with_suffix(".json")
    fd.write_json(sidecar, dict(json.loads(sidecar.read_text()), npz_sha256=train.align_mod.file_sha256(args.alignments)))
    flags = [
        *case, "--max-source-positions", "512", "--word-end-margin-ms", "0", "--stop-token", "nocaptions",
        "--lora-dropout", ".25", "--encoder-dropout", ".1", "--day-input-mode", "shift_scale_ortho",
        "--day-identity-dropout", ".1", "--word-gain-sd", ".1", "--full-jitter-max", "4",
        "--dual-view-crop-weight", ".25", "--midpause-aug-prob", ".2", "--twoturn-aug-prob", ".2",
        "--long-silence-neg-prob", ".2", "--long-silence-quanta-range", "4,8",
        "--audio-rehearsal-cache", str(tmp_path / "mel.h5"), "--audio-rehearsal-prob", "1",
        "--audio-rehearsal-batch-size", "3", "--stem-align-weight", ".25",
        "--conv-recall-floor", "0", "--conv-recall-tolerance", "1", "--conv-max-wer-regression", "1",
    ]
    last = _distributed(flags, args.out)
    info = fd.read_run_info(args.out)
    assert info["world_size"] == 2
    for row in last["history"]:
        assert row["val_prefix"]["post_pause_recovery_words"] > 0
        assert row["audio_steps"] == row["steps"] == 3
        assert all(math.isfinite(v) for k, v in row.items() if k.endswith("loss"))
    assert any(row["stem_align_loss"] > 0 for row in last["history"])
    assert any(row["conv_eligible"] for row in last["history"])
    for name, key in (("BEST", "best_ckpt_epoch"), ("BEST_WER", "best_wer_ckpt_epoch")):
        assert torch.load(args.out / f"{name}.pt", weights_only=True)["epoch"] == info[key]
