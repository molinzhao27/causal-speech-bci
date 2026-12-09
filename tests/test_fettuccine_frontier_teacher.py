"""CPU-only offline teacher contracts, including interrupted epoch publication."""
import copy
import hashlib
import json
import math
import os
import shutil
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from test_fettuccine_whisper import backbone, make_cache, save_tiny_backbone
from test_causal_future_recal import setup_run
import train_fettuccine_whisper as train
from bit_experiments import fettuccine_data as fd, fettuccine_whisper as fw


@pytest.fixture(autouse=True)
def cpu():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def parse(*options):
    return train.parser().parse_args(["--out", ".", *options])


def assert_state_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_state_equal(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for av, bv in zip(a, b):
            assert_state_equal(av, bv)
    else:
        assert a == b


def test_default_model_and_optimizer_match_legacy(monkeypatch):
    monkeypatch.setattr(fw, "word_augmentation_module", lambda: pytest.fail("default imported word hooks"))
    pretrained = backbone()
    torch.manual_seed(27)
    default = fw.FettuccineWhisper(copy.deepcopy(pretrained))
    torch.manual_seed(27)
    reference = fw.FettuccineWhisper(copy.deepcopy(pretrained), (512, 256, 128, 64),
                                     lora_rank=8, lora_dropout=.25, label_smoothing=0)
    assert_state_equal(default.state_dict(), reference.state_dict())
    assert default.day_input is None and default.aux_ctc is None
    assert default.augment.jitter_steps == 30 and default.augment.max_masked_channels == 16
    actual = fw.AdamWTwoStage(default, 40)
    legacy = torch.optim.AdamW(reference.parameters(), lr=1e-3, weight_decay=.1)
    raw = [torch.randn(17, 512), torch.randn(35, 512)]
    for epoch in range(40):
        step, count, high, low = (epoch, 35, .001, .0008) if epoch < 35 else (epoch-35, 5, .0008, .00001)
        lr = low + (high - low) * (1 + math.cos(math.pi * step / (count - 1))) / 2
        assert actual.set_epoch(epoch) == lr
        if epoch not in (0, 35):
            continue
        reference.set_lora(epoch >= 35)
        legacy.param_groups[0]["lr"] = lr
        torch.manual_seed(epoch)
        actual.zero_grad()
        loss = default.loss(raw, [[1, 0, 3], [1, 3]], [4, 5])
        torch.manual_seed(epoch)
        legacy.zero_grad()
        logits = reference(raw, torch.tensor([[4, 5, 1, 0], [4, 5, 1, 3]]))
        expected = F.cross_entropy(logits.flatten(0, 1), torch.tensor([-100, 1, 0, 3, -100, 1, 3, -100]))
        assert torch.equal(loss, expected)
        loss.backward()
        expected.backward()
        actual.step()
        legacy.step()
        assert_state_equal(actual.state_dict(), legacy.state_dict())
        assert_state_equal(default.state_dict(), reference.state_dict())


def test_t12_preset_overrides_and_group_rates():
    args = parse("--dataset-preset", "t12")
    model = fd.teacher_from_metadata(backbone(), dict(architecture=train.architecture(args, [0, 1]), in_channels=256))
    assert model.whisper.model.encoder.layers[0].self_attn.q_proj.dropout.p == .15
    assert tuple(getattr(model.augment, k) for k in train.AUG_FIELDS) == (.501, 11, 8, 11, 16, .594)
    opt = fw.AdamWTwoStage(model, 800, 35, lr_min=args.lr_min, weight_decay=args.weight_decay)
    assert len(opt.param_groups) == 1 and opt.param_groups[0]["weight_decay"] == .05
    assert opt.set_epoch(799) == 1e-7
    args = parse("--weight-decay", ".2", "--gain-sd", "0", "--lora-dropout", "0", "--lr-min", "0",
                 "--dataset-preset", "t12", "--channel-mask-count", "3", "--channel-mask-max", "4",
                 "--time-mask-count", "5", "--jitter-max", "6", "--white-noise-sd", ".1")
    assert (args.weight_decay, args.channel_gain_sd, args.lora_dropout, args.lr_min) == (.2, 0, 0, 0)
    assert tuple(getattr(args, k) for k in train.AUG_FIELDS) == (0, 3, 4, 5, 6, .1)
    opt = fw.AdamWTwoStage(model, 800, 35, lr_adapter=.001, lr_lora=.0002, lr_min=1e-6, warmup_epochs=10)
    for epoch, rates in [(0, (.0001, 0)), (9, (.001, 0)), (35, (None, .00002)),
                         (44, (None, .0002)), (799, (1e-6, 1e-6))]:
        opt.set_epoch(epoch)
        assert all(rate is None or group["lr"] == pytest.approx(rate)
                   for group, rate in zip(opt.param_groups, rates))
    assert all(p.requires_grad for p in opt.param_groups[1]["params"])


def test_ctc_smoothing_and_lengths():
    model = fw.FettuccineWhisper(backbone(), (8, 8, 4, 4), in_channels=256, label_smoothing=.05,
                                 aux_ctc_type="char28", aux_ctc_weight=.25).eval()
    trials = [torch.randn(19, 256), torch.randn(49, 256)]
    features = model.adapter_features(trials)
    ids = torch.tensor([[4, 5, 1, 0], [4, 5, 1, 3]])
    logits = model(trials, ids)
    ce = F.cross_entropy(logits.flatten(0, 1), torch.tensor([-100, 1, 0, 3, -100, 1, 3, -100]), label_smoothing=.05)
    logp = model.aux_ctc(features).float().log_softmax(-1).transpose(0, 1)
    ctc = F.ctc_loss(logp, torch.tensor([2, 2, 1, 3]), (19, 32), (3, 1))
    loss = model.loss(trials, [[1, 0, 3], [1, 3]], [4, 5], ctc_targets=[[2, 2, 1], [3]])
    torch.testing.assert_close(loss, ce + .25 * ctc)
    loss.backward()
    assert model.aux_ctc.weight.grad.abs().sum() > 0
    assert train.ctc_encoder("char28")("A b!") == [2, 1, 3]


def test_legacy_run_descriptor_and_missing_optional_module(monkeypatch):
    args = parse()
    arch = train.architecture(args, [0])
    old = dict(manifest={"past": [0]}, settings={"epochs": 300})
    current = dict(old, architecture=arch, dataset="brandman_2024_text", in_channels=512,
                   settings={**old["settings"], **{k: getattr(args, k) for k in train.FRONTIER_FIELDS}})
    train.check_resume_info(old, current)
    with pytest.raises(ValueError, match="Resume settings"):
        train.check_resume_info(old, dict(current, architecture={**arch, "ema_decay": .99}))
    import bit_experiments
    monkeypatch.delattr(bit_experiments, "word_augmentations", raising=False)
    monkeypatch.setitem(sys.modules, "bit_experiments.word_augmentations", None)
    with pytest.raises(RuntimeError, match="bit_experiments.word_augmentations"):
        fw.FettuccineWhisper(backbone(), (4, 4, 4, 4), day_input_mode="ortho", day_ids=[0])


@pytest.fixture
def fake_g2p(monkeypatch):
    # Keep CI offline. Both repo G2P routes still consume actual BIT vocabulary and boundary rules.
    from unittest.mock import Mock
    factory = Mock(side_effect=lambda: lambda _: ["AE1", "B", " ", "EY2", "."])
    monkeypatch.setitem(sys.modules, "g2p_en", SimpleNamespace(G2p=factory))
    train.fd.phoneme_ctc_encoder.cache_clear()
    yield factory
    train.fd.phoneme_ctc_encoder.cache_clear()


def test_bit_vocabulary_and_augmented_text(fake_g2p):
    fixed = train.ctc_encoder("phoneme41", fixed_sentences=["ab a"])
    dynamic = train.ctc_encoder("phoneme41")
    vocab = json.loads((train.ROOT / "external/bit/vocab.json").read_text())
    expected = [vocab.index(p) for p in ("AE", "B", "SIL", "EY", "SIL")]
    assert dynamic("ab a") == fixed("ab a") == expected
    assert len(vocab) == 41 and expected[-1] == 40


@pytest.mark.parametrize("setup_run", ["historical_t12"], indirect=True)
def test_student_and_teacher_reuse_one_g2p_for_new_sentences(fake_g2p, setup_run, tmp_path, monkeypatch):
    import train_causal_fettuccine as student
    from bit_experiments import causal_fettuccine_whisper as cw
    argv, aligner = setup_run
    cache = argv[argv.index("--cache") + 1]
    directory = tmp_path / "gate1"
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", fd.read_run_info(directory)["wait_token_id"])
    align = tmp_path / "align.npz"
    student.align_mod.run(student.align_mod.parser().parse_args([
        "--cache", cache, "--ctc-checkpoint", str(aligner), "--out", str(align),
        "--pretrain-max-day", "15", "--device", "cpu", "--val-only"]))
    out = tmp_path / "student"
    student.run(student.parser().parse_args([
        "--cache", cache, "--alignments", str(align), "--out", str(out), "--hf-model", str(directory / "backbone"),
        "--pretrain-max-day", "15", "--adapter-widths", "16,12,12,12", "--max-source-positions", "128",
        "--aux-phoneme-ctc-weight", ".2", "--batch-size", "4", "--micro-batch-size", "2", "--max-epochs", "1",
        "--max-tokens", "2", "--prefix-eval-max-trials", "1", "--crop-prob", "0", "--device", "cpu", "--val-only"]))
    stats = json.loads((out / "log.jsonl").read_text())
    assert stats["steps"] == 4 and stats["phoneme_ctc_loss"] > 0
    fake_g2p.assert_called_once_with()
    encode = student.fd.phoneme_ctc_encoder()
    assert encode is student.fd.phoneme_ctc_encoder() is train.ctc_encoder("phoneme41")
    for text in ("ab a", "a ab", "ab"):
        assert encode(text)[-1] == 40
    fake_g2p.assert_called_once_with()


def test_small_teacher_ema_best_and_exact_resume(tmp_path, monkeypatch, fake_g2p):
    cache, source, out, resumed = (tmp_path / key for key in ("cache.h5", "hf", "run", "resumed"))
    make_cache(cache, "willett_2023_text", 256)
    save_tiny_backbone(source)
    # Full Small embedding/adapter widths and rank, one Transformer block per stack for CPU CI.
    from transformers import WhisperForConditionalGeneration
    cfg = backbone().config
    cfg.d_model = 768
    cfg.encoder_attention_heads = cfg.decoder_attention_heads = 12
    WhisperForConditionalGeneration(cfg).save_pretrained(source)
    args = parse("--cache", str(cache), "--out", str(out), "--hf-model", str(source), "--pretrain-max-day", "0",
                 "--dataset-preset", "t12", "--adapter-widths", "768,384,192,96", "--lora-rank", "16",
                 "--aux-ctc-type", "phoneme41", "--aux-ctc-weight", ".25", "--ema-decay", ".99",
                 "--label-smoothing", ".05", "--lr-adapter", ".001", "--lr-lora", ".0002", "--warmup-epochs", "1",
                 "--epochs", "2", "--lora-start-epoch", "1", "--batch-size", "2", "--micro-batch-size", "1",
                 "--max-tokens", "2", "--device", "cpu", "--val-only")
    original = fd.save_checkpoint
    seen = []
    observed = fd.predictions
    def record_prediction(model, *inputs):
        seen.append(model.aux_ctc.weight.detach().clone())
        return observed(model, *inputs)
    monkeypatch.setattr(fd, "predictions", record_prediction)
    def snapshot(path, state):
        original(path, state)
        if path.name == "LAST.pt" and len(state["history"]) == 1:
            # Recreate a preemption immediately after LAST, before BEST or log publication.
            shutil.copytree(out, resumed, copy_function=os.link)
            assert torch.equal(state["ema"]["aux_ctc.weight"], seen[0])
            assert not torch.equal(state["model"]["aux_ctc.weight"], seen[0])
    with monkeypatch.context() as m:
        m.setattr(fd, "save_checkpoint", snapshot)
        summary = train.run(args)
    args.resume, args.out = True, resumed
    assert train.run(args) == summary
    assert torch.equal(seen[1], seen[2])
    a = torch.load(out / "LAST.pt", weights_only=True)
    b = torch.load(resumed / "LAST.pt", weights_only=True)
    assert_state_equal(a, b)
    best = torch.load(resumed / "BEST.pt", weights_only=True)
    assert torch.equal(best["model"]["aux_ctc.weight"], seen[best["epoch"]])
    assert best["architecture"] == b["architecture"] == json.loads((out / "run.json").read_text())["architecture"]
    assert best["model"]["adapter.project.weight"].shape[:2] == (768, 768)
    assert best["model"]["aux_ctc.weight"].shape == (41, 768)
    assert best["model"]["whisper.model.encoder.layers.0.self_attn.q_proj.a.weight"].shape == (16, 768)
    del a, b
    teacher, digest = fd.load_teacher(resumed / "BEST.pt", tmp_path / "unused_student", best["manifest"], "cpu", 256)
    assert digest == hashlib.sha256((resumed / "BEST.pt").read_bytes()).hexdigest()
    assert_state_equal(fd.learned_state(teacher), best["model"])
    assert teacher.whisper.config.d_model == 768 and not any(p.requires_grad for p in teacher.parameters())
    with pytest.raises(ValueError, match="historical days"):
        fd.load_teacher(resumed / "BEST.pt", source, {**best["manifest"], "past": [1]}, "cpu", 256)


def test_word_hooks_retokenize_and_checkpoint_day_maps(tmp_path, monkeypatch):
    source, cache = tmp_path / "hf", tmp_path / "cache.h5"
    save_tiny_backbone(source)
    make_cache(cache)
    calls = []
    class DayInput(torch.nn.Module):
        def __init__(self, channels, *, day_ids, mode, identity_dropout):
            super().__init__()
            assert day_ids == [0] and mode == "ortho" and identity_dropout == .3
            self.bias = torch.nn.Parameter(torch.zeros(channels))

        def forward(self, raw, day_ids):
            assert day_ids == [0] * len(raw)
            calls.append(("day", self.training))
            return raw + self.bias

    def checked_pool(train_split, ids, intervals):
        assert train_split.group.name == "/train" and ids == [0, 1] and set(intervals) == set(ids)
        return "pool"

    def augment(x, text, bins, **opts):
        assert bins == [(0, 3)] and text == "ab"
        assert opts["split"] == "train" and opts["day_idx"] == 0 and opts["splice_pool"] == "pool"
        assert opts["word_splice_prob"] == .35
        calls.append(("word", opts["trial_id"]))
        return x.flip((0,)), "ba", bins

    def verified(_path, split, *, split_objs):
        assert split["past"] == [0] and set(split_objs) == {"train", "val"}
        return {"train": {0: [(0, 60)], 1: [(0, 60)]}}, {"npz_sha256": "verified-digest"}

    word_module = SimpleNamespace(augment_words=augment, DayInputAlignment=DayInput, SameDaySplicePool=checked_pool,
                                  ms_to_bins=lambda values: [(x//20, y//20) for x, y in values])
    monkeypatch.setattr(fw, "word_augmentation_module", lambda: word_module)
    monkeypatch.setattr(train, "word_augmentation_module", lambda: word_module)
    monkeypatch.setitem(sys.modules, "build_historical_t15_alignments", SimpleNamespace(load_and_verify_alignments=verified))
    tokenize = fd.tokenize
    def record_targets(texts, tokenizer):
        assert texts == ["ba", "ba"]
        return tokenize(texts, tokenizer)
    monkeypatch.setattr(fd, "tokenize", record_targets)
    train_batch = fd.train_batch
    def record_batch(*args, **kwargs):
        assert kwargs["ctc_targets"] == [[3, 2], [3, 2]]
        return train_batch(*args, **kwargs)
    monkeypatch.setattr(fd, "train_batch", record_batch)
    out = tmp_path / "run"
    args = parse("--cache", str(cache), "--out", str(out), "--hf-model", str(source), "--pretrain-max-day", "0",
                 "--adapter-widths", "8,8,4,4", "--epochs", "1", "--device", "cpu", "--val-only",
                 "--max-tokens", "2", "--alignments", "aligned.npz", "--word-splice-prob", ".35",
                 "--day-input-mode", "ortho", "--day-identity-dropout", ".3", "--aux-ctc-weight", ".25")
    train.run(args)
    assert sorted(v for k, v in calls if k == "word") == [0, 1]
    assert [v for k, v in calls if k == "day"] == [True, False]
    assert torch.load(out / "BEST.pt", weights_only=True)["model"]["day_input.bias"].count_nonzero()
    assert json.loads((out / "run.json").read_text())["alignments_sha256"] == "verified-digest"


def test_rclone_restore_after_last_before_marker(tmp_path, monkeypatch):
    """Use the rclone local backend so this test cannot contact Drive or need credentials."""
    binary = shutil.which("rclone")
    if not binary:
        pytest.skip("Install rclone to exercise its local filesystem backend")
    source, cache, local, remote = (tmp_path / n for n in ("hf", "cache.h5", "local", "remote"))
    save_tiny_backbone(source)
    make_cache(cache)
    args = parse("--cache", str(cache), "--out", str(local), "--hf-model", str(source), "--pretrain-max-day", "0",
                 "--adapter-widths", "8,8,4,4", "--epochs", "2", "--device", "cpu", "--val-only",
                 "--ema-decay", ".9", "--max-tokens", "2", "--rclone-dest", str(remote), "--rclone-bin", binary)
    command = train.DriveCheckpoints.command
    def interrupt_after_first_last(self, *argv, **kwargs):
        if argv[0] == "copyto" and argv[2] == self.remote("BEST.pt"):
            raise InterruptedError
        return command(self, *argv, **kwargs)
    with monkeypatch.context() as m:
        m.setattr(train.DriveCheckpoints, "command", interrupt_after_first_last)
        with pytest.raises(InterruptedError):
            train.run(args)
    assert (remote / "LAST.pt").exists() and not (remote / "sync_meta.json").exists()
    baseline = tmp_path / "baseline"
    args.resume, args.out, args.rclone_dest = False, baseline, None
    expected = train.run(args)
    args.resume, args.out, args.rclone_dest = True, tmp_path / "fresh", str(remote)
    assert train.run(args) == expected
    assert_state_equal(torch.load(baseline / "LAST.pt", weights_only=True),
                       torch.load(args.out / "LAST.pt", weights_only=True))
    for name in ("BEST.pt", "LAST.pt", "sync_meta.json", "log.jsonl"):
        assert (remote / name).read_bytes() == (args.out / name).read_bytes()
    meta = json.loads((remote / "sync_meta.json").read_text())
    assert meta["epoch"] == 1 and meta["global_step"] == 2
    drive = train.DriveCheckpoints(str(remote), binary)
    stale = torch.load(local / "LAST.pt", weights_only=True)
    with pytest.raises(RuntimeError, match="newer"):
        drive.publish(local, stale["history"], stale["best"], publish_best=True)
    args.lora_rank = 3
    with pytest.raises(ValueError, match="Resume settings"):
        train.run(args)


def test_phoneme_encoder_word_cmu_cache_avoids_rescoring_splices(monkeypatch):
    oov_calls = []

    class FakeCmuG2p:
        cmu = {"hello": [["HH", "AH0", "L", "OW1"]], "world": [["W", "ER1", "L", "D"]]}

        def __call__(self, word):
            oov_calls.append(word)
            return ["B", "AE1", "Z"]

    monkeypatch.setitem(sys.modules, "g2p_en", SimpleNamespace(G2p=FakeCmuG2p))
    train.fd.phoneme_ctc_encoder.cache_clear()
    try:
        enc = train.fd.phoneme_ctc_encoder()
        vocab = json.loads((train.ROOT / "external/bit/vocab.json").read_text())
        expected = [vocab.index(p) for p in ("HH", "AH", "L", "OW", "SIL", "B", "AE", "Z", "SIL", "W", "ER", "L", "D", "SIL")]
        assert enc("Hello bazzz world!") == expected
        assert enc("world bazzz hello") != expected
        assert enc("bazzz hello")[-1] == vocab.index("SIL")
        assert oov_calls == ["bazzz"]
    finally:
        train.fd.phoneme_ctc_encoder.cache_clear()


@pytest.fixture
def validation_lock(monkeypatch):
    """Catch even transient opens of the locked HDF5 group."""
    import h5py
    original = h5py.Group.__getitem__

    def checked(group, key):
        if isinstance(key, str):
            assert "test" not in (group.name + "/" + key).split("/")
        return original(group, key)

    monkeypatch.setattr(h5py.Group, "__getitem__", checked)


@pytest.mark.parametrize("subject,filename,n_days,n_train,n_val", [
    ("t15", "t15_b2t25_cache.h5", 45, 8072, 713),
    ("t12", "t12_b2t24_cache.h5", 24, 8800, 440),
])
def test_real_all_days_manifest(validation_lock, subject, filename, n_days, n_train, n_val):
    import h5py
    import numpy as np
    from eval_conversational_streaming import recorded_order

    cache = train.ROOT / "data/processed" / filename
    if not cache.is_file():
        pytest.skip(f"{subject} cache unavailable")
    with h5py.File(cache) as f:
        tr, va = (fd.CacheSplit(f, k) for k in ("train", "val"))
        split = fd.manifest(tr, va, all_days=True)
        assert split["past"] == list(range(n_days)) and split["future"] == []
        assert len(tr.indices(split["past"])) == n_train
        assert va.indices(split["past"]) == list(range(n_val))
        ids, order_key = recorded_order(va, split["past"])
        assert order_key == "block_trial" and sorted(ids) == list(range(n_val))
        if subject == "t12":
            source_rows = np.random.RandomState(42).permutation(880)[:n_val]
            assert ids == sorted(range(n_val), key=lambda i: (va.days[i], va.blocks[i], source_rows[i]))
        fd.verify_manifest(tr, va, split)
        with pytest.raises(ValueError, match="at least one future day"):
            fd.manifest(tr, va, pretrain_max_day=n_days - 1)
        with pytest.raises(ValueError, match="manifest"):
            fd.verify_manifest(tr, va, {**split, "past": split["past"][:-1]})


def test_all_days_union_and_empty_split_guard(tmp_path, validation_lock):
    import h5py
    cache = tmp_path / "cache.h5"
    make_cache(cache)
    with h5py.File(cache, "r+") as f:
        f["val/day_idx"][0] = 3
        f["val/day"][0] = "[2024, 1, 4]"
        tr, va = (fd.CacheSplit(f, k) for k in ("train", "val"))
        assert fd.manifest(tr, va, all_days=True)["past"] == [0, 1, 2, 3]
        with pytest.raises(ValueError, match="mapping"):
            fd.manifest(tr, va, pretrain_max_day=1)
        with pytest.raises(ValueError, match="combined"):
            fd.manifest(tr, va, pretrain_max_day=1, all_days=True)
        for obj in (tr, va):
            old = obj.days
            obj.days = old[:0]
            with pytest.raises(ValueError, match="non-empty"):
                fd.manifest(tr, va, all_days=True)
            obj.days = old
        va.dates[0] = "2025.12.01"
        with pytest.raises(ValueError, match="mapping"):
            fd.manifest(tr, va, all_days=True)


@pytest.mark.parametrize("other", [["--pretrain-max-day", "15"], ["--heldout-dates", "2024.01.02"]])
def test_all_days_cli_excludes_holdout(other):
    import train_ctc_recal as ctc
    import build_historical_t15_alignments as align
    import train_causal_fettuccine as causal
    for module, required in [(train, []), (align, []), (causal, ["--alignments", "align"]),
                             (ctc, ["--cache", "cache", "--backbone", "gru_phoneme_ctc"])]:
        with pytest.raises(SystemExit):
            module.parser().parse_args(["--out", ".", *required, "--all-days", *other])


def test_all_days_trainers_enforce_validation_and_scratch_ctc(tmp_path, validation_lock):
    import train_ctc_recal as ctc
    import build_historical_t15_alignments as align
    import train_causal_fettuccine as causal

    args = ["--all-days", "--out", str(tmp_path), "--cache", "unopened.h5", "--device", "cpu"]
    for module, required in [(train, []), (align, []), (causal, ["--alignments", "align"]),
                             (ctc, ["--backbone", "gru_phoneme_ctc"])]:
        with pytest.raises(ValueError, match="--val-only"):
            module.run(module.parser().parse_args([*args, *required, "--allow-test", "--split", "test"]))
    with pytest.raises(ValueError, match="scratch initialization"):
        ctc.run(ctc.parser().parse_args([*args, "--backbone", "bit_phoneme_ctc", "--val-only"]))


@pytest.mark.parametrize("subject,size,seed,legacy_id", [
    ("t15", "small", 42, "c4e5a2e3a2da0ed05b2784b6350117f2c7db2eacb4627dcbff516a4e31f08543"),
    ("t15", "base", 42, "dd3fd08f71e8fcd6945d3cb0f87fe7a5df7ad5873a7e54ecf1abdedc878281ea"),
    ("t15", "small", 43, "10ef57612a673ff6182df1c59b9d8de6eed9e78dc325ff78849cdfc6c25f3615"),
    ("t12", "base", 42, "7dcfc40cc9d73417bcbd5dd6450e9fa504f7f2ad30eed1968750a5e4e1295125"),
])
def test_frontier_legacy_run_id(tmp_path, validation_lock, monkeypatch, subject, size, seed, legacy_id):
    # Three published T15 sync markers and the T12 launch descriptor from the pre-change bundle.
    t12, small = subject == "t12", size == "small"
    args = parse("--out", str(tmp_path), "--dataset-preset", subject, "--pretrain-max-day", "15" if t12 else "33",
                 "--hf-model", f"openai/whisper-{size}.en", "--adapter-widths", "768,384,192,96" if small else "512,256,128,64",
                 "--lora-rank", "16", "--label-smoothing", ".05", "--ema-decay", ".9996" if small else ".9995",
                 "--lr-adapter", ".0004" if small else ".0006", "--lr-lora", ".0002" if small else ".0003",
                 "--lr-min", "1e-7" if t12 else "1e-6", "--warmup-epochs", "10", "--epochs", "800" if small else "700",
                 "--aux-ctc-type", "phoneme41", "--aux-ctc-weight", ".25", "--word-warp-prob", ".9", "--word-gain-sd", ".6",
                 "--word-crop-prob", ".4", "--word-splice-prob", ".25" if t12 else ".30", "--day-input-mode", "shift_scale_ortho",
                 "--day-identity-dropout", ".1", "--micro-batch-size", "16", "--eval-every", "10",
                 "--seed", str(seed), "--device", "cpu", "--val-only")
    if not args.cache.is_file():
        pytest.skip(f"{subject} cache unavailable")
    digest = ("6ee02fb0cd9704bea59a01bfe302b61644256ed08b47fb79da30926b172a5fbf" if t12 else
              "924ebac1b3d50dd283d147685385dcaa6b36dbe952b14a35fc0c1820395925ea")
    monkeypatch.setattr(train, "TrainingWords", lambda *a: SimpleNamespace(digest=digest))
    monkeypatch.setattr(train, "ctc_encoder", lambda *a, **kw: None)

    class DescriptorChecked(Exception):
        pass

    hash_run = train.run_id

    def check(info):
        assert hash_run(info) == legacy_id and "all_days" not in info["settings"]
        raise DescriptorChecked

    monkeypatch.setattr(train, "run_id", check)
    with pytest.raises(DescriptorChecked):
        train.run(args)


@pytest.mark.parametrize("setup_run,subject,cutoff,last_day", [
    (None, "t15", 33, 44), ("v2d_t12", "t12", 15, 23),
], indirect=["setup_run"])
def test_all_days_training_and_replay(setup_run, tmp_path, monkeypatch, validation_lock, subject, cutoff, last_day):
    from datetime import date, timedelta
    import h5py
    import numpy as np
    import train_ctc_recal as ctc
    import build_historical_t15_alignments as align
    import train_causal_fettuccine as student
    import eval_causal_streaming as streaming
    import eval_conversational_streaming as conversation
    from bit_experiments import causal_fettuccine_whisper as cw
    from bit_experiments.word_augmentations import DayInputAlignment

    argv, _ = setup_run
    cache = argv[argv.index("--cache") + 1]
    tiny = tmp_path / "gate1"
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", fd.read_run_info(tiny)["wait_token_id"])
    days = [0, cutoff, cutoff + 1, last_day]
    # Six words enable the five-second pause probes. A long first phone sequence
    # supplies an entire 16-bin speech window for train-only CTC calibration.
    monkeypatch.setattr(align.phoneme_frames, "bit_phoneme_sequences",
                        lambda texts, vocab: [[2] * 5 + [40] + [2, 40] * (len(text.split()) - 1) for text in texts])
    with h5py.File(cache, "r+") as f:
        for group in ("train", "val"):
            mapped = np.array(days)[f[group]["day_idx"][:]]
            dates = [date(2024, 1, 1) + timedelta(days=int(d)) for d in mapped]
            f[group]["day_idx"][:] = mapped
            f[group]["day"][:] = [json.dumps([d.year, d.month, d.day]) for d in dates]
            f[group]["sentence"][:] = [s + " world today now" for s in f[group]["sentence"].asstr()[:]]
            spikes = np.repeat(f[group]["spikes"][:], 3, axis=0)
            del f[group]["spikes"]
            f[group]["spikes"] = spikes
            f[group]["offsets"][:] *= 3
        tr, va = (fd.CacheSplit(f, k) for k in ("train", "val"))
        historical = fd.manifest(tr, va, pretrain_max_day=cutoff)
        split = fd.manifest(tr, va, all_days=True)
        assert split["past"] == days and split["future"] == []
    base = ["--cache", cache, "--device", "cpu", "--val-only"]
    all_days = [*base, "--all-days"]
    gru = tmp_path / "gru"
    ctc_args = ["--backbone", "gru_phoneme_ctc", "--init", "none", "--epochs", "1", "--eval-every", "1",
                "--batch-size", "4", "--out", str(gru)]
    ctc.run(ctc.parser().parse_args(all_days + ctc_args))
    info = fd.read_run_info(gru)
    assert (info["n_train"], info["n_val"], info["manifest"]) == (10, 4, split)
    assert info["provenance"] == dict(scope="past_only_from_scratch", init=None)
    with pytest.raises(ValueError, match="split changed"):
        ctc.run(ctc.parser().parse_args(base + ctc_args + ["--pretrain-max-day", str(cutoff), "--resume"]))

    path = tmp_path / f"{subject}_all{last_day + 1}_gru_align.npz"
    produce = ["--ctc-checkpoint", str(gru), "--out", str(path)]
    with pytest.raises(ValueError, match="chronological|past days"):
        align.run(align.parser().parse_args(base + produce + ["--pretrain-max-day", str(cutoff)]))
    meta = align.run(align.parser().parse_args(all_days + produce))
    assert meta["ctc_checkpoint_sha256"] == align.file_sha256(gru / "BEST.pt")
    assert meta["npz_sha256"] == align.file_sha256(path)
    with h5py.File(cache) as f:
        loaded, _ = align.load_and_verify_alignments(path, split, split_objs={k: fd.CacheSplit(f, k) for k in ("train", "val")})
        assert set(loaded["train"]) == set(range(10)) and set(loaded["val"]) == set(range(4))
    with pytest.raises(ValueError, match="pretrain_max_day"):
        align.load_and_verify_alignments(path, historical)
    # The same past list alone cannot authorize a truncated chronological artifact.
    with pytest.raises(ValueError, match="day selection"):
        align.load_and_verify_alignments(path, {**split, "future": [last_day + 1]})

    shared = ["--dataset-preset", subject, "--hf-model", str(tiny / "backbone"), "--alignments", str(path),
              "--adapter-widths", "16,12,12,12", "--batch-size", "4", "--micro-batch-size", "2",
              "--epochs", "1", "--max-tokens", "3", "--word-splice-prob", ".25", "--day-input-mode", "ortho"]
    teacher = tmp_path / "teacher"
    train.run(train.parser().parse_args(all_days + shared + ["--out", str(teacher)]))
    descriptor = fd.read_run_info(teacher)
    assert descriptor["settings"]["all_days"] and descriptor["architecture"]["day_ids"] == days
    best, _ = fd.load_checkpoint(teacher / "BEST.pt")
    assert best["manifest"] == split and best["run_id"] == train.run_id(descriptor)
    with pytest.raises(ValueError, match="Resume settings"):
        train.check_resume_info(descriptor, {**descriptor, "manifest": historical})
    with pytest.raises(ValueError, match="same verified historical days"):
        student.load_teacher(teacher / "BEST.pt", tiny / "backbone", historical, "cpu")

    decoder = tmp_path / "student"
    causal = [*all_days, *shared, "--teacher-ckpt", str(teacher / "BEST.pt"), "--kd-logit-weight", ".25",
              "--stop-token", "nocaptions", "--prefix-sink-bins", "4", "--unet-causal-mode", "frame_ln",
              "--max-source-positions", "544", "--final-flush-pad-ms", "80", "--prefix-eval-max-trials", "4"]
    student.run(student.parser().parse_args(causal + ["--out", str(decoder)]))
    kd = json.loads((decoder / "log.jsonl").read_text())
    assert kd["kd_logit_loss"] > 0 and kd["effective_lexical_tokens"] > 0
    child = tmp_path / "convft"
    student.run(student.parser().parse_args(causal + ["--out", str(child), "--init-from-ckpt", str(decoder / "BEST.pt"),
                                                     "--long-silence-neg-prob", ".25"]))
    child_info = fd.read_run_info(child)
    assert child_info["settings"]["init_from_ckpt_sha256"] == align.file_sha256(decoder / "BEST.pt")
    assert child_info["n_val"] == 4 and child_info["manifest"] == split

    seen = set()
    forward = DayInputAlignment.forward

    def record_days(self, x, day_ids):
        seen.update(map(int, day_ids))
        return forward(self, x, day_ids)

    monkeypatch.setattr(DayInputAlignment, "forward", record_days)
    evaluate = [*base, "--checkpoint-dir", str(child), "--alignments", str(path), "--max-tokens", "3"]
    result = streaming.run(streaming.parser().parse_args(evaluate + ["--out", str(tmp_path / "stream"), "--chunk-ms", "320",
                         "--policies", "confla3_075_hyst015", "--primary-policy", "confla3_075_hyst015"]))
    assert result["offline"]["trials"] == 4 and seen == set(days)
    seen.clear()
    output = tmp_path / "conversation"
    result = conversation.run(conversation.parser().parse_args(evaluate + ["--out", str(output), "--all-days",
                  "--suites", "uncued_single", "--wake-modes", "ctc_gated_decoder", "--tail-sec", ".32",
                  "--calibrate-ctc-on-train"]))
    assert result["validation_days"] == days and seen == set(days)
    assert min(result["ctc_calibration"][k] for k in ("quiet_windows", "active_windows")) > 0
    rows = [json.loads(line) for line in (output / "trials.jsonl").read_text().splitlines()]
    assert {i for row in rows for i in row["trial_ids"]} == set(range(4))
