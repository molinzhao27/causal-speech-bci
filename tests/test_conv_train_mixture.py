"""Conversational training regression tests with session-specific neural markers."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_causal_future_recal import setup_run  # noqa: F401
from test_causal_l0_v2 import (
    FettuccineWhisper, TINY_EOS, TINY_IN_CHANNELS, TINY_PROMPT, TINY_WAIT,
    TINY_WIDTHS, _make_tiny_backbone, cw, make_v2, training,
)


class Tokenizer:
    model_max_length = 64
    prefix_tokens = TINY_PROMPT
    words = ["one", "two", "three", "four", "five"]

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=[1 + self.words.index(w) + (10 if i else 0)
                                         for i, w in enumerate(text.split())])

    def decode(self, ids, **kwargs):
        return "".join((" " if i > 10 else "") + self.words[(i - 1) % 10] for i in ids)


def setup(branch, split="train"):
    tokenizer = Tokenizer()
    refs = {0: "one two three four", 1: "five", 2: "five"}
    tokens = {i: tokenizer(ref).input_ids for i, ref in refs.items()}
    spans = {i: training.token_word_boundaries(tokenizer, ids) for i, ids in tokens.items()}
    intervals = {i: [(640 + 200*j, 800 + 200*j) for j in range(len(words))] for i, words in spans.items()}
    data = [torch.full((80, TINY_IN_CHANNELS), float(i + 1)) for i in refs]
    for x in data:
        x[22:] += 10
    train = SimpleNamespace(group=SimpleNamespace(name="/" + split), days=[0, 0, 1],
                            offsets=[0, 80, 160, 240], spikes=lambda i: data[i])
    args = SimpleNamespace(**training.CONV_SETTINGS)
    args.midpause_aug_prob = float(branch == "mid")
    args.twoturn_aug_prob = float(branch == "two")
    args.long_silence_neg_prob = float(branch == "sil")
    args.midpause_quanta_range = "4,4"
    args.long_silence_quanta_range = "6,6"
    return training.ConversationalMixture(train, refs, tokens, spans, intervals, tokenizer, args)


def example(mix, seed=3, wait=50361, capacity=1488):
    return mix.example(0, capacity=capacity, preonset_cap=96, jitter_max=0, rng=np.random.default_rng(seed),
                       flush_bins=16, quantum_bins=16, prespeech_crop_prob=0.3, eos_id=TINY_EOS,
                       wait_id=wait, word_end_margin_ms=160)


def test_pool_scope_and_long_negative():
    with pytest.raises(ValueError, match="historical training"):
        setup("sil", "val")
    ex = example(setup("sil"))
    assert ex["spikes"].shape == (96, TINY_IN_CHANNELS)
    assert set(ex["spikes"].flatten().tolist()) <= {1, 2}
    assert ex["target"] == [50361] and ex["ctc_target"] == ex["kd_spans"] == []


def test_pause_targets_alignment_and_fallback():
    mix = setup("mid")
    for seed in range(30):
        ex = example(mix, seed)
        if ex["kd_spans"][0][2] + 8 < ex["crop_bins"] < ex["kd_spans"][0][2] + 64:
            break
    first, second = ex["kd_spans"]
    _, _, cut, _ = first
    assert second[1] == cut and second[3] == cut + 64
    assert cut + 8 < ex["crop_bins"] < cut + 64
    assert set(ex["spikes"][cut:cut+64].flatten().tolist()) <= {1, 2}
    words = [w for _, _, w in mix.spans[0]]
    j = sum(b <= cut * 20 for a, b in mix.intervals[0])
    assert ex["intervals_ms"][j:] == [(a+1280, b+1280) for a, b in mix.intervals[0][j:]]
    assert ex["target"] == mix.tokens[0] + [TINY_EOS]
    assert ex["crop_target"] == mix.tokens[0][:j] + [50361]
    assert ex["crop_ctc_target"] == training.encode_ctc_text_compat(" ".join(words[:j]))
    assert example(mix, capacity=100)["standard"]


def test_packed_turns_boundaries_and_spacing():
    mix = setup("two")
    for seed in range(8):
        ex = example(mix, seed)
        first, second = ex["kd_spans"]
        assert (first[0], second[0]) == (0, 1)
        assert 0 <= first[3] <= 32
        assert ex["intervals_ms"][0][0] == first[3] * 20
        gap = second[3] - (first[2] - first[1] + first[3])
        assert gap in (16, 32, 48, 64)
        assert ex["intervals_ms"][-1][0] == second[3] * 20
        assert len(ex["spikes"]) <= 1488
        assert ex["target"] == mix.tokenizer("one two three four five").input_ids + [TINY_EOS]
        assert ex["ctc_target"] == training.encode_ctc_text_compat("one two three four five")


@pytest.mark.parametrize("branch", ["std", "mid", "two", "sil"])
def test_teacher_sees_only_clean_sources_and_finite_gradients(branch, monkeypatch):
    mix = setup(branch)
    ex = example(mix, wait=TINY_WAIT)
    model = make_v2()
    teacher = FettuccineWhisper(_make_tiny_backbone(max_source_positions=256, encoder_layers=6),
                                widths=TINY_WIDTHS, in_channels=TINY_IN_CHANNELS).eval()
    called = []
    original = teacher.encode

    def encode(xs):
        assert not torch.is_grad_enabled()
        called.extend(xs)
        return original(xs)

    monkeypatch.setattr(teacher, "encode", encode)
    opt = training.PilotAdamW(model, 60, 0, 1.5e-4)
    stats = training.train_dual_view_batch(
        model, opt, [ex], list(TINY_PROMPT), 1, torch.device("cpu"), crop_weight=0.25, lambda_ctc=0.1,
        silence_ctc_weight=0.2, teacher=teacher, kd_hidden_weight=0.5, kd_logit_weight=0.25)
    assert all(np.isfinite(list(stats.values())))
    assert [x.data_ptr() for x in called] == [x.data_ptr() for x in ex["kd_sources"].values()]
    assert (stats["kd_hidden_loss"] > 0) == (branch != "sil")
    assert (stats["kd_logit_loss"] > 0) == (branch == "std")
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert all(p.grad is None for p in teacher.parameters())


def test_fresh_warm_start_and_resume_precedence(tmp_path):
    model = make_v2()
    weights = cw.learned_state(model)
    parent = tmp_path / "BEST.pt"
    manifest = {"past": list(range(34))}
    torch.save(dict(model=weights, manifest=manifest), parent)
    child = make_v2()
    training.warm_start(child, parent, tmp_path, True, manifest)
    assert all(torch.equal(child.state_dict()[k], v) for k, v in weights.items())
    optimizer = training.PilotAdamW(child, 60, 0, 1.5e-4)
    assert optimizer.set_epoch(0) == pytest.approx(1.5e-4)
    (tmp_path / "LAST.pt").touch()
    parent.unlink()
    training.warm_start(child, parent, tmp_path, True, manifest)

def test_piecewise_hidden_gradient_indices():
    model = make_v2()
    teacher = FettuccineWhisper(_make_tiny_backbone(max_source_positions=256, encoder_layers=6),
                                widths=TINY_WIDTHS, in_channels=TINY_IN_CHANNELS).eval()
    ex = example(setup("two"), wait=TINY_WAIT)
    width = teacher.whisper.config.d_model
    h = torch.randn(1, len(ex["spikes"]) + model.prefix_sink_bins, width, requires_grad=True)
    logits = torch.zeros(1, 1, 1)
    enc = SimpleNamespace(last_hidden_state=h)
    windows = list(training.kd_windows(ex, 16, 256))
    frames = sum(n for _, _, _, n in windows)
    loss, _ = training.conversation_kd([ex], enc, logits, None, None, teacher, model,
                                       16, 1, 0, 2, frames, 0)
    loss.backward()
    expected = torch.zeros(h.size(1), dtype=torch.bool)
    for _, _, dst, n in windows:
        start = dst + model.prefix_sink_bins + 16
        expected[start:start+n] = True
    assert torch.equal(h.grad[0].abs().sum(-1) > 0, expected)
    first, second = ex["kd_spans"]
    gap_start = first[2] - first[1] + first[3] + model.prefix_sink_bins
    gap_end = second[3] + model.prefix_sink_bins
    assert h.grad[0, gap_start:gap_end].count_nonzero() == 0


def test_default_flags_preserve_pilot_settings():
    args = training.parser().parse_args(["--alignments", "align", "--out", "out"])
    assert {key: getattr(args, key) for key in training.CONV_SETTINGS} == training.CONV_SETTINGS


def test_defaults_token_limit_and_silent_crop(monkeypatch):
    monkeypatch.setattr(Tokenizer, "model_max_length", 1024)
    mix = setup("mid")
    assert mix.max_target_tokens == 448 - len(TINY_PROMPT) + 1
    assert training.CONV_SETTINGS["midpause_quanta_range"] == "4,20"
    assert training.CONV_SETTINGS["long_silence_quanta_range"] == "6,48"
    # Capacity forces a standard two-view example within conversational training.
    for seed in range(30):
        ex = example(mix, seed, capacity=80)
        if ex["is_silent"]:
            assert ex["crop_ctc_target"] == []
            break
    else:
        pytest.fail("Expected a silent crop")


def test_midpause_trims_only_preonset_before_capacity_check():
    mix = setup("mid")
    x = torch.cat([torch.zeros(120, TINY_IN_CHANNELS), mix.train.spikes(0)])
    original = mix.train.spikes
    mix.train.spikes = lambda i: x if i == 0 else original(i)
    mix.intervals[0] = [(a + 2400, b + 2400) for a, b in mix.intervals[0]]
    start, end = mix.active[0][0]
    mix.active[0][0] = (start + 120, end + 120)
    ex = example(mix, capacity=208)
    assert not ex["standard"]
    assert ex["kd_spans"][0][3] == 96
    assert ex["intervals_ms"][0][0] == 96 * 20


def test_always_wait_exact_cued_decoder_is_ineligible():
    windows = []
    def decode(xs, *args, **kwargs):
        if kwargs["allow_wait"]:
            windows.extend(x.clone() for x in xs)
        return [SimpleNamespace(tokens=[] if kwargs["allow_wait"] else Tokenizer()("one two three four five one").input_ids,
                                waited=kwargs["allow_wait"]) for x in xs]

    model = SimpleNamespace(eval=lambda: None, greedy=decode)
    val = SimpleNamespace(group=SimpleNamespace(name="/val"), days=[0]*40,
                          offsets=np.arange(41)*120, spikes=lambda i: torch.full((120, 1), i),
                          reference=lambda i: "one two three four five one")
    times = {i: [(640 + j*200, 800 + j*200) for j in range(6)] for i in range(40)}
    def run():
        return training.evaluate_val_prefixes(model, Tokenizer(), val, list(times), times,
            micro_batch=8, device=torch.device("cpu"), max_tokens=8, stop_mode="nocaptions",
            word_end_margin_ms=160, conversational=True)
    stats = run()
    cued = training.predict_full_val(model, Tokenizer(), val, [0], 1, torch.device("cpu"), 8)
    assert training.fd.metrics(cued)["wer"] == 0
    assert stats["aligned_complete_word_recall"] == stats["post_pause_recovery_rate"] == 0
    assert not training.conv_rank(0., stats, .102)[0]
    assert stats["conv_score"] == 1
    assert stats["midpause_5s_wait_rate_n"] == stats["long_silence_wait_rate_n"] == 32
    assert all(250 <= len(x) <= 500 for x in windows[32:64])
    saved, windows[:] = windows.copy(), []
    assert run() == stats
    assert all(torch.equal(a, b) for a, b in zip(saved, windows, strict=True))
    val.group.name = "/train"
    with pytest.raises(ValueError, match="historical val"):
        run()


@pytest.mark.parametrize("setup_run", ["historical_t12"], indirect=True)
def test_t12_conversation_day_boundary(setup_run):
    argv, _ = setup_run
    base = setup("mid")
    args = SimpleNamespace(**training.CONV_SETTINGS, pretrain_max_day=15)
    args.midpause_aug_prob = 1
    with training.h5py.File(argv[argv.index("--cache") + 1]) as cache:
        train, val = [training.fd.CacheSplit(cache, name) for name in ("train", "val")]
        def mixture(day):
            return training.ConversationalMixture(train, {day: base.refs[0]}, {day: base.tokens[0]},
                {day: base.spans[0]}, {day: base.intervals[0]}, base.tokenizer, args)

        assert mixture(15).train.spikes(15).shape[1] == 256
        with pytest.raises(ValueError, match="historical training"):
            mixture(16)
        def decode(xs, *args, **kwargs):
            assert all(x.shape[1] == 256 for x in xs)
            return [SimpleNamespace(tokens=[], waited=True) for x in xs]
        def probes(day):
            return training.evaluate_val_prefixes(SimpleNamespace(eval=lambda: None, greedy=decode),
                base.tokenizer, val, [day], {day: [(640 + j*100, 720 + j*100) for j in range(6)]},
                micro_batch=1, device=torch.device("cpu"), max_tokens=4, stop_mode="nocaptions",
                word_end_margin_ms=160, conversational=True, max_day=15)
        assert probes(15)["conv_score"] == 1
        with pytest.raises(ValueError, match="historical val"):
            probes(16)


@pytest.mark.parametrize("dataset,channels,last_day", [("brandman_2024_text", 512, 33), ("willett_2023_text", 256, 15)])
def test_trainer_guardrail_provenance_and_final_export(tmp_path, monkeypatch, dataset, channels, last_day):
    mix = setup("mid")
    train = mix.train
    train.dataset, train.in_channels = dataset, channels
    train.indices = lambda past: [0, 1, 2]
    train.reference = mix.refs.__getitem__
    cache = tmp_path / "cache.h5"
    with training.h5py.File(cache, "w"):
        pass
    manifest = dict(past=list(range(last_day + 1)), future=[])
    monkeypatch.setattr(training.fd, "CacheSplit", lambda *a, **kw: train)
    monkeypatch.setattr(training.align_mod, "build_manifest", lambda *a, **kw: manifest)
    monkeypatch.setattr(training.align_mod, "load_and_verify_alignments", lambda *a, **kw: (
        dict(train=mix.intervals, val=mix.intervals), dict(npz_sha256="fixture", scope="past_only_from_scratch")))
    model = make_v2()
    monkeypatch.setattr(cw, "load_causal_model", lambda out: (model, mix.tokenizer))
    def step(*args, **kwargs):
        with torch.no_grad():
            model.prefix_sink.add_(1)
            training.update_ema(model, kwargs["ema"])
        return dict.fromkeys(("loss", "ce_loss", "ctc_loss", "full_ce_loss", "crop_ce_loss",
                              "kd_hidden_loss", "kd_logit_loss", "effective_lexical_tokens"), 0)
    monkeypatch.setattr(training, "train_dual_view_batch", step)
    scores = iter([0.1, 0., 0., 0.] if last_day == 15 else [0.1, 0.10, 0.102, 0.103])
    monkeypatch.setattr(training, "predict_full_val", lambda *a, **kw: [dict(wer=next(scores))])
    monkeypatch.setattr(training.fd, "metrics", lambda rows: rows[0])
    parent = tmp_path / "parent.pt"
    torch.save(dict(model=cw.learned_state(model), manifest=manifest), parent)
    out = tmp_path / "child"
    (out / "backbone").mkdir(parents=True)
    (out / "backbone/tokenizer.json").touch()
    args = training.parser().parse_args(["--cache", str(cache), "--out", str(out), "--alignments", "align",
        "--init-from-ckpt", str(parent), "--max-epochs", "11", "--eval-every", "5", "--resume",
        "--val-only", "--pretrain-max-day", str(last_day),
        *(["--unet-causal-mode", "block", "--prefix-sink-bins", "4", "--ctc-tap", "adapter",
           "--lora-rank", "32", "--lora-targets", "attn_ffn", "--unfreeze-encoder-ln"] if last_day == 15 else []), "--device", "cpu", "--stop-token", "nocaptions",
        "--midpause-aug-prob", "0.2", "--ema-decay", "0.5", "--lr-max", "0.00015", "--save-eval-snapshots"])
    fallback = last_day == 33
    if fallback:
        probes = [(0.9, .93, .93), (.5, .93, .93), (.5, .93, .93), (1., 0., 0.)]
    else:
        probes = [(.6, .68, .65), (1., 0., 0.), (.8, .70, .72), (1., 0., 0.)]
    metrics = (dict(conv_score=score, aligned_complete_word_recall=recall, post_pause_recovery_rate=recovery)
               for score, recall, recovery in probes)
    monkeypatch.setattr(training, "evaluate_val_prefixes", lambda *a, **kw: next(metrics))
    assert training.run(args)["best_epoch"] == (-1 if fallback else 9)
    info = json.loads((out / "run.json").read_text())
    assert info["best_from_parent_fallback"] == fallback
    assert info["eligible_conv_epochs"] == (2 if fallback else 1)
    settings = json.loads((out / "run.json").read_text())["settings"]
    assert settings["init_from_ckpt_sha256"] == hashlib.sha256(parent.read_bytes()).hexdigest()
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert log[0]["parent_val_wer"] == 0.1
    assert [r["lr"] for r in log[:4]] == pytest.approx(np.linspace(1e-5, 1.5e-4, 4))
    exports = [training.fd.load_checkpoint(out / name)[0] for name in
               ("EVAL4.pt", "EVAL9.pt", "EVAL10.pt", "BEST.pt", "FINAL_EMA.pt")]
    assert [x["epoch"] for x in exports] == [4, 9, 10, -1 if fallback else 9, 10]
    if fallback:
        for k, v in torch.load(parent, weights_only=True)["model"].items():
            torch.testing.assert_close(exports[3]["model"][k], v, rtol=0, atol=0)
    for k, v in exports[-1]["model"].items():
        torch.testing.assert_close(v, exports[2]["model"][k])
    parent_metrics = dict(conv_score=.7, aligned_complete_word_recall=.9, post_pause_recovery_rate=.8)
    assert training.conv_rank(.102, parent_metrics, .102, parent_metrics)[0]
    assert not training.conv_rank(.103, parent_metrics, .102, parent_metrics)[0]
    for metric, low in (("aligned_complete_word_recall", .84), ("post_pause_recovery_rate", .74)):
        assert not training.conv_rank(0, parent_metrics | {metric: low}, .102, parent_metrics)[0]


def test_launcher_parent_verification_and_eval_resume(tmp_path):
    import os
    import subprocess

    launcher = training.ROOT / "ops/paper1/run_pilot2_conv_ft.sh"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    def executable(name, body):
        file = bin_dir / name
        file.write_text("#!/usr/bin/env bash\nset -eu\n" + body)
        file.chmod(0o755)
        return str(file)

    executable("flock", "exit 0")
    py = executable("fake-python", """
if [[ "$1" == -c ]]; then
    if [[ "$2" == *restore_rclone_checkpoint* ]]; then echo 0; else exit 1; fi
else
    echo "$*" >> "$PAPER1_ROOT/calls"
    while [[ "$1" != --out ]]; do shift; done
    mkdir -p "$2"
    if [[ "$2" == "$CKPT" ]]; then touch "$2/BEST.pt" "$2/FINAL_EMA.pt" "$2/run.json"; fi
fi
""")
    remote = executable("fake-rclone", """
case "$1" in
    cat) test -e completed ;;
    copyto) if [[ "$2" == */.complete ]]; then echo "$*" >> "$PAPER1_ROOT/uploads"; else cp "$2" "$3"; fi ;;
    md5sum) md5sum "$2" ;;
    copy) echo "$*" >> "$PAPER1_ROOT/uploads" ;;
    *) exit 1 ;;
esac
""")
    for name in ("cache", "align.json", "align.npz", "teacher", "parent", "local",
                 "child/backbone/config.json", "child/backbone/tokenizer.json", "child/backbone/model.safetensors"):
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(name)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", PAPER1_ROOT=str(tmp_path),
               PYTHON=py, RCLONE=remote, OUT="out", CKPT="child", CACHE="cache", ALIGN="align",
               TEACHER="teacher", TEACHER_SHA256="", INIT="local", PARENT_REMOTE="./parent",
               PARENT_SHA256="", REQUIRE_PARENT_SHA256="1")
    def launch():
        return subprocess.run(["bash", str(launcher)], env=env, capture_output=True, text=True)
    local = tmp_path / "local"
    assert launch().returncode
    env["PARENT_SHA256"] = "0"*64
    assert launch().returncode and local.read_text() == "local"
    env["PARENT_SHA256"] = hashlib.sha256(local.read_bytes()).hexdigest()
    result = launch()
    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls").read_text()
    assert calls.count("eval_conversational_streaming.py --val-only") == 4
    assert calls.count("--calibrate-ctc-on-train") == 4
    assert calls.count("--max-chains 12 --max-midpause-trials 60 --max-silence-sessions 20") == 2
    assert "--midpause-quanta-range 4,20 --long-silence-quanta-range 6,48 --save-eval-snapshots" in calls
    assert all((tmp_path / f"out/{stage}_{name}/.complete").exists() for stage in ("conv_single", "conv_multi") for name in ("BEST", "FINAL_EMA"))
    assert launch().returncode == 0 and (tmp_path / "calls").read_text() == calls
    local.unlink()
    env["PARENT_SHA256"] = ""
    (tmp_path / "completed").touch()
    assert launch().returncode == 0 and local.read_text() == "parent"
    assert not list(tmp_path.glob("local.*"))
    assert "[e]val_conversational_streaming.py|[r]un_pilot2_conv_ft.sh" in (
        launcher.parent / "a100_keepalive.py").read_text()

def test_sync_uploads_current_eval_snapshot_before_last(tmp_path, monkeypatch):
    (tmp_path / "run.json").write_text("{}")
    torch.save({"history": [{"epoch": 5, "steps": 3}]}, tmp_path / "LAST.pt")
    for epoch in (0, 5):
        (tmp_path / f"EVAL{epoch}.pt").touch()
    uploads = []
    def copy(cmd, **kwargs):
        uploads.append(cmd[3])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(training.subprocess, "run", copy)
    assert training.sync_to_rclone(tmp_path, "drive:pilot", allow_older_remote_overwrite=True)
    assert "drive:pilot/EVAL0.pt" not in uploads
    assert uploads.index("drive:pilot/EVAL5.pt") < uploads.index("drive:pilot/LAST.pt")
