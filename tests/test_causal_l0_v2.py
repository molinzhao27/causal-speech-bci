"""Paper 1 pilot regressions for bounded streaming and shared-prefix training."""

import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import textwrap
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers.modeling_outputs import BaseModelOutput

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_causal_streaming as streaming
import export_causal_coreml as export
import train_causal_fettuccine as training
from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import fettuccine_data as fd
from bit_experiments.fettuccine_whisper import FettuccineWhisper
from test_causal_future_recal import setup_run
from test_causal_fettuccine_whisper import (
    TINY_EOS, TINY_IN_CHANNELS, TINY_PROMPT, TINY_WAIT, TINY_WIDTHS, _make_tiny_backbone,
)


def make_v2():
    model = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=256, encoder_layers=6),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        max_source_positions=256,
        stop_mode="nocaptions",
        wait_token_id=TINY_WAIT,
        prefix_sink_bins=4,
        unet_causal_mode="block",
        lora_rank=32,
        lora_targets="attn_ffn",
        lora_dropout=0.25,
        unfreeze_encoder_ln=True,
        ctc_tap="adapter",
    )
    with torch.no_grad():
        for module in model.whisper.model.encoder.modules():
            if isinstance(module, cw.LoRAProjection):
                module.b.weight.normal_(std=0.02)
    return model


@torch.inference_mode()
def test_fp64_every_layer_and_shared_prefix_are_bit_exact():
    model = make_v2().double().eval()
    raw = torch.randn(160, TINY_IN_CHANNELS, dtype=torch.double)
    layers = list(model.adapter.down) + [model.adapter.bottleneck] + list(model.adapter.up) + list(model.adapter.refine)
    factors = [1, 2, 4, 8, 16, 8, 4, 2, 1, 8, 4, 2, 1]
    activations = {}

    def record(index):
        def hook(module, inputs, output):
            activations[index] = output
        return hook

    handles = [layer.register_forward_hook(record(i)) for i, layer in enumerate(layers)]
    try:
        full = model.encode([raw, raw[:29]])
        reference_layers = activations.copy()
        assert model.whisper.model.encoder.layer_norm.weight.requires_grad
        assert not any(p.requires_grad for p in model.whisper.model.decoder.parameters())
        assert full.encoder_attention_mask[1, 0, 0, :33].eq(0).all()
        assert full.encoder_attention_mask[1, 0, 0, 33:].lt(0).all()
        assert model.ctc_log_probs(full)[1].tolist() == [160, 29]
        for boundary in (16, 32, 64, 128):
            changed = raw.clone()
            changed[boundary:] += 20 * torch.randn_like(changed[boundary:])
            perturbed = model.encode([changed, raw[:29]])
            for i, factor in enumerate(factors):
                assert (activations[i][..., :boundary // factor] - reference_layers[i][..., :boundary // factor]).abs().max() == 0.0
            assert (perturbed.last_hidden_state[:, :boundary + 4] - full.last_hidden_state[:, :boundary + 4]).abs().max() == 0.0
            assert (perturbed.adapter_out[:, :boundary] - full.adapter_out[:, :boundary]).abs().max() == 0.0
            separately = model.encode([raw[:boundary], raw[:min(29, boundary)]])
            crop = training.slice_encoder_prefixes(model, full, [0], [boundary])
            assert (crop.last_hidden_state[0] - separately.last_hidden_state[0]).abs().max() == 0.0
    finally:
        for handle in handles:
            handle.remove()


class Tokens:
    prefix_tokens = TINY_PROMPT
    labels = {1: " un", 2: "fold", 3: " this", 4: " right", 5: " now", 6: " with", 7: " me", 8: " please"}

    def decode(self, ids, **kwargs):
        return "".join(self.labels.get(i, "") for i in ids)


@pytest.mark.parametrize("name,visible", list(zip(streaming.PILOT_POLICY_NAMES, (7, 4))))
def test_confidence_local_agreement_hysteresis_and_tail_cap(name, visible):
    tok = Tokens()
    policy = streaming.make_policies([name])[name]
    proposal = [1, 2, 3, 4, 5, 6, 7, 8]
    weak = [math.log(0.5)] * len(proposal)
    confidence = [math.log(0.6), math.log(0.95), *weak[2:]]
    for frame in (1, 2):
        policy.step(tok, proposal, confidence, frame * 320, False)
        assert policy.committed_ids == ()
        assert len(policy.traj.words) == visible
    policy.step(tok, proposal, weak, 960, False)
    assert policy.committed_ids == ()
    policy.step(tok, proposal, confidence, 1280, False)
    assert policy.committed_ids == (1, 2)
    assert policy.commit_times_ms == [1280]
    policy.step(tok, [1, 2, 5], confidence[:3], 1600, False, score_prev=-1, score_cand=-0.9)
    assert policy.hyst_rejected == 1
    policy.step(tok, [1, 2, 5], confidence[:3], 1920, False, score_prev=-1, score_cand=-0.8)
    assert policy.hyst_accepted == 1
    policy.step(tok, proposal, confidence, 2000, True)
    assert len(policy.committed_words) == 7


@pytest.mark.parametrize("separator", [" ", ",", "-"])
def test_confidence_gate_ignores_standalone_separators(separator):
    tok = Tokens()
    tok.labels = dict(enumerate(["one", separator, " two", " three"], start=1))
    policy = streaming.make_policies([streaming.PILOT_POLICY_NAMES[0]])[streaming.PILOT_POLICY_NAMES[0]]
    probs = [0.99, 0.10, 0.98, 0.97]
    for chunk in range(1, 4):
        policy.step(tok, [1, 2, 3, 4], list(map(math.log, probs)), chunk * 320, False)
    assert policy.committed_words == ("one", "two")
    assert policy.committed_ids == (1, 2, 3)


@torch.inference_mode()
def test_overflow_decisions_and_outputs_have_no_future_dependency(monkeypatch):
    model = make_v2().double().eval()
    tok = Tokens()
    monkeypatch.setattr(model, "no_speech_probability", lambda enc, prompt: [
        0.99 if len(enc.last_hidden_state[i, :v]) < 52 else 0.1
        for i, v in enumerate(enc.valid_lengths)
    ])
    raw = torch.randn(128, TINY_IN_CHANNELS, dtype=torch.double)
    altered = raw.clone()
    altered[96:] += 100
    def rollout(x):
        state = streaming.CausalOverflowTrim(max_bins=64, threshold=0.95, lead_quanta=1)
        result = []
        for end in range(16, len(x) + 1, 16):
            start, pad = state.window(end, 16, final=end == len(x))
            indices = x[start:end - state.unencoded_bins]
            encoded = model.encode([torch.nn.functional.pad(indices, (0, 0, 0, pad))])
            result.append((start, state.unencoded_bins, encoded.last_hidden_state))
            score = model.no_speech_probability(encoded, tok.prefix_tokens)[0]
            state.observe(end - 16, end, score)
        assert state.first_speech_quantum == 2
        assert state.dropped_quanta == 1
        return result

    first, second = rollout(raw), rollout(altered)
    for a, b in zip(first[:6], second[:6], strict=True):
        assert a[:2] == b[:2]
        assert (a[2] - b[2]).abs().max() == 0.0
    assert first[3][0] == 16
    assert first[-1][1] == 48


def test_beam_recovers_better_path_honors_prefix_and_raw_probabilities(monkeypatch):
    model = make_v2().eval()
    cfg = model.whisper.config
    def logits_for(ids):
        logits = torch.full((cfg.vocab_size,), -10.0)
        if len(ids) == len(TINY_PROMPT):
            logits[1], logits[2], logits[TINY_WAIT] = 7.0, 6.7, 1.0
        elif ids[-1] == 1:
            logits[3:13] = 3.0
        else:
            logits[TINY_EOS], logits[TINY_WAIT] = 9.0, 10.0
        return logits

    def forward(*, decoder_input_ids, **kwargs):
        rows = torch.stack([logits_for(ids.tolist()) for ids in decoder_input_ids])
        return SimpleNamespace(logits=rows[:, None], past_key_values=None)

    monkeypatch.setattr(model.whisper, "forward", forward)
    enc = BaseModelOutput(last_hidden_state=torch.zeros(2, 16, cfg.d_model))
    beam = model.streaming_beam(enc, TINY_PROMPT, [[], [7]], 2, beam_size=2, allow_wait=True)
    assert beam.tokens == [[2], [7]]
    assert beam.waited == [True, True]
    assert beam.ended == [False, False]
    assert beam.logprobs[0][0] == logits_for(TINY_PROMPT).log_softmax(0)[2].item()
    assert beam.no_speech_probs == [logits_for(TINY_PROMPT).softmax(0)[TINY_WAIT].item(), 0.0]
    banned = model.streaming_beam(
        enc, TINY_PROMPT, [[], [2]], 1, beam_size=2, suppress_tokens=[1], begin_suppress_tokens=[2],
    )
    assert not banned.tokens[0] or banned.tokens[0][0] not in (1, 2)
    assert banned.tokens[1] == [2] and banned.ended[1]
    direct = model.no_speech_probability(enc, TINY_PROMPT)
    greedy = model.streaming_greedy(enc, TINY_PROMPT, [[], [7]], 2, allow_wait=True)
    beam_one = model.streaming_beam(enc, TINY_PROMPT, [[], [7]], 2, beam_size=1, allow_wait=True)
    assert beam_one.no_speech_probs == greedy.no_speech_probs == [direct[0], 0.0]


def test_preonset_cap_signed_jitter_and_active_overlength():
    x = torch.arange(1900).float()[:, None]
    class FixedShift:
        def __init__(self, shift):
            self.shift = shift

        def integers(self, lo, hi):
            assert (lo, hi) == (-30, 31)
            return self.shift

    for shift in (-30, 30):
        y, iv, stride = training.prepare_full_view(
            x, [(400 * 20, 1600 * 20)], capacity=1488, preonset_cap=96, flush_bins=24,
            jitter_max=30, rng=FixedShift(shift),
        )
        assert stride == 1 and iv[0][0] == (96 + shift) * 20
        assert y[96 + shift].item() == 400
        assert y[iv[0][1] // 20 - 1].item() == 1599
    y, iv, stride = training.prepare_full_view(
        x, [(50 * 20, 1700 * 20)], capacity=1488, preonset_cap=96, flush_bins=24,
        jitter_max=30, rng=FixedShift(30),
    )
    assert stride == 2 and iv[0][1] < len(y) * 20
    assert y[iv[0][1] // 20 - 1].item() == 1698.5


def test_best_checkpoint_selection_ignores_long_validation_trial_alignments(tmp_path, monkeypatch):
    class Tokenizer(Tokens):
        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=[1, 2, 3])

    capacity = 1488
    raw = [torch.arange(1900).float()[:, None], torch.arange(1478).float()[:, None]]
    common = dict(dataset="brandman_2024_text", in_channels=512, reference=lambda i: "unfold this")
    train = SimpleNamespace(**common, spikes=lambda i: raw[0][:100], indices=lambda past: [0])
    val = SimpleNamespace(
        **common, spikes=raw.__getitem__, offsets=[0, 1900, 3378],
        indices=lambda past: [0, 1], days=[0, 0],
    )
    cache = tmp_path / "cache.h5"
    with training.h5py.File(cache, "w"):
        pass
    monkeypatch.setattr(fd, "CacheSplit", lambda cache, name, **kw: {"train": train, "val": val}[name])
    monkeypatch.setattr(training.align_mod, "build_manifest", lambda *a, **kw: {"past": list(range(34)), "future": []})
    monkeypatch.setattr(cw, "load_causal_model", lambda out: (model, Tokenizer()))

    def train_batch(model, *args, **kwargs):
        with torch.no_grad():
            model.prefix_sink.add_(1)
        return dict.fromkeys(
            ("loss", "ce_loss", "ctc_loss", "full_ce_loss", "crop_ce_loss",
             "kd_hidden_loss", "kd_logit_loss", "effective_lexical_tokens"), 0,
        )

    monkeypatch.setattr(training, "train_dual_view_batch", train_batch)
    intervals = [(6000, 10000), (12000, 34000)]
    checkpoints = []
    decodes = []
    for i, aligned in enumerate(({0: intervals, 1: intervals}, {0: intervals[::-1], 1: intervals[::-1]}, {})):
        monkeypatch.setattr(training.align_mod, "load_and_verify_alignments", lambda *a, **kw: (
            {"train": {0: [(0, 800), (800, 1600)]}, "val": aligned},
            {"npz_sha256": "fixture", "scope": "past_only_from_scratch"},
        ))
        torch.manual_seed(42)
        model = make_v2()
        model.neural_capacity = capacity
        with torch.no_grad():
            model.prefix_sink.zero_()

        def decode(xs, prompt, max_tokens, *, allow_empty_start, allow_wait):
            if not allow_wait:
                assert len(xs) == 2
                torch.testing.assert_close(xs[0], raw[0][:capacity])
                torch.testing.assert_close(xs[1][:1478], raw[1])
                assert len(xs[1]) == capacity and not xs[1][1478:].any()
            tokens = [1, 2, 3] if model.prefix_sink[0, 0, 0] == 2 else [1, 2]
            return [SimpleNamespace(tokens=tokens) for _ in xs]

        monkeypatch.setattr(model, "greedy", decode)
        out = tmp_path / str(i)
        (out / "backbone").mkdir(parents=True)
        (out / "backbone" / "tokenizer.json").touch()
        args = training.parser().parse_args([
            "--val-only", "--device", "cpu", "--pretrain-max-day", "33", "--resume",
            "--cache", str(cache), "--out", str(out), "--alignments", "unused",
            "--stop-token", "nocaptions", "--dual-view-crop-weight", "0.25",
            "--max-epochs", "2", "--eval-every", "1", "--micro-batch-size", "2", "--final-flush-pad-ms", "480",
        ])
        summary = training.run(args)
        assert summary["best_epoch"] == 1 and summary["val"]["wer"] == 0
        checkpoints.append(fd.load_checkpoint(out / "BEST.pt")[0])
        decodes.append((out / "decodes/val_greedy_real.csv").read_bytes())

    for checkpoint in checkpoints[1:]:
        assert checkpoint["epoch"] == checkpoints[0]["epoch"]
        for name, value in checkpoint["model"].items():
            assert torch.equal(value, checkpoints[0]["model"][name])
    assert decodes[0] == decodes[1] == decodes[2]

    last_path = out / "LAST.pt"
    last, _ = fd.load_checkpoint(last_path)
    last["history"] = last["history"][:1]
    last["model"]["prefix_sink"].fill_(1)
    last["best"]["model"]["prefix_sink"].fill_(1)
    last["best"].update(epoch=0, wer=0.0)
    del last["best"]["val_input"]
    fd.save_checkpoint(last_path, last)
    # The legacy aligned score is zero, but the old checkpoint misses a word on the raw prefix.
    assert training.run(args)["best_epoch"] == 1
    assert (out / "decodes/val_greedy_real.csv").read_bytes() == decodes[0]


@pytest.mark.parametrize("last_failures", [2, 4])
def test_rclone_retries_last_before_uploading_best(tmp_path, monkeypatch, capsys, last_failures):
    for name in ("BEST.pt", "summary.json"):
        (tmp_path / name).touch()
    (tmp_path / "run.json").write_text("{}")
    history = [{"epoch": 0, "steps": 3}, {"epoch": 1, "steps": 3}]
    training.write_log(tmp_path, history)
    torch.save({"history": history, "best": {"wer": 0.2}}, tmp_path / "LAST.pt")
    uploads = []
    delays = []

    def copy(cmd, **kwargs):
        if cmd[1] == "cat":
            return subprocess.CompletedProcess(cmd, 4, "", "file not found")
        if cmd[1] == "lsf":
            return subprocess.CompletedProcess(cmd, 0, "", "")
        name = Path(cmd[2]).name
        uploads.append(name)
        return SimpleNamespace(returncode=int(name == "LAST.pt" and uploads.count(name) <= last_failures))

    monkeypatch.setattr(training.subprocess, "run", copy)
    monkeypatch.setattr(training.time, "sleep", delays.append)
    success = training.sync_to_rclone(tmp_path, "gdrive:pilot/")
    if last_failures == 2:
        assert success
        assert uploads == [
            "run.json", "LAST.pt", "LAST.pt", "LAST.pt", "sync_meta.json", "BEST.pt", "log.jsonl", "summary.json",
        ]
        assert delays == [2, 5]
    else:
        assert not success
        assert uploads == ["run.json", *(["LAST.pt"] * 4)]
        assert delays == [2, 5, 10]
        assert "LAST.pt to gdrive:pilot failed after 4 attempts: exit code 1" in capsys.readouterr().out
    meta = json.loads((tmp_path / "sync_meta.json").read_text())
    assert (meta["epoch"], meta["global_step"], meta["best_val_wer"]) == (1, 6, 0.2)
    assert meta["run_id"] and meta["updated_at_utc"].endswith("+00:00")


@pytest.mark.parametrize("remote,epoch,step,override,refuses", [
    ("sync_meta.json", 5, 30, False, True),
    ("sync_meta.json", 4, 31, False, True),
    ("sync_meta.json", 4, 30, False, False),
    ("sync_meta.json", 5, 30, True, False),
    ("log.jsonl", 5, 30, False, False),
    ("log.jsonl", 3, 30, False, False),
    (None, 0, 0, False, False),
])
def test_rclone_checks_remote_generation(tmp_path, monkeypatch, remote, epoch, step, override, refuses):
    torch.save({"epoch": 4, "global_step": 30}, tmp_path / "LAST.pt")
    reads, uploads = [], []

    def rclone(cmd, **kwargs):
        if cmd[1] == "cat":
            name = Path(cmd[2]).name
            reads.append(name)
            if name == remote:
                row = json.dumps({"epoch": epoch, "global_step": step, "last_md5": "linked"})
                return subprocess.CompletedProcess(cmd, 0, row, "")
            return subprocess.CompletedProcess(cmd, 3, "", "directory not found")
        if cmd[1] == "lsjson":
            return subprocess.CompletedProcess(cmd, 0, '{"Hashes": {"md5": "linked"}}', "")
        if cmd[1] == "lsf":
            return subprocess.CompletedProcess(cmd, 3, "", "directory not found")
        uploads.append(Path(cmd[2]).name)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(training.subprocess, "run", rclone)
    if refuses:
        with pytest.raises(RuntimeError, match="Drive has a newer checkpoint generation"):
            training.sync_to_rclone(tmp_path, "gdrive:pilot")
        assert uploads == []
    else:
        assert training.sync_to_rclone(tmp_path, "gdrive:pilot", allow_older_remote_overwrite=override)
        assert uploads == ["LAST.pt", "sync_meta.json"]
    assert reads == ([] if override else ["sync_meta.json"])


def test_rclone_detects_last_uploaded_without_its_metadata(tmp_path, monkeypatch):
    torch.save({"epoch": 4, "global_step": 30}, tmp_path / "LAST.pt")
    downloads = []

    def rclone(cmd, **kwargs):
        if cmd[1] == "cat":
            meta = json.dumps({"epoch": 3, "global_step": 20, "last_md5": "older"})
            return subprocess.CompletedProcess(cmd, 0, meta, "")
        if cmd[1] == "lsjson":
            return subprocess.CompletedProcess(cmd, 0, '{"Hashes": {"md5": "newer"}}', "")
        assert cmd[1:3] == ["copyto", "gdrive:pilot/LAST.pt"]
        downloads.append(cmd[2])
        torch.save({"epoch": 5, "global_step": 40}, cmd[3])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(training.subprocess, "run", rclone)
    with pytest.raises(RuntimeError, match="Drive has a newer checkpoint generation.*epoch 5, step 40"):
        training.sync_to_rclone(tmp_path, "gdrive:pilot")
    assert downloads == ["gdrive:pilot/LAST.pt"]
    assert not list(tmp_path.glob(".sync-check-*"))


@pytest.mark.parametrize("sidecar", [None, {}, {"last_md5": "stale"}])
def test_stale_drive_progress_cannot_hide_newer_last(tmp_path, monkeypatch, pilot_launcher, sidecar):
    monkeypatch.chdir(tmp_path)
    remote = tmp_path / "drive/pilot"
    remote.mkdir(parents=True)
    local = tmp_path / "local"
    local.mkdir()
    training.write_log(remote, [{"epoch": 8}])
    if sidecar is not None:
        (remote / "sync_meta.json").write_text(json.dumps({"epoch": 8, **sidecar}))
    torch.save({"epoch": 10, "global_step": 100}, remote / "LAST.pt")
    torch.save({"epoch": 9, "global_step": 90}, local / "LAST.pt")
    rclone = str(tmp_path / "bin/rclone")

    with pytest.raises(RuntimeError, match="Drive has a newer checkpoint generation.*epoch 10, step 100"):
        training.sync_to_rclone(local, "gdrive:pilot", rclone)
    assert training.restore_rclone_checkpoint(local, "gdrive:pilot", rclone)
    assert training.last_generation(training.read_last(local / "LAST.pt")) == (10, 100)


@pytest.fixture
def pilot_launcher(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    (tmp_path / "scripts").symlink_to(repo / "scripts", target_is_directory=True)
    for name in ("data.h5", "align.npz", "align.json"):
        (tmp_path / name).write_text("fixture")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    def executable(name, script, interpreter=sys.executable):
        path = bin_dir / name
        path.write_text(f"#!{interpreter}\n" + textwrap.dedent(script).lstrip())
        path.chmod(0o755)
        return str(path)

    executable("flock", "exit 0\n", "/bin/sh")
    rclone = executable("rclone", """
        import hashlib, json, shutil, sys
        from pathlib import Path

        args = sys.argv[1:]
        with Path('rclone_calls.jsonl').open('a') as log:
            log.write(json.dumps(args) + '\\n')

        def resolve(path):
            return Path('drive', path.removeprefix('gdrive:')) if path.startswith('gdrive:') else Path(path)

        source = resolve(args[1]) if args[1] != '--exclude' else None
        if args[0] == 'cat' and source.is_file():
            sys.stdout.write(source.read_text())
        elif args[0] == 'lsjson' and source.is_file():
            print(json.dumps({'Hashes': {'md5': hashlib.md5(source.read_bytes()).hexdigest()}}))
        elif args[0] == 'lsf' and source.is_dir():
            for path in source.iterdir():
                if args[2] == '--files-only' and path.is_file():
                    print(path.name)
                if args[2] == '--dirs-only' and path.is_dir():
                    print(path.name + '/')
        elif args[0] == 'copyto' and source.is_file():
            shutil.copyfile(source, resolve(args[2]))
        elif args[0] != 'copy':
            sys.exit(3)
    """)
    python = executable("python", """
        import os, sys
        from pathlib import Path

        if sys.argv[1] == '-c' and 'save_pretrained' in sys.argv[2]:
            assert sys.argv[3] == 'openai/whisper-base.en'
            for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors'):
                (Path(sys.argv[4]) / name).write_text('repaired')
        elif sys.argv[1] == '-u':
            assert '--val-only' in sys.argv
            with Path('python_calls.log').open('a') as log:
                log.write(sys.argv[2] + '\\n')
            if '--checkpoint-dir' in sys.argv:
                backbone = Path(sys.argv[sys.argv.index('--checkpoint-dir') + 1], 'backbone')
                assert (backbone / 'model.safetensors').stat().st_size
            Path(sys.argv[sys.argv.index('--out') + 1]).mkdir(parents=True, exist_ok=True)
        else:
            os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
    """)
    env = {
        **os.environ, "PAPER1_ROOT": str(tmp_path), "PYTHON": python, "RCLONE": rclone,
        "CACHE": "data.h5", "ALIGN": "align", "CKPT": "ckpt", "OUT": "out", "DRIVE": "gdrive:BIT/paper1",
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
    }
    for key in ("TEACHER", "TEACHER_REMOTE", "TEACHER_SHA256"):
        env.pop(key, None)

    def run(name, **overrides):
        return subprocess.run(["bash", repo / "ops/paper1" / name], env={**env, **overrides},
                              cwd=tmp_path, capture_output=True, text=True, timeout=60)

    return run


@pytest.mark.parametrize("progress,local_state", [
    ("sync_meta.json", "older"), ("stale_metadata", "older"), ("log.jsonl", "corrupt"), (None, "older"),
])
def test_pilot2_launcher_downloads_default_teacher_and_restores_newer_last(tmp_path, pilot_launcher, progress, local_state):
    teacher = tmp_path / "drive/BIT/checkpoints/fettuccine-base-s42/BEST.pt"
    teacher.parent.mkdir(parents=True)
    teacher.write_bytes(b"teacher")
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    if local_state == "older":
        torch.save({"history": [{"epoch": 0, "steps": 3}]}, ckpt / "LAST.pt")
    else:
        (ckpt / "LAST.pt").write_bytes(b"corrupt")
    remote = tmp_path / "drive/BIT/paper1/checkpoints/pilot2_causal_l0_v2_s42"
    remote.mkdir(parents=True)
    history = [{"epoch": 0, "steps": 3}, {"epoch": 1, "steps": 4}]
    torch.save({"history": history}, remote / "LAST.pt")
    for name in ("run.json", "BEST.pt"):
        (remote / name).write_text(name)
    if progress == "sync_meta.json":
        digest = hashlib.md5((remote / "LAST.pt").read_bytes()).hexdigest()
        (remote / progress).write_text(json.dumps({"epoch": 1, "global_step": 7, "last_md5": digest}))
        training.write_log(remote, history)
    elif progress == "stale_metadata":
        (remote / "sync_meta.json").write_text('{"epoch": 0, "global_step": 3, "last_md5": "stale"}')
    elif progress:
        training.write_log(remote, history)
    for marker in (".training_complete", "beam_1/.complete", "beam_2/.complete"):
        path = tmp_path / "out" / marker
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    result = pilot_launcher("run_pilot2_causal_l0_v2.sh", TEACHER_SHA256="")
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "checkpoints/pilot2_inputs/OfflineBEST.pt").read_bytes() == b"teacher"
    assert (remote / ".training_complete").is_file()
    for artifact in remote.iterdir():
        local = tmp_path / "out" if artifact.name == ".training_complete" else ckpt
        assert (local / artifact.name).read_bytes() == artifact.read_bytes()
    assert not list(ckpt.glob(".restore-*"))
    calls = [json.loads(line) for line in (tmp_path / "rclone_calls.jsonl").read_text().splitlines()]
    assert calls[0][:2] == ["copyto", "gdrive:BIT/checkpoints/fettuccine-base-s42/BEST.pt"]
    assert (tmp_path / "python_calls.log").read_text().splitlines() == [
        "scripts/train_causal_fettuccine.py", "scripts/eval_causal_streaming.py", "scripts/eval_causal_streaming.py",
    ]


def test_pilot2_launcher_rejects_teacher_with_wrong_digest(tmp_path, pilot_launcher):
    teacher = tmp_path / "drive/BIT/checkpoints/fettuccine-base-s42/BEST.pt"
    teacher.parent.mkdir(parents=True)
    teacher.write_bytes(b"corrupt download")
    result = pilot_launcher("run_pilot2_causal_l0_v2.sh")
    assert result.returncode != 0
    assert "Teacher SHA-256 mismatch" in result.stderr
    assert not list((tmp_path / "checkpoints/pilot2_inputs").iterdir())
    assert not (tmp_path / "python_calls.log").exists()


@pytest.mark.parametrize("existing_files", [(), ("config.json", "tokenizer.json", "model.safetensors")])
def test_pilot1_launcher_repairs_partial_backbone(tmp_path, pilot_launcher, existing_files):
    backbone = tmp_path / "ckpt/backbone"
    backbone.mkdir(parents=True)
    for name in ("run.json", "BEST.pt"):
        (backbone.parent / name).write_text("fixture")
    for name in existing_files:
        (backbone / name).write_text("old")
    result = pilot_launcher("run_pilot1_zero_retrain_eval.sh")
    assert result.returncode == 0, result.stderr
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        assert (backbone / name).read_text() == "repaired"
    assert (tmp_path / "python_calls.log").read_text().splitlines() == ["scripts/eval_causal_streaming.py"] * 4


@pytest.mark.parametrize("setup_run", ["historical_t12"], indirect=True)
@pytest.mark.parametrize("warm", [False, True], ids=["scratch-block-rank16", "warm-start"])
def test_logit_only_kd_one_epoch_one_step(setup_run, tmp_path, monkeypatch, warm):
    import analyze_causality_gap_attribution as gap

    argv, aligner = setup_run
    cache = argv[argv.index("--cache") + 1]
    directory = Path(argv[argv.index("--checkpoint-dir") + 1])
    info = fd.read_run_info(directory)
    align = tmp_path / "align.npz"
    training.align_mod.run(training.align_mod.parser().parse_args([
        "--cache", cache, "--ctc-checkpoint", str(aligner), "--out", str(align),
        "--pretrain-max-day", "15", "--device", "cpu", "--val-only",
    ]))
    widths = tuple(info["widths"])
    monkeypatch.setattr(cw, "WIDTHS", widths)
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", info["wait_token_id"])
    tiny_teacher = partial(FettuccineWhisper, widths=widths)
    monkeypatch.setattr(training, "FettuccineWhisper", tiny_teacher)
    backbone = training.WhisperForConditionalGeneration.from_pretrained(directory / "backbone")
    teacher = tiny_teacher(backbone, in_channels=256)
    teacher_path = tmp_path / "teacher.pt"
    fd.save_checkpoint(teacher_path, dict(model=fd.learned_state(teacher), manifest=info["manifest"]))
    out = tmp_path / "logit_kd"
    init = ["--init-from-ckpt", str(directory / "BEST.pt")] if warm else ["--unet-causal-mode", "block", "--lora-rank", "16"]
    args = training.parser().parse_args([
        "--out", str(out), "--cache", cache, "--hf-model", str(directory / "backbone"),
        "--alignments", str(align), "--pretrain-max-day", "15", "--max-source-positions", "128",
        "--max-epochs", "1", "--batch-size", "16", "--micro-batch-size", "4", "--max-tokens", "4",
        "--prefix-eval-max-trials", "2", "--lora-start-epoch", "0", "--device", "cpu", "--val-only",
        "--stop-token", "nocaptions", "--teacher-ckpt", str(teacher_path),
        "--kd-hidden-weight", "0.0", "--kd-logit-weight", "0.35", "--kd-temp", "2.0", *init,
    ])
    summary = training.run(args)
    record = json.loads((out / "log.jsonl").read_text())
    assert summary["epochs"] == record["steps"] == 1
    assert record["effective_lexical_tokens"] == 48 and record["kd_hidden_loss"] == 0
    assert math.isfinite(record["kd_logit_loss"]) and record["kd_logit_loss"] > 0
    assert record["loss"] == pytest.approx(record["ce_loss"] + 0.3 * record["ctc_loss"] + 0.35 * record["kd_logit_loss"])
    saved, _ = fd.load_checkpoint(out / "BEST.pt")
    assert saved["config"]["teacher_sha256"] == hashlib.sha256(teacher_path.read_bytes()).hexdigest()
    if warm:
        parent, digest = fd.load_checkpoint(directory / "BEST.pt")
        assert fd.read_run_info(out)["settings"]["init_from_ckpt_sha256"] == digest
        assert any(not torch.equal(v, saved["model"][k]) for k, v in parent["model"].items())
    model, _ = cw.load_causal_model(out)
    cw.restore(model, saved["model"])
    assert gap.future_jacobian(model.double().eval(), torch.randn(32, 256, dtype=torch.double)) == 0.0


def test_full_training_step_ema_resume_and_ffn_merge(tmp_path, monkeypatch):
    student = make_v2()
    teacher = FettuccineWhisper(
        _make_tiny_backbone(max_source_positions=256, encoder_layers=6), widths=TINY_WIDTHS, in_channels=TINY_IN_CHANNELS,
    ).eval().requires_grad_(False)
    optimizer = training.PilotAdamW(student, 5, 0, 1e-3)
    ema = {"decay": 0.999, "weights": {n: p.detach().clone() for n, p in cw.learned_parameters(student)}}
    device = torch.device("cpu")
    spans = [(0, 1, "hi"), (1, 2, "there")]
    x = torch.randn(107, TINY_IN_CHANNELS)
    args = dict(
        capacity=200, preonset_cap=96, jitter_max=6, flush_bins=20, quantum_bins=16,
        prespeech_crop_prob=1.0, eos_id=TINY_EOS, wait_id=TINY_WAIT, word_end_margin_ms=0,
    )
    example = training.make_dual_view_example(
        x, "hi there", [1, 2], spans, [(640, 840), (850, 1000)], rng=np.random.default_rng(0), **args,
    )
    assert example["target"] == [1, 2, TINY_EOS]
    assert example["crop_target"] == [TINY_WAIT]

    seen = {"student": [], "teacher": []}
    def spy(model, name):
        original = model.encode
        def record(xs, **kwargs):
            seen[name].append(xs)
            return original(xs, **kwargs)
        monkeypatch.setattr(model, "encode", record)

    spy(student, "student")
    spy(teacher, "teacher")
    tracked = "whisper.model.encoder.layers.0.fc2.b.weight"
    start = ema["weights"][tracked].clone()
    stats = training.train_dual_view_batch(
        student, optimizer, [example], list(TINY_PROMPT), 1, device, crop_weight=0.25, lambda_ctc=0.1,
        silence_ctc_weight=0.2, teacher=teacher, kd_hidden_weight=0.5, kd_logit_weight=0.25, ema=ema,
    )
    assert all(math.isfinite(value) for value in stats.values())
    assert all(stats[key] > 0 for key in ("full_ce_loss", "crop_ce_loss", "kd_hidden_loss", "kd_logit_loss", "ctc_loss"))
    assert stats["effective_lexical_tokens"] == 2
    assert len(seen["student"]) == len(seen["teacher"]) == 1
    assert torch.equal(seen["student"][0][0], seen["teacher"][0][0])
    current = cw.learned_state(student)
    assert not torch.equal(start, current[tracked])
    torch.testing.assert_close(ema["weights"][tracked], start.lerp(current[tracked], 0.001))
    assert "whisper.model.encoder.layer_norm.weight" in current
    assert "prefix_sink" in current
    assert all(p.grad is None for p in teacher.parameters())
    with training.validation_weights(student, ema):
        best = dict(model=cw.learned_state(student), epoch=0, rows=[{"ref": "hi", "hyp": "hi"}])
        training.export_best(tmp_path, best, {"past": [0]}, {"ema_decay": 0.999})
    assert torch.equal(cw.learned_state(student)[tracked], current[tracked])
    fd.save_checkpoint(tmp_path / "LAST.pt", dict(model=current, ema_state=ema["weights"], optimizer=optimizer.state_dict()))
    resumed = make_v2()
    last, _ = fd.load_checkpoint(tmp_path / "LAST.pt")
    cw.restore(resumed, last["model"])
    resumed_optimizer = training.PilotAdamW(resumed, 5, 0, 1e-3)
    resumed_optimizer.load_state_dict(last["optimizer"])
    assert all(torch.equal(resumed.state_dict()[k], v) for k, v in current.items())
    exported, _ = fd.load_checkpoint(tmp_path / "BEST.pt")
    assert exported["config"] == {"ema_decay": 0.999}
    assert torch.equal(exported["model"][tracked], last["ema_state"][tracked])
    resumed_ema = {"decay": 0.999, "weights": last["ema_state"]}
    for model, optim, average in ((student, optimizer, ema), (resumed, resumed_optimizer, resumed_ema)):
        torch.manual_seed(700)
        training.train_dual_view_batch(
            model, optim, [example], list(TINY_PROMPT), 1, device, crop_weight=0.25, lambda_ctc=0.1,
            silence_ctc_weight=0.2, teacher=teacher, kd_hidden_weight=0.5, kd_logit_weight=0.25, ema=average,
        )
    for name, value in cw.learned_state(student).items():
        assert torch.equal(value, resumed.state_dict()[name])
        assert torch.equal(ema["weights"][name], resumed_ema["weights"][name])
    cw.restore(resumed, exported["model"])
    resumed.eval()
    merged = export.merge_lora(copy.deepcopy(resumed)).eval()
    assert not any(isinstance(p, cw.LoRAProjection) for p in merged.modules())
    with torch.no_grad():
        a = resumed.encode([x]).last_hidden_state
        b = merged.encode([x]).last_hidden_state
    assert (a - b).abs().max() < 1e-5


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML execution requires macOS")
@torch.inference_mode()
def test_v2_coreml_dynamic_context_includes_sinks_and_masks_padding(tmp_path, monkeypatch):
    ct = pytest.importorskip("coremltools")
    model = make_v2().eval()
    offline = FettuccineWhisper(
        _make_tiny_backbone(), widths=TINY_WIDTHS, in_channels=TINY_IN_CHANNELS,
    ).eval()
    export.export_models(model, offline, tmp_path, 64)
    encoder, step = [
        ct.models.MLModel(str(tmp_path / f"{name}.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY)
        for name in ("CausalEncoder", "WhisperDecoderStep")
    ]
    monkeypatch.setattr(export, "MAX_TOKENS", 4)
    cfg = dict(
        prefix_tokens=list(TINY_PROMPT), eos_id=TINY_EOS, wait_id=TINY_WAIT,
        suppress_tokens=[], begin_suppress_tokens=[], prefix_sink_bins=4,
    )
    raw = torch.randn(64, TINY_IN_CHANNELS).half().float()
    for n in (16, 32, 61):
        encoded = encoder.predict(export.encoded_input(raw[:n].numpy(), n, (n + 15) // 16 * 16))
        pytorch = model.encode([raw[:n]])
        hidden = encoded["encoder_hidden"]
        np.testing.assert_array_equal(hidden[:, n + 4:], 0)
        flat_pred = torch.as_tensor(hidden[:, :n + 4]).float().flatten()
        assert torch.nn.functional.cosine_similarity(flat_pred, pytorch.last_hidden_state.flatten(), dim=0) > 0.999
        predicted = export.greedy_coreml(step, encoded["cross_kv"], n, cfg, [4], final=False)
        expected = model.streaming_greedy(pytorch, TINY_PROMPT, [[4]], 4, allow_wait=True)
        assert predicted == expected.tokens[0]
