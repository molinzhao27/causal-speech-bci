"""Clean-audio rehearsal uses the original Whisper filters and the deployed causal backbone."""
import copy
import hashlib
import json
import subprocess
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest
import torch
from scipy.io import wavfile
from torch.nn import functional as F
from transformers import WhisperFeatureExtractor

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import build_audio_rehearsal_cache as builder
import train_causal_fettuccine as cli
from bit_experiments import causal_fettuccine_whisper as cw, coreml_ane_v2d as ane, fettuccine_data as fd
from test_causal_fettuccine_train import make_tiny_whisper
from test_fettuccine_frontier_teacher import assert_state_equal
from test_paper1_training_speedups import _make_variable_length_cache_and_alignments


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def guard_test_split(monkeypatch):
    original = h5py.Group.__getitem__

    def guarded(group, key):
        if isinstance(key, str):
            assert "test" not in (group.name + "/" + key).split("/"), "Opened the locked split"
        return original(group, key)

    monkeypatch.setattr(h5py.Group, "__getitem__", guarded)


def make_model(backbone, *, audio=True, **kwargs):
    torch.manual_seed(123)
    return cw.CausalFettuccineWhisper(
        copy.deepcopy(backbone), widths=(16, 8, 8, 8), in_channels=128, max_source_positions=64,
        unet_causal_mode="frame_ln_stationary", prefix_sink_bins=4, audio_rehearsal=audio,
        lora_targets="attn_cross_all", lora_dropout=0., unfreeze_encoder_ln=True, **kwargs,
    )


def wave(path, seconds, rate=16000):
    samples = np.arange(int(seconds * rate))
    pcm = (np.sin(samples * 2 * np.pi * 331 / rate) * 16000).astype("<i2")
    wavfile.write(path, rate, pcm)
    return pcm.astype(np.float32) / 32768


def write_manifest(path, rows):
    path.write_text("".join(json.dumps(dict(audio=name, text=text)) + "\n" for name, text in rows))


@pytest.mark.parametrize("causal_stem", [False, True])
@pytest.mark.parametrize("bidir", [False, True])
def test_stem_matches_pretrained_filters_and_ragged_masks(tmp_path, causal_stem, bidir):
    backbone, _ = make_tiny_whisper(tmp_path / "hf")
    model = make_model(backbone, ctc_tap="adapter", inter_ctc_layer=1, dual_mask_bidir_prob=.3).double().eval()
    pretrained = backbone.double().model.encoder
    # Nonzero biases also exercise hidden padding between the centered convolutions.
    with torch.no_grad():
        pretrained.conv1.bias.fill_(.17)
        model.audio_stem["conv1"].bias.copy_(pretrained.conv1.bias)
    mels = [torch.randn(80, n, dtype=torch.float64) for n in (18, 9, 1)]
    out = model.encode_audio_rehearsal(mels, causal_stem=causal_stem, bidirectional=bidir)
    assert out.valid_lengths_cpu == [13, 9, 5]
    assert out.last_hidden_state.shape == (3, 13, 16)
    assert out.ctc_logits.shape == (3, 9, 28) and out.inter_ctc_logits.shape == (3, 9, 41)
    assert torch.equal(out.ctc_logits, model.ctc_head(out.adapter_out))
    assert torch.equal(out.inter_ctc_logits, model.inter_ctc_head(out.inter_hidden))
    for i, mel in enumerate(mels):
        n = (mel.size(1) + 1) // 2
        x = mel[None]
        for layer in (pretrained.conv1, pretrained.conv2):
            x = (F.conv1d(F.pad(x, (2, 0)), layer.weight, layer.bias, stride=layer.stride)
                 if causal_stem else layer(x))
            x = F.gelu(x)
        torch.testing.assert_close(out.adapter_out[i, :n], x[0].T, atol=1e-12, rtol=0)
        single = model.encode_audio_rehearsal([mel], causal_stem=causal_stem, bidirectional=bidir)
        torch.testing.assert_close(out.last_hidden_state[i, :4+n], single.last_hidden_state[0], atol=1e-12, rtol=0)
        assert not out.last_hidden_state[i, 4+n:].count_nonzero()
        assert not out.encoder_attention_mask[i, :, :, :4+n].count_nonzero()
        assert (out.encoder_attention_mask[i, :, :, 4+n:] < -1e20).all()


@pytest.mark.parametrize("fast", [False, True])
def test_audio_zero_future_jacobian_with_positive_controls(tmp_path, fast):
    backbone, _ = make_tiny_whisper(tmp_path / "hf")
    model = make_model(backbone, dual_mask_bidir_prob=.5).double().train()
    model.fast_causal_attn = fast
    model.training_lookahead_bins = 8
    x = torch.randn(80, 23, dtype=torch.float64, requires_grad=True)
    out = model.encode_audio_rehearsal([x]).last_hidden_state[0, 4:]
    eye = torch.eye(out.size(-1), dtype=x.dtype)
    for t in (0, 1, 4, 7, 10):
        jac, = torch.autograd.grad(out[t], x, grad_outputs=eye, is_grads_batched=True, retain_graph=True)
        assert jac[:, :, 2*t + 1:].abs().max().item() == 0.
        assert jac[:, :, 2*t].abs().max().item() > 0.
    for opts in (dict(causal_stem=False), dict(bidirectional=True)):
        h = model.encode_audio_rehearsal([x], **opts).last_hidden_state[0, 8, 0]
        grad, = torch.autograd.grad(h, x)
        assert grad[:, 9:].abs().max() > 0.


def test_audio_gradients_freeze_and_bf16(tmp_path):
    backbone, _ = make_tiny_whisper(tmp_path / "hf")
    model = make_model(backbone).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    before = copy.deepcopy(model.audio_stem.state_dict())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        enc = model.encode_audio_rehearsal([torch.randn(80, 21), torch.randn(80, 18)])
        logits, labels, _, _ = cli._teacher_forced_sparse(model, enc, [[4, 5, 0], [7, 0]], [1])
        ctc = F.ctc_loss(enc.ctc_logits.float().log_softmax(-1).transpose(0, 1),
                         torch.tensor([3, 4, 5]), [11, 9], [2, 1])
        (F.cross_entropy(logits.float(), labels) + .2 * ctc).backward()
    for p in (model.whisper.model.encoder.layers[0].self_attn.q_proj.b.weight,
              model.whisper.model.encoder.layer_norm.weight,
              model.whisper.model.decoder.layers[0].encoder_attn.v_proj.b.weight,
              model.prefix_sink, model.ctc_head[1].weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
    assert all(p.grad is None for p in model.adapter.parameters())
    assert all(not p.requires_grad and p.grad is None for p in model.audio_stem.parameters())
    optimizer.step()
    assert_state_equal(model.audio_stem.state_dict(), before)
    state = cw.learned_state(model)
    assert not any("audio_stem" in name or "encoder.conv" in name for name in state)
    assert state.keys() == cw.learned_state(make_model(backbone, audio=False)).keys()


def test_neural_inference_and_w8_export_functions_identical(tmp_path):
    backbone, _ = make_tiny_whisper(tmp_path / "hf")
    models = [make_model(backbone, audio=enabled) for enabled in (False, True)]
    x = torch.randn(32, 128, requires_grad=True)
    outputs, exports = [], []
    for model in models:
        model.configure("zero_shot", "off")
        model.eval()
        outputs.append(model.encode([x]).last_hidden_state)
        exports.append(ane.build_functions(model, "ane_bc1s", "matmul4d", pass2_bins=32, prefill_len=4, cache_size=16))
    assert torch.equal(*outputs)
    grad, = torch.autograd.grad(outputs[1][0, 4+7, 3], x)
    assert grad[7].abs().max() > 0 and grad[8:].abs().max().item() == 0.
    assert exports[0].keys() == exports[1].keys()
    for name in exports[0]:
        assert_state_equal(exports[0][name][0].state_dict(), exports[1][name][0].state_dict())


def test_w8_package_size_and_weights(tmp_path):
    pytest.importorskip("coremltools")
    backbone, _ = make_tiny_whisper(tmp_path / "hf")
    sizes, weights = [], []
    for enabled in (False, True):
        model = make_model(backbone, audio=enabled)
        model.configure("zero_shot", "off")
        path = tmp_path / str(enabled)
        ane.export_bundle(model.eval(), path, {}, {}, quant="w8", pass2_bins=32, prefill_len=4, cache_size=16)
        sizes.append({p.relative_to(path): p.stat().st_size for p in path.rglob("*") if p.is_file()
                      and ".mlpackage" in str(p)})
        weights.append({p.relative_to(path): hashlib.sha256(p.read_bytes()).hexdigest() for p in path.rglob("weight.bin")})
    assert weights[0] and weights[0] == weights[1]
    assert sizes[0] == sizes[1]


def test_manifest_cache_exact_features_duration_and_val_exclusion(tmp_path):
    wave(tmp_path / "short.wav", .04)
    wave(tmp_path / "long.wav", .42)
    signal = wave(tmp_path / "kept.wav", .204)
    manifest = tmp_path / "source.jsonl"
    write_manifest(manifest, [("short.wav", "short"), ("absent.wav", "HELLO, World!"),
                              ("long.wav", "long"), ("kept.wav", "Kept sentence"), ("absent.wav", "capped")])
    exclude = tmp_path / "neural.h5"
    with h5py.File(exclude, "w") as f:
        f["val/sentence"] = ["hello world"]
    out = tmp_path / "audio.h5"
    args = builder.parser().parse_args(["--manifest", str(manifest), "--out", str(out), "--min-seconds", ".1",
                                        "--max-seconds", ".3", "--max-utterances", "1", "--val-only",
                                        "--exclude-cache", str(exclude)])
    builder.run(args)
    with h5py.File(out) as f:
        assert f["offsets"].dtype == np.int64 and list(f["offsets"]) == [0, 20]
        assert f["log_mel"].dtype == np.float16 and f["sentence"].asstr()[:].tolist() == ["kept sentence"]
        assert f.attrs["excluded_val_count"] == 1 and len(f.attrs["val_exclude_sha256"]) == 64
        assert f.attrs["sample_rate"] == 16000 and f.attrs["n_mels"] == 80 and f.attrs["source"] == str(manifest)
        assert f.attrs["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
        expected = WhisperFeatureExtractor()(signal, sampling_rate=16000, truncation=False,
                                             padding=False, return_tensors="np").input_features[0].T
        np.testing.assert_array_equal(f["log_mel"][:], expected.astype(np.float16))


def test_librispeech_flac_and_generic_json_array(tmp_path):
    wav = tmp_path / "a.wav"
    wave(wav, .4, rate=8000)
    folder = tmp_path / "train-clean-100" / "123" / "456"
    folder.mkdir(parents=True)
    utt = "123-456-0001"
    flac = folder / (utt + ".flac")
    try:
        import soundfile as sf
    except ImportError:
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(wav), str(flac)], check=True)
    else:
        signal, rate = sf.read(wav)
        sf.write(flac, signal, rate)
    (folder / "123-456.trans.txt").write_text(utt + " CLEAN SPEECH\n")
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps([dict(audio=str(flac), text="A different transcript")]))
    for flag, source, sentence in (("--librispeech", folder.parent.parent, "clean speech"),
                                   ("--manifest", manifest, "a different transcript")):
        out = tmp_path / (flag + ".h5")
        builder.run(builder.parser().parse_args([flag, str(source), "--out", str(out), "--min-seconds", ".1"]))
        with h5py.File(out) as f:
            assert f["sentence"].asstr()[0] == sentence and f["log_mel"].shape == (40, 80)


@pytest.fixture
def training_case(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)
    torch.manual_seed(17)
    make_tiny_whisper(Path("hf"))
    _make_variable_length_cache_and_alignments(Path("."), in_channels=512, n_train=6, all_days=True)
    for i in range(3):
        wave(Path(f"{i}.wav"), .37 + .07*i)
    write_manifest(Path("m.jsonl"), [("0.wav", "Hello"), ("1.wav", "Good morning"), ("2.wav", "Hello world today")])
    builder.run(builder.parser().parse_args(["--manifest", "m.jsonl", "--out", "audio.h5", "--min-seconds", ".1"]))
    return ["--cache", "varlen_all.h5", "--alignments", "varlen_align_all.npz", "--all-days", "--hf-model", "hf",
            "--adapter-widths", "16,8,8,8", "--unet-causal-mode", "frame_ln_stationary", "--prefix-sink-bins", "4",
            "--lora-targets", "attn_cross_all", "--unfreeze-encoder-ln", "--lora-start-epoch", "0",
            "--max-source-positions", "128", "--epochs", "2", "--eval-every", "1", "--batch-size", "2",
            "--micro-batch-size", "1", "--max-tokens", "2", "--prefix-eval-max-trials", "1", "--device", "cpu",
            "--val-only"]


def test_legacy_run_id(training_case):
    args = cli.parser().parse_args([*training_case, "--out", "legacy"])
    cli.run(args)
    info = fd.read_run_info(args.out)
    assert not any(k.startswith("audio_rehearsal") for k in info["settings"])
    assert "audio_steps" not in json.loads((args.out / "log.jsonl").read_text().splitlines()[0])
    info.pop("versions")
    marker = json.loads((args.out / "sync_meta.json").read_text())["run_id"]
    assert marker == hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    # Golden run IDs from 376e030. Only the numpy-written NPZ digest varies with numpy.
    known = {"e29252a0702757681c0a49c8f9ac4acc586c86ee5ceb6d24df69a0072cb694a0":
             "3c7250f2204cfddcf115145361ffb1b852c339928c2990d62b8a67ac8de02f6f",
             "9c6b4e5b01378fb544373ba90ac44aa39b1e49dde88341a1b993c88ad3fef9fd":
             "8b77cddcc6069cbd29bcd3395e6f12832648db4145f0ca37adcb95962f365b39"}
    if info["alignments_sha256"] in known:
        assert marker == known[info["alignments_sha256"]]
    info["alignments_sha256"] = "0" * 64
    assert hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest() == (
        "89b35a1bc4c8a4a409e29908438fd6a8b46bedaa606a3d0fcffb94641f07bc42")


def test_rehearsal_accumulation_matches_full_batch_ce_and_ctc(training_case):
    backbone, tok = make_tiny_whisper(Path("accum_hf"))
    model = make_model(backbone).eval()
    reference = copy.deepcopy(model)
    args = cli.parser().parse_args([*training_case, "--out", "unused", "--audio-rehearsal-batch-size", "3",
                                    "--audio-rehearsal-ctc-weight", ".2", "--audio-rehearsal-weight", ".7"])
    with h5py.File("audio.h5", "r") as cache:
        audio = cli.AudioRehearsal(cache, tok, 0, args)
        rng = np.random.default_rng(22)
        ids = copy.deepcopy(rng).integers(3, size=3)
        assert len(set(ids)) > 1
        mels = [torch.from_numpy(cache["log_mel"][audio.offsets[i]:audio.offsets[i + 1]].T) for i in ids]
        enc = reference.encode_audio_rehearsal(mels)
        targets = [audio.targets[i] for i in ids]
        logits, labels, _ = cli.teacher_forced(reference, enc, targets, tok.prefix_tokens)
        ce = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        ctc = reference.ctc_loss_from_encoder(enc, [audio.ctc[i] for i in ids])
        (.7 * (ce + .2 * ctc)).backward()
        observed = audio.backward(model, tok.prefix_tokens, rng, torch.device("cpu"))
    torch.testing.assert_close(observed, torch.stack((ce.detach(), ctc.detach())))
    for (_, actual), (_, expected) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        if expected.grad is None:
            assert actual.grad is None
        else:
            torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("dual_view", [False, True])
def test_two_epoch_rehearsal_resume_and_cache_lock(training_case, monkeypatch, dual_view):
    flags = [*training_case, "--ctc-tap", "encoder", "--audio-rehearsal-cache", "audio.h5", "--audio-rehearsal-prob", ".6",
             "--audio-rehearsal-weight", ".5", "--audio-rehearsal-batch-size", "3",
             "--audio-rehearsal-ctc-weight", ".2", "--ema-decay", ".9"]
    if dual_view:
        flags += ["--dual-view-crop-weight", ".25", "--stop-token", "nocaptions", "--compile"]
        compile_model = fd.compile_for_training
        monkeypatch.setattr(fd, "compile_for_training", lambda m: compile_model(m, backend="eager"))
    def run(out, *extra):
        cli.run(cli.parser().parse_args([*flags, "--out", out, *extra]))
        return torch.load(Path(out) / "LAST.pt", weights_only=True)

    full = run("full")
    class Preempted(Exception):
        pass

    original = fd.save_checkpoint
    def stop(path, data):
        original(path, data)
        if path.name == "LAST.pt":
            raise Preempted

    with monkeypatch.context() as mp:
        mp.setattr(fd, "save_checkpoint", stop)
        with pytest.raises(Preempted):
            run("resume")
    resumed = run("resume", "--resume")
    for state in (full, resumed):
        for rec in state["history"]:
            rec.pop("wall_s")
        assert [r["audio_steps"] for r in state["history"]] == [1, 2]
        assert all(r["audio_ce_loss"] > 0 and r["audio_ctc_loss"] > 0 for r in state["history"] if r["audio_steps"])
        assert not any("audio_stem" in k for k in state["model"])
    assert_state_equal(full, resumed)
    probe, _ = cw.load_causal_model(Path("resume"))
    cw.restore(probe, resumed["model"])
    assert not hasattr(probe, "audio_stem")
    settings = fd.read_run_info(Path("resume"))["settings"]
    assert {k for k in settings if k.startswith("audio_rehearsal_")} == {
        "audio_rehearsal_" + name for name in ("cache_sha256", "prob", "weight", "batch_size",
                                               "causal_stem", "ctc_weight")}
    with h5py.File("audio.h5", "r+") as f:
        f["log_mel"][0, 0] += 1
    with pytest.raises(ValueError, match="Resume settings"):
        run("resume", "--resume")


@pytest.mark.parametrize("extra", [["--allow-test"], ["--split", "test", "--allow-test"],
                                   ["--extra-train-h5", "unused.h5"]])
def test_rehearsal_rejects_paths_that_access_test_before_opening_any_cache(extra):
    args = cli.parser().parse_args(["--alignments", "missing", "--out", "missing", "--audio-rehearsal-cache", "missing",
                                    "--unet-causal-mode", "frame_ln", *extra])
    with pytest.raises(ValueError, match="val-only|fingerprints BIT-test"):
        cli.run(args)


def test_rehearsal_t15_matched_augmentations_deterministic_and_bounded(training_case):
    backbone, tok = make_tiny_whisper(Path("aug_hf"))
    args = cli.parser().parse_args([
        *training_case, "--out", "unused",
        "--audio-rehearsal-stretch-range", "1.4,2.2",
        "--audio-rehearsal-noise-sd", "0.15",
        "--audio-rehearsal-pre-pad-max", "40",
        "--audio-rehearsal-post-pad-max", "30",
        "--audio-rehearsal-specaug-freq", "12",
        "--audio-rehearsal-specaug-time", "8",
    ])
    with h5py.File("audio.h5", "r") as cache:
        audio = cli.AudioRehearsal(cache, tok, 0, args)
        assert audio.has_aug
        raw = torch.from_numpy(cache["log_mel"][audio.offsets[0]:audio.offsets[1]].T)
        out1 = audio._augment_mel(raw, np.random.default_rng(7), max_mel_frames=96)
        out2 = audio._augment_mel(raw, np.random.default_rng(7), max_mel_frames=96)
        assert torch.equal(out1, out2)
        assert out1.shape[0] == 80 and out1.shape[1] <= 96 and out1.shape[1] > raw.shape[1]
        assert not torch.equal(out1[:, :raw.shape[1]], raw.float())
        # Aggressive stretch + padding must never exceed max_mel_frames cap.
        capped = audio._augment_mel(raw, np.random.default_rng(9), max_mel_frames=45)
        assert capped.shape == (80, 45)
        assert torch.isfinite(capped).all()


def test_rehearsal_augmented_two_epoch_resume_and_settings_lock(training_case, monkeypatch):
    flags = [
        *training_case, "--ctc-tap", "encoder", "--audio-rehearsal-cache", "audio.h5",
        "--audio-rehearsal-prob", ".8", "--audio-rehearsal-weight", ".5",
        "--audio-rehearsal-batch-size", "2", "--audio-rehearsal-ctc-weight", ".1",
        "--audio-rehearsal-stretch-range", "1.3,2.0",
        "--audio-rehearsal-noise-sd", "0.12",
        "--audio-rehearsal-pre-pad-max", "16",
        "--audio-rehearsal-post-pad-max", "12",
        "--audio-rehearsal-specaug-freq", "8",
        "--audio-rehearsal-specaug-time", "6",
        "--dual-view-crop-weight", ".2", "--stop-token", "nocaptions", "--ema-decay", ".9",
    ]
    def run(out, *extra):
        cli.run(cli.parser().parse_args([*flags, "--out", out, *extra]))
        return torch.load(Path(out) / "LAST.pt", weights_only=True)

    full = run("aug_full")
    class Preempted(Exception):
        pass
    original = fd.save_checkpoint
    def stop(path, data):
        original(path, data)
        if path.name == "LAST.pt":
            raise Preempted
    with monkeypatch.context() as mp:
        mp.setattr(fd, "save_checkpoint", stop)
        with pytest.raises(Preempted):
            run("aug_resume")
    resumed = run("aug_resume", "--resume")
    for state in (full, resumed):
        for rec in state["history"]:
            rec.pop("wall_s")
        assert all(r["audio_ce_loss"] > 0 for r in state["history"] if r["audio_steps"])
    assert_state_equal(full, resumed)
    settings = fd.read_run_info(Path("aug_resume"))["settings"]
    assert settings["audio_rehearsal_stretch_range"] == "1.3,2.0"
    assert settings["audio_rehearsal_noise_sd"] == 0.12
    assert settings["audio_rehearsal_pre_pad_max"] == 16
    assert settings["audio_rehearsal_post_pad_max"] == 12
    assert settings["audio_rehearsal_specaug_freq"] == 8
    assert settings["audio_rehearsal_specaug_time"] == 6


@pytest.mark.parametrize("bad_flag", [
    ["--audio-rehearsal-stretch-range", "0.0,1.5"],
    ["--audio-rehearsal-stretch-range", "2.0,1.0"],
    ["--audio-rehearsal-stretch-range", "bad"],
    ["--audio-rehearsal-noise-sd", "-0.1"],
    ["--audio-rehearsal-pre-pad-max", "-1"],
    ["--audio-rehearsal-specaug-freq", "-2"],
])
def test_rehearsal_augmentation_validation(bad_flag):
    args = cli.parser().parse_args(["--alignments", "missing", "--out", "missing", "--val-only", *bad_flag])
    with pytest.raises(ValueError, match="audio-rehearsal-stretch-range|augmentation parameter"):
        cli.run(args)
