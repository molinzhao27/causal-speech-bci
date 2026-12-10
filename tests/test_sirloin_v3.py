"""Strict prefix, export and training regressions for opt-in SIRLOIN v3."""
import copy
import json
import math
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import eval_causal_streaming as replay
import train_causal_fettuccine as cli
from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import coreml_ane_v2d as ane
from bit_experiments import fettuccine_data as fd
from bit_experiments import fettuccine_whisper as fw
from bit_experiments import word_augmentations as wa
from test_causal_fettuccine_train import DummyTokenizer, make_tiny_whisper
from test_causal_fettuccine_whisper import _make_tiny_backbone, TINY_PROMPT, TINY_WIDTHS
from test_paper1_training_speedups import _make_variable_length_cache_and_alignments


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def make_model(mode, **kwargs):
    model = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=68), TINY_WIDTHS, max_source_positions=68,
        in_channels=128, prefix_sink_bins=4, unet_causal_mode=mode, **kwargs)
    model.configure("zero_shot", "off")
    return model.eval()


@pytest.mark.parametrize("mode,levels", [("frame_ln_stationary", 4), ("ema_group_unet", 3), ("ema_group_unet", 4)])
@pytest.mark.parametrize("center", [0., 9.5])
def test_encoder_zero_future_jacobian_and_partial_stream(mode, levels, center):
    m = make_model(mode, unet_max_downsample_levels=levels, causal_input_center_tau_bins=center,
                   day_input_mode="shift_scale_ortho", day_ids=[0])
    with torch.no_grad():
        m.day_input.maps["0"].bias.normal_(std=.2)
    x = torch.randn(47, 128)
    other = torch.randn(39, 128)
    with torch.no_grad():
        batch = m.encode([x, other], day_ids=[0, 0]).last_hidden_state[0, 4:]
        state = m.init_incremental_state(day_id=0)
        chunks = []
        for i, chunk in enumerate(x.split([1, 7, 13, 16, 10])):
            h, _, state = m.encode_chunk_incremental(chunk[None], state, final=i == 4)
            chunks.append(h[0])
        assert (batch - torch.cat(chunks)).abs().max() < 1e-4
    m.double()
    x = x.double().requires_grad_()
    for inputs in ([x], [x, other.double()]):
        h = m.encode(inputs, day_ids=[0] * len(inputs)).last_hidden_state[0, 4:]
        basis = torch.eye(h.size(-1), dtype=h.dtype)
        for t in range(15, 32):
            jac, = torch.autograd.grad(h[t], x, grad_outputs=basis, is_grads_batched=True, retain_graph=True)
            assert jac[:, t + 1:].abs().max().item() == 0.
            assert jac[:, t].abs().max().item() > 0.


def test_stationary_bottleneck_receives_every_frame_and_ema_filter_geometry():
    net = make_model("frame_ln_stationary").adapter.double()
    assert [b[0].dilation[0] for b in net.down] == [1, 2, 4, 8]
    assert [b[0].dilation[0] for b in net.refine] == [8, 4, 2, 1]
    assert net.bottleneck[0].dilation == (16,) and all(isinstance(up, nn.Conv1d) for up in net.up)
    x = torch.randn(1, 128, 17, dtype=torch.float64, requires_grad=True)
    h = x
    for block in net.down:
        h = block(h)
    deep = net.bottleneck(h)
    for t in range(1, 17):
        grad, = torch.autograd.grad(deep[0, 0, t], x, retain_graph=True)
        assert grad[..., t].abs().max() > 0
        assert not grad[..., t+1:].count_nonzero()
    ema = make_model("ema_group_unet", unet_max_downsample_levels=3).adapter
    assert ema.quantum == 8 and len(ema.reduce[-1]) == 0
    assert ema.bottleneck[1].alpha == pytest.approx(1 - math.exp(-8 / 32))
    assert [layer.dilation[0] for layer in ema.bottleneck if isinstance(layer, cw.CausalConv1d)] == [1, 2, 4]
    for reduce in ema.reduce[:3]:
        depthwise, pointwise = reduce
        assert depthwise.groups == depthwise.in_channels and depthwise.stride == (2,)
        torch.testing.assert_close(depthwise.weight[0, 0], torch.tensor([.25, .5, .25]))
        assert pointwise.kernel_size == (1,)


def test_ema_and_past_only_center_against_scalar_recurrence():
    norm = cw.CausalGroupEMANorm(2, 8, 3.5).double()
    x = torch.randn(2, 8, 51, dtype=torch.float64)
    decay = math.exp(-1 / 3.5)
    mean, second = torch.zeros(2, 2, dtype=x.dtype), torch.ones(2, 2, dtype=x.dtype)
    prior = torch.zeros_like(x[..., 0])
    expected, centered = [], []
    for frame in x.unbind(-1):
        g = frame.reshape(2, 2, 4)
        mean = decay * mean + (1-decay) * g.mean(-1)
        second = decay * second + (1-decay) * g.square().mean(-1)
        expected.append(((g - mean[..., None]) * (second - mean.square() + norm.eps).rsqrt()[..., None]).reshape(2, 8))
        centered.append(frame - prior)
        prior = decay * prior + (1-decay) * frame
    y, state = norm.forward_state(x)
    torch.testing.assert_close(y, torch.stack(expected, -1), atol=2e-14, rtol=0)
    partial, stash = norm.forward_state(x[..., :21])
    tail, last = norm.forward_state(x[..., 21:], stash)
    torch.testing.assert_close(torch.cat((partial, tail), -1), y, atol=2e-14, rtol=0)
    torch.testing.assert_close(last, state, atol=2e-14, rtol=0)
    z, _ = cw.center_causal_inputs(x.transpose(1, 2), 3.5)
    torch.testing.assert_close(z, torch.stack(centered, 1), atol=2e-14, rtol=0)


@pytest.mark.parametrize("target,number", [("attn_cross_all", 16), ("attn_ffn_cross_all", 20)])
def test_fold_every_projection_nonzero_bit_exact(target, number):
    model = make_model("frame_ln_stationary", lora_targets=target, lora_rank=4, lora_ffn_rank=2)
    with torch.no_grad():
        modules = {k: m for k, m in model.named_modules() if isinstance(m, fw.LoRAProjection)}
        assert len(modules) == number
        for k, m in modules.items():
            assert m.a.out_features == (2 if k.endswith(("fc1", "fc2")) else 4)
            m.b.weight.normal_(std=.05)
        def outputs(m):
            enc = m.encode([x])
            return enc.last_hidden_state, m.whisper(encoder_outputs=enc, decoder_input_ids=ids).logits
        x, ids = torch.randn(31, 128), torch.tensor([TINY_PROMPT])
        before = outputs(model)
        ane.fold_lora_modules(model)
        assert not any(isinstance(m, fw.LoRAProjection) for m in model.modules())
        assert all(torch.equal(a, b) for a, b in zip(before, outputs(model)))


@pytest.mark.parametrize("mode", ["frame_ln_stationary", "ema_group_unet"])
def test_w8_coreml_graph_and_frontend_state(mode, tmp_path):
    ct = pytest.importorskip("coremltools")
    model = make_model(mode, causal_input_center_tau_bins=12., lora_targets="attn_ffn_cross_all",
                       unet_max_downsample_levels=3)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, fw.LoRAProjection):
                m.b.weight.normal_(std=.03)
        funcs = ane.build_functions(model, "ane_bc1s", "matmul4d", pass2_bins=32, prefill_len=4, cache_size=16)
        assert "pass2_bidir" not in funcs
        f = funcs["causal_step"][0].network.frontend
        smooth, halos = torch.zeros(f.smooth_state_shape), torch.zeros(f.unet_state_shape)
        state = model.init_incremental_state()
        blocks, bias = ane.day_affine(model, -1)
        for _ in range(3):
            x = torch.randn(1, 16, 128)
            _, native, state.smooth_halo, state.unet_halos = model._incremental_frontend(
                x, state.smooth_halo, state.unet_halos)
            y, smooth, halos = f(ane._bc(x), torch.ones(1, 1, 1, 16), blocks, bias, smooth, halos)
            torch.testing.assert_close(ane._seq(y), native, atol=1e-5, rtol=1e-5)
    # Every export tensor and its shape is identical to an explicitly pre-folded model.
    folded = ane.fold_lora_modules(copy.deepcopy(model))
    reference = ane.build_functions(folded, "ane_bc1s", "matmul4d", pass2_bins=32, prefill_len=4, cache_size=16)
    for name, (func, _) in funcs.items():
        assert not any(isinstance(m, fw.LoRAProjection) for m in func.modules())
        weights = dict(func.named_parameters())
        golden = dict(reference[name][0].named_parameters())
        assert weights.keys() == golden.keys()
        assert all(torch.equal(v, golden[k]) for k, v in weights.items())

    path = tmp_path / "bundle"
    ane.export_bundle(model, path, {}, {}, quant="w8", pass2_bins=32, prefill_len=4, cache_size=16)
    for name, package in (("causal_step", ane.ENCODER), ("decode_step_b3", ane.DECODER)):
        spec = ct.utils.load_spec(str(path / package))
        ops = next(iter(spec.mlProgram.functions[name].block_specializations.values())).operations
        assert any(op.type.startswith("constexpr_") for op in ops)
        assert not any("lora" in value.name.lower() for op in ops for value in op.outputs)
    runtime = ane.CoreMLV2dRuntime(path, "CPU_ONLY", cpu_state_io=True)
    state = model.init_incremental_state()
    for length in (16, 16, 7):
        raw = torch.randn(1, length, 128)
        hidden, _, state = model.encode_chunk_incremental(raw, state, final=length < 16)
        output = runtime.causal_step(raw[0].numpy())
        np.testing.assert_allclose(output["encoder_hidden"], hidden.numpy(), atol=.06, rtol=.02)
    with pytest.raises(ValueError, match="dual-mask"):
        runtime.pass2_bidir(raw[0].numpy())


def test_balancing_anchor_and_fast_word_range():
    ids = list(range(1000))
    days = np.array([10] * 990 + [41] * 10)
    rng = np.random.default_rng(3)
    order = cli.epoch_order(ids, days, 1., rng)
    assert 440 < sum(days[i] == 41 for i in order) < 560
    assert len(set(order)) < len(ids)
    assert cli.epoch_order(ids, days, 0., np.random.default_rng(3)) == np.random.default_rng(3).permutation(ids).tolist()
    day_input = nn.Linear(4, 2)
    refs = {n: p.detach().clone() for n, p in day_input.named_parameters()}
    with torch.no_grad():
        day_input.weight.add_(1.)
    loss = cli.day_anchor_penalty(day_input, refs)
    assert loss.item() == pytest.approx(8.0)
    loss.backward()
    torch.testing.assert_close(day_input.weight.grad, torch.full((2, 4), 2.0))
    assert all(t.grad is None for t in refs.values())
    assert wa.parse_warp_range("0.55,1.25") == (.55, 1.25)
    x, _, intervals = wa.augment_words(torch.randn(40, 8), "one two", [(0, 20), (20, 40)],
                                        rng=rng, word_warp_range=(.55, .55), word_warp_prob=1.,
                                        word_gain_sd=0., word_crop_prob=0.)
    assert len(x) == 22 and intervals == [(0, 11), (11, 22)]


def test_curriculum_every_layer_and_validation():
    assert cli.parse_curriculum("0:16,40:8,80:4,110:0") == ((0, 16), (40, 8), (80, 4), (110, 0))
    for bad in ("1:16,2:0", "0:-1,1:0", "0:1,0:0", "0:8"):
        with pytest.raises(ValueError):
            cli.parse_curriculum(bad)
    m = make_model("frame_ln_stationary")
    m.configure("fettuccine_finetune", "off")
    m.fast_causal_attn = False
    m.training_lookahead_bins = 4
    masks = []
    def capture(module, args, kwargs):
        masks.append(kwargs["attention_mask"].detach())
    handles = [layer.register_forward_pre_hook(capture, with_kwargs=True) for layer in m.whisper.model.encoder.layers]
    try:
        for training, budget in ((True, 4), (False, 0), (True, 0)):
            if training and not budget:
                m.training_lookahead_bins = 0
            m.train(training)
            masks.clear()
            m.encode([torch.randn(32, 128), torch.randn(31, 128)], apply_jitter=False)
            assert len(masks) == len(handles)
            for mask in masks:
                assert mask[0, 0, 12, 12 + budget] == 0
                assert mask[0, 0, 12, 13 + budget] < -1e6
    finally:
        for handle in handles:
            handle.remove()


def test_ctc_unnorm_true_high_blank_frames_and_finished_nbest():
    tok = DummyTokenizer({1: "a", 2: "b"})
    logits = torch.full((4, 28), -60.)
    logits[:, 0] = 0.
    logits[2, 2] = 1.
    lp = logits.log_softmax(-1)
    scorer = cw.PrefixBeamScorer(tok, lp, .6, None, 0., "unnorm")
    targets = cw.encode_ctc_text("ab")
    expected = -torch.nn.functional.ctc_loss(lp.clamp_min(-30.)[:, None], torch.tensor(targets),
                                             torch.tensor([4]), torch.tensor([2]), reduction="sum")
    assert scorer.score([(1, 2)], terminal=True)[0] == pytest.approx(expected.item() * .6)
    legacy = cw.PrefixBeamScorer(tok, lp, .6, None, 0.)
    assert legacy.score([(1, 2)], terminal=True) == [-math.inf]
    model = make_model("ema_group_unet")
    enc = model.encode([torch.randn(17, 128), torch.randn(19, 128)])
    for width in (3, 5, 8):
        baseline = model.streaming_beam(enc, TINY_PROMPT, [[4], []], 4, beam_size=width)
        result = model.streaming_beam(enc, TINY_PROMPT, [[4], []], 4, beam_size=width, save_nbest=3)
        assert baseline.tokens == result.tokens and baseline.ended == result.ended
        for row, hyps in enumerate(result.nbest):
            assert len({tuple(h["tokens"]) for h in hyps}) == len(hyps) == 3
            assert all(h["stop_token"] == model.whisper.config.eos_token_id for h in hyps)
            assert not row == 0 or all(h["tokens"][0] == 4 for h in hyps)
            assert [h["score"] for h in hyps] == sorted((h["score"] for h in hyps), reverse=True)


def write_export(path, trials):
    with h5py.File(path, "w") as f:
        f.attrs["source"] = "wairagkar2025"
        for index, session, values in trials:
            g = f.create_group(f"trial_{index:04d}")
            g["input_features"] = values
            g.attrs.update(w_index=index, session=session, sentence_label="Hello world", n_time_steps=len(values))


def test_overlap_guard_hashes_all_and_blocks_transformed_known_source(tmp_path):
    path, _ = _make_variable_length_cache_and_alignments(tmp_path, n_train=4, all_days=True)
    export = tmp_path / "w.hdf5"
    with h5py.File(path, "r+") as f:
        val = fd.CacheSplit(f, "val")
        test = f.create_group("test")
        test["day_idx"] = [0, 1]
        test["offsets"] = [0, 3, 9]
        test["spikes"] = np.arange(144, dtype=np.float32).reshape(9, 16)
        unique = np.full((17, 16), 5., dtype="f4")
        session = "t15_day900"
        write_export(export, [(0, np.bytes_("T15_DAY25"), unique * 2), (1, session, val.spikes(3).numpy()),
                              (2, session, test["spikes"][3:]), (3, session, unique), (4, session, unique)])
        del f["val/sentence"]  # screening must work without either held-out label dataset
        with h5py.File(export) as extra:
            train = fd.CacheSplit(f, "train")
            screened = fd.ExtraTrainSplit(f, train, [extra])
            assert screened.audit["official_trials"] == {"val": 4, "test": 2}
            assert screened.audit["excluded"] == dict(heldout=2, known_overlap=1, duplicate=1, unverified_chronology=0)
            assert screened.rows.tolist() == [3] and screened.extra_days[0] >= 100
            np.testing.assert_array_equal(screened.spikes(len(train.days)), unique)
            assert screened.reference(len(train.days)) == "Hello world"
            historical = fd.ExtraTrainSplit(f, train, [extra], latest_date="2023.12.31")
            assert not historical.extra_days and historical.audit["excluded"]["unverified_chronology"] == 2
            test["offsets"][-1] -= 1
            with pytest.raises(ValueError, match="Incomplete trial coverage"):
                fd.ExtraTrainSplit(f, train, [extra])


def test_packed_source_ids_and_chronology(tmp_path):
    official, _ = _make_variable_length_cache_and_alignments(tmp_path, n_train=4, all_days=True)
    packed = tmp_path / "extra.h5"
    with h5py.File(official, "r+") as f, h5py.File(packed, "w") as extra:
        f.copy("val", "test")
        f.copy("train", extra)
        extra.attrs["dataset"] = f.attrs["dataset"]
        g = extra["train"]
        g["w_session"] = np.array([b"t15_day25", b"t15_day025", b"t15_day900", b"t15_day999"])
        g["w_index"] = [0, 9001, 9002, 9003]
        g["day_idx"][:] = [0, 0, 1, 2]
        g["day"][:] = ["[2023,8,11]", "[2023,8,11]", "[2023,9,1]", "[2024,1,1]"]
        g["spikes"][:] += 5
        train = fd.CacheSplit(f, "train")
        screened = fd.ExtraTrainSplit(f, train, [extra], latest_date="2023.12.31")
        assert screened.rows.tolist() == [1, 2] and screened.extra_days == [100, 101]
        assert screened.audit["excluded"] == dict(heldout=0, known_overlap=1, duplicate=0, unverified_chronology=1)
        g["w_session"][0] = b"invalid"
        with pytest.raises(ValueError, match="source trial identity"):
            fd.ExtraTrainSplit(f, train, [extra])


def test_two_epoch_output_kd_cli_and_replay(tmp_path, monkeypatch):
    path, align = _make_variable_length_cache_and_alignments(tmp_path, in_channels=128, n_train=4, all_days=True)
    teacher_dir = tmp_path / "teacher"
    backbone, _ = make_tiny_whisper(teacher_dir / "backbone")
    backbone.config.eos_token_id = 15  # lexical IDs 4..11 lie below EOS, as in production
    backbone.save_pretrained(teacher_dir / "backbone")
    arch = dict(widths=list(TINY_WIDTHS), day_input_mode="shift_scale_ortho", day_ids=[0, 1])
    teacher = fw.FettuccineWhisper(backbone, in_channels=128, **arch)
    with torch.no_grad():
        teacher.day_input.maps["0"].bias.fill_(.25)
    manifest = json.loads(align.with_suffix(".json").read_text())["manifest"]
    fd.save_checkpoint(teacher_dir / "BEST.pt", dict(model=fd.learned_state(teacher), architecture=arch,
                                                     manifest=manifest, in_channels=128))
    # Exercise native converter input in the training CLI, preserving the official alignment manifest.
    with h5py.File(path, "r+") as f:
        f.copy("val", "test")
        del f["test/sentence"]
    extra = tmp_path / "extra.hdf5"
    write_export(extra, [(9000, "t15_day999", np.full((24, 128), .2, dtype="f4"))])
    out = tmp_path / "student"
    monkeypatch.setitem(cli.align_mod.HISTORICAL_MAX_DAY, ("brandman_2024_text", 128), 1)
    options = [
        "--cache", str(path), "--alignments", str(align), "--out", str(out),
        "--hf-model", str(teacher_dir / "backbone"), "--teacher-ckpt", str(teacher_dir / "BEST.pt"),
        "--extra-train-h5", str(extra), "--all-days", "--val-only", "--device", "cpu",
        "--adapter-widths", "16,8,8,8", "--max-source-positions", "68", "--prefix-sink-bins", "4",
        "--unet-causal-mode", "ema_group_unet", "--unet-max-downsample-levels", "3",
        "--causal-input-center-tau-bins", "8", "--lora-targets", "attn_ffn_cross_all",
        "--lora-rank", "2", "--lora-ffn-rank", "3", "--lora-start-epoch", "0",
        "--day-input-mode", "shift_scale_ortho", "--init-from-teacher", "day_only",
        "--day-anchor-l2", ".5", "--day-balanced-sampling", ".5", "--day-weight-decay", "0",
        "--lookahead-curriculum", "0:4,1:0", "--word-warp-range", "0.55,1.25", "--word-warp-prob", ".5",
        "--kd-hidden-weight", "0", "--kd-dec-hidden-weight", "0", "--kd-logit-weight", ".60",
        "--kd-logit-mode", "full_vocab", "--dual-mask-bidir-prob", "0", "--max-epochs", "2",
        "--eval-every", "1", "--max-tokens", "3", "--batch-size", "3", "--micro-batch-size", "2",
        "--final-flush-pad-ms", "0", "--prefix-eval-max-trials", "2",
    ]
    cli.run(cli.parser().parse_args(options))
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert [r["training_lookahead_bins"] for r in log] == [4, 0]
    assert all(r["kd_logit_loss"] > 0 and r["kd_hidden_loss"] == 0 for r in log)
    assert all(math.isfinite(r["loss"]) and r["steps"] == 2 for r in log)
    state = torch.load(out / "LAST.pt", weights_only=True)
    assert state["optimizer"]["param_groups"][-1]["weight_decay"] == 0
    info = fd.read_run_info(out)
    assert info["settings"]["extra_train_audit"]["admitted"] == 1 and info["extra_day_ids"] == [100]
    cli.run(cli.parser().parse_args([*options, "--resume"]))
    args = replay.parser().parse_args([
        "--cache", str(path), "--alignments", str(align), "--checkpoint-dir", str(out), "--out", str(tmp_path / "eval"),
        "--all-days", "--val-only", "--device", "cpu", "--chunk-ms", "320", "--policies", "la3",
        "--beam-sizes", "1,3,5,8", "--save-nbest", "3", "--ctc-scorer-mode", "unnorm",
        "--max-tokens", "3", "--max-trials", "2", "--batch-size", "2",
    ])
    replay.run(args)
    for width in (1, 3, 5, 8):
        rows = (tmp_path / f"eval/beam_{width}/chunk_320_la3.jsonl").read_text().splitlines()
        assert len(rows) == 2
        for row in map(json.loads, rows):
            assert "nbest" in row
            if width > 1:
                assert row["nbest"] and all(math.isfinite(h["score"]) for h in row["nbest"])


def test_compiled_output_only_kd_backward(monkeypatch):
    model = make_model("ema_group_unet", lora_targets="attn_ffn_cross_all", lora_rank=2)
    model.configure("fettuccine_finetune", "off")
    teacher = fw.FettuccineWhisper(_make_tiny_backbone(max_source_positions=68),
                                   widths=TINY_WIDTHS, in_channels=128)
    teacher.configure("zero_shot", "off")
    teacher.eval().requires_grad_(False)
    fd.compile_for_training(model, backend="aot_eager")
    fd.compile_for_training(teacher, backend="aot_eager")
    monkeypatch.setattr(cli, "_active_kd_window", lambda *a, **k: pytest.fail("unused hidden teacher target"))
    examples = [dict(spikes=torch.randn(16, 128), target=[5, 6, 100], crop_target=[],
                     crop_bins=0, ctc_target=[2, 3], active_bins=(0, 16), is_silent=False)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    stats = cli.train_dual_view_batch(model, optimizer, examples, TINY_PROMPT, 1, torch.device("cpu"),
                                      crop_weight=0., lambda_ctc=.2, silence_ctc_weight=.2,
                                      teacher=teacher, kd_hidden_weight=0., kd_dec_hidden_weight=0.,
                                      kd_logit_weight=.6, kd_logit_mode="full_vocab")
    assert stats["kd_hidden_loss"] == 0. and stats["kd_logit_loss"] > 0.
    for mod in model.modules():
        if isinstance(mod, fw.LoRAProjection):
            assert mod.a.weight.grad is not None and mod.b.weight.grad is not None
            assert mod.b.weight.grad.isfinite().all()


def test_frame_ln_stationary_conversational_incremental_and_coreml_bench_guards(tmp_path):
    from types import SimpleNamespace
    import bench_coreml_v2d as bench
    import eval_conversational_streaming as conv_eval

    model = make_model("frame_ln_stationary", lora_targets="attn_ffn_cross_all", lora_rank=2)
    model.eval()
    tok = SimpleNamespace(prefix_tokens=list(TINY_PROMPT))
    args = SimpleNamespace(policy="confla3_075_hyst015")
    dec = conv_eval.Decoder(model, tok, args, use_incremental=True)
    raw = torch.randn(32, 128)
    assert dec._can_incremental_for(raw) is True

    # Verify bench_coreml_v2d.read_reference accepts frame_ln_stationary checkpoints.
    ckpt_dir = tmp_path / "stat_ckpt"
    ckpt_dir.mkdir()
    model.whisper.save_pretrained(ckpt_dir / "backbone")
    from transformers import WhisperTokenizerFast
    # Write minimal tokenizer + run.json + BEST.pt matching cw.load_causal_model
    config = dict(
        in_channels=128, widths=list(TINY_WIDTHS), lookahead_bins=0, chunk_bins=16,
        prefix_sink_bins=4, causal_unet=True, unet_causal_mode="frame_ln_stationary",
        unet_max_downsample_levels=0, ctc_tap="encoder", ctc_weight=0.25,
        lora_targets="attn_ffn_cross_all", lora_rank=2, lora_ffn_rank=2,
        day_input_mode="none", max_source_positions=68,
    )
    manifest = {"split": "val", "trials": 2}
    fd.write_json(ckpt_dir / "run.json", {"config": config, "manifest": manifest})
    fd.save_checkpoint(ckpt_dir / "BEST.pt", {"config": config, "manifest": manifest, "model": cw.learned_state(model)})
    # Mock load_causal_model to avoid needing tokenizer files on disk for tiny config
    orig_load = cw.load_causal_model
    try:
        cw.load_causal_model = lambda d: (make_model("frame_ln_stationary", lora_targets="attn_ffn_cross_all", lora_rank=2), tok)
        loaded, loaded_tok, info, sha = bench.read_reference(ckpt_dir)
        assert loaded.unet_causal_mode == "frame_ln_stationary"
        assert loaded_tok is tok and info["config"] == config and len(sha) == 64
    finally:
        cw.load_causal_model = orig_load
